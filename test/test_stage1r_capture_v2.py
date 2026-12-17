"""Blind contract and adversarial tests for `read2iso.stage1r.capture_v2` (M12.5-T3).

Written strictly against `src/read2iso/stage1r/capture_v2.pyi` and the public sibling
`.pyi` stubs (`bench.pyi`, `observation_v2.pyi`, `calibration_eval.pyi`).
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.calibration_eval import (
    CrossPlatformPairResult,
    EMAuditSummary,
    audit_phase2_em_records,
)
from read2iso.stage1r.capture_v2 import (
    CAPTURE_V2_SCHEMA_VERSION,
    NUISANCE_FEATURE_NAMES,
    HierarchicalCaptureCalibrator,
    HierarchicalCaptureConfig,
    TranscriptNuisanceFeatures,
    evaluate_hierarchical_cross_platform_pair,
    extract_transcript_nuisance_features,
    fit_hierarchical_calibrators,
    load_hierarchical_calibrator,
    resolve_d037_forbidden_genes,
    save_hierarchical_calibrator,
    strip_ensembl_version,
)
from read2iso.stage1r.observation_v2 import (
    PlatformType,
    RegularizedEMConfig,
    fit_regularized_phase2_em,
)


def _make_record(
    matrix: np.ndarray,
    *,
    gene_id: str = "ENSG00000100001.1",
    sample_id: str = "S1",
    time: float = 0.0,
    replicate: int = 0,
) -> ReadLikelihoods:
    csr = sparse.csr_array(np.asarray(matrix, dtype=np.float64))
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=time, replicate=replicate, a=csr)


def _simulate_gene_reads(
    rng: np.random.Generator,
    true_pi: np.ndarray,
    capture_w: np.ndarray,
    n_reads: int,
    *,
    ambiguity: float = 0.06,
) -> np.ndarray:
    """Simulate a column-stochastic read-likelihood matrix under capture bias `capture_w`.

    Read types are drawn from `Q @ theta` where `theta_k proportional to capture_w[k] * true_pi[k]`
    and each column of `Q` sums to 1.0, so capture-corrected Phase-2 EM recovers `true_pi`.
    """
    k = true_pi.shape[0]
    theta = true_pi * capture_w
    theta = theta / np.sum(theta)
    if k == 1 or ambiguity <= 0.0:
        q_mat = np.eye(k, dtype=np.float64)
    else:
        off = ambiguity / (k - 1)
        q_mat = np.full((k, k), off, dtype=np.float64)
        np.fill_diagonal(q_mat, 1.0 - ambiguity)
    mix_probs = q_mat @ theta
    counts = rng.multinomial(n_reads, mix_probs)
    rows = [np.tile(q_mat[t_idx], (int(cnt), 1)) for t_idx, cnt in enumerate(counts) if cnt > 0]
    return np.vstack(rows)


def _true_level1_log_effect(
    platform: PlatformType,
    feat: TranscriptNuisanceFeatures,
    *,
    short_hinge_nt: float = 700.0,
    long_hinge_nt: float = 4000.0,
) -> float:
    """Synthetic linear nuisance effect in the Level-1 feature basis (centered across ONT_CDNA / PACBIO_KINNEX)."""
    log_len = float(np.log(float(feat.length) / 1800.0))
    short_h = max(0.0, float(np.log(short_hinge_nt / float(feat.length))))
    long_h = max(0.0, float(np.log(float(feat.length) / long_hinge_nt)))
    gc_c = feat.gc - 0.50
    gc_diff = feat.gc5 - feat.gc3
    polya = feat.internal_polya_density

    # Antisymmetric across ONT_CDNA vs PACBIO_KINNEX so relative platform capture is exact.
    delta = -0.35 * log_len + 0.30 * short_h - 0.45 * long_h - 1.40 * gc_c + 0.55 * gc_diff + 0.80 * polya
    if platform == "ONT_CDNA":
        return delta
    if platform == "PACBIO_KINNEX":
        return -delta
    if platform == "ONT_DRNA":
        return 0.5 * delta
    return 0.0


def _build_synthetic_cohort(
    *,
    n_genes: int = 10,
    n_contexts: int = 5,
    seed: int = 202605,
    include_level2_residuals: bool = True,
    reads_per_gene: float = 10_000.0,
    platforms: tuple[PlatformType, ...] = ("ONT_CDNA", "PACBIO_KINNEX"),
) -> tuple[
    dict[str, dict[PlatformType, dict[str, dict[str, float]]]],
    dict[str, SplitRole],
    dict[str, TranscriptNuisanceFeatures],
    dict[str, tuple[str, ...]],
    dict[PlatformType, dict[str, float]],
]:
    """Build a multi-context, multi-platform synthetic training cohort with known L1 + L2 capture bias."""
    rng = np.random.default_rng(seed)
    features: dict[str, TranscriptNuisanceFeatures] = {}
    gene_to_txs: dict[str, tuple[str, ...]] = {}
    true_weights: dict[PlatformType, dict[str, float]] = {p: {} for p in platforms}

    # Three distinct length/GC/poly(A) archetypes per gene to span all 6 Level-1 nuisance features.
    length_archetypes = (480, 1850, 5600)
    gc_archetypes = (0.36, 0.50, 0.66)
    gc5_offsets = (-0.12, 0.02, 0.14)
    polya_archetypes = (0.24, 0.04, 0.00)

    for g_idx in range(n_genes):
        gid = f"ENSG000001{g_idx:05d}.1"
        chrom = f"chr{(g_idx % 5) + 1}"  # chr1..chr5 (all outside D037 chr8/9/18)
        tx_ids: list[str] = []
        raw_l2 = rng.uniform(-0.55, 0.55, size=3) if include_level2_residuals else np.zeros(3, dtype=np.float64)
        raw_l2 = raw_l2 - np.mean(raw_l2)

        for k in range(3):
            tid = f"ENST000002{g_idx:03d}{k:02d}.1"
            tx_ids.append(tid)
            length = int(round(length_archetypes[k] * float(rng.uniform(0.85, 1.18))))
            gc = float(np.clip(gc_archetypes[k] + rng.uniform(-0.04, 0.04), 0.25, 0.78))
            gc5 = float(np.clip(gc + 0.5 * gc5_offsets[k] + rng.uniform(-0.03, 0.03), 0.15, 0.88))
            gc3 = float(np.clip(gc - 0.5 * gc5_offsets[k] + rng.uniform(-0.03, 0.03), 0.15, 0.88))
            polya = float(np.clip(polya_archetypes[k] + rng.uniform(0.0, 0.08), 0.0, 0.50))
            feat = TranscriptNuisanceFeatures(
                transcript_id=tid,
                gene_id=gid,
                length=length,
                gc=gc,
                gc5=gc5,
                gc3=gc3,
                internal_polya_density=polya,
                chromosome=chrom,
            )
            features[tid] = feat

            for plat in platforms:
                l1 = _true_level1_log_effect(plat, feat)
                if plat == "ONT_CDNA":
                    l2 = float(raw_l2[k])
                elif plat == "PACBIO_KINNEX":
                    l2 = -float(raw_l2[k])
                else:
                    l2 = 0.0
                true_weights[plat][tid] = float(np.exp(l1 + l2))

        gene_to_txs[gid] = tuple(tx_ids)

    counts_by_context: dict[str, dict[PlatformType, dict[str, dict[str, float]]]] = {}
    split_roles: dict[str, SplitRole] = {}
    for c_idx in range(n_contexts):
        ctx_id = f"CTX_TRAIN_{c_idx}"
        split_roles[ctx_id] = "train"
        counts_by_context[ctx_id] = {p: {} for p in platforms}
        for gid, tx_ids in gene_to_txs.items():
            # Draw well-expressed molar proportions (>= 0.12) across isoforms.
            pi = rng.dirichlet(np.array([3.0, 3.0, 3.0], dtype=np.float64))
            pi = np.clip(pi, 0.12, 0.76)
            pi = pi / np.sum(pi)
            for plat in platforms:
                w = np.array([true_weights[plat][tid] for tid in tx_ids], dtype=np.float64)
                obs_prop = (pi * w) / np.sum(pi * w)
                counts_by_context[ctx_id][plat][gid] = {
                    tid: float(reads_per_gene * obs_prop[k]) for k, tid in enumerate(tx_ids)
                }

    return counts_by_context, split_roles, features, gene_to_txs, true_weights


class TestConstantsAndEnsemblD037Helpers:
    def test_module_constants_match_contract(self) -> None:
        assert isinstance(CAPTURE_V2_SCHEMA_VERSION, str)
        assert len(CAPTURE_V2_SCHEMA_VERSION.strip()) > 0
        assert NUISANCE_FEATURE_NAMES == (
            "log_length",
            "short_hinge_lt700",
            "long_hinge_gt4000",
            "gc",
            "gc5_minus_gc3",
            "internal_polya_density",
        )

    def test_strip_ensembl_version_exact_versioned_unversioned_and_spikeins(self) -> None:
        assert strip_ensembl_version("ENSG00000009307.16") == "ENSG00000009307"
        assert strip_ensembl_version("ENSG00000009307.99") == "ENSG00000009307"
        assert strip_ensembl_version("ENST00000372839.7") == "ENST00000372839"
        assert strip_ensembl_version("ENSG00000009307") == "ENSG00000009307"
        assert strip_ensembl_version("SIRV101") == "SIRV101"
        assert strip_ensembl_version("ERCC-00002") == "ERCC-00002"
        # Idempotency
        for ident in ("ENSG00000009307.16", "ENST00000372839.7", "ENSG00000009307", "SIRV101"):
            stripped = strip_ensembl_version(ident)
            assert strip_ensembl_version(stripped) == stripped

    def test_resolve_d037_forbidden_genes_chrom_normalization_and_reporting_union(self) -> None:
        gene_chromosomes = {
            "ENSG00000009307.16": "8",
            "ENSG00000100002.4": "chr9",
            "ENSG00000100003": "CHR18",
            "ENSG00000100004.2": "chr1",
            "ENSG00000100005.5": "chr2",
        }
        reporting_genes = ("ENSG00000100005.5", "ENSG00000999999.12")
        forbidden = resolve_d037_forbidden_genes(
            confirmation_chromosomes=("chr8", "9", "CHR18"),
            reporting_gene_ids=reporting_genes,
            gene_chromosomes=gene_chromosomes,
        )

        assert isinstance(forbidden, frozenset)
        # Confirmation-chromosome genes (exact + version-stripped)
        assert "ENSG00000009307.16" in forbidden
        assert "ENSG00000009307" in forbidden
        assert "ENSG00000100002.4" in forbidden
        assert "ENSG00000100002" in forbidden
        assert "ENSG00000100003" in forbidden
        # M02 reporting genes union (both present in gene_chromosomes and absent from it)
        assert "ENSG00000100005.5" in forbidden
        assert "ENSG00000100005" in forbidden
        assert "ENSG00000999999.12" in forbidden
        assert "ENSG00000999999" in forbidden
        # Non-confirmation, non-reporting gene must NOT be forbidden
        assert "ENSG00000100004.2" not in forbidden
        assert "ENSG00000100004" not in forbidden

    def test_resolve_d037_forbidden_genes_no_chromosome_prefix_collisions(self) -> None:
        gene_chromosomes = {
            "ENSG_CHR8.1": "chr8",
            "ENSG_8.2": "8",
            "ENSG_CHR8_UPPER.3": "CHR8",
            "ENSG_CHR18.1": "chr18",
            "ENSG_CHR1.1": "chr1",
        }
        forbidden = resolve_d037_forbidden_genes(
            confirmation_chromosomes=("8",),
            reporting_gene_ids=(),
            gene_chromosomes=gene_chromosomes,
        )
        assert {"ENSG_CHR8.1", "ENSG_CHR8", "ENSG_8.2", "ENSG_8", "ENSG_CHR8_UPPER.3", "ENSG_CHR8_UPPER"} <= forbidden
        assert "ENSG_CHR18.1" not in forbidden
        assert "ENSG_CHR18" not in forbidden
        assert "ENSG_CHR1.1" not in forbidden

    def test_resolve_d037_forbidden_genes_empty_inputs(self) -> None:
        forbidden = resolve_d037_forbidden_genes(
            confirmation_chromosomes=(),
            reporting_gene_ids=(),
            gene_chromosomes={"ENSG00000100001.1": "chr1"},
        )
        assert forbidden == frozenset()


class TestDataModelValidation:
    def test_transcript_nuisance_features_valid_boundaries_and_frozen(self) -> None:
        feat_min = TranscriptNuisanceFeatures(
            transcript_id="ENST000001.1",
            gene_id="ENSG000001.1",
            length=1,
            gc=0.0,
            gc5=0.0,
            gc3=0.0,
            internal_polya_density=0.0,
        )
        assert isinstance(feat_min.chromosome, str)

        feat_max = TranscriptNuisanceFeatures(
            transcript_id="ENST000002.1",
            gene_id="ENSG000002.1",
            length=12_345,
            gc=1.0,
            gc5=1.0,
            gc3=1.0,
            internal_polya_density=1.0,
            chromosome="chr1",
        )
        assert feat_max.chromosome == "chr1"

        with pytest.raises(dataclasses.FrozenInstanceError):
            feat_min.gc = 0.5  # type: ignore[misc]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"transcript_id": ""},
            {"gene_id": ""},
            {"length": 0},
            {"length": -150},
            {"gc": -0.01},
            {"gc": 1.01},
            {"gc": float("nan")},
            {"gc": float("inf")},
            {"gc5": -0.001},
            {"gc5": 1.001},
            {"gc5": float("nan")},
            {"gc3": -0.1},
            {"gc3": 1.2},
            {"gc3": float("-inf")},
            {"internal_polya_density": -0.01},
            {"internal_polya_density": 1.01},
            {"internal_polya_density": float("nan")},
            {"internal_polya_density": float("inf")},
        ],
    )
    def test_transcript_nuisance_features_rejects_invalid_values(self, overrides: dict[str, object]) -> None:
        kwargs: dict[str, object] = {
            "transcript_id": "ENST000001.1",
            "gene_id": "ENSG000001.1",
            "length": 1000,
            "gc": 0.5,
            "gc5": 0.5,
            "gc3": 0.5,
            "internal_polya_density": 0.05,
        }
        kwargs.update(overrides)
        with pytest.raises(ValueError):
            TranscriptNuisanceFeatures(**kwargs)  # type: ignore[arg-type]

    def test_hierarchical_capture_config_defaults_boundaries_and_frozen(self) -> None:
        cfg = HierarchicalCaptureConfig()
        assert 0.0 < cfg.short_hinge_nt < cfg.long_hinge_nt
        assert cfg.ridge_lambda >= 0.0
        assert cfg.eb_tau > 0.0
        assert 0.0 < cfg.min_expr_prop < 1.0
        assert cfg.min_gene_reads > 0.0
        assert cfg.log_eps > 0.0
        assert 0.0 < cfg.min_weight < cfg.max_weight
        assert cfg.max_isoforms_per_gene >= 2
        assert cfg.terminal_window_nt >= 1
        assert cfg.polya_window_nt >= 1
        assert 0.0 < cfg.polya_min_a_fraction <= 1.0

        # Boundary valid values
        cfg_edge = HierarchicalCaptureConfig(
            short_hinge_nt=100.0,
            long_hinge_nt=200.0,
            ridge_lambda=0.0,
            eb_tau=0.01,
            min_expr_prop=0.001,
            min_gene_reads=1.0,
            log_eps=1e-9,
            min_weight=0.01,
            max_weight=100.0,
            max_isoforms_per_gene=2,
            terminal_window_nt=1,
            polya_window_nt=1,
            polya_min_a_fraction=1.0,
        )
        assert cfg_edge.ridge_lambda == 0.0
        assert cfg_edge.max_isoforms_per_gene == 2

        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.eb_tau = 5.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        "overrides",
        [
            {"short_hinge_nt": 0.0},
            {"short_hinge_nt": -100.0},
            {"short_hinge_nt": 4000.0, "long_hinge_nt": 4000.0},
            {"short_hinge_nt": 5000.0, "long_hinge_nt": 4000.0},
            {"short_hinge_nt": float("nan")},
            {"long_hinge_nt": float("inf")},
            {"ridge_lambda": -1e-6},
            {"ridge_lambda": float("nan")},
            {"eb_tau": 0.0},
            {"eb_tau": -2.0},
            {"eb_tau": float("nan")},
            {"eb_tau": float("inf")},
            {"min_expr_prop": 0.0},
            {"min_expr_prop": 1.0},
            {"min_expr_prop": -0.05},
            {"min_expr_prop": 1.5},
            {"min_gene_reads": 0.0},
            {"min_gene_reads": -10.0},
            {"log_eps": 0.0},
            {"log_eps": -1e-6},
            {"min_weight": 0.0},
            {"min_weight": -0.5},
            {"min_weight": 1.0, "max_weight": 1.0},
            {"min_weight": 5.0, "max_weight": 2.0},
            {"max_isoforms_per_gene": 1},
            {"max_isoforms_per_gene": 0},
            {"terminal_window_nt": 0},
            {"terminal_window_nt": -5},
            {"polya_window_nt": 0},
            {"polya_window_nt": -1},
            {"polya_min_a_fraction": 0.0},
            {"polya_min_a_fraction": -0.2},
            {"polya_min_a_fraction": 1.01},
        ],
    )
    def test_hierarchical_capture_config_rejects_invalid_values(self, overrides: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            HierarchicalCaptureConfig(**overrides)  # type: ignore[arg-type]


class TestExtractTranscriptNuisanceFeatures:
    def test_extract_plain_and_gzipped_fasta_gencode_and_spikein_headers(self, tmp_path: Path) -> None:
        seq_gencode = "GGGGCCCCGGGGCCCCGGGG" + ("AT" * 30) + "AAAATTTTAAAATTTTAAAA"  # 100 nt
        seq_spikein = "GCGC" * 20  # 80 nt, 100% GC

        fasta_text = (
            ">ENST00000100001.2|ENSG00000009307.16|OTTHUMG00000001|OTTHUMT00000001|CSDE1-201|CSDE1|100|protein_coding|\n"
            f"{seq_gencode[:50]}\n"
            f"{seq_gencode[50:]}\n"
            ">SIRV101\n"
            f"{seq_spikein}\n"
        )

        plain_fa = tmp_path / "transcripts.fa"
        gz_fa = tmp_path / "transcripts.fa.gz"
        plain_fa.write_text(fasta_text, encoding="utf-8")
        with gzip.open(gz_fa, "wt", encoding="utf-8") as fh:
            fh.write(fasta_text)

        chrom_map = {"ENSG00000009307": "chr8"}
        from_plain = extract_transcript_nuisance_features(
            plain_fa,
            terminal_window_nt=20,
            polya_window_nt=20,
            polya_min_a_fraction=0.75,
            gene_chromosomes=chrom_map,
        )
        from_gz = extract_transcript_nuisance_features(
            str(gz_fa),
            terminal_window_nt=20,
            polya_window_nt=20,
            polya_min_a_fraction=0.75,
            gene_chromosomes=chrom_map,
        )

        assert from_plain == from_gz
        assert set(from_plain.keys()) == {"ENST00000100001.2", "SIRV101"}

        f_gencode = from_plain["ENST00000100001.2"]
        assert f_gencode.transcript_id == "ENST00000100001.2"
        assert f_gencode.gene_id == "ENSG00000009307.16"
        assert f_gencode.length == 100
        assert f_gencode.gc == pytest.approx(0.20, abs=1e-12)
        assert f_gencode.gc5 == pytest.approx(1.0, abs=1e-12)
        assert f_gencode.gc3 == pytest.approx(0.0, abs=1e-12)
        assert f_gencode.chromosome == "chr8"

        f_spike = from_plain["SIRV101"]
        assert f_spike.transcript_id == "SIRV101"
        assert f_spike.gene_id == "SIRV101"
        assert f_spike.length == 80
        assert f_spike.gc == pytest.approx(1.0, abs=1e-12)
        assert f_spike.gc5 == pytest.approx(1.0, abs=1e-12)
        assert f_spike.gc3 == pytest.approx(1.0, abs=1e-12)
        assert f_spike.internal_polya_density == pytest.approx(0.0, abs=1e-12)

    def test_extract_exact_gc_gc5_gc3_multiline_lowercase_and_short_seq(self, tmp_path: Path) -> None:
        # 5' 20 nt: 5 G/C + 15 A/T -> gc5 = 0.25
        # middle 40 nt: 20 G/C + 20 A/T -> 0.50
        # 3' 20 nt: 15 G/C + 5 A/T -> gc3 = 0.75
        # overall 80 nt: 40 G/C -> gc = 0.50
        seg5 = "gcgcg" + "atatt" * 3
        seg_mid = ("gc" * 10) + ("at" * 10)
        seg3 = "GCGCGCGCGCGCGCG" + "atata"
        seq_mixed = seg5 + seg_mid + seg3
        assert len(seq_mixed) == 80

        # Short transcript (< terminal_window_nt=20): 6 GC, 4 AT -> gc == gc5 == gc3 == 0.60
        seq_short = "GGCCgcATAT"

        fa = tmp_path / "mixed.fa"
        fa.write_text(
            f">ENST_MIX.1|ENSG_MIX.1\n{seq_mixed[:25]}\n{seq_mixed[25:55]}\n{seq_mixed[55:]}\n"
            f">ENST_SHORT.1|ENSG_SHORT.1\n{seq_short}\n",
            encoding="utf-8",
        )
        feats = extract_transcript_nuisance_features(fa, terminal_window_nt=20, polya_window_nt=10, polya_min_a_fraction=0.8)

        f_mix = feats["ENST_MIX.1"]
        assert f_mix.length == 80
        assert f_mix.gc == pytest.approx(0.50, abs=1e-12)
        assert f_mix.gc5 == pytest.approx(0.25, abs=1e-12)
        assert f_mix.gc3 == pytest.approx(0.75, abs=1e-12)

        f_short = feats["ENST_SHORT.1"]
        assert f_short.length == 10
        assert f_short.gc == pytest.approx(0.60, abs=1e-12)
        assert f_short.gc5 == pytest.approx(0.60, abs=1e-12)
        assert f_short.gc3 == pytest.approx(0.60, abs=1e-12)

    def test_extract_excludes_terminal_3prime_polya_tail_but_detects_internal_polya_tract(self, tmp_path: Path) -> None:
        # Adversarial check: terminal 3' poly(A) tail of length polya_window_nt=20 must NOT count as internal poly(A).
        seq_terminal_tail_only = ("GCGC" * 25) + ("A" * 20)  # 120 nt; interior has 0 A's, terminal 20 nt is pure poly(A)
        seq_one_internal_tract = ("GCGC" * 10) + ("A" * 20) + ("GCGC" * 15)  # 120 nt; 1 internal 20-nt A tract
        seq_two_internal_tracts = ("GCGC" * 5) + ("A" * 20) + ("GCGC" * 5) + ("A" * 20) + ("GCGC" * 10)  # 120 nt; 2 tracts
        seq_short_all_a = "A" * 20  # length == polya_window_nt -> entire sequence is excluded as terminal 3' window

        fa = tmp_path / "polya.fa"
        fa.write_text(
            f">TX_TAIL_ONLY|G1\n{seq_terminal_tail_only}\n"
            f">TX_INTERNAL_1|G1\n{seq_one_internal_tract}\n"
            f">TX_INTERNAL_2|G1\n{seq_two_internal_tracts}\n"
            f">TX_SHORT_ALL_A|G1\n{seq_short_all_a}\n",
            encoding="utf-8",
        )
        feats = extract_transcript_nuisance_features(
            fa,
            terminal_window_nt=20,
            polya_window_nt=20,
            polya_min_a_fraction=0.75,
        )

        assert feats["TX_TAIL_ONLY"].internal_polya_density == pytest.approx(0.0, abs=1e-12)
        assert feats["TX_SHORT_ALL_A"].internal_polya_density == pytest.approx(0.0, abs=1e-12)
        assert feats["TX_INTERNAL_1"].internal_polya_density > 0.0
        assert feats["TX_INTERNAL_2"].internal_polya_density > feats["TX_INTERNAL_1"].internal_polya_density
        assert feats["TX_INTERNAL_2"].internal_polya_density <= 1.0

    def test_extract_gene_chromosomes_lookup_exact_and_stripped(self, tmp_path: Path) -> None:
        fa = tmp_path / "chroms.fa"
        fa.write_text(
            ">ENST1.1|ENSG00000100001.4\n" + ("ACGT" * 20) + "\n"
            ">ENST2.1|ENSG00000100002.16\n" + ("ACGT" * 20) + "\n"
            ">ENST3.1|ENSG00000100003.1\n" + ("ACGT" * 20) + "\n",
            encoding="utf-8",
        )
        feats = extract_transcript_nuisance_features(
            fa,
            gene_chromosomes={
                "ENSG00000100001.4": "chr1",  # exact versioned match
                "ENSG00000100002": "chr18",  # version-stripped base match
            },
        )
        assert feats["ENST1.1"].chromosome == "chr1"
        assert feats["ENST2.1"].chromosome == "chr18"
        assert feats["ENST3.1"].chromosome == ""

    def test_extract_rejects_invalid_parameters_and_missing_file(self, tmp_path: Path) -> None:
        fa = tmp_path / "ok.fa"
        fa.write_text(">T1|G1\nACGTACGTACGT\n", encoding="utf-8")

        with pytest.raises(ValueError):
            extract_transcript_nuisance_features(fa, terminal_window_nt=0)
        with pytest.raises(ValueError):
            extract_transcript_nuisance_features(fa, polya_window_nt=0)
        with pytest.raises(ValueError):
            extract_transcript_nuisance_features(fa, polya_min_a_fraction=0.0)
        with pytest.raises(ValueError):
            extract_transcript_nuisance_features(fa, polya_min_a_fraction=1.1)
        with pytest.raises((FileNotFoundError, OSError)):
            extract_transcript_nuisance_features(tmp_path / "does_not_exist.fa")


class TestFitHierarchicalCalibratorsGuardsAndShrinkage:
    @pytest.mark.parametrize("bad_role", ["val", "test", "confirmation_locked", None])
    def test_split_leakage_guard_rejects_non_train_and_missing_direct_contexts(
        self,
        bad_role: SplitRole | None,
    ) -> None:
        counts, split_roles, features, _, _ = _build_synthetic_cohort(n_genes=4, n_contexts=2, seed=101)
        tampered_roles = dict(split_roles)
        if bad_role is None:
            del tampered_roles["CTX_TRAIN_1"]
        else:
            tampered_roles["CTX_TRAIN_1"] = bad_role

        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(
                counts,
                sample_split_roles=tampered_roles,
                features_by_transcript=features,
            )

    @pytest.mark.parametrize("bad_role", ["val", "test", "confirmation_locked", None])
    def test_split_leakage_guard_rejects_non_train_and_missing_sample_id_map(
        self,
        bad_role: SplitRole | None,
    ) -> None:
        counts, split_roles, features, _, _ = _build_synthetic_cohort(n_genes=4, n_contexts=2, seed=102)
        sample_id_map: dict[tuple[str, PlatformType], str] = {
            ("CTX_TRAIN_0", "ONT_CDNA"): "SAMPLE_ONT_0",
            ("CTX_TRAIN_0", "PACBIO_KINNEX"): "SAMPLE_PB_0",
            ("CTX_TRAIN_1", "ONT_CDNA"): "SAMPLE_ONT_1",
            ("CTX_TRAIN_1", "PACBIO_KINNEX"): "SAMPLE_PB_1",
        }
        # Keep direct context keys as "train" so ONLY checking sample_id_map catches the leak!
        roles: dict[str, SplitRole] = {
            **split_roles,
            "SAMPLE_ONT_0": "train",
            "SAMPLE_PB_0": "train",
            "SAMPLE_ONT_1": "train",
            "SAMPLE_PB_1": "train",
        }

        # Valid control first
        cal_ok = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=roles,
            features_by_transcript=features,
            sample_id_map=sample_id_map,
        )
        assert set(cal_ok.keys()) == {"ONT_CDNA", "PACBIO_KINNEX"}

        # Now taint one mapped sample ID
        bad_roles = dict(roles)
        if bad_role is None:
            del bad_roles["SAMPLE_PB_1"]
        else:
            bad_roles["SAMPLE_PB_1"] = bad_role

        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(
                counts,
                sample_split_roles=bad_roles,
                features_by_transcript=features,
                sample_id_map=sample_id_map,
            )

    def test_split_leakage_guard_allows_extra_unused_non_train_roles(self) -> None:
        counts, split_roles, features, _, _ = _build_synthetic_cohort(n_genes=5, n_contexts=2, seed=103)
        full_roles: dict[str, SplitRole] = {
            **split_roles,
            "CTX_VAL_UNUSED": "val",
            "CTX_TEST_UNUSED": "test",
            "CTX_CONF_UNUSED": "confirmation_locked",
        }
        cals = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=full_roles,
            features_by_transcript=features,
        )
        for cal in cals.values():
            assert "CTX_VAL_UNUSED" not in cal.training_sample_ids
            assert "CTX_TEST_UNUSED" not in cal.training_sample_ids
            assert "CTX_CONF_UNUSED" not in cal.training_sample_ids

    def test_d037_forbidden_genes_excluded_from_level1_and_level2_exact_and_version_bumped(self) -> None:
        counts_clean, split_roles, features_clean, _, _ = _build_synthetic_cohort(n_genes=6, n_contexts=3, seed=201)

        # Resolve D037 forbidden genes on chr8 + reporting gene (versioned .16 and .1)
        forbidden = resolve_d037_forbidden_genes(
            confirmation_chromosomes=("chr8", "chr9", "chr18"),
            reporting_gene_ids=("ENSG00000188888.1",),
            gene_chromosomes={"ENSG00000009307.16": "8"},
        )

        # Build a polluted copy containing:
        # 1) exact forbidden gene ENSG00000009307.16
        # 2) version-bumped forbidden gene ENSG00000009307.99
        # 3) version-bumped reporting gene ENSG00000188888.99
        # All given extreme 1000x opposing capture bias so any leakage into Level-1 or Level-2 is unmistakable.
        counts_with_forbidden = {
            ctx: {plat: {g: dict(tx_map) for g, tx_map in g_map.items()} for plat, g_map in p_map.items()}
            for ctx, p_map in counts_clean.items()
        }
        features_with_forbidden = dict(features_clean)
        forbidden_specs = [
            ("ENSG00000009307.16", "chr8", ("ENST_FORB_EXACT_1.1", "ENST_FORB_EXACT_2.1")),
            ("ENSG00000009307.99", "chr8", ("ENST_FORB_BUMP_1.1", "ENST_FORB_BUMP_2.1")),
            ("ENSG00000188888.99", "chr2", ("ENST_FORB_REP_1.1", "ENST_FORB_REP_2.1")),
        ]
        tx_to_gene: dict[str, str] = {tid: f.gene_id for tid, f in features_clean.items()}
        forbidden_txs: list[str] = []

        for gid, chrom, (t1, t2) in forbidden_specs:
            features_with_forbidden[t1] = TranscriptNuisanceFeatures(t1, gid, 420, 0.32, 0.30, 0.34, 0.35, chrom)
            features_with_forbidden[t2] = TranscriptNuisanceFeatures(t2, gid, 7200, 0.72, 0.75, 0.69, 0.00, chrom)
            tx_to_gene[t1] = gid
            tx_to_gene[t2] = gid
            forbidden_txs.extend([t1, t2])
            for ctx in counts_with_forbidden:
                counts_with_forbidden[ctx]["ONT_CDNA"][gid] = {t1: 99_000.0, t2: 100.0}
                counts_with_forbidden[ctx]["PACBIO_KINNEX"][gid] = {t1: 100.0, t2: 99_000.0}

        cfg = HierarchicalCaptureConfig(eb_tau=1.0, ridge_lambda=0.1, min_expr_prop=0.0005, min_gene_reads=50.0)
        cals_clean = fit_hierarchical_calibrators(
            counts_clean,
            sample_split_roles=split_roles,
            features_by_transcript=features_clean,
            forbidden_gene_ids=forbidden,
            config=cfg,
        )
        cals_polluted = fit_hierarchical_calibrators(
            counts_with_forbidden,
            sample_split_roles=split_roles,
            features_by_transcript=features_with_forbidden,
            forbidden_gene_ids=forbidden,
            config=cfg,
        )

        for plat in ("ONT_CDNA", "PACBIO_KINNEX"):
            cal_c = cals_clean[plat]
            cal_p = cals_polluted[plat]

            # Must not enter Level-2 residuals or obs counts
            for tid in forbidden_txs:
                assert tid not in cal_p.level2_log_residuals
                assert tid not in cal_p.level2_obs_counts

            # Audit must be completely clean
            assert cal_p.audit_no_forbidden_genes(tx_to_gene) == ()
            assert cal_p.audit_no_forbidden_genes(tx_to_gene, forbidden_gene_ids=forbidden) == ()

            # Must not perturb Level-1 fit either (exact invariance)
            np.testing.assert_allclose(cal_p.feature_mean, cal_c.feature_mean, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cal_p.feature_std, cal_c.feature_std, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cal_p.level1_coef, cal_c.level1_coef, rtol=1e-12, atol=1e-12)
            assert cal_p.level1_intercept == pytest.approx(cal_c.level1_intercept, abs=1e-12)

            # During capture_weights, forbidden genes MUST receive u_t = 0.0 (Level-1 fallback only)
            w_with_l2 = cal_p.capture_weights(forbidden_txs, features_by_transcript=features_with_forbidden, allow_level2=True)
            w_l1_only = cal_p.capture_weights(forbidden_txs, features_by_transcript=features_with_forbidden, allow_level2=False)
            np.testing.assert_allclose(w_with_l2, w_l1_only, rtol=1e-12, atol=1e-12)

    def test_audit_no_forbidden_genes_and_runtime_guard_detect_tampered_residuals(self) -> None:
        counts, split_roles, features, _, _ = _build_synthetic_cohort(n_genes=5, n_contexts=3, seed=202)
        forbidden = frozenset({"ENSG00000009307", "ENSG00000009307.16"})
        cals = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=split_roles,
            features_by_transcript=features,
            forbidden_gene_ids=forbidden,
        )
        cal = cals["ONT_CDNA"]

        # Adversarially inject two forbidden transcripts (exact and .99 bumped) into level2_log_residuals
        forb_tx_a = "ENST_FORB_B.1"
        forb_tx_b = "ENST_FORB_A.1"
        tampered_residuals = dict(cal.level2_log_residuals)
        tampered_residuals[forb_tx_a] = 1.4
        tampered_residuals[forb_tx_b] = -1.3
        tampered_counts = dict(cal.level2_obs_counts)
        tampered_counts[forb_tx_a] = 1
        tampered_counts[forb_tx_b] = 1
        tampered = dataclasses.replace(
            cal,
            level2_log_residuals=tampered_residuals,
            level2_obs_counts=tampered_counts,
        )

        tx_to_gene = {tid: f.gene_id for tid, f in features.items()}
        tx_to_gene[forb_tx_a] = "ENSG00000009307.16"
        tx_to_gene[forb_tx_b] = "ENSG00000009307.99"

        offending = tampered.audit_no_forbidden_genes(tx_to_gene)
        assert offending == (forb_tx_b, forb_tx_a)  # strictly sorted

        # Runtime capture_weights must STILL force u_t = 0.0 via features_by_transcript OR explicit gene_ids!
        ext_features = dict(features)
        ext_features[forb_tx_a] = TranscriptNuisanceFeatures(forb_tx_a, "ENSG00000009307.16", 1500, 0.5, 0.5, 0.5, 0.0, "chr8")
        ext_features[forb_tx_b] = TranscriptNuisanceFeatures(forb_tx_b, "ENSG00000009307.99", 2500, 0.5, 0.5, 0.5, 0.0, "chr8")

        w_via_feats_l2 = tampered.capture_weights([forb_tx_a, forb_tx_b], features_by_transcript=ext_features, allow_level2=True)
        w_via_feats_l1 = tampered.capture_weights([forb_tx_a, forb_tx_b], features_by_transcript=ext_features, allow_level2=False)
        np.testing.assert_allclose(w_via_feats_l2, w_via_feats_l1, rtol=1e-12, atol=1e-12)

        w_via_gids_l2 = tampered.capture_weights(
            [forb_tx_a, forb_tx_b],
            features_by_transcript=None,
            gene_ids=["ENSG00000009307.16", "ENSG00000009307.99"],
            allow_level2=True,
        )
        w_via_gids_l1 = tampered.capture_weights(
            [forb_tx_a, forb_tx_b],
            features_by_transcript=None,
            gene_ids=["ENSG00000009307.16", "ENSG00000009307.99"],
            allow_level2=False,
        )
        np.testing.assert_allclose(w_via_gids_l2, w_via_gids_l1, rtol=1e-12, atol=1e-12)

        # Runtime D037 guard in calibrate_likelihoods via record.gene_id when features_by_transcript is omitted
        rec_forb = _make_record(
            np.array([[0.8, 0.2], [0.3, 0.7], [0.5, 0.5]], dtype=np.float64),
            gene_id="ENSG00000009307.99",
            sample_id="S_FORB",
        )
        cal_forb_l2 = tampered.calibrate_likelihoods(
            rec_forb,
            [forb_tx_a, forb_tx_b],
            features_by_transcript=None,
            allow_level2=True,
        )
        cal_forb_l1 = tampered.calibrate_likelihoods(
            rec_forb,
            [forb_tx_a, forb_tx_b],
            features_by_transcript=None,
            allow_level2=False,
        )
        np.testing.assert_allclose(cal_forb_l2.a.toarray(), cal_forb_l1.a.toarray(), rtol=1e-12, atol=1e-12)

    def test_eb_shrinkage_monotonicity_in_tau(self) -> None:
        counts, split_roles, features, gene_to_txs, _ = _build_synthetic_cohort(
            n_genes=6,
            n_contexts=4,
            seed=301,
            include_level2_residuals=True,
        )
        # Add one gene whose two isoforms have IDENTICAL sequence features but strong opposing bias
        # so its Level-1 residual is guaranteed strictly non-zero.
        gid = "ENSG_IDENTICAL_FEAT.1"
        t_hi, t_lo = "ENST_IDENT_HI.1", "ENST_IDENT_LO.1"
        features[t_hi] = TranscriptNuisanceFeatures(t_hi, gid, 2000, 0.50, 0.50, 0.50, 0.0, "chr1")
        features[t_lo] = TranscriptNuisanceFeatures(t_lo, gid, 2000, 0.50, 0.50, 0.50, 0.0, "chr1")
        for ctx in counts:
            counts[ctx]["ONT_CDNA"][gid] = {t_hi: 8000.0, t_lo: 2000.0}
            counts[ctx]["PACBIO_KINNEX"][gid] = {t_hi: 2000.0, t_lo: 8000.0}

        taus = (0.5, 2.0, 10.0)
        fitted = {}
        for tau in taus:
            cfg = HierarchicalCaptureConfig(eb_tau=tau, ridge_lambda=0.1, min_expr_prop=0.02, min_gene_reads=50.0)
            fitted[tau] = fit_hierarchical_calibrators(
                counts,
                sample_split_roles=split_roles,
                features_by_transcript=features,
                config=cfg,
            )["ONT_CDNA"]

        for tid in (t_hi, t_lo):
            n_t = fitted[0.5].level2_obs_counts[tid]
            assert n_t == 4
            u_small = fitted[0.5].level2_log_residuals[tid]
            u_mid = fitted[2.0].level2_log_residuals[tid]
            u_large = fitted[10.0].level2_log_residuals[tid]

            # Strict shrinkage toward 0 as eb_tau increases
            assert abs(u_small) > abs(u_mid) > abs(u_large) > 0.0
            # Exact Empirical-Bayes ratio (n_t / (n_t + tau))
            expected_ratio = (n_t / (n_t + 10.0)) / (n_t / (n_t + 0.5))
            assert (u_large / u_small) == pytest.approx(expected_ratio, rel=1e-5)

        # Check non-zero residual transcripts across the cohort also shrink monotonically
        checked = 0
        for txs in gene_to_txs.values():
            for tid in txs:
                u0 = fitted[0.5].level2_log_residuals.get(tid, 0.0)
                if abs(u0) > 1e-4:
                    u1 = fitted[2.0].level2_log_residuals[tid]
                    u2 = fitted[10.0].level2_log_residuals[tid]
                    assert abs(u0) > abs(u1) > abs(u2) > 0.0
                    checked += 1
        assert checked >= 1

    def test_eb_shrinkage_monotonicity_in_context_count_n_t(self) -> None:
        # Part 1: identical counts repeated across 1, 3, and 8 contexts (features=None so r_bar_t is exact & constant)
        def _make_n_contexts(n_ctx: int) -> tuple[dict[str, dict[PlatformType, dict[str, dict[str, float]]]], dict[str, SplitRole]]:
            c_map: dict[str, dict[PlatformType, dict[str, dict[str, float]]]] = {}
            r_map: dict[str, SplitRole] = {}
            for idx in range(n_ctx):
                cid = f"CTX_{idx}"
                r_map[cid] = "train"
                c_map[cid] = {
                    "ONT_CDNA": {
                        "G1": {"T1A": 8000.0, "T1B": 2000.0},
                        "G2": {"T2A": 3000.0, "T2B": 7000.0},
                    },
                    "PACBIO_KINNEX": {
                        "G1": {"T1A": 2000.0, "T1B": 8000.0},
                        "G2": {"T2A": 7000.0, "T2B": 3000.0},
                    },
                }
            return c_map, r_map

        tau = 2.0
        cfg = HierarchicalCaptureConfig(eb_tau=tau, min_expr_prop=0.02, min_gene_reads=50.0)
        c1, r1 = _make_n_contexts(1)
        c3, r3 = _make_n_contexts(3)
        c8, r8 = _make_n_contexts(8)
        cal_1 = fit_hierarchical_calibrators(c1, sample_split_roles=r1, config=cfg)["ONT_CDNA"]
        cal_3 = fit_hierarchical_calibrators(c3, sample_split_roles=r3, config=cfg)["ONT_CDNA"]
        cal_8 = fit_hierarchical_calibrators(c8, sample_split_roles=r8, config=cfg)["ONT_CDNA"]

        assert cal_1.level2_obs_counts["T1A"] == 1
        assert cal_3.level2_obs_counts["T1A"] == 3
        assert cal_8.level2_obs_counts["T1A"] == 8

        u1 = cal_1.level2_log_residuals["T1A"]
        u3 = cal_3.level2_log_residuals["T1A"]
        u8 = cal_8.level2_log_residuals["T1A"]
        assert 0.0 < abs(u1) < abs(u3) < abs(u8)
        assert (u8 / u1) == pytest.approx((8.0 / (8.0 + tau)) / (1.0 / (1.0 + tau)), rel=1e-5)

        # Part 2: within a single fit with features, a transcript seen in 5 contexts shrinks less than an identical one seen in 1 context
        counts, roles, features, _, _ = _build_synthetic_cohort(n_genes=4, n_contexts=5, seed=302)
        features["T_RARE_HI"] = TranscriptNuisanceFeatures("T_RARE_HI", "G_RARE", 2000, 0.5, 0.5, 0.5, 0.0, "chr1")
        features["T_RARE_LO"] = TranscriptNuisanceFeatures("T_RARE_LO", "G_RARE", 2000, 0.5, 0.5, 0.5, 0.0, "chr1")
        features["T_FREQ_HI"] = TranscriptNuisanceFeatures("T_FREQ_HI", "G_FREQ", 2000, 0.5, 0.5, 0.5, 0.0, "chr1")
        features["T_FREQ_LO"] = TranscriptNuisanceFeatures("T_FREQ_LO", "G_FREQ", 2000, 0.5, 0.5, 0.5, 0.0, "chr1")

        # G_RARE appears in only 1 training context; G_FREQ appears in all 5 training contexts with identical counts
        counts["CTX_TRAIN_0"]["ONT_CDNA"]["G_RARE"] = {"T_RARE_HI": 8000.0, "T_RARE_LO": 2000.0}
        counts["CTX_TRAIN_0"]["PACBIO_KINNEX"]["G_RARE"] = {"T_RARE_HI": 2000.0, "T_RARE_LO": 8000.0}
        for ctx in counts:
            counts[ctx]["ONT_CDNA"]["G_FREQ"] = {"T_FREQ_HI": 8000.0, "T_FREQ_LO": 2000.0}
            counts[ctx]["PACBIO_KINNEX"]["G_FREQ"] = {"T_FREQ_HI": 2000.0, "T_FREQ_LO": 8000.0}

        cal_single = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=roles,
            features_by_transcript=features,
            config=cfg,
        )["ONT_CDNA"]
        assert cal_single.level2_obs_counts["T_RARE_HI"] == 1
        assert cal_single.level2_obs_counts["T_FREQ_HI"] == 5
        assert abs(cal_single.level2_log_residuals["T_FREQ_HI"]) > abs(cal_single.level2_log_residuals["T_RARE_HI"]) > 0.0

    def test_level1_fallback_unseen_novel_transcripts_ablation_and_weight_bounds(self) -> None:
        counts, split_roles, features, gene_to_txs, _ = _build_synthetic_cohort(n_genes=6, n_contexts=4, seed=401)
        cfg = HierarchicalCaptureConfig(eb_tau=0.5, min_weight=0.1, max_weight=10.0)
        cal = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=split_roles,
            features_by_transcript=features,
            config=cfg,
        )["ONT_CDNA"]

        assert cal.feature_names == NUISANCE_FEATURE_NAMES
        assert cal.feature_mean.shape == (len(NUISANCE_FEATURE_NAMES),)
        assert cal.feature_std.shape == (len(NUISANCE_FEATURE_NAMES),)
        assert cal.level1_coef.shape == (len(NUISANCE_FEATURE_NAMES),)

        # Empty level1_log_weights
        empty_l1 = cal.level1_log_weights([])
        assert empty_l1.shape == (0,)

        # Unseen / novel Mode B transcript (n_t == 0) with features
        novel_feat = TranscriptNuisanceFeatures(
            transcript_id="NOVEL_MODE_B_001",
            gene_id="ENSG_NOVEL_1.1",
            length=6200,
            gc=0.68,
            gc5=0.74,
            gc3=0.62,
            internal_polya_density=0.05,
            chromosome="chr3",
        )
        ext_features = {**features, novel_feat.transcript_id: novel_feat}
        mu_novel = cal.level1_log_weights([novel_feat])
        assert mu_novel.shape == (1,)
        assert np.all(np.isfinite(mu_novel))

        w_novel_l2 = cal.capture_weights([novel_feat.transcript_id], features_by_transcript=ext_features, allow_level2=True)
        w_novel_l1 = cal.capture_weights([novel_feat.transcript_id], features_by_transcript=ext_features, allow_level2=False)
        expected_novel = np.clip(np.exp(mu_novel), cfg.min_weight, cfg.max_weight)
        np.testing.assert_allclose(w_novel_l2, expected_novel, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(w_novel_l1, expected_novel, rtol=1e-12, atol=1e-12)

        # Unseen transcript with no features still returns strictly finite bounded weight
        w_no_feat = cal.capture_weights(["TOTALLY_UNKNOWN_TX"], features_by_transcript=None, allow_level2=True)
        assert w_no_feat.shape == (1,)
        assert np.all(np.isfinite(w_no_feat))
        assert cfg.min_weight <= float(w_no_feat[0]) <= cfg.max_weight

        # Seen transcript with non-zero residual differs between allow_level2=True and allow_level2=False
        seen_txs = [tid for txs in gene_to_txs.values() for tid in txs]
        w_seen_l2 = cal.capture_weights(seen_txs, features_by_transcript=features, allow_level2=True)
        w_seen_l1 = cal.capture_weights(seen_txs, features_by_transcript=features, allow_level2=False)
        assert np.all(np.isfinite(w_seen_l2))
        assert np.all((w_seen_l2 >= cfg.min_weight - 1e-12) & (w_seen_l2 <= cfg.max_weight + 1e-12))
        assert not np.allclose(w_seen_l2, w_seen_l1)

        # Extreme residuals must clip strictly to [min_weight, max_weight] and remain finite
        cal_extreme = dataclasses.replace(
            cal,
            level2_log_residuals={"TX_HUGE": 500.0, "TX_TINY": -500.0},
            level2_obs_counts={"TX_HUGE": 1, "TX_TINY": 1},
        )
        w_clipped = cal_extreme.capture_weights(["TX_HUGE", "TX_TINY"], features_by_transcript=None, allow_level2=True)
        assert np.all(np.isfinite(w_clipped))
        assert float(w_clipped[0]) == pytest.approx(cfg.max_weight, rel=1e-12)
        assert float(w_clipped[1]) == pytest.approx(cfg.min_weight, rel=1e-12)

        # Mismatched gene_ids length raises ValueError
        with pytest.raises(ValueError):
            cal.capture_weights(seen_txs[:2], gene_ids=["G1"])

    def test_fit_rejects_invalid_inputs(self) -> None:
        counts, roles, features, _, _ = _build_synthetic_cohort(n_genes=3, n_contexts=2, seed=402)

        # 1. Empty counts_by_context
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators({}, sample_split_roles=roles)

        # 2. Invalid platform key
        bad_plat = {"CTX_TRAIN_0": {"INVALID_PLAT": {"G1": {"T1": 500.0, "T2": 500.0}}}}
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(bad_plat, sample_split_roles={"CTX_TRAIN_0": "train"})  # type: ignore[arg-type]

        # 3. Negative, NaN, and Inf counts
        for bad_val in (-1.0, float("nan"), float("inf")):
            bad_counts = {
                "CTX_TRAIN_0": {
                    "ONT_CDNA": {"G1": {"T1": bad_val, "T2": 500.0}},
                    "PACBIO_KINNEX": {"G1": {"T1": 500.0, "T2": 500.0}},
                }
            }
            with pytest.raises(ValueError):
                fit_hierarchical_calibrators(bad_counts, sample_split_roles={"CTX_TRAIN_0": "train"})

        # 4. Zero eligible shared genes (disjoint gene sets across platforms)
        disjoint = {
            "CTX_TRAIN_0": {
                "ONT_CDNA": {"G_ONLY_A": {"TA1": 500.0, "TA2": 500.0}},
                "PACBIO_KINNEX": {"G_ONLY_B": {"TB1": 500.0, "TB2": 500.0}},
            }
        }
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(disjoint, sample_split_roles={"CTX_TRAIN_0": "train"})

        # 5. Zero eligible shared genes because all shared genes are forbidden
        all_genes = frozenset(counts["CTX_TRAIN_0"]["ONT_CDNA"].keys())
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(
                counts,
                sample_split_roles=roles,
                features_by_transcript=features,
                forbidden_gene_ids=all_genes,
            )

        # 6. Zero eligible shared genes because total gene reads are below min_gene_reads
        low_depth = {
            "CTX_TRAIN_0": {
                "ONT_CDNA": {"G1": {"T1": 2.0, "T2": 3.0}},
                "PACBIO_KINNEX": {"G1": {"T1": 3.0, "T2": 2.0}},
            }
        }
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(
                low_depth,
                sample_split_roles={"CTX_TRAIN_0": "train"},
                config=HierarchicalCaptureConfig(min_gene_reads=100.0),
            )

        # 7. Zero eligible shared genes because all shared genes have only 1 isoform
        single_iso = {
            "CTX_TRAIN_0": {
                "ONT_CDNA": {"G1": {"T1": 1000.0}},
                "PACBIO_KINNEX": {"G1": {"T1": 1000.0}},
            }
        }
        with pytest.raises(ValueError):
            fit_hierarchical_calibrators(single_iso, sample_split_roles={"CTX_TRAIN_0": "train"})


class TestCalibrateLikelihoods:
    def test_calibrate_likelihoods_preserves_canonical_csr_non_mutating_and_scales_columns(self) -> None:
        counts, roles, features, gene_to_txs, _ = _build_synthetic_cohort(n_genes=5, n_contexts=3, seed=501)
        cal = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=roles,
            features_by_transcript=features,
            config=HierarchicalCaptureConfig(eb_tau=0.5),
        )["ONT_CDNA"]

        gid, tx_ids = next(iter(gene_to_txs.items()))
        rng = np.random.default_rng(502)
        raw_mat = rng.uniform(0.05, 1.0, size=(24, len(tx_ids)))
        raw_mat[0, 1] = 0.0
        raw_mat[5, 2] = 0.0
        record = _make_record(raw_mat, gene_id=gid, sample_id="S_TEST", time=2.5, replicate=1)
        orig_dense = record.a.toarray().copy()
        orig_data = record.a.data.copy()

        for allow_l2 in (True, False):
            w = cal.capture_weights(tx_ids, features_by_transcript=features, allow_level2=allow_l2)
            cal_rec = cal.calibrate_likelihoods(record, tx_ids, features_by_transcript=features, allow_level2=allow_l2)

            assert cal_rec is not record
            assert isinstance(cal_rec, ReadLikelihoods)
            assert cal_rec.gene_id == record.gene_id
            assert cal_rec.sample_id == record.sample_id
            assert cal_rec.time == record.time
            assert cal_rec.replicate == record.replicate
            assert cal_rec.n_reads == record.n_reads
            assert cal_rec.n_isoforms == record.n_isoforms

            # Canonical CSR preserved
            assert sparse.issparse(cal_rec.a)
            assert cal_rec.a.format == "csr"
            assert cal_rec.a.has_canonical_format

            # Input record strictly unmutated
            np.testing.assert_array_equal(record.a.toarray(), orig_dense)
            np.testing.assert_array_equal(record.a.data, orig_data)

            # Exact column scaling A_cal[:, k] == A[:, k] * w_k
            np.testing.assert_allclose(cal_rec.a.toarray(), orig_dense * w[None, :], rtol=1e-12, atol=1e-12)

    def test_calibrate_likelihoods_raises_on_transcript_length_mismatch(self) -> None:
        counts, roles, features, gene_to_txs, _ = _build_synthetic_cohort(n_genes=4, n_contexts=2, seed=503)
        cal = fit_hierarchical_calibrators(counts, sample_split_roles=roles, features_by_transcript=features)["ONT_CDNA"]
        gid, tx_ids = next(iter(gene_to_txs.items()))
        record = _make_record(np.ones((10, 3), dtype=np.float64), gene_id=gid, sample_id="S1")

        with pytest.raises(ValueError):
            cal.calibrate_likelihoods(record, tx_ids[:2], features_by_transcript=features)
        with pytest.raises(ValueError):
            cal.calibrate_likelihoods(record, [*tx_ids, "EXTRA_TX"], features_by_transcript=features)

    def test_calibrate_likelihoods_sign_convention_matches_platform_capture_calibrator(self) -> None:
        # Directly verify sign convention: w_k = observed / reference, so:
        # 1) Over-captured isoform gets larger w_k > under-captured isoform.
        # 2) calibrate_likelihoods multiplies column k by w_k (A_cal[:, k] = A[:, k] * w_k).
        # 3) EM with capture_weights=w recovers true molar pi_k proportional to c_k / w_k.
        tx_ids = ("T_OVER", "T_MID", "T_UNDER")
        true_w = np.array([3.0, 1.0, 1.0 / 3.0], dtype=np.float64)
        cal = HierarchicalCaptureCalibrator(
            platform="ONT_CDNA",
            config=HierarchicalCaptureConfig(min_weight=0.05, max_weight=20.0),
            feature_names=NUISANCE_FEATURE_NAMES,
            feature_mean=np.zeros(len(NUISANCE_FEATURE_NAMES), dtype=np.float64),
            feature_std=np.ones(len(NUISANCE_FEATURE_NAMES), dtype=np.float64),
            level1_coef=np.zeros(len(NUISANCE_FEATURE_NAMES), dtype=np.float64),
            level1_intercept=0.0,
            level2_log_residuals={tid: float(np.log(true_w[k])) for k, tid in enumerate(tx_ids)},
            level2_obs_counts={tid: 10 for tid in tx_ids},
            excluded_gene_ids=frozenset(),
            training_sample_ids=("CTX_0",),
        )

        w = cal.capture_weights(tx_ids, features_by_transcript=None, allow_level2=True)
        np.testing.assert_allclose(w, true_w, rtol=1e-12, atol=1e-12)
        assert w[0] > w[1] > w[2]

        rng = np.random.default_rng(504)
        true_pi = np.array([0.20, 0.35, 0.45], dtype=np.float64)
        raw_mat = _simulate_gene_reads(rng, true_pi, true_w, n_reads=20_000, ambiguity=0.05)
        rec_raw = _make_record(raw_mat, gene_id="G_SIGN", sample_id="S_SIGN")

        # Verify column scaling by w_k
        rec_scaled = cal.calibrate_likelihoods(rec_raw, tx_ids, features_by_transcript=None, allow_level2=True)
        np.testing.assert_allclose(rec_scaled.a.toarray(), raw_mat * true_w[None, :], rtol=1e-12, atol=1e-12)

        # Verify EM with capture_weights=w recovers true_pi (pi_k proportional to c_k / w_k)
        em_cfg = RegularizedEMConfig(prior_strength=1e-4, damping=1.0, min_prob=1e-8, tol=1e-11, max_iter=2000)
        res_raw = fit_regularized_phase2_em(rec_raw, config=em_cfg)
        res_cal = fit_regularized_phase2_em(rec_raw, config=em_cfg, capture_weights=w)
        assert res_cal.converged is True
        assert res_cal.collapsed_supported_isoforms == 0
        assert res_cal.monotone_violations == 0
        # Uncalibrated EM is severely biased toward T_OVER; calibrated EM recovers true_pi within < 0.01 MAE
        assert float(np.mean(np.abs(res_raw.pi - true_pi))) > 0.15
        assert float(np.mean(np.abs(res_cal.pi - true_pi))) < 0.01

        # Verify restoring inverse-biased likelihood columns via calibrate_likelihoods + EM also recovers true_pi
        q_mat = np.array([[0.70, 0.15, 0.15], [0.15, 0.70, 0.15], [0.15, 0.15, 0.70]], dtype=np.float64)
        mix = q_mat @ true_pi
        counts_by_type = np.maximum(1, np.round(4000.0 * mix).astype(int))
        a_canonical = np.vstack([np.tile(q_mat[i], (int(counts_by_type[i]), 1)) for i in range(3)])
        rec_inv_biased = _make_record(a_canonical / true_w[None, :], gene_id="G_SIGN_INV", sample_id="S_SIGN")
        rec_restored = cal.calibrate_likelihoods(rec_inv_biased, tx_ids, features_by_transcript=None, allow_level2=True)
        res_restored = fit_regularized_phase2_em(rec_restored, config=em_cfg)
        assert res_restored.collapsed_supported_isoforms == 0
        assert float(np.mean(np.abs(res_restored.pi - true_pi))) < 0.01


class TestEvaluateHierarchicalCrossPlatformPair:
    def test_end_to_end_multi_platform_calibration_reduces_mae_below_002_with_zero_em_collapses(self) -> None:
        # 1. Fit strictly on train contexts (val/test roles declared but never passed to fit)
        train_counts, train_roles, features, gene_to_txs, true_weights = _build_synthetic_cohort(
            n_genes=12,
            n_contexts=6,
            seed=601,
            include_level2_residuals=True,
            reads_per_gene=12_000.0,
        )
        all_roles: dict[str, SplitRole] = {
            **train_roles,
            "CTX_HELDOUT_TEST": "test",
            "CTX_HELDOUT_VAL": "val",
        }
        cfg = HierarchicalCaptureConfig(
            eb_tau=0.4,
            ridge_lambda=1e-2,
            min_expr_prop=0.02,
            min_gene_reads=50.0,
            min_weight=0.05,
            max_weight=20.0,
        )
        calibrators = fit_hierarchical_calibrators(
            train_counts,
            sample_split_roles=all_roles,
            features_by_transcript=features,
            config=cfg,
        )

        # 2. Simulate held-out context with brand-new molar isoform proportions under the same capture bias
        rng = np.random.default_rng(602)
        records_a: dict[str, ReadLikelihoods] = {}
        records_b: dict[str, ReadLikelihoods] = {}
        weights_by_key: dict[tuple[str, str], np.ndarray] = {}

        for gid, tx_ids in gene_to_txs.items():
            true_pi = rng.dirichlet(np.array([2.5, 2.5, 2.5], dtype=np.float64))
            w_a_true = np.array([true_weights["ONT_CDNA"][t] for t in tx_ids], dtype=np.float64)
            w_b_true = np.array([true_weights["PACBIO_KINNEX"][t] for t in tx_ids], dtype=np.float64)

            mat_a = _simulate_gene_reads(rng, true_pi, w_a_true, n_reads=15_000, ambiguity=0.05)
            mat_b = _simulate_gene_reads(rng, true_pi, w_b_true, n_reads=15_000, ambiguity=0.05)
            records_a[gid] = _make_record(mat_a, gene_id=gid, sample_id="HELDOUT_ONT")
            records_b[gid] = _make_record(mat_b, gene_id=gid, sample_id="HELDOUT_PB")

            weights_by_key[(gid, "HELDOUT_ONT")] = calibrators["ONT_CDNA"].capture_weights(
                tx_ids, features_by_transcript=features, allow_level2=True
            )
            weights_by_key[(gid, "HELDOUT_PB")] = calibrators["PACBIO_KINNEX"].capture_weights(
                tx_ids, features_by_transcript=features, allow_level2=True
            )

        em_cfg = RegularizedEMConfig(prior_strength=1e-4, damping=1.0, min_prob=1e-8, tol=1e-11, max_iter=2000)

        # Full hierarchical (Level 1 + Level 2)
        res_full = evaluate_hierarchical_cross_platform_pair(
            "heldout_test",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_to_txs,
            gene_to_txs,
            calibrators["ONT_CDNA"],
            calibrators["PACBIO_KINNEX"],
            features_by_transcript=features,
            allow_level2=True,
            em_config=em_cfg,
            max_mae=0.02,
        )
        assert isinstance(res_full, CrossPlatformPairResult)
        assert res_full.split_name == "heldout_test"
        assert res_full.platform_a == "ONT_CDNA"
        assert res_full.platform_b == "PACBIO_KINNEX"
        assert res_full.n_genes == 12
        assert res_full.n_isoforms_evaluated == 36
        assert res_full.raw_mae > 0.06
        assert res_full.calibrated_mae < res_full.raw_mae
        assert res_full.calibrated_mae < 0.02
        assert res_full.calibrated_pearson_r > res_full.raw_pearson_r
        assert res_full.passed is True

        # Level-1 ablation (allow_level2=False) improves over raw, while Level-1+2 beats Level-1 alone
        res_l1 = evaluate_hierarchical_cross_platform_pair(
            "heldout_test_l1",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_to_txs,
            gene_to_txs,
            calibrators["ONT_CDNA"],
            calibrators["PACBIO_KINNEX"],
            features_by_transcript=features,
            allow_level2=False,
            em_config=em_cfg,
            max_mae=0.02,
        )
        assert res_l1.calibrated_mae < res_l1.raw_mae
        assert res_full.calibrated_mae < res_l1.calibrated_mae

        # Audit 0 EM collapses, 0 monotone violations, KKT <= tol across all held-out calibrated records
        all_records = [*records_a.values(), *records_b.values()]
        em_summary, _ = audit_phase2_em_records(
            all_records,
            capture_weights_by_key=weights_by_key,
            em_config=em_cfg,
            max_kkt_residual=1e-10,
        )
        assert isinstance(em_summary, EMAuditSummary)
        assert em_summary.n_gene_samples == len(all_records)
        assert em_summary.n_converged == len(all_records)
        assert em_summary.total_collapses == 0
        assert em_summary.total_monotone_violations == 0
        assert em_summary.max_kkt_residual <= 1e-10
        assert em_summary.passed is True

        # Passing None calibrators leaves calibrated_mae equal to raw_mae
        res_none = evaluate_hierarchical_cross_platform_pair(
            "heldout_uncal",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_to_txs,
            gene_to_txs,
            None,
            None,
            features_by_transcript=features,
            em_config=em_cfg,
            max_mae=0.02,
        )
        assert res_none.calibrated_mae == pytest.approx(res_none.raw_mae, abs=1e-10)
        assert res_none.passed is False

        # Tightening max_mae below achieved MAE honestly marks passed=False
        res_strict = evaluate_hierarchical_cross_platform_pair(
            "heldout_strict",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_to_txs,
            gene_to_txs,
            calibrators["ONT_CDNA"],
            calibrators["PACBIO_KINNEX"],
            features_by_transcript=features,
            allow_level2=True,
            em_config=em_cfg,
            max_mae=1e-9,
        )
        assert res_strict.passed is False

    def test_heldout_unseen_novel_genes_improve_via_level1_fallback(self) -> None:
        # Train on 12 genes with purely sequence-driven bias; evaluate on 6 completely UNSEEN genes (n_t == 0).
        train_counts, train_roles, train_features, _, _ = _build_synthetic_cohort(
            n_genes=12,
            n_contexts=4,
            seed=610,
            include_level2_residuals=False,
        )
        calibrators = fit_hierarchical_calibrators(
            train_counts,
            sample_split_roles=train_roles,
            features_by_transcript=train_features,
            config=HierarchicalCaptureConfig(eb_tau=2.0, ridge_lambda=1e-3),
        )

        rng = np.random.default_rng(611)
        novel_features: dict[str, TranscriptNuisanceFeatures] = {}
        novel_gene_to_txs: dict[str, tuple[str, ...]] = {}
        records_a: dict[str, ReadLikelihoods] = {}
        records_b: dict[str, ReadLikelihoods] = {}

        for g_idx in range(6):
            gid = f"ENSG_NOVEL_OOD_{g_idx:03d}.1"
            tx_ids = (f"ENST_NOVEL_{g_idx}_0.1", f"ENST_NOVEL_{g_idx}_1.1", f"ENST_NOVEL_{g_idx}_2.1")
            novel_gene_to_txs[gid] = tx_ids
            specs = [
                (450, 0.35, 0.30, 0.40, 0.25),
                (1900, 0.50, 0.50, 0.50, 0.02),
                (6200, 0.67, 0.72, 0.62, 0.00),
            ]
            for tid, (length, gc, gc5, gc3, polya) in zip(tx_ids, specs, strict=True):
                novel_features[tid] = TranscriptNuisanceFeatures(tid, gid, length, gc, gc5, gc3, polya, "chr4")

            true_pi = rng.dirichlet(np.array([2.5, 2.5, 2.5], dtype=np.float64))
            w_a = np.array([np.exp(_true_level1_log_effect("ONT_CDNA", novel_features[t])) for t in tx_ids])
            w_b = np.array([np.exp(_true_level1_log_effect("PACBIO_KINNEX", novel_features[t])) for t in tx_ids])
            records_a[gid] = _make_record(_simulate_gene_reads(rng, true_pi, w_a, n_reads=12_000), gene_id=gid, sample_id="OOD_A")
            records_b[gid] = _make_record(_simulate_gene_reads(rng, true_pi, w_b, n_reads=12_000), gene_id=gid, sample_id="OOD_B")

        res_novel = evaluate_hierarchical_cross_platform_pair(
            "novel_ood_genes",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            novel_gene_to_txs,
            novel_gene_to_txs,
            calibrators["ONT_CDNA"],
            calibrators["PACBIO_KINNEX"],
            features_by_transcript=novel_features,
            allow_level2=True,
            max_mae=0.02,
        )
        assert res_novel.raw_mae > 0.06
        assert res_novel.calibrated_mae < res_novel.raw_mae
        assert res_novel.calibrated_mae < 0.02
        assert res_novel.passed is True

    def test_evaluate_rejects_invalid_max_mae_mismatched_order_and_disjoint_genes(self) -> None:
        mat = np.eye(3, dtype=np.float64).repeat(20, axis=0)
        rec_a = {"G1": _make_record(mat, gene_id="G1", sample_id="A")}
        rec_b = {"G1": _make_record(mat, gene_id="G1", sample_id="B")}
        g2t_a = {"G1": ("T1", "T2", "T3")}
        g2t_b_ok = {"G1": ("T1", "T2", "T3")}
        g2t_b_reversed = {"G1": ("T3", "T2", "T1")}

        # Invalid max_mae <= 0 or NaN
        for bad_mae in (0.0, -0.02, float("nan")):
            with pytest.raises(ValueError):
                evaluate_hierarchical_cross_platform_pair(
                    "bad_mae",
                    "ONT_CDNA",
                    "PACBIO_KINNEX",
                    rec_a,
                    rec_b,
                    g2t_a,
                    g2t_b_ok,
                    None,
                    None,
                    max_mae=bad_mae,
                )

        # Mismatched transcript ordering across all shared genes
        with pytest.raises(ValueError):
            evaluate_hierarchical_cross_platform_pair(
                "mismatched_order",
                "ONT_CDNA",
                "PACBIO_KINNEX",
                rec_a,
                rec_b,
                g2t_a,
                g2t_b_reversed,
                None,
                None,
            )

        # Zero shared genes
        rec_b_disjoint = {"G_OTHER": _make_record(mat, gene_id="G_OTHER", sample_id="B")}
        g2t_b_disjoint = {"G_OTHER": ("T1", "T2", "T3")}
        with pytest.raises(ValueError):
            evaluate_hierarchical_cross_platform_pair(
                "disjoint",
                "ONT_CDNA",
                "PACBIO_KINNEX",
                rec_a,
                rec_b_disjoint,
                g2t_a,
                g2t_b_disjoint,
                None,
                None,
            )


class TestCalibratorSerialization:
    def test_save_and_load_canonical_json_sha256_determinism_and_exact_roundtrip(self, tmp_path: Path) -> None:
        counts, roles, features, gene_to_txs, _ = _build_synthetic_cohort(
            n_genes=6,
            n_contexts=3,
            seed=701,
            platforms=("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX"),
        )
        forbidden = resolve_d037_forbidden_genes(
            confirmation_chromosomes=("chr8", "chr9", "chr18"),
            reporting_gene_ids=("ENSG00000188888.1",),
            gene_chromosomes={"ENSG00000009307.16": "chr8"},
        )
        cfg = HierarchicalCaptureConfig(eb_tau=1.5, ridge_lambda=0.05, min_weight=0.1, max_weight=12.0)
        calibrators = fit_hierarchical_calibrators(
            counts,
            sample_split_roles=roles,
            features_by_transcript=features,
            forbidden_gene_ids=forbidden,
            config=cfg,
        )

        out_1 = tmp_path / "calibrators_1.json"
        out_2 = tmp_path / "calibrators_2.json"
        digest_1 = save_hierarchical_calibrator(out_1, calibrators)
        # Reversed insertion order must yield the exact same canonical JSON and SHA-256 digest
        reversed_calibrators = dict(reversed(list(calibrators.items())))
        digest_2 = save_hierarchical_calibrator(out_2, reversed_calibrators)

        assert isinstance(digest_1, str)
        assert len(digest_1) == 64
        assert all(ch in "0123456789abcdef" for ch in digest_1)
        assert digest_1 == hashlib.sha256(out_1.read_bytes()).hexdigest()
        assert digest_1 == digest_2
        assert out_1.read_bytes() == out_2.read_bytes()

        loaded = load_hierarchical_calibrator(out_1)
        assert set(loaded.keys()) == set(calibrators.keys())

        sample_txs = [tid for txs in gene_to_txs.values() for tid in txs]
        for plat, orig in calibrators.items():
            got = loaded[plat]
            assert isinstance(got, HierarchicalCaptureCalibrator)
            assert got.platform == orig.platform
            assert got.config == orig.config
            assert got.feature_names == orig.feature_names
            np.testing.assert_allclose(got.feature_mean, orig.feature_mean, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(got.feature_std, orig.feature_std, rtol=0.0, atol=1e-12)
            np.testing.assert_allclose(got.level1_coef, orig.level1_coef, rtol=0.0, atol=1e-12)
            assert got.level1_intercept == pytest.approx(orig.level1_intercept, rel=0.0, abs=1e-12)
            assert dict(got.level2_log_residuals) == pytest.approx(dict(orig.level2_log_residuals), rel=0.0, abs=1e-12)
            assert dict(got.level2_obs_counts) == dict(orig.level2_obs_counts)
            assert isinstance(got.excluded_gene_ids, frozenset)
            assert got.excluded_gene_ids == orig.excluded_gene_ids
            assert isinstance(got.training_sample_ids, tuple)
            assert got.training_sample_ids == orig.training_sample_ids

            # Exact prediction equivalence after round-trip
            np.testing.assert_allclose(
                got.capture_weights(sample_txs, features_by_transcript=features, allow_level2=True),
                orig.capture_weights(sample_txs, features_by_transcript=features, allow_level2=True),
                rtol=1e-12,
                atol=1e-12,
            )

            # Frozen dataclass immutability preserved
            with pytest.raises(dataclasses.FrozenInstanceError):
                got.level1_intercept = 999.0  # type: ignore[misc]

    def test_load_hierarchical_calibrator_rejects_malformed_json(self, tmp_path: Path) -> None:
        # 1. Invalid JSON syntax
        broken = tmp_path / "broken.json"
        broken.write_text("{not valid json", encoding="utf-8")
        with pytest.raises(ValueError):
            load_hierarchical_calibrator(broken)

        # 2. Top-level JSON list instead of object
        as_list = tmp_path / "list.json"
        as_list.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        with pytest.raises(ValueError):
            load_hierarchical_calibrator(as_list)

        # 3. Empty JSON object
        empty_obj = tmp_path / "empty.json"
        empty_obj.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError):
            load_hierarchical_calibrator(empty_obj)

        # 4. Bogus schema / missing required fields
        bogus = tmp_path / "bogus.json"
        bogus.write_text(json.dumps({"schema_version": "bogus-v999", "unexpected": True}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_hierarchical_calibrator(bogus)

        # 5. Missing file
        with pytest.raises((FileNotFoundError, OSError)):
            load_hierarchical_calibrator(tmp_path / "missing.json")
