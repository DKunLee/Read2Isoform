"""Blind contract and adversarial tests for `read2iso.stage1r.tokenizer_v2` (M11-T3 / M11-C3).

Written strictly against `src/read2iso/stage1r/tokenizer_v2.pyi` and
`docs/milestones/M11-stage1r-engine.md` with direct per-module imports and zero skips.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.tokenizer_v2 import (
    CatalogTranscriptEntry,
    CrypticJunctionEvidence,
    DesignIdentifiabilityReport,
    IntronChainKey,
    IsoMatchIndex,
    ModeBCrypticExpander,
    ModeBExpansionConfig,
    ModeBExpansionResult,
    canonicalize_intron_chain,
    compute_design_identifiability,
    harmonize_catalogs,
)
from read2iso.tokenizer import TranscriptStructure


def _make_tx(
    tx_id: str,
    exons: tuple[tuple[int, int], ...],
    *,
    gene_id: str = "UNC13A",
    chrom: str = "chr19",
    strand: str = "-",
) -> TranscriptStructure:
    return TranscriptStructure(
        transcript_id=tx_id,
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,  # type: ignore[arg-type]
        exons=exons,
    )


def _matrix_with_exact_kappa(target_kappa: float) -> np.ndarray:
    """Construct a 2x2 non-negative matrix with unit-norm columns and exact condition number `target_kappa`."""
    cos_t = (target_kappa**2 - 1.0) / (target_kappa**2 + 1.0)
    sin_t = (2.0 * target_kappa) / (target_kappa**2 + 1.0)
    return np.array([[1.0, cos_t], [0.0, sin_t]], dtype=np.float64)


class TestIsoMatchHarmonization:
    def test_canonicalize_intron_chain_multiexon_and_monoexon(self) -> None:
        # Same internal introns (200, 500) and (600, 900), different TSS/TES
        t_gencode = _make_tx("ENST0001", ((100, 200), (500, 600), (900, 1200)), chrom="chr1", strand="+")
        t_refseq = _make_tx("NM_0001", ((80, 200), (500, 600), (900, 1350)), chrom="chr1", strand="+")
        # 1bp shift in internal splice donor (201 vs 200) -> MUST differ
        t_shift = _make_tx("CHESS_1", ((100, 201), (500, 600), (900, 1200)), chrom="chr1", strand="+")
        # Opposite strand -> MUST differ
        t_strand = _make_tx("ENST_NEG", ((100, 200), (500, 600), (900, 1200)), chrom="chr1", strand="-")

        k_gc = canonicalize_intron_chain(t_gencode)
        k_rs = canonicalize_intron_chain(t_refseq)
        k_sh = canonicalize_intron_chain(t_shift)
        k_st = canonicalize_intron_chain(t_strand)

        assert isinstance(k_gc, IntronChainKey)
        assert k_gc == k_rs
        assert k_gc.introns == ((200, 500), (600, 900))
        assert k_gc.monoexon_bin is None
        assert k_gc != k_sh
        assert k_gc != k_st

        # Mono-exonic transcripts: empty introns, non-None monoexon_bin
        m1 = _make_tx("MONO_1", ((1000, 1500),), chrom="chr2", strand="+")
        m2 = _make_tx("MONO_2", ((1005, 1495),), chrom="chr2", strand="+")
        m3 = _make_tx("MONO_3", ((5000, 5500),), chrom="chr2", strand="+")

        km1 = canonicalize_intron_chain(m1, monoexon_bin_nt=50)
        km2 = canonicalize_intron_chain(m2, monoexon_bin_nt=50)
        km3 = canonicalize_intron_chain(m3, monoexon_bin_nt=50)
        assert km1.introns == ()
        assert km1.monoexon_bin is not None
        assert km1 == km2
        assert km1 != km3

    def test_harmonize_catalogs_100_percent_precision_and_recall(self) -> None:
        # 4 true structural equivalence classes across GENCODE, RefSeq, CHESS, and NOVEL
        entries = (
            # Class A: 3-exon chain ((200, 500), (600, 900)) across 3 catalogs with different IDs & TSS/TES
            CatalogTranscriptEntry("GENCODE", _make_tx("ENST_A", ((100, 200), (500, 600), (900, 1100)), chrom="chr1", strand="+")),
            CatalogTranscriptEntry("RefSeq", _make_tx("NM_A", ((75, 200), (500, 600), (900, 1250)), chrom="chr1", strand="+")),
            CatalogTranscriptEntry("CHESS", _make_tx("CHS_A", ((120, 200), (500, 600), (900, 1050)), chrom="chr1", strand="+")),
            # Class B: exon-skipping isoform ((200, 900),) across 2 catalogs
            CatalogTranscriptEntry("GENCODE", _make_tx("ENST_B", ((100, 200), (900, 1100)), chrom="chr1", strand="+")),
            CatalogTranscriptEntry("NOVEL", _make_tx("NOV_B", ((90, 200), (900, 1180)), chrom="chr1", strand="+")),
            # Class C: 1bp shifted splice acceptor ((200, 501), (600, 900)) -> distinct from Class A
            CatalogTranscriptEntry("CHESS", _make_tx("CHS_C", ((100, 200), (501, 600), (900, 1100)), chrom="chr1", strand="+")),
            # Class D: opposite strand same coordinates -> distinct from Class A
            CatalogTranscriptEntry("RefSeq", _make_tx("NM_D", ((100, 200), (500, 600), (900, 1100)), chrom="chr1", strand="-")),
        )
        truth_class = {
            ("GENCODE", "ENST_A"): "A",
            ("RefSeq", "NM_A"): "A",
            ("CHESS", "CHS_A"): "A",
            ("GENCODE", "ENST_B"): "B",
            ("NOVEL", "NOV_B"): "B",
            ("CHESS", "CHS_C"): "C",
            ("RefSeq", "NM_D"): "D",
        }

        index = harmonize_catalogs(entries, end_tolerance_nt=50)
        assert isinstance(index, IsoMatchIndex)
        assert len(index.groups) == 4
        assert len(index.by_key) == 4

        # Pairwise precision and recall == 1.00
        keys = list(truth_class.keys())
        tp = fp = fn = 0
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                same_true = truth_class[k1] == truth_class[k2]
                same_pred = index.transcript_to_canonical[k1] == index.transcript_to_canonical[k2]
                if same_pred and same_true:
                    tp += 1
                elif same_pred and not same_true:
                    fp += 1
                elif not same_pred and same_true:
                    fn += 1
        assert tp == 4
        assert fp == 0
        assert fn == 0

        # Lookup matches novel ID with identical internal intron chain and returns None for unseen chain
        query_match = _make_tx("QUERY_A", ((50, 200), (500, 600), (900, 1400)), chrom="chr1", strand="+")
        found = index.lookup(query_match)
        assert found is not None
        assert found.canonical_id == index.transcript_to_canonical[("GENCODE", "ENST_A")]

        query_novel = _make_tx("QUERY_NOVEL", ((100, 200), (500, 700), (900, 1100)), chrom="chr1", strand="+")
        assert index.lookup(query_novel) is None

        # Shuffled input order yields identical equivalence classes
        index_rev = harmonize_catalogs(tuple(reversed(entries)), end_tolerance_nt=50)
        assert len(index_rev.groups) == len(index.groups)
        for i, k1 in enumerate(keys):
            for k2 in keys[i + 1 :]:
                assert (index_rev.transcript_to_canonical[k1] == index_rev.transcript_to_canonical[k2]) == (
                    index.transcript_to_canonical[k1] == index.transcript_to_canonical[k2]
                )

    def test_harmonize_catalogs_monoexon_tolerance_and_empty_entries(self) -> None:
        # Empty catalog handling
        empty_index = harmonize_catalogs((), end_tolerance_nt=50)
        assert isinstance(empty_index, IsoMatchIndex)
        assert empty_index.groups == ()
        assert len(empty_index.by_key) == 0
        assert len(empty_index.transcript_to_canonical) == 0
        assert empty_index.lookup(_make_tx("Q_EMPTY", ((100, 500),), chrom="chr1", strand="+")) is None

        # Mono-exon entries: within end_tolerance_nt=50 (including straddling a bin boundary) vs outside
        mono_entries = (
            CatalogTranscriptEntry("GENCODE", _make_tx("M_A1", ((524, 1200),), chrom="chr3", strand="+")),
            CatalogTranscriptEntry("RefSeq", _make_tx("M_A2", ((526, 1205),), chrom="chr3", strand="+")),
            CatalogTranscriptEntry("CHESS", _make_tx("M_FAR", ((700, 1200),), chrom="chr3", strand="+")),
        )
        mono_index = harmonize_catalogs(mono_entries, end_tolerance_nt=50)
        assert len(mono_index.groups) == 2
        assert mono_index.transcript_to_canonical[("GENCODE", "M_A1")] == mono_index.transcript_to_canonical[("RefSeq", "M_A2")]
        assert mono_index.transcript_to_canonical[("GENCODE", "M_A1")] != mono_index.transcript_to_canonical[("CHESS", "M_FAR")]

        # Lookup within tolerance matches; lookup outside tolerance returns None
        q_near = _make_tx("M_Q_NEAR", ((520, 1210),), chrom="chr3", strand="+")
        found_near = mono_index.lookup(q_near)
        assert found_near is not None
        assert found_near.canonical_id == mono_index.transcript_to_canonical[("GENCODE", "M_A1")]

        q_far = _make_tx("M_Q_FAR", ((2000, 2600),), chrom="chr3", strand="+")
        assert mono_index.lookup(q_far) is None


class TestModeBCrypticExpander:
    def _unc13a_fixture(self) -> tuple[tuple[TranscriptStructure, ...], CrypticJunctionEvidence]:
        # UNC13A-like minus-strand gene with canonical 3-exon and exon-skipping isoforms
        annotated = (
            _make_tx("UNC13A_CANON", ((1000, 1200), (2000, 2200), (3000, 3300)), gene_id="UNC13A", chrom="chr19", strand="-"),
            _make_tx("UNC13A_SKIP", ((1000, 1200), (3000, 3300)), gene_id="UNC13A", chrom="chr19", strand="-"),
        )
        cryptic = CrypticJunctionEvidence(
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            cryptic_exon=(1500, 1628),
            upstream_exon=(1000, 1200),
            downstream_exon=(2000, 2200),
            supporting_reads=42,
            supporting_replicates=4,
            is_artifact=False,
            canonical_splice_motif=True,
        )
        return annotated, cryptic

    def _stmn2_fixture(self) -> tuple[tuple[TranscriptStructure, ...], CrypticJunctionEvidence]:
        # STMN2-like plus-strand gene with cryptic exon 2a
        annotated = (
            _make_tx("STMN2_FULL", ((100, 300), (1000, 1200), (2000, 2400)), gene_id="STMN2", chrom="chr8", strand="+"),
            _make_tx("STMN2_ALT", ((100, 300), (2000, 2400)), gene_id="STMN2", chrom="chr8", strand="+"),
        )
        cryptic = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(550, 777),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=35,
            supporting_replicates=3,
            is_artifact=False,
            canonical_splice_motif=True,
        )
        return annotated, cryptic

    def test_promotes_unc13a_and_stmn2_cryptic_exons_with_swap_equivariance_lt_1e15(self) -> None:
        cfg = ModeBExpansionConfig(
            min_supporting_reads=5,
            min_supporting_replicates=2,
            require_canonical_motif=True,
            reject_artifacts=True,
        )
        expander = ModeBCrypticExpander(cfg)

        for annotated, cryptic in (self._unc13a_fixture(), self._stmn2_fixture()):
            annotated_before = list(annotated)
            res = expander.expand_gene_graph_mode_b(annotated, (cryptic,))

            assert isinstance(res, ModeBExpansionResult)
            assert res.gene_id == annotated[0].gene_id
            assert list(annotated) == annotated_before
            assert len(res.promoted_cryptic_ids) >= 1
            assert len(res.rejected_candidates) == 0
            assert len(res.expanded_structures) == len(annotated) + len(res.promoted_cryptic_ids)
            assert len(res.expanded_tokenization.isoform_ids) == len(res.expanded_structures)
            assert set(res.promoted_cryptic_ids).issubset(set(res.expanded_tokenization.isoform_ids))
            # Core M11-C3 gate: < 1e-15 0 <-> 1 swap equivariance
            assert res.swap_equivariance_max_err < 1e-15
            assert np.all(np.isfinite(res.expanded_tokenization.b_tilde_active))

            # Independently verify promoted TranscriptStructure.exons contain the cryptic exon in valid sorted order
            by_tid = {tx.transcript_id: tx for tx in res.expanded_structures}
            for pid in res.promoted_cryptic_ids:
                promoted_tx = by_tid[pid]
                exons = promoted_tx.exons
                assert cryptic.cryptic_exon in exons
                assert cryptic.upstream_exon in exons
                assert cryptic.downstream_exon in exons
                assert all(s < e for s, e in exons)
                assert all(exons[i][1] < exons[i + 1][0] for i in range(len(exons) - 1))
                assert exons.index(cryptic.upstream_exon) < exons.index(cryptic.cryptic_exon) < exons.index(cryptic.downstream_exon)

            # Independently recompute 0 <-> 1 label-swap equivariance directly on b_tilde_active
            tok = res.expanded_tokenization
            b_bin = np.asarray(tok.b_binary, dtype=np.float64)
            b_tilde_act = np.asarray(tok.b_tilde_active, dtype=np.float64)
            active_idx = np.asarray(tok.active_site_indices, dtype=int)
            assert b_tilde_act.shape[1] == len(active_idx)
            assert len(active_idx) >= 1

            for col_pos, site_idx in enumerate(active_idx):
                b_col = b_bin[:, site_idx]
                t_col = b_tilde_act[:, col_pos]
                mask0 = b_col == 0.0
                mask1 = b_col == 1.0
                assert np.any(mask0) and np.any(mask1)
                # Values within each binary state must be identical
                v0 = float(t_col[mask0][0])
                v1 = float(t_col[mask1][0])
                assert float(np.max(np.abs(t_col[mask0] - v0))) < 1e-15
                assert float(np.max(np.abs(t_col[mask1] - v1))) < 1e-15
                assert abs(v1 - v0) > 1e-12
                # Under 0 <-> 1 swap, signed (v0 + v1 == 0) or mean-centered (b - mean(b)) encoding
                # must negate identically: f(1 - b) == -f(b) to < 1e-15.
                b_swapped = 1.0 - b_col
                if abs(v0 + v1) < 1e-12:
                    t_swapped = np.where(b_swapped == 1.0, v1, v0)
                else:
                    scale = v1 - v0
                    t_swapped = scale * (b_swapped - float(np.mean(b_swapped)))
                assert float(np.max(np.abs(t_swapped + t_col))) < 1e-15

        # Default config call also succeeds cleanly
        default_expander = ModeBCrypticExpander()
        annotated, cryptic = self._unc13a_fixture()
        res_def = default_expander.expand_gene_graph_mode_b(annotated, (cryptic,))
        assert res_def.swap_equivariance_max_err < 1e-15

    def test_rejects_artifacts_low_support_and_noncanonical_motifs(self) -> None:
        annotated, valid_cryptic = self._stmn2_fixture()
        cfg = ModeBExpansionConfig(
            min_supporting_reads=10,
            min_supporting_replicates=2,
            require_canonical_motif=True,
            reject_artifacts=True,
        )
        expander = ModeBCrypticExpander(cfg)

        artifact_cand = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(400, 480),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=500,
            supporting_replicates=10,
            is_artifact=True,
            canonical_splice_motif=True,
        )
        low_reads_cand = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(490, 530),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=3,
            supporting_replicates=5,
            is_artifact=False,
            canonical_splice_motif=True,
        )
        low_rep_cand = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(800, 860),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=25,
            supporting_replicates=1,
            is_artifact=False,
            canonical_splice_motif=True,
        )
        noncanonical_cand = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(880, 940),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=25,
            supporting_replicates=3,
            is_artifact=False,
            canonical_splice_motif=False,
        )

        candidates = (valid_cryptic, artifact_cand, low_reads_cand, low_rep_cand, noncanonical_cand)
        res = expander.expand_gene_graph_mode_b(annotated, candidates)

        assert len(res.promoted_cryptic_ids) == 1
        rejected_indices = {idx for idx, _ in res.rejected_candidates}
        assert rejected_indices == {1, 2, 3, 4}
        assert res.swap_equivariance_max_err < 1e-15

        # Relaxing canonical motif gate allows noncanonical_cand while still rejecting artifact
        cfg_noncanon = ModeBExpansionConfig(
            min_supporting_reads=10,
            min_supporting_replicates=2,
            require_canonical_motif=False,
            reject_artifacts=True,
        )
        res_nc = ModeBCrypticExpander(cfg_noncanon).expand_gene_graph_mode_b(annotated, (artifact_cand, noncanonical_cand))
        assert len(res_nc.promoted_cryptic_ids) == 1
        assert {idx for idx, _ in res_nc.rejected_candidates} == {0}

    def test_order_independence_across_candidate_permutations(self) -> None:
        annotated, c1 = self._stmn2_fixture()
        c2 = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(1400, 1550),
            upstream_exon=(1000, 1200),
            downstream_exon=(2000, 2400),
            supporting_reads=20,
            supporting_replicates=3,
            is_artifact=False,
            canonical_splice_motif=True,
        )
        expander = ModeBCrypticExpander(
            ModeBExpansionConfig(min_supporting_reads=5, min_supporting_replicates=2, require_canonical_motif=True, reject_artifacts=True)
        )
        res_a = expander.expand_gene_graph_mode_b(annotated, (c1, c2))
        res_b = expander.expand_gene_graph_mode_b(annotated, (c2, c1))

        assert res_a.promoted_cryptic_ids == res_b.promoted_cryptic_ids
        assert res_a.expanded_structures == res_b.expanded_structures
        np.testing.assert_allclose(res_a.expanded_tokenization.b_tilde_active, res_b.expanded_tokenization.b_tilde_active, atol=1e-15)

    def test_invalid_inputs_raise_value_error(self) -> None:
        expander = ModeBCrypticExpander()
        annotated, valid_c = self._stmn2_fixture()

        # Empty annotated_structures
        with pytest.raises(ValueError):
            expander.expand_gene_graph_mode_b((), (valid_c,))

        # Mismatched gene_id among annotated_structures
        bad_ann = (
            annotated[0],
            _make_tx("OTHER_TX", ((100, 300), (2000, 2400)), gene_id="OTHER_GENE", chrom="chr8", strand="+"),
        )
        with pytest.raises(ValueError):
            expander.expand_gene_graph_mode_b(bad_ann, ())

        # Mismatched candidate strand
        bad_strand = CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="-",
            cryptic_exon=(550, 777),
            upstream_exon=(100, 300),
            downstream_exon=(1000, 1200),
            supporting_reads=20,
            supporting_replicates=3,
        )
        with pytest.raises(ValueError):
            expander.expand_gene_graph_mode_b(annotated, (bad_strand,))

        # Invalid cryptic exon coordinates (end <= start or overlapping flanking exons)
        for bad_exon in ((600, 600), (650, 600), (250, 700), (550, 1050)):
            with pytest.raises(ValueError):
                bad_c = CrypticJunctionEvidence(
                    gene_id="STMN2",
                    chrom="chr8",
                    strand="+",
                    cryptic_exon=bad_exon,
                    upstream_exon=(100, 300),
                    downstream_exon=(1000, 1200),
                    supporting_reads=20,
                    supporting_replicates=3,
                )
                expander.expand_gene_graph_mode_b(annotated, (bad_c,))


class TestDesignIdentifiability:
    def test_identifiable_conditionally_identifiable_and_unidentifiable_thresholds(self) -> None:
        warn_t = 10.0
        unid_t = 100.0

        # Well-conditioned (kappa = 2.0) -> IDENTIFIABLE
        rep_id = compute_design_identifiability(
            _matrix_with_exact_kappa(2.0),
            gene_id="G_ID",
            kappa_warn_threshold=warn_t,
            kappa_unidentifiable_threshold=unid_t,
            collinearity_cos_threshold=0.999,
        )
        assert isinstance(rep_id, DesignIdentifiabilityReport)
        assert rep_id.gene_id == "G_ID"
        assert rep_id.n_reads == 2
        assert rep_id.n_isoforms == 2
        assert rep_id.numerical_rank == 2
        assert rep_id.nullspace_dim == 0
        assert rep_id.kappa_design == pytest.approx(2.0, rel=1e-9)
        assert rep_id.zero_support_isoforms == ()
        assert rep_id.collinear_pairs == ()
        assert rep_id.status == "IDENTIFIABLE"
        assert rep_id.singular_values.dtype == np.float64
        assert rep_id.singular_values[0] >= rep_id.singular_values[1]

        # Moderate ill-conditioning (kappa = 30.0) -> CONDITIONALLY_IDENTIFIABLE
        rep_cond = compute_design_identifiability(
            _matrix_with_exact_kappa(30.0),
            gene_id="G_COND",
            kappa_warn_threshold=warn_t,
            kappa_unidentifiable_threshold=unid_t,
            collinearity_cos_threshold=0.99,
        )
        assert rep_cond.numerical_rank == 2
        assert rep_cond.nullspace_dim == 0
        assert rep_cond.kappa_design == pytest.approx(30.0, rel=1e-7)
        assert rep_cond.status == "CONDITIONALLY_IDENTIFIABLE"
        # cos(theta) = (900 - 1) / (900 + 1) ~= 0.9978 > 0.99
        assert (0, 1) in rep_cond.collinear_pairs

        # Severe ill-conditioning (kappa = 500.0 >= 100.0) -> UNIDENTIFIABLE even at full rank
        rep_high = compute_design_identifiability(
            _matrix_with_exact_kappa(500.0),
            gene_id="G_HIGH_K",
            kappa_warn_threshold=warn_t,
            kappa_unidentifiable_threshold=unid_t,
        )
        assert rep_high.kappa_design == pytest.approx(500.0, rel=1e-6)
        assert rep_high.status == "UNIDENTIFIABLE"

    def test_flags_duplicate_columns_rank_deficiency_zero_support_and_empty_reads(self) -> None:
        # Duplicate columns -> dim(ker G) == 1, collinear_pairs includes (0, 1)
        dup_mat = np.array(
            [
                [0.8, 0.8, 0.1],
                [0.2, 0.2, 0.9],
                [0.5, 0.5, 0.4],
            ],
            dtype=np.float64,
        )
        rep_dup = compute_design_identifiability(dup_mat, gene_id="G_DUP")
        assert rep_dup.numerical_rank == 2
        assert rep_dup.nullspace_dim == 1
        assert np.isinf(rep_dup.kappa_design)
        assert (0, 1) in rep_dup.collinear_pairs
        assert rep_dup.status == "UNIDENTIFIABLE"

        # Non-duplicate linear dependence: col2 == col0 + col1 -> dim(ker G) == 1
        dep_mat = np.array(
            [
                [1.0, 0.0, 1.0],
                [0.0, 1.0, 1.0],
                [0.5, 0.2, 0.7],
            ],
            dtype=np.float64,
        )
        rep_dep = compute_design_identifiability(dep_mat, gene_id="G_DEP")
        assert rep_dep.numerical_rank == 2
        assert rep_dep.nullspace_dim == 1
        assert np.isinf(rep_dep.kappa_design)
        assert rep_dep.status == "UNIDENTIFIABLE"

        # Zero-support isoform column (index 1)
        zero_mat = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        rep_zero = compute_design_identifiability(zero_mat, gene_id="G_ZERO")
        assert rep_zero.zero_support_isoforms == (1,)
        assert rep_zero.nullspace_dim >= 1
        assert np.isinf(rep_zero.kappa_design)
        assert rep_zero.status == "UNIDENTIFIABLE"

        # Empty reads (R == 0)
        rep_empty = compute_design_identifiability(np.zeros((0, 3), dtype=np.float64), gene_id="G_EMPTY")
        assert rep_empty.n_reads == 0
        assert rep_empty.n_isoforms == 3
        assert np.isinf(rep_empty.kappa_design)
        assert rep_empty.status == "UNIDENTIFIABLE"

    def test_accepts_all_input_types_and_is_column_scale_invariant(self) -> None:
        base = np.array(
            [
                [0.9, 0.1, 0.0],
                [0.1, 0.8, 0.1],
                [0.0, 0.1, 0.9],
            ],
            dtype=np.float64,
        )
        scaled = base * np.array([[1.0, 1000.0, 0.001]])

        rec = ReadLikelihoods(gene_id="G_REC", sample_id="S1", time=0.0, replicate=0, a=sparse.csr_array(base))
        rep_dense = compute_design_identifiability(base, gene_id="G_REC")
        rep_scaled = compute_design_identifiability(scaled, gene_id="G_REC")
        rep_csr_arr = compute_design_identifiability(sparse.csr_array(base), gene_id="G_REC")
        rep_csr_mat = compute_design_identifiability(sparse.csr_matrix(base), gene_id="G_REC")
        rep_record = compute_design_identifiability(rec)

        assert rep_record.gene_id == "G_REC"
        for other in (rep_scaled, rep_csr_arr, rep_csr_mat, rep_record):
            assert other.numerical_rank == rep_dense.numerical_rank
            assert other.nullspace_dim == rep_dense.nullspace_dim
            assert other.status == rep_dense.status
            assert other.kappa_design == pytest.approx(rep_dense.kappa_design, rel=1e-12)
            np.testing.assert_allclose(other.singular_values, rep_dense.singular_values, rtol=1e-12, atol=1e-12)

    def test_rejects_invalid_inputs_and_threshold_ordering(self) -> None:
        # Non-2D
        with pytest.raises(ValueError):
            compute_design_identifiability(np.ones(4, dtype=np.float64))
        with pytest.raises(ValueError):
            compute_design_identifiability(np.ones((2, 2, 2), dtype=np.float64))
        # K == 0
        with pytest.raises(ValueError):
            compute_design_identifiability(np.zeros((4, 0), dtype=np.float64))
        # Negative or non-finite entries
        with pytest.raises(ValueError):
            compute_design_identifiability(np.array([[1.0, -0.1], [0.0, 1.0]], dtype=np.float64))
        with pytest.raises(ValueError):
            compute_design_identifiability(np.array([[1.0, np.nan], [0.0, 1.0]], dtype=np.float64))
        with pytest.raises(ValueError):
            compute_design_identifiability(np.array([[1.0, np.inf], [0.0, 1.0]], dtype=np.float64))
        # Invalid threshold ordering
        with pytest.raises(ValueError):
            compute_design_identifiability(
                np.eye(2, dtype=np.float64),
                kappa_warn_threshold=100.0,
                kappa_unidentifiable_threshold=50.0,
            )
