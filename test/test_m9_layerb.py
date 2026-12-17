"""Independent, implementation-blind contract verification suite for `read2iso.forecast.layerb` (`M09-T03b`).

All expected values, mathematical oracles, schemas, error guards, and synthetic fixtures are derived
strictly from `docs/m09-fiveday-and-layerb/interface-contract-layerb.md` (`v1.2`),
`docs/m09-fiveday-and-layerb/contract-layerb-v1.2-reconciliation.md`, and
`docs/m06-observation-model/interface-contract-observation.md` (`v1.1`).
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import math
import shutil
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    PairedBootstrapComparison,
)
from read2iso.forecast.evaluate import GaussNewtonJDiagnostics
from read2iso.forecast.layerb import (
    LayerBObsStage,
    Real2x2CaseStudyResult,
    RealLayerBPanel,
    RealLayerBPanelReport,
    RealSampleSpec,
    analyze_real_2x2_coordination,
    build_real_layer_b_panel,
    compute_bulk_mixture_j_bound,
    compute_capture_length_j_offset,
    evaluate_real_layer_b_panel,
    filter_development_gene_manifest,
)
from read2iso.likelihoods import ReadLikelihoods, validate_dataset
from read2iso.observation import is_withheld
from read2iso.tokenizer import ACTN4_GENE_ID, HNRNPD_GENE_ID

needs_samtools = pytest.mark.skipif(shutil.which("samtools") is None, reason="needs samtools on PATH")

ALL_STAGES: tuple[LayerBObsStage, ...] = (
    "stage1",
    "stage2_p1",
    "stage2_p2",
    "step3a_p1",
    "step3a_p2",
)
PERM_HNRNPD: tuple[int, int, int, int] = (3, 1, 0, 2)
PERM_ACTN4: tuple[int, int, int, int] = (3, 2, 1, 0)

# Raw m6-gene-set.tsv isoform length order so PERM_HNRNPD / PERM_ACTN4 yield canonical (00, 10, 01, 11)
HNRNPD_RAW_LENGTHS: tuple[int, int, int, int] = (2984, 2051, 2231, 1494)
HNRNPD_CANONICAL_LENGTHS: tuple[int, int, int, int] = (1494, 2051, 2984, 2231)
ACTN4_RAW_LENGTHS: tuple[int, int, int, int] = (3878, 3871, 3884, 3850)
ACTN4_CANONICAL_LENGTHS: tuple[int, int, int, int] = (3850, 3884, 3871, 3878)

MINIMAP2_PG = "@PG\tID:minimap2\tPN:minimap2\tVN:2.31\tCL:minimap2 -t 8 --eqx -N 100 -ax map-ont ref.fa r.fq"

REAL_GENE_SET_PATH = Path("reports/m6-gene-set.tsv")
REAL_GFF_PATH = Path("data/gse245324/GSE245324_ONT_annotation.gff.gz")
REAL_SHORTLIST_PATH = Path("reports/m2-shortlist.tsv")


# ---------------------------------------------------------------------------
# Independent synthetic fixture & BAM construction helpers
# ---------------------------------------------------------------------------


def _non_polya_dna(length: int) -> str:
    """Return a deterministic DNA string of exact `length` with no terminal poly-A/T run."""
    return ("ACGT" * ((length // 4) + 1))[:length]


def _sam_line(
    qname: str,
    flag: int,
    rname: str,
    pos_1based: int,
    cigar: str,
    seq: str,
    score: int,
) -> str:
    """Format one valid SAM alignment line carrying an `AS:i:` tag."""
    return "\t".join([qname, str(flag), rname, str(pos_1based), "60", cigar, "*", "0", "0", seq, "*", f"AS:i:{score}"])


def _write_bam(tmp_path: Path, stem: str, tx_lengths: dict[str, int], sam_lines: list[str]) -> Path:
    """Convert synthetic SAM records to a real BAM file using `samtools view -b`."""
    header = ["@HD\tVN:1.6\tSO:unsorted"]
    for tname, tlen in tx_lengths.items():
        header.append(f"@SQ\tSN:{tname}\tLN:{tlen}")
    header.append(MINIMAP2_PG)

    sam_path = tmp_path / f"{stem}.sam"
    bam_path = tmp_path / f"{stem}.bam"
    sam_path.write_text("\n".join([*header, *sam_lines]) + "\n", encoding="utf-8")
    subprocess.run(["samtools", "view", "-b", "-o", str(bam_path), str(sam_path)], check=True)
    return bam_path


def _write_oarfish_quant(path: Path, tx_lengths: dict[str, int], counts_by_tx: dict[str, float]) -> Path:
    """Write a synthetic Oarfish `.quant` TSV (`tname`, `len`, `num_reads`)."""
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["tname", "len", "num_reads"])
        for tname, tlen in tx_lengths.items():
            writer.writerow([tname, tlen, f"{counts_by_tx.get(tname, 0.0):.6f}"])
    return path


def _select_read_names(prefix: str, *, n_train: int, n_withheld: int, split_seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministically pick read names partitioned cleanly by `is_withheld(name, split_seed)`."""
    train: list[str] = []
    withheld: list[str] = []
    idx = 0
    while len(train) < n_train or len(withheld) < n_withheld:
        qname = f"{prefix}_r{idx:05d}"
        idx += 1
        if is_withheld(qname, split_seed=split_seed):
            if len(withheld) < n_withheld:
                withheld.append(qname)
        else:
            if len(train) < n_train:
                train.append(qname)
    return train, withheld


def _assert_sign(value: object, expected: int) -> None:
    """Verify sign indicator matches expected in {-1, 0, +1} whether represented numerically or as a string."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if expected > 0:
            assert value > 0
        elif expected < 0:
            assert value < 0
        else:
            assert value == 0
    elif isinstance(value, str):
        low = value.strip().lower()
        if expected > 0:
            assert low in {"+", "+1", "1", "pos", "positive"}
        elif expected < 0:
            assert low in {"-", "-1", "neg", "negative"}
        else:
            assert low in {"0", "zero", "none", "neutral"}
    else:
        raise AssertionError(f"Unexpected sign_j_bulk type/value: {value!r}")


def _build_synthetic_panel_fixtures(
    tmp_path: Path,
    *,
    sample_layout: list[tuple[str, float, int, dict[str, float], bool]],
    include_trunc_quant: bool = True,
    split_seed_hint: int = 0,
    untrained_in_day0_tx: str | None = None,
) -> dict[str, object]:
    """Create synthetic gene-set, tx2gene, GFF, shortlist, Oarfish quant, and BAM files.

    `sample_layout` entries are `(sample_id, day, replicate, hnrnpd_canonical_weights_4, zero_hnrnpd_reads)`.
    """
    # Active dev genes + OOV transcripts + confirmation genes (which MUST be filtered out by M9-S4)
    hnr_txs = ("TCONS_HNR_0", "TCONS_HNR_1", "TCONS_HNR_2", "TCONS_HNR_3")
    hnr_oov = "TCONS_HNR_OOV"
    act_txs = ("TCONS_ACT_0", "TCONS_ACT_1", "TCONS_ACT_2", "TCONS_ACT_3")
    act_oov = "TCONS_ACT_OOV"
    tun1_id = "ENSG_TUNING_DEV_01.1"
    tun1_txs = ("TCONS_TUN1_0", "TCONS_TUN1_1")
    tun1_oov = "TCONS_TUN1_OOV"
    tun2_id = "ENSG_TUNING_DEV_02.1"
    tun2_txs = ("TCONS_TUN2_0", "TCONS_TUN2_1", "TCONS_TUN2_2")
    tun2_oov = "TCONS_TUN2_OOV"
    zero_id = "ENSG_ZERO_DEV_01.1"
    zero_txs = ("TCONS_ZERO_0", "TCONS_ZERO_1")

    # Confirmation genes covering chr8, chr9 tuning, chr18, and off-chr8/9/18 reporting
    conf_chr8_id = "ENSG_CONF_CHR8.1"
    conf_chr9_tun_id = "ENSG00000107372.13"
    conf_chr8_tun_id = "ENSG00000187735.14"
    conf_chr18_id = "ENSG_CONF_CHR18.1"
    conf_rep_chr1_id = "ENSG_CONF_REP_CHR1.1"

    tx_lengths: dict[str, int] = {
        hnr_txs[0]: HNRNPD_RAW_LENGTHS[0],  # 2984 (canonical 01)
        hnr_txs[1]: HNRNPD_RAW_LENGTHS[1],  # 2051 (canonical 10)
        hnr_txs[2]: HNRNPD_RAW_LENGTHS[2],  # 2231 (canonical 11)
        hnr_txs[3]: HNRNPD_RAW_LENGTHS[3],  # 1494 (canonical 00)
        hnr_oov: 1800,
        act_txs[0]: ACTN4_RAW_LENGTHS[0],  # 3878 (canonical 11)
        act_txs[1]: ACTN4_RAW_LENGTHS[1],  # 3871 (canonical 01)
        act_txs[2]: ACTN4_RAW_LENGTHS[2],  # 3884 (canonical 10)
        act_txs[3]: ACTN4_RAW_LENGTHS[3],  # 3850 (canonical 00)
        act_oov: 3600,
        tun1_txs[0]: 1200,
        tun1_txs[1]: 1600,
        tun1_oov: 1400,
        tun2_txs[0]: 1100,
        tun2_txs[1]: 1500,
        tun2_txs[2]: 1900,
        tun2_oov: 1300,
        zero_txs[0]: 1000,
        zero_txs[1]: 1200,
        "TCONS_CONF_CHR8_0": 1000,
        "TCONS_CONF_CHR8_1": 1200,
        "TCONS_CONF_CHR9T_0": 1000,
        "TCONS_CONF_CHR9T_1": 1200,
        "TCONS_CONF_CHR8T_0": 1000,
        "TCONS_CONF_CHR8T_1": 1200,
        "TCONS_CONF_CHR18_0": 1000,
        "TCONS_CONF_CHR18_1": 1200,
        "TCONS_CONF_REP_0": 1000,
        "TCONS_CONF_REP_1": 1200,
    }

    tx_to_gene: dict[str, str] = {
        **{t: HNRNPD_GENE_ID for t in (*hnr_txs, hnr_oov)},
        **{t: ACTN4_GENE_ID for t in (*act_txs, act_oov)},
        **{t: tun1_id for t in (*tun1_txs, tun1_oov)},
        **{t: tun2_id for t in (*tun2_txs, tun2_oov)},
        **{t: zero_id for t in zero_txs},
        "TCONS_CONF_CHR8_0": conf_chr8_id,
        "TCONS_CONF_CHR8_1": conf_chr8_id,
        "TCONS_CONF_CHR9T_0": conf_chr9_tun_id,
        "TCONS_CONF_CHR9T_1": conf_chr9_tun_id,
        "TCONS_CONF_CHR8T_0": conf_chr8_tun_id,
        "TCONS_CONF_CHR8T_1": conf_chr8_tun_id,
        "TCONS_CONF_CHR18_0": conf_chr18_id,
        "TCONS_CONF_CHR18_1": conf_chr18_id,
        "TCONS_CONF_REP_0": conf_rep_chr1_id,
        "TCONS_CONF_REP_1": conf_rep_chr1_id,
    }

    gene_chrom: dict[str, str] = {
        HNRNPD_GENE_ID: "chr4",
        ACTN4_GENE_ID: "chr19",
        tun1_id: "chr2",
        tun2_id: "chr3",
        zero_id: "chr5",
        conf_chr8_id: "chr8",
        conf_chr9_tun_id: "chr9",
        conf_chr8_tun_id: "chr8",
        conf_chr18_id: "chr18",
        conf_rep_chr1_id: "chr1",
    }

    gene_set_path = tmp_path / "m6-gene-set.tsv"
    gene_rows = [
        (HNRNPD_GENE_ID, "extra", "NA", 4, hnr_txs),
        (ACTN4_GENE_ID, "extra", "NA", 4, act_txs),
        (tun1_id, "shortlist", "tuning", 2, tun1_txs),
        (tun2_id, "shortlist", "tuning", 3, tun2_txs),
        (zero_id, "extra", "NA", 2, zero_txs),
        (conf_chr8_id, "extra", "NA", 2, ("TCONS_CONF_CHR8_0", "TCONS_CONF_CHR8_1")),
        (conf_chr9_tun_id, "shortlist", "tuning", 2, ("TCONS_CONF_CHR9T_0", "TCONS_CONF_CHR9T_1")),
        (conf_chr8_tun_id, "shortlist", "tuning", 2, ("TCONS_CONF_CHR8T_0", "TCONS_CONF_CHR8T_1")),
        (conf_chr18_id, "extra", "NA", 2, ("TCONS_CONF_CHR18_0", "TCONS_CONF_CHR18_1")),
        (conf_rep_chr1_id, "shortlist", "reporting", 2, ("TCONS_CONF_REP_0", "TCONS_CONF_REP_1")),
    ]
    with gene_set_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            [
                "gene_id",
                "source",
                "m2_split",
                "n_isoforms",
                "isoform_ids",
                "isoform_lengths",
                "mean_count",
                "min_sample_count",
                "ambiguous_share",
            ]
        )
        for gid, src, m2s, n_iso, iso_ids in gene_rows:
            lengths_csv = ",".join(str(tx_lengths[t]) for t in iso_ids)
            writer.writerow([gid, src, m2s, str(n_iso), ",".join(iso_ids), lengths_csv, "200.0", "80.0", "0.75"])

    shortlist_path = tmp_path / "m2-shortlist.tsv"
    shortlist_rows = [
        (tun1_id, "tuning", 2, tun1_txs),
        (tun2_id, "tuning", 3, tun2_txs),
        (conf_chr9_tun_id, "tuning", 2, ("TCONS_CONF_CHR9T_0", "TCONS_CONF_CHR9T_1")),
        (conf_chr8_tun_id, "tuning", 2, ("TCONS_CONF_CHR8T_0", "TCONS_CONF_CHR8T_1")),
        (conf_rep_chr1_id, "reporting", 2, ("TCONS_CONF_REP_0", "TCONS_CONF_REP_1")),
    ]
    with shortlist_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            [
                "gene_id",
                "split",
                "n_isoforms",
                "expression_tercile",
                "mean_count",
                "min_sample_count",
                "pilot_reads",
                "pilot_ambiguous_reads",
                "ambiguous_share",
                "all_fsm",
                "ulicevic_dtu",
                "isoform_ids",
            ]
        )
        for gid, split, n_iso, iso_ids in shortlist_rows:
            writer.writerow([gid, split, str(n_iso), "mid", "200.0", "80.0", "50", "30", "0.60", "true", "false", ",".join(iso_ids)])

    tx2gene_path = tmp_path / "tx2gene.tsv"
    with tx2gene_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["transcript_id", "gene_id"])
        for tname, gid in tx_to_gene.items():
            writer.writerow([tname, gid])

    gff_path = tmp_path / "annotation.gff.gz"
    with gzip.open(gff_path, "wt", encoding="utf-8") as fh:
        pos_cursor = 1000
        for tname, gid in tx_to_gene.items():
            chrom = gene_chrom[gid]
            tlen = tx_lengths[tname]
            start = pos_cursor
            end = pos_cursor + tlen - 1
            pos_cursor += tlen + 500
            attrs = f'transcript_id "{tname}"; gene_id "{gid}";'
            fh.write(f"{chrom}\tPacBio\ttranscript\t{start}\t{end}\t.\t+\t.\t{attrs}\n")
            fh.write(f"{chrom}\tPacBio\texon\t{start}\t{end}\t.\t+\t.\t{attrs}\n")

    # Build BAM + Oarfish quant files for each sample
    sample_specs: list[RealSampleSpec] = []
    expected_hnr_withheld_by_sample: dict[str, dict[int, int]] = {}
    expected_hnr_total_by_sample: dict[str, int] = {}

    # Canonical index -> raw HNRNPD transcript name: (00, 10, 01, 11) -> perm (3, 1, 0, 2)
    hnr_canon_txs = tuple(hnr_txs[i] for i in PERM_HNRNPD)
    act_canon_txs = tuple(act_txs[i] for i in PERM_ACTN4)

    for s_idx, (sample_id, day, replicate, hnr_weights, zero_hnrnpd) in enumerate(sample_layout):
        rng = np.random.default_rng(10_000 + s_idx)
        sam_lines: list[str] = []
        tx_counts: dict[str, float] = {t: 0.0 for t in tx_lengths}

        # 1. HNRNPD unequal-length reads (bridging + 5'-truncated multi-mapping + OOV)
        hnr_qnames: list[str] = []
        if not zero_hnrnpd:
            train_names, wh_names = _select_read_names(
                f"{sample_id}_hnr",
                n_train=90,
                n_withheld=16,
                split_seed=split_seed_hint,
            )
            hnr_all = [*train_names, *wh_names]
            hnr_qnames.extend(hnr_all)

            canon_probs = np.array(
                [hnr_weights["00"], hnr_weights["10"], hnr_weights["01"], hnr_weights["11"]],
                dtype=np.float64,
            )
            canon_probs = canon_probs / canon_probs.sum()

            for r_i, qname in enumerate(hnr_all):
                mode = r_i % 6
                if mode in (0, 1, 2):
                    # Unambiguous bridging read on one canonical isoform with realistic 5' truncation
                    c_idx = int(rng.choice(4, p=canon_probs))
                    tname = hnr_canon_txs[c_idx]
                    tlen = tx_lengths[tname]
                    gap = int(rng.integers(0, 25))
                    read_len = int(min(tlen - gap - 5, max(350, int(rng.integers(400, 1300)))))
                    start_0 = max(0, tlen - gap - read_len)
                    pos_1 = start_0 + 1
                    sam_lines.append(_sam_line(qname, 0, tname, pos_1, f"{read_len}M", _non_polya_dna(read_len), 2 * read_len))
                    tx_counts[tname] += 1.0
                elif mode == 3:
                    # Unequal-length multi-mapping read: full-length on shortest (1494 nt) vs 5'-truncated on longest (2984 nt)!
                    # Produces systematic step3a_p2 vs stage1 difference.
                    read_len = 1460
                    t_short = hnr_canon_txs[0]  # 1494 nt
                    t_long = hnr_canon_txs[2]   # 2984 nt
                    pos_short = 15  # 0-based start=14 <= five_prime_fuzz=25 (near full-length)
                    pos_long = tx_lengths[t_long] - 20 - read_len + 1  # heavily 5'-truncated on 2984 nt
                    score = 2 * read_len
                    sam_lines.append(_sam_line(qname, 0, t_short, pos_short, f"{read_len}M", _non_polya_dna(read_len), score))
                    sam_lines.append(_sam_line(qname, 256, t_long, pos_long, f"{read_len}M", "*", score))
                    tx_counts[t_short] += 0.5
                    tx_counts[t_long] += 0.5
                elif mode == 4:
                    # Multi-mapping read shared between 10 (2051 nt) and 11 (2231 nt) near 3' end
                    read_len = 900
                    t_a = hnr_canon_txs[1]
                    t_b = hnr_canon_txs[3]
                    pos_a = tx_lengths[t_a] - 10 - read_len + 1
                    pos_b = tx_lengths[t_b] - 10 - read_len + 1
                    score = 2 * read_len
                    sam_lines.append(_sam_line(qname, 0, t_a, pos_a, f"{read_len}M", _non_polya_dna(read_len), score))
                    sam_lines.append(_sam_line(qname, 256, t_b, pos_b, f"{read_len}M", "*", score - 2))
                    tx_counts[t_a] += 0.55
                    tx_counts[t_b] += 0.45
                else:
                    # OOV-shared or OOV-only read hitting TCONS_HNR_OOV
                    read_len = 700
                    pos_oov = tx_lengths[hnr_oov] - 15 - read_len + 1
                    score = 2 * read_len
                    if r_i % 12 == 5:
                        # OOV-only read (only emits in UNK datasets!)
                        if not (day == 0.0 and untrained_in_day0_tx == hnr_oov):
                            sam_lines.append(_sam_line(qname, 0, hnr_oov, pos_oov, f"{read_len}M", _non_polya_dna(read_len), score))
                            tx_counts[hnr_oov] += 1.0
                        else:
                            # Put on active isoform during Day 0 so hnr_oov stays untrained in Day 0
                            t_alt = hnr_canon_txs[0]
                            pos_alt = tx_lengths[t_alt] - 15 - read_len + 1
                            sam_lines.append(_sam_line(qname, 0, t_alt, pos_alt, f"{read_len}M", _non_polya_dna(read_len), score))
                            tx_counts[t_alt] += 1.0
                    else:
                        t_act = hnr_canon_txs[3]
                        pos_act = tx_lengths[t_act] - 15 - read_len + 1
                        sam_lines.append(_sam_line(qname, 0, t_act, pos_act, f"{read_len}M", _non_polya_dna(read_len), score))
                        if not (day == 0.0 and untrained_in_day0_tx == hnr_oov):
                            sam_lines.append(_sam_line(qname, 256, hnr_oov, pos_oov, f"{read_len}M", "*", score - 2))
                            tx_counts[hnr_oov] += 0.4
                        tx_counts[t_act] += 0.6

        # Count exact non-OOV-only reads for HNRNPD across split_seed 0 and 7
        hnr_active_qnames: set[str] = set()
        for line in sam_lines:
            cols = line.split("\t")
            if cols[2] in hnr_txs:
                hnr_active_qnames.add(cols[0])
        expected_hnr_total_by_sample[sample_id] = len(hnr_active_qnames)
        expected_hnr_withheld_by_sample[sample_id] = {
            0: sum(1 for q in hnr_active_qnames if is_withheld(q, split_seed=0)),
            7: sum(1 for q in hnr_active_qnames if is_withheld(q, split_seed=7)),
        }

        # 2. ACTN4 near-equal-length reads
        act_train, act_wh = _select_read_names(f"{sample_id}_act", n_train=45, n_withheld=10, split_seed=split_seed_hint)
        for r_i, qname in enumerate([*act_train, *act_wh]):
            c_idx = r_i % 4
            tname = act_canon_txs[c_idx]
            read_len = 800
            pos_1 = tx_lengths[tname] - 15 - read_len + 1
            sam_lines.append(_sam_line(qname, 0, tname, pos_1, f"{read_len}M", _non_polya_dna(read_len), 2 * read_len))
            tx_counts[tname] += 1.0
            if r_i % 5 == 0:
                pos_oov = tx_lengths[act_oov] - 15 - read_len + 1
                sam_lines.append(_sam_line(qname, 256, act_oov, pos_oov, f"{read_len}M", "*", 2 * read_len - 4))
                tx_counts[act_oov] += 0.3

        # 3. M02 tuning dev genes (tun1, tun2) with shift across days
        for g_tag, g_txs, g_oov in (("t1", tun1_txs, tun1_oov), ("t2", tun2_txs, tun2_oov)):
            t_train, t_wh = _select_read_names(f"{sample_id}_{g_tag}", n_train=36, n_withheld=8, split_seed=split_seed_hint)
            for r_i, qname in enumerate([*t_train, *t_wh]):
                # Shift isoform preference on day > 0
                if day == 0.0:
                    iso_idx = 0 if (r_i % 3 != 0) else (r_i % len(g_txs))
                else:
                    iso_idx = (len(g_txs) - 1) if (r_i % 3 != 0) else (r_i % len(g_txs))
                tname = g_txs[iso_idx]
                if day == 0.0 and untrained_in_day0_tx == tname:
                    tname = g_txs[0]
                read_len = 500
                pos_1 = tx_lengths[tname] - 10 - read_len + 1
                sam_lines.append(_sam_line(qname, 0, tname, pos_1, f"{read_len}M", _non_polya_dna(read_len), 2 * read_len))
                tx_counts[tname] += 1.0
                if r_i % 6 == 0:
                    pos_oov = tx_lengths[g_oov] - 10 - read_len + 1
                    sam_lines.append(_sam_line(qname, 256, g_oov, pos_oov, f"{read_len}M", "*", 2 * read_len - 4))
                    tx_counts[g_oov] += 0.3

        # 4. Add a few decoy confirmation-gene reads in BAM to verify M9-S4 never leaks them into panel
        sam_lines.append(_sam_line(f"{sample_id}_conf_decoy", 0, "TCONS_CONF_CHR8_0", 101, "400M", _non_polya_dna(400), 800))
        tx_counts["TCONS_CONF_CHR8_0"] += 1.0

        bam_path = _write_bam(tmp_path, sample_id, tx_lengths, sam_lines)
        stage2_quant = _write_oarfish_quant(tmp_path / f"{sample_id}.stage2.quant", tx_lengths, tx_counts)
        trunc_quant: Path | None = None
        if include_trunc_quant:
            trunc_counts = {k: v * (1.05 if k == hnr_canon_txs[0] else 0.98) for k, v in tx_counts.items()}
            trunc_quant = _write_oarfish_quant(tmp_path / f"{sample_id}.trunc.quant", tx_lengths, trunc_counts)

        sample_specs.append(
            RealSampleSpec(
                sample_id=sample_id,
                day=day,
                replicate=replicate,
                bam_path=bam_path,
                oarfish_stage2_quant=stage2_quant,
                oarfish_trunc_quant=trunc_quant,
            )
        )

    return {
        "sample_specs": tuple(sample_specs),
        "gene_set_path": gene_set_path,
        "tx2gene_path": tx2gene_path,
        "gff_path": gff_path,
        "shortlist_path": shortlist_path,
        "expected_dev_genes": {HNRNPD_GENE_ID, ACTN4_GENE_ID, tun1_id, tun2_id, zero_id},
        "expected_m2_tuning_dev_genes": {tun1_id, tun2_id},
        "expected_excluded_confirmation": {
            conf_chr8_id,
            conf_chr9_tun_id,
            conf_chr8_tun_id,
            conf_chr18_id,
            conf_rep_chr1_id,
        },
        "tun1_id": tun1_id,
        "tun2_id": tun2_id,
        "zero_id": zero_id,
        "hnr_oov": hnr_oov,
        "expected_hnr_total_by_sample": expected_hnr_total_by_sample,
        "expected_hnr_withheld_by_sample": expected_hnr_withheld_by_sample,
    }


# ---------------------------------------------------------------------------
# Group 0: Public surface exports and frozen dataclass immutability
# ---------------------------------------------------------------------------


def test_public_surface_exports_and_frozen_dataclasses(tmp_path: Path) -> None:
    """Verify every public dataclass and callable in `interface-contract-layerb.md` v1.2 is exported."""
    for fn in (
        filter_development_gene_manifest,
        compute_capture_length_j_offset,
        compute_bulk_mixture_j_bound,
        build_real_layer_b_panel,
        analyze_real_2x2_coordination,
        evaluate_real_layer_b_panel,
    ):
        assert callable(fn)

    for cls in (RealSampleSpec, RealLayerBPanel, Real2x2CaseStudyResult, RealLayerBPanelReport):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]

    spec = RealSampleSpec(sample_id="S0", day=0.0, replicate=1, bam_path=tmp_path / "s0.bam")
    assert spec.oarfish_stage2_quant is None
    assert spec.oarfish_trunc_quant is None
    with pytest.raises(FrozenInstanceError):
        spec.day = 3.0  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Oracle 1: Safeguard M9-S4 Confirmation Filter & Pre-BAM Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gzip_gff", [True, False])
def test_oracle1_filter_development_gene_manifest_synthetic(tmp_path: Path, gzip_gff: bool) -> None:
    """Oracle 1a: Excludes chr8/chr9/chr18 (including M02 tuning genes on chr8/9) and off-chr8,9,18 reporting genes."""
    gene_set = tmp_path / "gene_set.tsv"
    shortlist = tmp_path / "shortlist.tsv"
    gff_path = tmp_path / ("ann.gff.gz" if gzip_gff else "ann.gff")

    manifest_entries = [
        # (gene_id, chrom, m2_split_in_geneset, shortlist_split_or_None, should_exclude)
        ("ENSG_DEV_CHR1.1", "chr1", "NA", None, False),
        ("ENSG_DEV_TUN_CHR2.1", "chr2", "tuning", "tuning", False),
        (HNRNPD_GENE_ID, "chr4", "NA", None, False),
        (ACTN4_GENE_ID, "chr19", "NA", None, False),
        ("ENSG_CONF_CHR8_EXTRA.1", "chr8", "NA", None, True),
        ("ENSG_CONF_CHR8_NO_PREFIX.1", "8", "NA", None, True),
        ("ENSG00000107372.13", "chr9", "tuning", "tuning", True),
        ("ENSG00000187735.14", "chr8", "tuning", "tuning", True),
        ("ENSG_CONF_CHR9_NO_PREFIX.1", "9", "NA", None, True),
        ("ENSG_CONF_CHR18_EXTRA.1", "chr18", "NA", None, True),
        ("ENSG_CONF_CHR18_NO_PREFIX.1", "18", "NA", None, True),
        ("ENSG_CONF_REP_CHR1.1", "chr1", "reporting", "reporting", True),
        ("ENSG_CONF_REP_CHR5_SHORTLIST_ONLY.1", "chr5", "NA", "reporting", True),
    ]

    with gene_set.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["gene_id", "source", "m2_split", "n_isoforms", "isoform_ids", "isoform_lengths", "mean_count", "min_sample_count", "ambiguous_share"])
        for idx, (gid, _chrom, m2s, _ss, _excl) in enumerate(manifest_entries):
            w.writerow([gid, "shortlist" if m2s != "NA" else "extra", m2s, "2", f"TX_{idx}_0,TX_{idx}_1", "1000,1200", "200.0", "80.0", "0.8"])

    with shortlist.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "gene_id",
                "split",
                "n_isoforms",
                "expression_tercile",
                "mean_count",
                "min_sample_count",
                "pilot_reads",
                "pilot_ambiguous_reads",
                "ambiguous_share",
                "all_fsm",
                "ulicevic_dtu",
                "isoform_ids",
            ]
        )
        for idx, (gid, _chrom, _m2s, ss, _excl) in enumerate(manifest_entries):
            if ss is not None:
                w.writerow([gid, ss, "2", "mid", "200.0", "80.0", "50", "30", "0.6", "true", "false", f"TX_{idx}_0,TX_{idx}_1"])

    gff_lines = [
        f'{chrom}\tPacBio\ttranscript\t{1000 * (idx + 1)}\t{1000 * (idx + 1) + 999}\t.\t+\t.\ttranscript_id "TX_{idx}_0"; gene_id "{gid}";\n'
        for idx, (gid, chrom, _m2s, _ss, _excl) in enumerate(manifest_entries)
    ]
    if gzip_gff:
        with gzip.open(gff_path, "wt", encoding="utf-8") as fh:
            fh.writelines(gff_lines)
    else:
        gff_path.write_text("".join(gff_lines), encoding="utf-8")

    dev_rows, excluded_ids = filter_development_gene_manifest(gene_set, gff_path, shortlist)
    assert isinstance(dev_rows, list)
    assert isinstance(excluded_ids, tuple)

    dev_id_set = {row["gene_id"] for row in dev_rows}
    excl_id_set = set(excluded_ids)
    expected_dev = {gid for gid, _, _, _, excl in manifest_entries if not excl}
    expected_excl = {gid for gid, _, _, _, excl in manifest_entries if excl}

    assert dev_id_set == expected_dev
    assert excl_id_set == expected_excl
    assert dev_id_set.isdisjoint(excl_id_set)
    assert "ENSG00000107372.13" in excl_id_set
    assert "ENSG00000187735.14" in excl_id_set
    assert "ENSG00000107372.13" not in dev_id_set
    assert "ENSG00000187735.14" not in dev_id_set


def test_oracle1_filter_development_gene_manifest_real_metadata() -> None:
    """Oracle 1b: On real GSE245324 metadata (zero counts), excludes exact 36 confirmation genes & retains 164 dev (18 M02 tuning)."""
    if not (REAL_GENE_SET_PATH.exists() and REAL_GFF_PATH.exists() and REAL_SHORTLIST_PATH.exists()):
        pytest.skip("Real GSE245324 metadata files absent in this environment")

    dev_rows, excluded_ids = filter_development_gene_manifest(
        REAL_GENE_SET_PATH,
        REAL_GFF_PATH,
        REAL_SHORTLIST_PATH,
    )

    assert len(excluded_ids) == 36
    assert len(dev_rows) == 164

    dev_ids = {row["gene_id"] for row in dev_rows}
    excl_ids = set(excluded_ids)
    assert len(dev_ids) == 164
    assert len(excl_ids) == 36
    assert dev_ids.isdisjoint(excl_ids)

    # Specific chr8/chr9 M02 tuning genes MUST be excluded
    assert "ENSG00000107372.13" in excl_ids
    assert "ENSG00000187735.14" in excl_ids
    assert "ENSG00000107372.13" not in dev_ids
    assert "ENSG00000187735.14" not in dev_ids

    # Case-study genes MUST be retained
    assert HNRNPD_GENE_ID in dev_ids
    assert ACTN4_GENE_ID in dev_ids

    # Verify exact 18 M02 tuning dev genes
    with REAL_SHORTLIST_PATH.open("r", encoding="utf-8", newline="") as fh:
        shortlist_tuning = {row["gene_id"] for row in csv.DictReader(fh, delimiter="\t") if row["split"] == "tuning"}
        fh.seek(0)
        shortlist_reporting = {row["gene_id"] for row in csv.DictReader(fh, delimiter="\t") if row["split"] == "reporting"}

    assert len(dev_ids & shortlist_tuning) == 18
    assert len(dev_ids & shortlist_reporting) == 0


@pytest.mark.parametrize(
    "forbidden_gene_id",
    ["ENSG_CONF_CHR8.1", "ENSG00000107372.13", "ENSG00000187735.14", "ENSG_CONF_CHR18.1", "ENSG_CONF_REP_CHR1.1"],
)
def test_oracle1_build_panel_rejects_confirmation_gene_before_opening_bam(
    tmp_path: Path,
    forbidden_gene_id: str,
) -> None:
    """Oracle 1c: Passing any confirmation gene in target_gene_ids raises ValueError strictly before opening BAM."""
    # Reuse metadata writers without even creating any BAM file on disk
    gene_set = tmp_path / "m6-gene-set.tsv"
    shortlist = tmp_path / "m2-shortlist.tsv"
    tx2gene = tmp_path / "tx2gene.tsv"
    gff = tmp_path / "ann.gff.gz"

    genes = [
        (HNRNPD_GENE_ID, "chr4", "NA", None, "T1,T2"),
        ("ENSG_CONF_CHR8.1", "chr8", "NA", None, "T3,T4"),
        ("ENSG00000107372.13", "chr9", "tuning", "tuning", "T5,T6"),
        ("ENSG00000187735.14", "chr8", "tuning", "tuning", "T7,T8"),
        ("ENSG_CONF_CHR18.1", "chr18", "NA", None, "T9,T10"),
        ("ENSG_CONF_REP_CHR1.1", "chr1", "reporting", "reporting", "T11,T12"),
    ]
    with gene_set.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["gene_id", "source", "m2_split", "n_isoforms", "isoform_ids", "isoform_lengths", "mean_count", "min_sample_count", "ambiguous_share"])
        for gid, _ch, m2s, _ss, tids in genes:
            w.writerow([gid, "shortlist" if m2s != "NA" else "extra", m2s, "2", tids, "1000,1200", "200.0", "80.0", "0.8"])
    with shortlist.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(
            [
                "gene_id",
                "split",
                "n_isoforms",
                "expression_tercile",
                "mean_count",
                "min_sample_count",
                "pilot_reads",
                "pilot_ambiguous_reads",
                "ambiguous_share",
                "all_fsm",
                "ulicevic_dtu",
                "isoform_ids",
            ]
        )
        for gid, _ch, _m2s, ss, tids in genes:
            if ss is not None:
                w.writerow([gid, ss, "2", "mid", "200.0", "80.0", "50", "30", "0.6", "true", "false", tids])
    with tx2gene.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["transcript_id", "gene_id"])
        for gid, _ch, _m2s, _ss, tids in genes:
            for tid in tids.split(","):
                w.writerow([tid, gid])
    with gzip.open(gff, "wt", encoding="utf-8") as fh:
        for idx, (gid, ch, _m2s, _ss, tids) in enumerate(genes):
            tid0 = tids.split(",")[0]
            fh.write(f'{ch}\tPacBio\ttranscript\t{1000 * (idx + 1)}\t{1000 * (idx + 1) + 999}\t.\t+\t.\ttranscript_id "{tid0}"; gene_id "{gid}";\n')

    # Nonexistent BAM path: must raise ValueError BEFORE attempting to open BAM (not FileNotFoundError!)
    missing_bam = tmp_path / "never_opened.bam"
    specs = [RealSampleSpec(sample_id="S0", day=0.0, replicate=1, bam_path=missing_bam)]
    with pytest.raises(ValueError):
        build_real_layer_b_panel(
            specs,
            gene_set_path=gene_set,
            tx2gene_path=tx2gene,
            gff_path=gff,
            shortlist_path=shortlist,
            target_gene_ids={HNRNPD_GENE_ID, forbidden_gene_id},
        )


# ---------------------------------------------------------------------------
# Oracle 2: Safeguard M9-D4 Exact Float64 Confounder Oracles
# ---------------------------------------------------------------------------


def test_oracle2_capture_length_j_offset_exact_float64() -> None:
    """Oracle 2a: Exact float64 match (< 1e-14) for HNRNPD, ACTN4, equal-length, and sign symmetry."""
    hnr = compute_capture_length_j_offset((1494, 2051, 2984, 2231))
    expected_hnr = math.log((2231 * 1494) / (2051 * 2984))
    assert abs(expected_hnr - (-0.607685159270737)) < 1e-14
    assert abs(hnr["delta_j_prop_len"] - expected_hnr) < 1e-14
    assert abs(hnr["delta_j_prop_len"] - (-0.607685159270737)) < 1e-14
    assert abs(hnr["delta_j_inv_len"] - (-hnr["delta_j_prop_len"])) < 1e-15
    assert abs(hnr["length_ratio_max_min"] - (2984.0 / 1494.0)) < 1e-14

    act = compute_capture_length_j_offset((3850, 3884, 3871, 3878))
    expected_act = math.log((3878 * 3850) / (3884 * 3871))
    assert abs(expected_act - (-0.006985716904436564)) < 1e-14
    assert abs(act["delta_j_prop_len"] - expected_act) < 1e-14
    assert abs(act["delta_j_prop_len"] - (-0.006985716904436564)) < 1e-14
    assert abs(act["delta_j_inv_len"] - (-act["delta_j_prop_len"])) < 1e-15
    assert abs(act["length_ratio_max_min"] - (3884.0 / 3850.0)) < 1e-14

    eq = compute_capture_length_j_offset((1603, 1603, 1603, 1603))
    assert abs(eq["delta_j_prop_len"]) < 1e-15
    assert abs(eq["delta_j_inv_len"]) < 1e-15
    assert abs(eq["length_ratio_max_min"] - 1.0) < 1e-15

    pos = compute_capture_length_j_offset([2000, 1000, 1000, 2000])
    assert abs(pos["delta_j_prop_len"] - math.log(4.0)) < 1e-14
    assert abs(pos["delta_j_inv_len"] + math.log(4.0)) < 1e-14
    assert abs(pos["length_ratio_max_min"] - 2.0) < 1e-14


@pytest.mark.parametrize(
    "bad_lengths",
    [
        (),
        (1000,),
        (1000, 2000, 3000),
        (1000, 2000, 3000, 4000, 5000),
        (0, 2051, 2984, 2231),
        (1494, 0, 2984, 2231),
        (-1494, 2051, 2984, 2231),
        (1494, 2051, -1, 2231),
        (1494, 2051, 2984, 0),
    ],
)
def test_oracle2_capture_length_j_offset_error_guards(bad_lengths: tuple[int, ...]) -> None:
    """Oracle 2b: ValueError on non-positive or wrong-length canonical_lengths_nt."""
    with pytest.raises(ValueError):
        compute_capture_length_j_offset(bad_lengths)


def test_oracle2_bulk_mixture_j_bound_exact_float64() -> None:
    """Oracle 2c: Exact closed-form Simpson's paradox covariance & J_bulk(w) across positive, anti-correlated, constant, and general inputs."""
    expected_sym_j = 2.0 * math.log(34.0 / 16.0)
    assert abs(expected_sym_j - 1.5075436047527604) < 1e-14

    pos = compute_bulk_mixture_j_bound((0.2, 0.2), (0.8, 0.8))
    assert abs(float(pos["cov_at_half"]) - 0.09) < 1e-12  # type: ignore[arg-type]
    assert abs(float(pos["j_bulk_at_half"]) - expected_sym_j) < 1e-12  # type: ignore[arg-type]
    assert abs(float(pos["j_bulk_at_half"]) - 1.5075436047527604) < 1e-12  # type: ignore[arg-type]
    assert abs(float(pos["max_abs_j_bulk_endpoints"]) - expected_sym_j) < 1e-12  # type: ignore[arg-type]
    assert abs(float(pos["w_at_max"]) - 0.5) < 0.02  # type: ignore[arg-type]
    _assert_sign(pos["sign_j_bulk"], +1)
    assert isinstance(pos["unconstrained_caveat"], str) and len(pos["unconstrained_caveat"].strip()) > 0

    neg = compute_bulk_mixture_j_bound((0.2, 0.8), (0.8, 0.2))
    assert abs(float(neg["cov_at_half"]) - (-0.09)) < 1e-12  # type: ignore[arg-type]
    assert abs(float(neg["j_bulk_at_half"]) - (-expected_sym_j)) < 1e-12  # type: ignore[arg-type]
    assert abs(float(neg["max_abs_j_bulk_endpoints"]) - expected_sym_j) < 1e-12  # type: ignore[arg-type]
    _assert_sign(neg["sign_j_bulk"], -1)
    assert isinstance(neg["unconstrained_caveat"], str) and len(neg["unconstrained_caveat"].strip()) > 0

    for early, late in (((0.5, 0.2), (0.5, 0.8)), ((0.2, 0.5), (0.8, 0.5)), ((0.4, 0.6), (0.4, 0.6))):
        const = compute_bulk_mixture_j_bound(early, late)
        assert abs(float(const["cov_at_half"])) < 1e-15  # type: ignore[arg-type]
        assert abs(float(const["j_bulk_at_half"])) < 1e-15  # type: ignore[arg-type]
        assert abs(float(const["max_abs_j_bulk_endpoints"])) < 1e-15  # type: ignore[arg-type]
        _assert_sign(const["sign_j_bulk"], 0)
        assert isinstance(const["unconstrained_caveat"], str) and len(const["unconstrained_caveat"].strip()) > 0

    # Asymmetric case verified against independent first-principles evaluation
    p1_0, p2_0 = 0.15, 0.30
    p1_1, p2_1 = 0.75, 0.85
    asym = compute_bulk_mixture_j_bound((p1_0, p2_0), (p1_1, p2_1), n_grid=199)
    expected_cov_half = 0.25 * (p1_0 - p1_1) * (p2_0 - p2_1)
    pi0 = np.array([(1 - p1_0) * (1 - p2_0), p1_0 * (1 - p2_0), (1 - p1_0) * p2_0, p1_0 * p2_0], dtype=np.float64)
    pi1 = np.array([(1 - p1_1) * (1 - p2_1), p1_1 * (1 - p2_1), (1 - p1_1) * p2_1, p1_1 * p2_1], dtype=np.float64)
    pi_half = 0.5 * pi0 + 0.5 * pi1
    expected_j_half = math.log((pi_half[3] * pi_half[0]) / (pi_half[1] * pi_half[2]))
    assert abs(float(asym["cov_at_half"]) - expected_cov_half) < 1e-12  # type: ignore[arg-type]
    assert abs(float(asym["j_bulk_at_half"]) - expected_j_half) < 1e-12  # type: ignore[arg-type]
    assert float(asym["max_abs_j_bulk_endpoints"]) >= abs(expected_j_half) - 1e-12  # type: ignore[arg-type]
    assert 0.0 < float(asym["w_at_max"]) < 1.0  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("psi_early", "psi_late", "n_grid"),
    [
        ((0.0, 0.5), (0.5, 0.5), 199),
        ((1.0, 0.5), (0.5, 0.5), 199),
        ((-0.1, 0.5), (0.5, 0.5), 199),
        ((0.5, 1.2), (0.5, 0.5), 199),
        ((0.5, 0.5), (0.0, 0.5), 199),
        ((0.5, 0.5), (0.5, 1.0), 199),
        ((math.nan, 0.5), (0.5, 0.5), 199),
        ((0.5, 0.5), (math.inf, 0.5), 199),
        ((0.2, 0.2), (0.8, 0.8), 0),
        ((0.2, 0.2), (0.8, 0.8), -10),
        ((0.2, 0.2), (0.8, 0.8), False),
    ],
)
def test_oracle2_bulk_mixture_j_bound_error_guards(
    psi_early: tuple[float, float],
    psi_late: tuple[float, float],
    n_grid: int,
) -> None:
    """Oracle 2d: ValueError on out-of-(0, 1) marginals or invalid n_grid."""
    with pytest.raises(ValueError):
        compute_bulk_mixture_j_bound(psi_early, psi_late, n_grid=n_grid)


# ---------------------------------------------------------------------------
# Oracle 3: Multi-Sample Unequal-Length Layer B Panel, split_seed != 0,
#           Single-Day-0 P1 Fallback, Coordination, & Panel Evaluation
# ---------------------------------------------------------------------------


@needs_samtools
def test_oracle3_build_panel_standard_cohort_split_seed_and_unequal_length(tmp_path: Path) -> None:
    """Oracle 3a: Multi-sample n_day0>=2 panel verifies M9-S4, Day-0 unk_weights, P1 zero_coverage==0, split_seed=0 vs 7, and step3a_p2 != stage1."""
    layout = [
        ("D0_R1", 0.0, 1, {"00": 0.42, "10": 0.12, "01": 0.14, "11": 0.32}, False),
        ("D0_R2", 0.0, 2, {"00": 0.40, "10": 0.13, "01": 0.15, "11": 0.32}, False),
        ("D3_R1", 3.0, 1, {"00": 0.26, "10": 0.14, "01": 0.16, "11": 0.44}, False),
        ("D5_R1", 5.0, 1, {"00": 0.18, "10": 0.12, "01": 0.14, "11": 0.56}, False),
    ]
    fx = _build_synthetic_panel_fixtures(
        tmp_path,
        sample_layout=layout,
        untrained_in_day0_tx="TCONS_HNR_OOV",
    )
    sample_specs: tuple[RealSampleSpec, ...] = fx["sample_specs"]  # type: ignore[assignment]

    panel_s0 = build_real_layer_b_panel(
        sample_specs,
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=0,
    )
    panel_s7 = build_real_layer_b_panel(
        sample_specs,
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=7,
    )

    expected_dev: set[str] = fx["expected_dev_genes"]  # type: ignore[assignment]
    expected_m2: set[str] = fx["expected_m2_tuning_dev_genes"]  # type: ignore[assignment]
    expected_excl: set[str] = fx["expected_excluded_confirmation"]  # type: ignore[assignment]
    expected_wh_by_sample: dict[str, dict[int, int]] = fx["expected_hnr_withheld_by_sample"]  # type: ignore[assignment]
    expected_tot_by_sample: dict[str, int] = fx["expected_hnr_total_by_sample"]  # type: ignore[assignment]

    for seed, panel in ((0, panel_s0), (7, panel_s7)):
        assert isinstance(panel, RealLayerBPanel)
        assert panel.sample_specs == sample_specs
        assert set(panel.dev_gene_ids) == expected_dev
        assert set(panel.m2_tuning_dev_gene_ids) == expected_m2
        assert set(panel.excluded_confirmation_gene_ids) == expected_excl
        assert set(panel.dev_gene_ids).isdisjoint(set(panel.excluded_confirmation_gene_ids))
        assert panel.unk_weights_source == "day0_mean_num_reads"

        # Verify all 5 stages and Option A tuple[ReadLikelihoods, ...] container schema (v1.2)
        for attr in ("datasets_all", "datasets_withheld", "datasets_unk_all", "datasets_unk_withheld"):
            stage_map = getattr(panel, attr)
            assert set(stage_map.keys()) == set(ALL_STAGES)
            is_unk = "unk" in attr
            for stage in ALL_STAGES:
                assert set(stage_map[stage].keys()) == expected_dev
                for gid in panel.dev_gene_ids:
                    recs = stage_map[stage][gid]
                    assert isinstance(recs, tuple)
                    assert len(recs) == len(sample_specs)
                    expected_cols = len(panel.isoform_ids_by_gene[gid]) + (1 if is_unk else 0)
                    validate_dataset(recs, {gid: expected_cols})
                    for rec, spec in zip(recs, sample_specs, strict=True):
                        assert isinstance(rec, ReadLikelihoods)
                        assert rec.gene_id == gid
                        assert rec.sample_id == spec.sample_id
                        assert rec.time == spec.day
                        assert rec.replicate == spec.replicate
                        assert rec.n_isoforms == expected_cols

        # Protocol P1 invariants: zero_coverage == 0, p1_fallback_reason == "none", row-set conservation
        for spec in sample_specs:
            diag = panel.stage_diagnostics[spec.sample_id]
            assert diag["p1_fallback_reason"] == "none"
            assert int(diag["kept_training_reads"]) + int(diag["kept_withheld_reads"]) == int(diag["kept_reads"])  # type: ignore[arg-type]
            assert int(diag["kept_reads"]) > 0  # type: ignore[arg-type]
            assert int(diag["kept_withheld_reads"]) > 0  # type: ignore[arg-type]
            assert math.isfinite(float(diag["end_gap_decay"])) and float(diag["end_gap_decay"]) > 0.0  # type: ignore[arg-type]
            assert math.isfinite(float(diag["truncation_mean"])) and float(diag["truncation_mean"]) > 0.0  # type: ignore[arg-type]
            assert float(diag["eta_hat"]) == pytest.approx(float(diag["end_gap_decay"]), rel=0.0, abs=1e-15)  # type: ignore[arg-type]
            assert float(diag["trunc_mean_hat"]) == pytest.approx(float(diag["truncation_mean"]), rel=0.0, abs=1e-15)  # type: ignore[arg-type]
            assert int(diag["zero_coverage"]) == 0  # type: ignore[arg-type]
            stages_diag = diag["stages"]
            assert isinstance(stages_diag, dict)
            for p1_stage in ("stage2_p1", "step3a_p1"):
                assert int(stages_diag[p1_stage]["zero_coverage"]) == 0  # type: ignore[index,arg-type]
            for s3_stage in ("step3a_p1", "step3a_p2"):
                assert math.isfinite(float(stages_diag[s3_stage]["end_gap_decay"])) and float(stages_diag[s3_stage]["end_gap_decay"]) > 0.0  # type: ignore[index,arg-type]
                assert math.isfinite(float(stages_diag[s3_stage]["truncation_mean"])) and float(stages_diag[s3_stage]["truncation_mean"]) > 0.0  # type: ignore[index,arg-type]

        # Row-set conservation across stage1, stage2_p1, step3a_p1 and exact withheld count matching split_seed
        for idx, spec in enumerate(sample_specs):
            r_s1_all = panel.datasets_all["stage1"][HNRNPD_GENE_ID][idx]
            r_s1_wh = panel.datasets_withheld["stage1"][HNRNPD_GENE_ID][idx]
            assert r_s1_all.n_reads == expected_tot_by_sample[spec.sample_id]
            assert r_s1_wh.n_reads == expected_wh_by_sample[spec.sample_id][seed]
            assert r_s1_wh.n_reads < r_s1_all.n_reads
            if spec.day > 0.0:
                # Day-3/5 include OOV-only HNRNPD reads that are absent from Day-0 training -> preserved by UNK & P1
                assert panel.datasets_unk_all["stage1"][HNRNPD_GENE_ID][idx].n_reads > r_s1_all.n_reads
            for p1_stage in ("stage2_p1", "step3a_p1"):
                assert panel.datasets_all[p1_stage][HNRNPD_GENE_ID][idx].n_reads == r_s1_all.n_reads
                assert panel.datasets_withheld[p1_stage][HNRNPD_GENE_ID][idx].n_reads == r_s1_wh.n_reads
                assert (
                    panel.datasets_unk_all[p1_stage][HNRNPD_GENE_ID][idx].n_reads
                    == panel.datasets_unk_all["stage1"][HNRNPD_GENE_ID][idx].n_reads
                )

        # Zero-read dev gene has 0 reads cleanly across all stages
        zero_id: str = fx["zero_id"]  # type: ignore[assignment]
        for stage in ALL_STAGES:
            for rec in panel.datasets_all[stage][zero_id]:
                assert rec.n_reads == 0

    # split_seed=0 vs split_seed=7 must genuinely change withheld splits (not hardcoded to 0)
    wh_counts_s0 = [panel_s0.stage_diagnostics[s.sample_id]["kept_withheld_reads"] for s in sample_specs]
    wh_counts_s7 = [panel_s7.stage_diagnostics[s.sample_id]["kept_withheld_reads"] for s in sample_specs]
    hnr_wh_s0 = [rec.a.toarray() for rec in panel_s0.datasets_withheld["stage1"][HNRNPD_GENE_ID]]
    hnr_wh_s7 = [rec.a.toarray() for rec in panel_s7.datasets_withheld["stage1"][HNRNPD_GENE_ID]]
    assert (wh_counts_s0 != wh_counts_s7) or any(
        a0.shape != a7.shape or not np.allclose(a0, a7) for a0, a7 in zip(hnr_wh_s0, hnr_wh_s7, strict=True)
    )

    # Unequal-length SpanTruncationModel (step3a_p2) must differ systematically from stage1 on HNRNPD
    max_norm_diff = 0.0
    for rec_s1, rec_3a in zip(
        panel_s0.datasets_all["stage1"][HNRNPD_GENE_ID],
        panel_s0.datasets_all["step3a_p2"][HNRNPD_GENE_ID],
        strict=True,
    ):
        a1 = rec_s1.a.toarray()
        a3 = rec_3a.a.toarray()
        if a1.shape == a3.shape and a1.shape[0] > 0:
            n1 = a1 / np.sum(a1, axis=1, keepdims=True)
            n3 = a3 / np.sum(a3, axis=1, keepdims=True)
            max_norm_diff = max(max_norm_diff, float(np.max(np.abs(n3 - n1))))
        elif a1.shape != a3.shape:
            max_norm_diff = max(max_norm_diff, 1.0)
    assert max_norm_diff > 1e-3, f"Expected unequal-length step3a_p2 to differ from stage1, max_norm_diff={max_norm_diff}"


@needs_samtools
@pytest.mark.parametrize("n_samples_case", ["one_day0_plus_day3", "sole_day0_only"])
def test_oracle3_single_day0_p1_fallback(tmp_path: Path, n_samples_case: str) -> None:
    """Oracle 3b (M9-D4): Single Day-0 sample (n_day0 == 1) falls back cleanly under P1 with explicit non-'none' reason and zero_coverage == 0."""
    if n_samples_case == "one_day0_plus_day3":
        layout = [
            ("D0_ONLY", 0.0, 1, {"00": 0.40, "10": 0.15, "01": 0.15, "11": 0.30}, False),
            ("D3_R1", 3.0, 1, {"00": 0.25, "10": 0.15, "01": 0.15, "11": 0.45}, False),
        ]
    else:
        layout = [
            ("D0_SOLE", 0.0, 1, {"00": 0.40, "10": 0.15, "01": 0.15, "11": 0.30}, False),
        ]
    fx = _build_synthetic_panel_fixtures(tmp_path, sample_layout=layout, include_trunc_quant=False)
    sample_specs: tuple[RealSampleSpec, ...] = fx["sample_specs"]  # type: ignore[assignment]

    panel = build_real_layer_b_panel(
        sample_specs,
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=0,
    )

    day0_id = sample_specs[0].sample_id
    day0_diag = panel.stage_diagnostics[day0_id]
    assert isinstance(day0_diag["p1_fallback_reason"], str)
    assert len(day0_diag["p1_fallback_reason"].strip()) > 0
    assert day0_diag["p1_fallback_reason"] != "none"

    if n_samples_case == "one_day0_plus_day3":
        assert panel.stage_diagnostics["D3_R1"]["p1_fallback_reason"] == "none"

    for spec in sample_specs:
        diag = panel.stage_diagnostics[spec.sample_id]
        stages_diag = diag["stages"]
        assert isinstance(stages_diag, dict)
        assert int(stages_diag["stage2_p1"]["zero_coverage"]) == 0  # type: ignore[index,arg-type]
        assert int(stages_diag["step3a_p1"]["zero_coverage"]) == 0  # type: ignore[index,arg-type]

    for stage in ("stage2_p1", "step3a_p1"):
        for gid in panel.dev_gene_ids:
            recs_s1 = panel.datasets_all["stage1"][gid]
            recs_p1 = panel.datasets_all[stage][gid]
            validate_dataset(recs_p1, {gid: len(panel.isoform_ids_by_gene[gid])})
            for r1, rp in zip(recs_s1, recs_p1, strict=True):
                assert rp.n_reads == r1.n_reads


@needs_samtools
def test_oracle3_build_panel_error_semantics(tmp_path: Path) -> None:
    """Oracle 3c: ValueError on empty sample_specs, missing Day-0, duplicate sample_id; FileNotFoundError on missing BAM."""
    layout = [
        ("D0_R1", 0.0, 1, {"00": 0.4, "10": 0.1, "01": 0.1, "11": 0.4}, False),
        ("D3_R1", 3.0, 1, {"00": 0.3, "10": 0.2, "01": 0.2, "11": 0.3}, False),
    ]
    fx = _build_synthetic_panel_fixtures(tmp_path, sample_layout=layout)
    specs: tuple[RealSampleSpec, ...] = fx["sample_specs"]  # type: ignore[assignment]
    common_kwargs = {
        "gene_set_path": fx["gene_set_path"],
        "tx2gene_path": fx["tx2gene_path"],
        "gff_path": fx["gff_path"],
        "shortlist_path": fx["shortlist_path"],
    }

    # 1. Empty sample_specs -> ValueError
    with pytest.raises(ValueError):
        build_real_layer_b_panel([], **common_kwargs)  # type: ignore[arg-type]

    # 2. Missing Day-0 sample -> ValueError
    with pytest.raises(ValueError):
        build_real_layer_b_panel([specs[1]], **common_kwargs)  # type: ignore[arg-type]

    # 3. Duplicate sample_id -> ValueError
    dup_spec = RealSampleSpec(
        sample_id=specs[0].sample_id,
        day=3.0,
        replicate=2,
        bam_path=specs[1].bam_path,
        oarfish_stage2_quant=specs[1].oarfish_stage2_quant,
    )
    with pytest.raises(ValueError):
        build_real_layer_b_panel([specs[0], dup_spec], **common_kwargs)  # type: ignore[arg-type]

    # 4. Missing BAM path (with valid dev target_gene_ids) -> FileNotFoundError
    missing_spec = RealSampleSpec(
        sample_id="S_MISSING",
        day=0.0,
        replicate=1,
        bam_path=tmp_path / "nonexistent_sample.bam",
    )
    with pytest.raises(FileNotFoundError):
        build_real_layer_b_panel(
            [missing_spec],
            target_gene_ids={HNRNPD_GENE_ID},
            **common_kwargs,  # type: ignore[arg-type]
        )


@needs_samtools
def test_oracle3_analyze_2x2_coordination_and_zero_read_sample_r16(tmp_path: Path) -> None:
    """Oracle 3d: analyze_real_2x2_coordination verifies CenteredJoint, ker G, Delta ell_prof, zero-bridge control, and R==0 sample NaN safety."""
    layout = [
        ("D0_R1", 0.0, 1, {"00": 0.44, "10": 0.10, "01": 0.12, "11": 0.34}, False),
        ("D0_R2", 0.0, 2, {"00": 0.42, "10": 0.11, "01": 0.13, "11": 0.34}, False),
        ("D3_ZERO", 3.0, 1, {"00": 0.25, "10": 0.25, "01": 0.25, "11": 0.25}, True),  # R == 0 for HNRNPD!
        ("D3_R2", 3.0, 2, {"00": 0.28, "10": 0.12, "01": 0.14, "11": 0.46}, False),
        ("D5_R1", 5.0, 1, {"00": 0.18, "10": 0.10, "01": 0.12, "11": 0.60}, False),
    ]
    fx = _build_synthetic_panel_fixtures(tmp_path, sample_layout=layout)
    panel = build_real_layer_b_panel(
        fx["sample_specs"],  # type: ignore[arg-type]
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=0,
    )

    # Supply frozen predictions (5-dim: 4 isoforms in raw order + UNK) & Layer A canonical day shares
    frozen_preds = {
        "B0": GeneForecastPrediction(
            gene_id=HNRNPD_GENE_ID,
            fold=0,
            pi_day3=np.array([0.12, 0.11, 0.32, 0.40, 0.05], dtype=np.float64),
            pi_day5=np.array([0.12, 0.11, 0.32, 0.40, 0.05], dtype=np.float64),
        ),
        "SeqCoordODE_tier0b_lean": GeneForecastPrediction(
            gene_id=HNRNPD_GENE_ID,
            fold=0,
            pi_day3=np.array([0.14, 0.12, 0.43, 0.26, 0.05], dtype=np.float64),
            pi_day5=np.array([0.12, 0.10, 0.56, 0.17, 0.05], dtype=np.float64),
        ),
    }
    layer_a_shares = {
        0.0: np.array([0.43, 0.11, 0.12, 0.34], dtype=np.float64),
        3.0: np.array([0.28, 0.12, 0.14, 0.46], dtype=np.float64),
        5.0: np.array([0.18, 0.10, 0.12, 0.60], dtype=np.float64),
    }

    res = analyze_real_2x2_coordination(
        panel,
        HNRNPD_GENE_ID,
        gene_name="HNRNPD",
        canonical_perm=PERM_HNRNPD,
        intervening_exonic_nt=563,
        frozen_predictions_by_model=frozen_preds,
        layer_a_day_shares=layer_a_shares,
    )
    assert isinstance(res, Real2x2CaseStudyResult)
    assert res.gene_id == HNRNPD_GENE_ID
    assert res.gene_name == "HNRNPD"
    assert res.canonical_perm == PERM_HNRNPD
    assert res.canonical_lengths_nt == HNRNPD_CANONICAL_LENGTHS
    assert res.intervening_exonic_nt == 563

    # Exact capture-length offset embedded in result
    assert abs(res.capture_length_offset["delta_j_prop_len"] - (-0.607685159270737)) < 1e-14
    assert isinstance(res.bulk_mixture_bound["unconstrained_caveat"], str)
    assert len(res.bulk_mixture_bound["unconstrained_caveat"].strip()) > 0
    assert math.isfinite(float(res.bulk_mixture_bound["max_abs_j_bulk_endpoints"]))  # type: ignore[arg-type]

    assert set(res.per_stage_fits.keys()) == set(ALL_STAGES)
    for stage in ALL_STAGES:
        fit = res.per_stage_fits[stage]
        per_sample = fit["per_sample_em"]
        assert isinstance(per_sample, dict)
        assert set(per_sample.keys()) == {s.sample_id for s in panel.sample_specs}

        # Verify R == 0 sample (D3_ZERO) produces NaN (never fake 0.0!) per R16
        z_entry = per_sample["D3_ZERO"]
        assert z_entry["n_reads"] == 0
        assert z_entry["n_bridging_reads"] == 0
        assert len(z_entry["pi"]) == 4
        assert all(math.isnan(float(v)) for v in z_entry["pi"])
        assert math.isnan(float(z_entry["psi1"]))
        assert math.isnan(float(z_entry["psi2"]))
        assert math.isnan(float(z_entry["j_hat"]))

        # Verify non-empty samples produce valid simplex & finite J_hat
        bridging_sum = 0
        for sid in ("D0_R1", "D0_R2", "D3_R2", "D5_R1"):
            entry = per_sample[sid]
            assert int(entry["n_reads"]) > 0
            pi_arr = np.asarray(entry["pi"], dtype=np.float64)
            assert pi_arr.shape == (4,)
            assert np.all(np.isfinite(pi_arr)) and np.all(pi_arr >= 0.0)
            assert abs(float(np.sum(pi_arr)) - 1.0) < 1e-10
            assert 0.0 <= float(entry["psi1"]) <= 1.0
            assert 0.0 <= float(entry["psi2"]) <= 1.0
            assert math.isfinite(float(entry["j_hat"]))
            bridging_sum += int(entry["n_bridging_reads"])

        assert int(fit["n_bridging_reads_total"]) == bridging_sum  # type: ignore[arg-type]
        assert bridging_sum > 0

        # CenteredJointObjective 4 models
        cj = fit["centered_joint"]
        assert isinstance(cj, dict)
        for model_key in ("coord_3d", "independent_choice", "constant_association", "heterogeneous_r4"):
            m_fit = cj[model_key]
            assert math.isfinite(float(m_fit["total_ll"]))
            assert math.isfinite(float(m_fit["j_mean"]))
            assert isinstance(m_fit["converged"], bool)
            j_vals = m_fit["j_values"]
            assert len(j_vals) == len(panel.sample_specs)
            assert all(math.isfinite(float(v)) for v in j_vals)

        # Gauss-Newton pooled + per-sample + exact zero-bridge control
        gn = fit["gauss_newton"]
        assert isinstance(gn, GaussNewtonJDiagnostics)
        assert gn.n_reads > 0
        assert gn.n_bridging_reads > 0
        assert math.isfinite(gn.delta_ell_prof) and gn.delta_ell_prof >= 0.0

        gn_by_s = fit["gauss_newton_by_sample"]
        assert isinstance(gn_by_s, dict)
        assert set(gn_by_s.keys()) == {s.sample_id for s in panel.sample_specs}
        for sid in ("D0_R1", "D0_R2", "D3_R2", "D5_R1"):
            assert isinstance(gn_by_s[sid], GaussNewtonJDiagnostics)
            assert gn_by_s[sid].n_reads > 0
        if gn_by_s["D3_ZERO"] is not None:
            assert isinstance(gn_by_s["D3_ZERO"], GaussNewtonJDiagnostics)
            assert gn_by_s["D3_ZERO"].n_reads == 0

        zb = fit["zero_bridge"]
        assert isinstance(zb, GaussNewtonJDiagnostics)
        assert zb.n_reads > 0
        assert zb.n_bridging_reads == 0
        assert zb.ker_g_has_j_component is True
        assert zb.delta_ell_prof < 1e-10

    assert set(res.frozen_encoder_eval.keys()) >= {"B0", "SeqCoordODE_tier0b_lean"}
    for m_key in ("B0", "SeqCoordODE_tier0b_lean"):
        assert len(res.frozen_encoder_eval[m_key]) > 0
    assert len(res.layer_a_vs_layer_b_comparison) > 0


@needs_samtools
def test_oracle3_evaluate_real_layer_b_panel_end_to_end(tmp_path: Path) -> None:
    """Oracle 3e: evaluate_real_layer_b_panel runs full HNRNPD/ACTN4/tuning/dev evaluation with finite bootstrap CIs."""
    layout = [
        ("D0_R1", 0.0, 1, {"00": 0.42, "10": 0.12, "01": 0.14, "11": 0.32}, False),
        ("D0_R2", 0.0, 2, {"00": 0.40, "10": 0.13, "01": 0.15, "11": 0.32}, False),
        ("D3_R1", 3.0, 1, {"00": 0.26, "10": 0.14, "01": 0.16, "11": 0.44}, False),
        ("D5_R1", 5.0, 1, {"00": 0.18, "10": 0.12, "01": 0.14, "11": 0.56}, False),
    ]
    fx = _build_synthetic_panel_fixtures(tmp_path, sample_layout=layout, include_trunc_quant=True)
    panel = build_real_layer_b_panel(
        fx["sample_specs"],  # type: ignore[arg-type]
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=0,
    )

    # Build synthetic frozen-encoder predictions for every dev gene across 3 models
    tun1_id: str = fx["tun1_id"]  # type: ignore[assignment]
    tun2_id: str = fx["tun2_id"]  # type: ignore[assignment]
    zero_id: str = fx["zero_id"]  # type: ignore[assignment]

    def _pred(gid: str, p3: list[float], p5: list[float]) -> GeneForecastPrediction:
        a3 = np.asarray(p3, dtype=np.float64)
        a5 = np.asarray(p5, dtype=np.float64)
        return GeneForecastPrediction(gene_id=gid, fold=0, pi_day3=a3 / a3.sum(), pi_day5=a5 / a5.sum())

    frozen_by_model = {
        "B0": {
            HNRNPD_GENE_ID: _pred(HNRNPD_GENE_ID, [0.14, 0.12, 0.30, 0.39, 0.05], [0.14, 0.12, 0.30, 0.39, 0.05]),
            ACTN4_GENE_ID: _pred(ACTN4_GENE_ID, [0.24, 0.24, 0.24, 0.24, 0.04], [0.24, 0.24, 0.24, 0.24, 0.04]),
            tun1_id: _pred(tun1_id, [0.65, 0.30, 0.05], [0.65, 0.30, 0.05]),
            tun2_id: _pred(tun2_id, [0.55, 0.20, 0.20, 0.05], [0.55, 0.20, 0.20, 0.05]),
            zero_id: _pred(zero_id, [0.50, 0.50], [0.50, 0.50]),
        },
        "B1": {
            HNRNPD_GENE_ID: _pred(HNRNPD_GENE_ID, [0.15, 0.13, 0.34, 0.33, 0.05], [0.15, 0.13, 0.36, 0.31, 0.05]),
            ACTN4_GENE_ID: _pred(ACTN4_GENE_ID, [0.24, 0.24, 0.24, 0.24, 0.04], [0.24, 0.24, 0.24, 0.24, 0.04]),
            tun1_id: _pred(tun1_id, [0.50, 0.45, 0.05], [0.45, 0.50, 0.05]),
            tun2_id: _pred(tun2_id, [0.40, 0.25, 0.30, 0.05], [0.35, 0.25, 0.35, 0.05]),
            zero_id: _pred(zero_id, [0.50, 0.50], [0.50, 0.50]),
        },
        "SeqCoordODE_tier0b_lean": {
            HNRNPD_GENE_ID: _pred(HNRNPD_GENE_ID, [0.15, 0.13, 0.42, 0.25, 0.05], [0.13, 0.11, 0.54, 0.17, 0.05]),
            ACTN4_GENE_ID: _pred(ACTN4_GENE_ID, [0.24, 0.24, 0.24, 0.24, 0.04], [0.24, 0.24, 0.24, 0.24, 0.04]),
            tun1_id: _pred(tun1_id, [0.28, 0.67, 0.05], [0.25, 0.70, 0.05]),
            tun2_id: _pred(tun2_id, [0.18, 0.18, 0.59, 0.05], [0.16, 0.17, 0.62, 0.05]),
            zero_id: _pred(zero_id, [0.50, 0.50], [0.50, 0.50]),
        },
    }

    report = evaluate_real_layer_b_panel(
        panel,
        frozen_predictions_by_model=frozen_by_model,
        baseline_cfg=BaselineFitConfig(n_bootstrap=100, seed=42),
    )
    assert isinstance(report, RealLayerBPanelReport)
    assert report.n_samples == len(panel.sample_specs)
    assert report.sample_ids == tuple(s.sample_id for s in panel.sample_specs)
    assert report.n_dev_genes == len(panel.dev_gene_ids)
    assert report.n_m2_tuning_dev_genes == len(panel.m2_tuning_dev_gene_ids)
    assert report.n_excluded_confirmation_genes == len(panel.excluded_confirmation_gene_ids)

    # Case studies populated for both HNRNPD and ACTN4
    assert set(report.case_studies.keys()) == {"HNRNPD", "ACTN4"}
    assert isinstance(report.case_studies["HNRNPD"], Real2x2CaseStudyResult)
    assert isinstance(report.case_studies["ACTN4"], Real2x2CaseStudyResult)
    assert report.case_studies["HNRNPD"].canonical_lengths_nt == HNRNPD_CANONICAL_LENGTHS
    assert report.case_studies["ACTN4"].canonical_lengths_nt == ACTN4_CANONICAL_LENGTHS

    # Oarfish abundance comparisons for every stage
    for stage in ALL_STAGES:
        for suffix in ("vs_oarfish_stage2", "vs_oarfish_trunc"):
            key = f"{stage}_{suffix}"
            assert key in report.panel_stage_vs_oarfish
            stats = report.panel_stage_vs_oarfish[key]
            assert int(stats["n_gene_samples"]) > 0
            assert math.isfinite(float(stats["median_abs_diff"])) and float(stats["median_abs_diff"]) >= 0.0
            assert math.isfinite(float(stats["p95_abs_diff"])) and float(stats["p95_abs_diff"]) >= float(stats["median_abs_diff"]) - 1e-15
            assert math.isfinite(float(stats["pearson_r"])) and -1.0 - 1e-12 <= float(stats["pearson_r"]) <= 1.0 + 1e-12

    # Withheld LL by subset ("all_dev", "m2_tuning_dev") -> stage -> model
    assert set(report.panel_withheld_ll_by_model.keys()) == {"all_dev", "m2_tuning_dev"}
    for subset_key in ("all_dev", "m2_tuning_dev"):
        sub_map = report.panel_withheld_ll_by_model[subset_key]
        assert set(sub_map.keys()) == set(ALL_STAGES)
        for stage in ALL_STAGES:
            assert set(sub_map[stage].keys()) == set(frozen_by_model.keys())
            for model_name, ll_val in sub_map[stage].items():
                assert math.isfinite(float(ll_val)), f"Non-finite LL for {subset_key}/{stage}/{model_name}: {ll_val}"
                assert float(ll_val) <= 1e-12

    # Paired bootstrap comparisons finite and well-ordered
    assert len(report.panel_bootstrap_comparisons) > 0
    for cmp_key, cmp_res in report.panel_bootstrap_comparisons.items():
        assert isinstance(cmp_res, PairedBootstrapComparison), f"Unexpected type for {cmp_key}: {type(cmp_res)}"
        assert math.isfinite(cmp_res.delta_multinomial_ll_per_read)
        ci_lo, ci_hi = cmp_res.ci95_multinomial_ll_per_read
        assert math.isfinite(ci_lo) and math.isfinite(ci_hi)
        assert ci_lo <= ci_hi + 1e-12
        assert isinstance(cmp_res.passes_strictly_positive_ll, bool)

    assert set(report.stage_diagnostics.keys()) == set(panel.stage_diagnostics.keys())


@needs_samtools
def test_oracle3_evaluate_panel_without_trunc_quant_reports_nan_cleanly(tmp_path: Path) -> None:
    """R16: Missing optional oarfish_trunc_quant yields n_gene_samples==0 and NaN stats rather than fake 0.0."""
    layout = [
        ("D0_R1", 0.0, 1, {"00": 0.42, "10": 0.12, "01": 0.14, "11": 0.32}, False),
        ("D0_R2", 0.0, 2, {"00": 0.40, "10": 0.13, "01": 0.15, "11": 0.32}, False),
        ("D3_R1", 3.0, 1, {"00": 0.26, "10": 0.14, "01": 0.16, "11": 0.44}, False),
    ]
    fx = _build_synthetic_panel_fixtures(tmp_path, sample_layout=layout, include_trunc_quant=False)
    panel = build_real_layer_b_panel(
        fx["sample_specs"],  # type: ignore[arg-type]
        gene_set_path=fx["gene_set_path"],  # type: ignore[arg-type]
        tx2gene_path=fx["tx2gene_path"],  # type: ignore[arg-type]
        gff_path=fx["gff_path"],  # type: ignore[arg-type]
        shortlist_path=fx["shortlist_path"],  # type: ignore[arg-type]
        split_seed=0,
    )
    tun1_id: str = fx["tun1_id"]  # type: ignore[assignment]
    tun2_id: str = fx["tun2_id"]  # type: ignore[assignment]
    zero_id: str = fx["zero_id"]  # type: ignore[assignment]
    preds = {
        "B0": {
            HNRNPD_GENE_ID: GeneForecastPrediction(HNRNPD_GENE_ID, 0, np.array([0.2, 0.2, 0.2, 0.35, 0.05]), np.array([0.2, 0.2, 0.2, 0.35, 0.05])),
            ACTN4_GENE_ID: GeneForecastPrediction(ACTN4_GENE_ID, 0, np.array([0.24, 0.24, 0.24, 0.24, 0.04]), np.array([0.24, 0.24, 0.24, 0.24, 0.04])),
            tun1_id: GeneForecastPrediction(tun1_id, 0, np.array([0.5, 0.45, 0.05]), np.array([0.5, 0.45, 0.05])),
            tun2_id: GeneForecastPrediction(tun2_id, 0, np.array([0.3, 0.3, 0.35, 0.05]), np.array([0.3, 0.3, 0.35, 0.05])),
            zero_id: GeneForecastPrediction(zero_id, 0, np.array([0.5, 0.5]), np.array([0.5, 0.5])),
        },
        "B1": {
            HNRNPD_GENE_ID: GeneForecastPrediction(HNRNPD_GENE_ID, 0, np.array([0.15, 0.15, 0.35, 0.30, 0.05]), np.array([0.15, 0.15, 0.35, 0.30, 0.05])),
            ACTN4_GENE_ID: GeneForecastPrediction(ACTN4_GENE_ID, 0, np.array([0.24, 0.24, 0.24, 0.24, 0.04]), np.array([0.24, 0.24, 0.24, 0.24, 0.04])),
            tun1_id: GeneForecastPrediction(tun1_id, 0, np.array([0.35, 0.60, 0.05]), np.array([0.35, 0.60, 0.05])),
            tun2_id: GeneForecastPrediction(tun2_id, 0, np.array([0.2, 0.25, 0.50, 0.05]), np.array([0.2, 0.25, 0.50, 0.05])),
            zero_id: GeneForecastPrediction(zero_id, 0, np.array([0.5, 0.5]), np.array([0.5, 0.5])),
        },
    }
    report = evaluate_real_layer_b_panel(
        panel,
        frozen_predictions_by_model=preds,
        baseline_cfg=BaselineFitConfig(n_bootstrap=50, seed=7),
    )
    for stage in ALL_STAGES:
        trunc_stats = report.panel_stage_vs_oarfish[f"{stage}_vs_oarfish_trunc"]
        assert int(trunc_stats["n_gene_samples"]) == 0
        assert math.isnan(float(trunc_stats["median_abs_diff"]))
        assert math.isnan(float(trunc_stats["p95_abs_diff"]))
        assert math.isnan(float(trunc_stats["pearson_r"]))
