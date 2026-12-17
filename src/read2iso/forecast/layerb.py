"""Real GSE245324 Layer B read-level coordination, truncation, and confounder analysis (M09, D036).

Implements the public surface specified in
`docs/m09-fiveday-and-layerb/interface-contract-layerb.md`
(v1.2, CEO Q1 Full 9-Sample Cohort, Built-In Safeguard M9-S4, and Mandatory Director
Safeguards M9-D4 & M9-D5):
- Mandatory pre-EM confirmation exclusion (`filter_development_gene_manifest`, excluding
  all 36 `D037` confirmation genes out of 200 and retaining 164 development genes
  including 18 confirmation-blind `M02` `tuning` genes).
- Exact capture-length (`compute_capture_length_j_offset`) and two-state bulk
  cell-mixture Simpson's paradox (`compute_bulk_mixture_j_bound`) confounder formulas.
- Multi-sample real BAM streaming (`build_real_layer_b_panel`) with Day-0
  `"day0_mean_num_reads"` `UNK` weights, `split_seed` hygiene, and `P1`/`P2`
  `CoverageModel` + `SpanTruncationModel` likelihoods.
- Canonical `2x2` coordination case-study evaluation (`analyze_real_2x2_coordination`
  for *HNRNPD* and *ACTN4*) and panel-wide frozen-encoder Layer B evaluation
  (`evaluate_real_layer_b_panel`).
"""

from __future__ import annotations

import csv
import gzip
import math
import re
import subprocess
import tempfile
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, groupby
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp

from read2iso.em import fit_em
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    PairedBootstrapComparison,
)
from read2iso.forecast.evaluate import (
    GaussNewtonJDiagnostics,
    SpanTruncationModel,
    compute_gauss_newton_j_diagnostics,
    make_zero_bridge_likelihoods,
)
from read2iso.forecast.fiveday import strip_ensembl_version
from read2iso.forecast.model import (
    SingleGeneCoordModel,
    fit_centered_joint,
)
from read2iso.joint import pack_gene
from read2iso.likelihoods import ReadLikelihoods
from read2iso.observation import (
    Alignment,
    CoverageModel,
    FilterSettings,
    KeptRead,
    SamRecord,
    filter_read,
    gene_likelihoods,
    is_withheld,
    minimap2_match_score,
)
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    CONFIRMATION_CHROMS,
    HNRNPD_GENE_ID,
    PERM_ACTN4,
    PERM_HNRNPD,
    reference_logits_to_phi_2x2,
    reorder_isoform_array,
    reorder_read_likelihoods,
)

LayerBObsStage = Literal["stage1", "stage2_p1", "stage2_p2", "step3a_p1", "step3a_p2"]

LAYER_B_OBS_STAGES: tuple[LayerBObsStage, ...] = (
    "stage1",
    "stage2_p1",
    "stage2_p2",
    "step3a_p1",
    "step3a_p2",
)

__all__ = [
    "LayerBObsStage",
    "Real2x2CaseStudyResult",
    "RealLayerBPanel",
    "RealLayerBPanelReport",
    "RealSampleSpec",
    "analyze_real_2x2_coordination",
    "build_real_layer_b_panel",
    "compute_bulk_mixture_j_bound",
    "compute_capture_length_j_offset",
    "evaluate_real_layer_b_panel",
    "filter_development_gene_manifest",
]

_DEFAULT_BASELINE_FIT_CONFIG = BaselineFitConfig()
_GFF_GENE_ID_RE = re.compile(r'(?:^|[;\s])gene_id(?:\s+"([^"]+)"|=([^;\s]+))')
_UNCONSTRAINED_FRECHET_CAVEAT = (
    "Unconstrained bulk cell-mixture caveat (RESEARCH_SHIFT.md §6.1): this bound anchors the two "
    "independent subpopulations to the observed early/late marginal endpoints; unconstrained "
    "arbitrary subpopulations can induce arbitrarily large |J_bulk| up to the Fréchet-Hoeffding "
    "bounds whenever 0 < Psi_1, Psi_2 < 1, so bulk RNA-seq alone cannot exclude heterogeneous "
    "cell-state mixtures without single-cell resolution."
)


@dataclass(frozen=True)
class RealSampleSpec:
    """One real `GSE245324` ONT sample entry in the bounded `Layer B` manifest."""

    sample_id: str
    day: float
    replicate: int
    bam_path: Path
    oarfish_stage2_quant: Path | None = None
    oarfish_trunc_quant: Path | None = None


@dataclass(frozen=True)
class RealLayerBPanel:
    """Confirmation-blind multi-sample real `Layer B` likelihood bundle (`164` dev genes, `0` confirmation)."""

    sample_specs: tuple[RealSampleSpec, ...]
    dev_gene_ids: tuple[str, ...]
    m2_tuning_dev_gene_ids: tuple[str, ...]
    excluded_confirmation_gene_ids: tuple[str, ...]
    isoform_ids_by_gene: Mapping[str, tuple[str, ...]]
    isoform_lengths_by_gene: Mapping[str, tuple[int, ...]]
    datasets_all: Mapping[LayerBObsStage, Mapping[str, tuple[ReadLikelihoods, ...]]]
    datasets_withheld: Mapping[LayerBObsStage, Mapping[str, tuple[ReadLikelihoods, ...]]]
    datasets_unk_all: Mapping[LayerBObsStage, Mapping[str, tuple[ReadLikelihoods, ...]]]
    datasets_unk_withheld: Mapping[LayerBObsStage, Mapping[str, tuple[ReadLikelihoods, ...]]]
    stage_diagnostics: Mapping[str, Mapping[str, object]]
    unk_weights_source: str
    oarfish_abundances: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]]


@dataclass(frozen=True)
class Real2x2CaseStudyResult:
    """Complete real-read `Layer B` coordination, truncation, and confounder analysis for *HNRNPD* or *ACTN4*."""

    gene_id: str
    gene_name: Literal["HNRNPD", "ACTN4"]
    canonical_perm: tuple[int, int, int, int]
    canonical_isoform_ids: tuple[str, str, str, str]
    canonical_lengths_nt: tuple[int, int, int, int]
    intervening_exonic_nt: int
    capture_length_offset: Mapping[str, float]
    bulk_mixture_bound: Mapping[str, object]
    per_stage_fits: Mapping[str, Mapping[str, object]]
    frozen_encoder_eval: Mapping[str, Mapping[str, float]]
    layer_a_vs_layer_b_comparison: Mapping[str, object]


@dataclass(frozen=True)
class RealLayerBPanelReport:
    """Aggregated real-read `Layer B` report across *HNRNPD*, *ACTN4*, `18` `M02` tuning, and `164` dev genes."""

    n_samples: int
    sample_ids: tuple[str, ...]
    n_dev_genes: int
    n_m2_tuning_dev_genes: int
    n_excluded_confirmation_genes: int
    case_studies: Mapping[str, Real2x2CaseStudyResult]
    panel_stage_vs_oarfish: Mapping[str, Mapping[str, float]]
    panel_withheld_ll_by_model: Mapping[str, Mapping[str, Mapping[str, float]]]
    panel_bootstrap_comparisons: Mapping[str, PairedBootstrapComparison]
    stage_diagnostics: Mapping[str, Mapping[str, object]]


# ---------------------------------------------------------------------------
# Private helpers (parsing, BAM streaming, and safe numerical primitives)
# ---------------------------------------------------------------------------


def _validate_nonnegative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def _validate_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _open_text_auto(path: Path):
    with open(path, "rb") as fb:
        is_gz = fb.read(2) == b"\x1f\x8b"
    if is_gz:
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def _parse_gff_gene_chroms(gff_path: Path, target_genes: set[str]) -> dict[str, str]:
    """Map each `gene_id` in `target_genes` to its GFF/GTF `seqname` (exact or base ENSG)."""
    if not target_genes:
        return {}
    base_to_targets: dict[str, list[str]] = {}
    for gid in target_genes:
        base_to_targets.setdefault(strip_ensembl_version(gid), []).append(gid)

    exact_chrom: dict[str, str] = {}
    base_chrom: dict[str, str] = {}
    with _open_text_auto(gff_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 9:
                continue
            match = _GFF_GENE_ID_RE.search(cols[8])
            if match is None:
                continue
            gid = match.group(1) or match.group(2)
            if not gid:
                continue
            seqname = cols[0]
            if gid in target_genes:
                prev = exact_chrom.get(gid)
                if prev is not None and prev != seqname:
                    raise ValueError(f"Conflicting chromosomes in {gff_path} for gene {gid!r}: {prev!r} vs {seqname!r}.")
                exact_chrom[gid] = seqname
            base = strip_ensembl_version(gid)
            if base in base_to_targets:
                prev_b = base_chrom.get(base)
                if prev_b is not None and prev_b != seqname and gid in target_genes:
                    raise ValueError(f"Conflicting chromosomes in {gff_path} for base gene {base!r}: {prev_b!r} vs {seqname!r}.")
                if prev_b is None:
                    base_chrom[base] = seqname

    resolved: dict[str, str] = {}
    missing: list[str] = []
    for gid in sorted(target_genes):
        if gid in exact_chrom:
            resolved[gid] = exact_chrom[gid]
        else:
            base = strip_ensembl_version(gid)
            if base in base_chrom:
                resolved[gid] = base_chrom[base]
            else:
                missing.append(gid)
    if missing:
        raise ValueError(f"Genes missing from {gff_path}: {missing[:5]} (total {len(missing)}).")
    return resolved


def _read_oarfish_quant(path: Path) -> dict[str, float]:
    if not path.exists():
        raise FileNotFoundError(f"Oarfish quant file not found: {path}")
    out: dict[str, float] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "tname" not in reader.fieldnames or "num_reads" not in reader.fieldnames:
            raise ValueError(f"Oarfish quant file {path} must have 'tname' and 'num_reads' columns.")
        for row in reader:
            val = float(row["num_reads"])
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid num_reads {val!r} for transcript {row['tname']!r} in {path}.")
            out[row["tname"]] = val
    return out


def _read_tx2gene(path: Path) -> dict[str, str]:
    if not path.exists():
        raise FileNotFoundError(f"tx2gene file not found: {path}")
    out: dict[str, str] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "transcript_id" not in reader.fieldnames or "gene_id" not in reader.fieldnames:
            raise ValueError(f"tx2gene file {path} must have 'transcript_id' and 'gene_id' columns.")
        for row in reader:
            out[row["transcript_id"]] = row["gene_id"]
    return out


@contextmanager
def _samtools_view_stream(path: Path) -> Iterator[Iterator[str]]:
    """Stream text lines of `samtools view -h <path>` with deterministic subprocess teardown."""
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            ["samtools", "view", "-h", str(path)],
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
        )
        assert proc.stdout is not None
        try:
            yield proc.stdout
        finally:
            proc.stdout.close()
            proc.wait()
        if proc.returncode != 0:
            err.seek(0)
            detail = err.read().decode(errors="replace").strip()
            raise RuntimeError(f"samtools view failed for {path} (exit {proc.returncode}): {detail}")


def _split_sam_header(lines: Iterator[str]) -> tuple[list[str], Iterator[str]]:
    header: list[str] = []
    for line in lines:
        if not line.startswith("@"):
            return header, chain([line], lines)
        header.append(line.rstrip("\n"))
    return header, iter(())


def _parse_sam_header(header: Sequence[str]) -> tuple[tuple[str, ...], np.ndarray, int]:
    names: list[str] = []
    lengths: list[int] = []
    minimap2_pg: dict[str, str] | None = None
    for line in header:
        fields = line.split("\t")
        if fields[0] == "@SQ":
            tags = dict(f.split(":", 1) for f in fields[1:] if ":" in f)
            names.append(tags["SN"])
            lengths.append(int(tags["LN"]))
        elif fields[0] == "@PG" and minimap2_pg is None:
            tags = dict(f.split(":", 1) for f in fields[1:] if ":" in f)
            if tags.get("ID") == "minimap2" or tags.get("PN") == "minimap2":
                minimap2_pg = tags
    if minimap2_pg is None:
        match_score = 0
    else:
        cl = minimap2_pg.get("CL")
        match_score = 2 if cl is None else minimap2_match_score(cl)
    return tuple(names), np.asarray(lengths, dtype=np.int64), match_score


def _parse_sam_record(line: str, ref_index: Mapping[str, int]) -> SamRecord:
    fields = line.rstrip("\n").split("\t")
    rname = fields[2]
    if rname == "*":
        ref_id = -1
    elif rname in ref_index:
        ref_id = ref_index[rname]
    else:
        raise ValueError(f"read {fields[0]!r}: RNAME {rname!r} is not in the @SQ header")
    score = next((int(tag[len("AS:i:") :]) for tag in fields[11:] if tag.startswith("AS:i:")), None)
    return SamRecord(
        name=fields[0],
        flag=int(fields[1]),
        ref_id=ref_id,
        pos=int(fields[3]) - 1,
        cigar=fields[5],
        seq=fields[9],
        score=score,
    )


def _stream_dev_bam_reads(
    bam_path: Path,
    dev_tx_names: frozenset[str],
    *,
    settings: FilterSettings,
) -> tuple[tuple[str, ...], np.ndarray, list[KeptRead]]:
    """Stream one BAM once, retaining only kept reads aligned to at least one dev-gene transcript."""
    with _samtools_view_stream(bam_path) as lines:
        header, body = _split_sam_header(lines)
        transcripts, lengths, match_score = _parse_sam_header(header)
        ref_index = {name: i for i, name in enumerate(transcripts)}
        dev_tx_idx = {ref_index[name] for name in dev_tx_names if name in ref_index}
        records = (_parse_sam_record(line, ref_index) for line in body)
        kept_dev: list[KeptRead] = []
        for _, group in groupby(records, key=lambda rec: rec.name):
            group_records = list(group)
            alignments, reason = filter_read(group_records, settings, match_score)
            if reason == "kept" and any(aln.transcript in dev_tx_idx for aln in alignments):
                kept_dev.append(KeptRead(name=group_records[0].name, alignments=alignments))
    return transcripts, lengths, kept_dev


def _remap_reads_to_canonical_header(
    reads: Sequence[KeptRead],
    sample_transcripts: tuple[str, ...],
    canon_index: Mapping[str, int],
) -> list[KeptRead]:
    """Remap `Alignment.transcript` indices to a shared canonical BAM header order if headers differ."""
    tx_map: list[int] = []
    for name in sample_transcripts:
        if name not in canon_index:
            raise ValueError(f"Transcript {name!r} missing from canonical BAM header.")
        tx_map.append(canon_index[name])
    remapped: list[KeptRead] = []
    for read in reads:
        new_alns = tuple(
            Alignment(transcript=tx_map[aln.transcript], start=aln.start, end=aln.end, weight=aln.weight)
            for aln in read.alignments
        )
        remapped.append(KeptRead(name=read.name, alignments=new_alns))
    return remapped


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size < 2 or xa.size != ya.size:
        return float("nan")
    dx = xa - xa.mean()
    dy = ya - ya.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15:
        return float("nan")
    return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


def _pi_to_phi_safe_2x2(pi: np.ndarray, *, floor: float = 1e-12) -> np.ndarray:
    """Convert canonical `(00, 10, 01, 11)` proportions to centered `(h_tilde_1, h_tilde_2, J)`."""
    p = np.asarray(pi, dtype=np.float64)
    p_safe = np.maximum(p, floor)
    p_safe = p_safe / float(p_safe.sum())
    z = np.log(p_safe[:3]) - math.log(float(p_safe[3]))
    return np.asarray(reference_logits_to_phi_2x2(z), dtype=np.float64)


def _read_mixture_ll_sum(a_mat: sp.csr_array, pi: np.ndarray) -> float:
    """Evaluate exact per-read mixture log-likelihood `sum_r log(a_r @ pi)` in float64."""
    if a_mat.shape[0] == 0:
        return 0.0
    p = np.asarray(pi, dtype=np.float64)
    if p.ndim != 1 or p.shape[0] != a_mat.shape[1]:
        raise ValueError(f"Prediction length {p.shape} does not match likelihood columns {a_mat.shape[1]}.")
    if not np.isfinite(p).all() or (p < 0.0).any():
        raise ValueError("Predicted simplex shares must be finite and non-negative.")
    if np.any(p <= 0.0):
        p = np.maximum(p, 1e-15)
        p = p / float(p.sum())
    mix = np.asarray(a_mat @ p, dtype=np.float64)
    mix = np.maximum(mix, 1e-300)
    return float(np.sum(np.log(mix)))


def _select_pred_for_day(pred: GeneForecastPrediction, day: float) -> np.ndarray:
    """Return `pi_day3` or `pi_day5` for a positive target day."""
    if abs(day - 3.0) <= abs(day - 5.0):
        return np.asarray(pred.pi_day3, dtype=np.float64)
    return np.asarray(pred.pi_day5, dtype=np.float64)


def _csr_row_signature(mat: sp.csr_array, row_idx: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    start = int(mat.indptr[row_idx])
    end = int(mat.indptr[row_idx + 1])
    return (
        tuple(int(c) for c in mat.indices[start:end]),
        tuple(float(v) for v in mat.data[start:end]),
    )


def _subtract_withheld_reads(rec_all: ReadLikelihoods, rec_wh: ReadLikelihoods) -> ReadLikelihoods:
    """Return strictly non-withheld training `ReadLikelihoods` (`R_train = R_all - R_wh`).

    Uses an O(R_wh) tail-slice fast path when `rec_all.a` is ordered `[train..., withheld...]`
    (as guaranteed by `build_real_layer_b_panel`), and falls back to exact CSR row multiset
    subtraction for arbitrary externally constructed synthetic `ReadLikelihoods`.
    """
    if rec_all.n_isoforms != rec_wh.n_isoforms:
        raise ValueError(
            f"Isoform column mismatch between all ({rec_all.n_isoforms}) and withheld ({rec_wh.n_isoforms}) "
            f"for {rec_all.gene_id!r}/{rec_all.sample_id!r}."
        )
    r_all = rec_all.n_reads
    r_wh = rec_wh.n_reads
    if r_wh == 0:
        return rec_all
    if r_wh > r_all:
        raise ValueError(
            f"Withheld read count ({r_wh}) exceeds total read count ({r_all}) "
            f"for {rec_all.gene_id!r}/{rec_all.sample_id!r}."
        )

    n_train = r_all - r_wh
    tail = rec_all.a[n_train:, :]
    if (tail - rec_wh.a).nnz == 0:
        train_a = (
            sp.csr_array(rec_all.a[:n_train, :].copy())
            if n_train > 0
            else sp.csr_array((0, rec_all.n_isoforms), dtype=np.float64)
        )
        return ReadLikelihoods(
            gene_id=rec_all.gene_id,
            sample_id=rec_all.sample_id,
            time=rec_all.time,
            replicate=rec_all.replicate,
            a=train_a,
        )

    # Fallback: exact multiset row subtraction for arbitrary row ordering.
    wh_counts: Counter[tuple[tuple[int, ...], tuple[float, ...]]] = Counter(
        _csr_row_signature(rec_wh.a, i) for i in range(r_wh)
    )
    keep_rows: list[int] = []
    for i in range(r_all):
        sig = _csr_row_signature(rec_all.a, i)
        if wh_counts[sig] > 0:
            wh_counts[sig] -= 1
        else:
            keep_rows.append(i)
    remaining = sum(wh_counts.values())
    if remaining != 0:
        raise ValueError(
            f"Unable to match {remaining} withheld read(s) inside datasets_all "
            f"for {rec_all.gene_id!r}/{rec_all.sample_id!r}."
        )
    train_a = (
        sp.csr_array(rec_all.a[keep_rows, :].copy())
        if keep_rows
        else sp.csr_array((0, rec_all.n_isoforms), dtype=np.float64)
    )
    return ReadLikelihoods(
        gene_id=rec_all.gene_id,
        sample_id=rec_all.sample_id,
        time=rec_all.time,
        replicate=rec_all.replicate,
        a=train_a,
    )


def _paired_layerb_bootstrap(
    gene_ids: Sequence[str],
    cand_ll: Mapping[str, float],
    ref_ll: Mapping[str, float],
    reads_by_gene: Mapping[str, int],
    *,
    b0_ll: Mapping[str, float] | None,
    ceil_ll: Mapping[str, float] | None,
    cand_ae: Mapping[str, float] | None,
    ref_ae: Mapping[str, float] | None,
    candidate_name: str,
    reference_name: str,
    n_bootstrap: int,
    seed: int,
) -> PairedBootstrapComparison:
    """Compute paired gene-bootstrap 95% CIs on Layer B withheld-read LL/read."""
    valid_genes = [g for g in gene_ids if reads_by_gene.get(g, 0) > 0 and g in cand_ll and g in ref_ll]
    if not valid_genes:
        nan_ci = (float("nan"), float("nan"))
        return PairedBootstrapComparison(
            candidate=candidate_name,
            reference=reference_name,
            horizon="combined",
            delta_multinomial_ll_per_read=float("nan"),
            ci95_multinomial_ll_per_read=nan_ci,
            delta_dm_ll_per_read=float("nan"),
            ci95_dm_ll_per_read=nan_ci,
            delta_gap_closed=float("nan"),
            ci95_gap_closed=nan_ci,
            delta_mean_ae_all=float("nan"),
            ci95_mean_ae_all=nan_ci,
            passes_strictly_positive_ll=False,
        )

    n_g = len(valid_genes)
    r_arr = np.array([float(reads_by_gene[g]) for g in valid_genes], dtype=np.float64)
    d_ll = np.array([float(cand_ll[g] - ref_ll[g]) for g in valid_genes], dtype=np.float64)
    tot_r = float(r_arr.sum())
    point_ll = float(d_ll.sum() / tot_r)

    has_gap = (
        b0_ll is not None
        and ceil_ll is not None
        and all(g in b0_ll and g in ceil_ll for g in valid_genes)
    )
    if has_gap:
        assert b0_ll is not None and ceil_ll is not None
        denom_arr = np.array([float(ceil_ll[g] - b0_ll[g]) for g in valid_genes], dtype=np.float64)
        tot_denom = float(denom_arr.sum())
        point_gap = float(d_ll.sum() / tot_denom) if (tot_denom / tot_r) > 1e-12 else float("nan")
    else:
        denom_arr = np.zeros((n_g,), dtype=np.float64)
        point_gap = float("nan")

    has_ae = (
        cand_ae is not None
        and ref_ae is not None
        and all(
            g in cand_ae and g in ref_ae and math.isfinite(cand_ae[g]) and math.isfinite(ref_ae[g])
            for g in valid_genes
        )
    )
    if has_ae:
        assert cand_ae is not None and ref_ae is not None
        d_ae = np.array([float(cand_ae[g] - ref_ae[g]) for g in valid_genes], dtype=np.float64)
        point_ae = float(d_ae.mean())
    else:
        d_ae = np.zeros((n_g,), dtype=np.float64)
        point_ae = float("nan")

    n_boot = max(1, int(n_bootstrap))
    rng = np.random.default_rng(int(seed))
    boot_ll = np.empty((n_boot,), dtype=np.float64)
    boot_gap = np.full((n_boot,), np.nan, dtype=np.float64)
    boot_ae = np.full((n_boot,), np.nan, dtype=np.float64)

    chunk = 500
    pos = 0
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, n_g, size=(sz, n_g), dtype=np.int32)
        r_sum = r_arr[idx].sum(axis=1)
        ll_sum = d_ll[idx].sum(axis=1)
        boot_ll[pos : pos + sz] = ll_sum / r_sum
        if has_gap:
            den_sum = denom_arr[idx].sum(axis=1)
            valid_den = (r_sum > 0.0) & ((den_sum / np.where(r_sum > 0.0, r_sum, 1.0)) > 1e-12)
            boot_gap[pos : pos + sz] = np.where(valid_den, ll_sum / np.where(valid_den, den_sum, 1.0), np.nan)
        if has_ae:
            boot_ae[pos : pos + sz] = d_ae[idx].mean(axis=1)
        pos += sz

    ci_ll = (float(np.percentile(boot_ll, 2.5)), float(np.percentile(boot_ll, 97.5)))
    if has_gap and np.any(np.isfinite(boot_gap)):
        ci_gap = (float(np.nanpercentile(boot_gap, 2.5)), float(np.nanpercentile(boot_gap, 97.5)))
    else:
        ci_gap = (float("nan"), float("nan"))
    if has_ae and np.any(np.isfinite(boot_ae)):
        ci_ae = (float(np.nanpercentile(boot_ae, 2.5)), float(np.nanpercentile(boot_ae, 97.5)))
    else:
        ci_ae = (float("nan"), float("nan"))

    return PairedBootstrapComparison(
        candidate=candidate_name,
        reference=reference_name,
        horizon="combined",
        delta_multinomial_ll_per_read=point_ll,
        ci95_multinomial_ll_per_read=ci_ll,
        delta_dm_ll_per_read=point_ll,
        ci95_dm_ll_per_read=ci_ll,
        delta_gap_closed=point_gap,
        ci95_gap_closed=ci_gap,
        delta_mean_ae_all=point_ae,
        ci95_mean_ae_all=ci_ae,
        passes_strictly_positive_ll=bool(math.isfinite(ci_ll[0]) and ci_ll[0] > 0.0),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def filter_development_gene_manifest(
    gene_set_path: str | Path,
    gff_path: str | Path,
    shortlist_path: str | Path,
) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    """Return `(dev_gene_rows, excluded_confirmation_gene_ids)` enforcing `D037` (`36` excluded, `164` dev)."""
    gene_set_file = Path(gene_set_path)
    gff_file = Path(gff_path)
    shortlist_file = Path(shortlist_path)
    for label, p in (("gene_set_path", gene_set_file), ("gff_path", gff_file), ("shortlist_path", shortlist_file)):
        if not p.exists():
            raise FileNotFoundError(f"{label} not found: {p}")

    with open(gene_set_file, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "gene_id" not in reader.fieldnames:
            raise ValueError(f"gene_set_path {gene_set_file} must be a TSV with a 'gene_id' column.")
        all_rows = [dict(row) for row in reader]

    reporting_exact: set[str] = set()
    reporting_base: set[str] = set()
    with open(shortlist_file, encoding="utf-8", newline="") as fh:
        sl_reader = csv.DictReader(fh, delimiter="\t")
        if sl_reader.fieldnames is None or "gene_id" not in sl_reader.fieldnames or "split" not in sl_reader.fieldnames:
            raise ValueError(f"shortlist_path {shortlist_file} must be a TSV with 'gene_id' and 'split' columns.")
        for row in sl_reader:
            if row["split"].strip() == "reporting":
                gid = row["gene_id"].strip()
                reporting_exact.add(gid)
                reporting_base.add(strip_ensembl_version(gid))

    all_gene_ids = {row["gene_id"].strip() for row in all_rows}
    gene_chroms = _parse_gff_gene_chroms(gff_file, all_gene_ids)

    dev_rows: list[dict[str, str]] = []
    excluded_ids: list[str] = []
    for row in all_rows:
        gid = row["gene_id"].strip()
        chrom = gene_chroms[gid]
        m2_split = row.get("m2_split", "").strip()
        is_conf = (
            chrom in CONFIRMATION_CHROMS
            or m2_split == "reporting"
            or gid in reporting_exact
            or strip_ensembl_version(gid) in reporting_base
        )
        if is_conf:
            excluded_ids.append(gid)
        else:
            dev_rows.append(row)

    return dev_rows, tuple(excluded_ids)


def compute_capture_length_j_offset(
    canonical_lengths_nt: Sequence[int],
) -> dict[str, float]:
    """Return exact `Delta J_capture` under `c propto ell` and `c propto 1/ell` for `(00, 10, 01, 11)` lengths."""
    if isinstance(canonical_lengths_nt, (str, bytes)) or len(canonical_lengths_nt) != 4:
        raise ValueError(
            f"canonical_lengths_nt must be a length-4 sequence in (00, 10, 01, 11) order, got {canonical_lengths_nt!r}."
        )
    vals: list[float] = []
    for idx, raw in enumerate(canonical_lengths_nt):
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
            raise ValueError(f"canonical_lengths_nt[{idx}] must be a finite strictly positive number, got {raw!r}.")
        fval = float(raw)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(f"canonical_lengths_nt[{idx}] must be finite and strictly positive, got {raw!r}.")
        vals.append(fval)

    l00, l10, l01, l11 = vals
    delta_j_prop_len = math.log((l11 * l00) / (l10 * l01))
    delta_j_inv_len = 0.0 if delta_j_prop_len == 0.0 else -delta_j_prop_len
    length_ratio_max_min = max(vals) / min(vals)
    return {
        "delta_j_prop_len": float(delta_j_prop_len),
        "delta_j_inv_len": float(delta_j_inv_len),
        "length_ratio_max_min": float(length_ratio_max_min),
    }


def compute_bulk_mixture_j_bound(
    psi_early: tuple[float, float],
    psi_late: tuple[float, float],
    *,
    n_grid: int = 199,
) -> dict[str, object]:
    """Compute exact two-state bulk cell-mixture Simpson's paradox induced `Cov_bulk` and `J_bulk(w)` (`RESEARCH_SHIFT §6.1`)."""
    if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)) or int(n_grid) < 3:
        raise ValueError(f"n_grid must be an integer >= 3 (not bool), got {n_grid!r}.")
    grid_n = int(n_grid)

    def _validate_psi_pair(label: str, pair: tuple[float, float]) -> tuple[float, float]:
        if isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise ValueError(f"{label} must be a length-2 tuple of probabilities in (0, 1), got {pair!r}.")
        out_pair: list[float] = []
        for idx, raw in enumerate(pair):
            if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
                raise ValueError(f"{label}[{idx}] must be a finite float strictly inside (0, 1), got {raw!r}.")
            fval = float(raw)
            if not math.isfinite(fval) or fval <= 0.0 or fval >= 1.0:
                raise ValueError(f"{label}[{idx}] must be strictly inside (0.0, 1.0), got {raw!r}.")
            out_pair.append(fval)
        return out_pair[0], out_pair[1]

    psi1_0, psi2_0 = _validate_psi_pair("psi_early", psi_early)
    psi1_1, psi2_1 = _validate_psi_pair("psi_late", psi_late)

    if psi1_0 == psi1_1 or psi2_0 == psi2_1:
        return {
            "max_abs_j_bulk_endpoints": 0.0,
            "w_at_max": 0.5,
            "cov_at_half": 0.0,
            "cov_max": 0.0,
            "j_bulk_at_half": 0.0,
            "sign_j_bulk": 0,
            "unconstrained_caveat": _UNCONSTRAINED_FRECHET_CAVEAT,
            "n_grid": grid_n,
            "psi_early": [psi1_0, psi2_0],
            "psi_late": [psi1_1, psi2_1],
        }

    pi0 = np.array(
        [
            (1.0 - psi1_0) * (1.0 - psi2_0),
            psi1_0 * (1.0 - psi2_0),
            (1.0 - psi1_0) * psi2_0,
            psi1_0 * psi2_0,
        ],
        dtype=np.float64,
    )
    pi1 = np.array(
        [
            (1.0 - psi1_1) * (1.0 - psi2_1),
            psi1_1 * (1.0 - psi2_1),
            (1.0 - psi1_1) * psi2_1,
            psi1_1 * psi2_1,
        ],
        dtype=np.float64,
    )

    w_grid = np.linspace(0.0, 1.0, grid_n + 2, dtype=np.float64)[1:-1]
    pi_bulk = w_grid[:, None] * pi0[None, :] + (1.0 - w_grid)[:, None] * pi1[None, :]
    j_bulk = np.log((pi_bulk[:, 3] * pi_bulk[:, 0]) / (pi_bulk[:, 1] * pi_bulk[:, 2]))
    abs_j = np.abs(j_bulk)
    best_idx = int(np.argmax(abs_j))

    pi_half = 0.5 * pi0 + 0.5 * pi1
    cov_at_half = 0.25 * (psi1_0 - psi1_1) * (psi2_0 - psi2_1)
    j_bulk_at_half = math.log((float(pi_half[3]) * float(pi_half[0])) / (float(pi_half[1]) * float(pi_half[2])))
    sign_j_bulk = 1 if cov_at_half > 0.0 else (-1 if cov_at_half < 0.0 else 0)

    return {
        "max_abs_j_bulk_endpoints": float(abs_j[best_idx]),
        "w_at_max": float(w_grid[best_idx]),
        "cov_at_half": float(cov_at_half),
        "cov_max": float(abs(cov_at_half)),
        "j_bulk_at_half": float(j_bulk_at_half),
        "sign_j_bulk": int(sign_j_bulk),
        "unconstrained_caveat": _UNCONSTRAINED_FRECHET_CAVEAT,
        "n_grid": grid_n,
        "psi_early": [psi1_0, psi2_0],
        "psi_late": [psi1_1, psi2_1],
    }


def build_real_layer_b_panel(
    sample_specs: Sequence[RealSampleSpec],
    *,
    gene_set_path: str | Path,
    tx2gene_path: str | Path,
    gff_path: str | Path,
    shortlist_path: str | Path,
    split_seed: int = 0,
    alpha_unk: float = 1e-3,
    target_gene_ids: frozenset[str] | set[str] | None = None,
) -> RealLayerBPanel:
    """Stream real BAMs into `164`-dev-gene `Layer B` datasets (`stage1`, `stage2_p1/p2`, `step3a_p1/p2`) with `M9-S4` filter."""
    seed_int = _validate_int("split_seed", split_seed)
    alpha_val = _validate_nonnegative_float("alpha_unk", alpha_unk)

    specs = tuple(sample_specs)
    if not specs:
        raise ValueError("sample_specs must not be empty.")

    seen_sids: set[str] = set()
    has_day0 = False
    for spec in specs:
        if not spec.sample_id or not spec.sample_id.strip():
            raise ValueError("Every RealSampleSpec must have a non-empty sample_id.")
        if spec.sample_id in seen_sids:
            raise ValueError(f"Duplicate sample_id in sample_specs: {spec.sample_id!r}.")
        seen_sids.add(spec.sample_id)
        if isinstance(spec.day, bool) or not math.isfinite(float(spec.day)):
            raise ValueError(f"Sample {spec.sample_id!r} has invalid non-finite day {spec.day!r}.")
        _validate_int(f"replicate({spec.sample_id})", spec.replicate)
        if float(spec.day) == 0.0:
            has_day0 = True
    if not has_day0:
        raise ValueError("sample_specs must contain at least one day == 0.0 sample for Day-0 unk_weights.")

    # Mandatory pre-EM confirmation exclusion BEFORE touching any BAM (Safeguard M9-S4).
    dev_rows, excluded_conf_ids = filter_development_gene_manifest(gene_set_path, gff_path, shortlist_path)
    excluded_exact = set(excluded_conf_ids)
    excluded_base = {strip_ensembl_version(gid) for gid in excluded_conf_ids}

    if target_gene_ids is not None:
        conf_requested = sorted(
            gid for gid in target_gene_ids if gid in excluded_exact or strip_ensembl_version(gid) in excluded_base
        )
        if conf_requested:
            raise ValueError(
                f"M9-S4 confirmation blindness violation: confirmation gene(s) passed in target_gene_ids: {conf_requested}."
            )
        dev_by_exact = {row["gene_id"].strip(): row for row in dev_rows}
        dev_by_base = {strip_ensembl_version(row["gene_id"].strip()): row for row in dev_rows}
        matched_ids: set[str] = set()
        unknown_targets: list[str] = []
        for req_gid in target_gene_ids:
            if req_gid in dev_by_exact:
                matched_ids.add(req_gid)
            elif strip_ensembl_version(req_gid) in dev_by_base:
                matched_ids.add(dev_by_base[strip_ensembl_version(req_gid)]["gene_id"].strip())
            else:
                unknown_targets.append(req_gid)
        if unknown_targets:
            raise ValueError(f"target_gene_ids contains gene(s) not in development manifest: {sorted(unknown_targets)}.")
        dev_rows = [row for row in dev_rows if row["gene_id"].strip() in matched_ids]
        if not dev_rows:
            raise ValueError("target_gene_ids selected zero development genes.")

    # Validate file existence after M9-S4 check.
    tx2gene = _read_tx2gene(Path(tx2gene_path))
    for spec in specs:
        bam_file = Path(spec.bam_path)
        if not bam_file.exists():
            raise FileNotFoundError(f"BAM file not found for sample {spec.sample_id!r}: {bam_file}")
        if spec.oarfish_stage2_quant is not None and not Path(spec.oarfish_stage2_quant).exists():
            raise FileNotFoundError(
                f"oarfish_stage2_quant not found for sample {spec.sample_id!r}: {spec.oarfish_stage2_quant}"
            )
        if spec.oarfish_trunc_quant is not None and not Path(spec.oarfish_trunc_quant).exists():
            raise FileNotFoundError(
                f"oarfish_trunc_quant not found for sample {spec.sample_id!r}: {spec.oarfish_trunc_quant}"
            )

    dev_gene_ids = tuple(row["gene_id"].strip() for row in dev_rows)
    dev_gene_set = set(dev_gene_ids)
    m2_tuning_dev_gene_ids = tuple(
        row["gene_id"].strip() for row in dev_rows if row.get("m2_split", "").strip() == "tuning"
    )

    isoform_ids_by_gene: dict[str, tuple[str, ...]] = {}
    manifest_lengths_by_gene: dict[str, tuple[int, ...] | None] = {}
    dev_tx_names: set[str] = set()
    for row in dev_rows:
        gid = row["gene_id"].strip()
        isos = tuple(t.strip() for t in row["isoform_ids"].split(",") if t.strip())
        if not isos:
            raise ValueError(f"Development gene {gid!r} has empty isoform_ids in {gene_set_path}.")
        isoform_ids_by_gene[gid] = isos
        dev_tx_names.update(isos)
        raw_lens = row.get("isoform_lengths", "").strip()
        if raw_lens:
            parsed_lens = tuple(int(x.strip()) for x in raw_lens.split(",") if x.strip())
            if len(parsed_lens) != len(isos):
                raise ValueError(
                    f"Gene {gid!r}: isoform_lengths count ({len(parsed_lens)}) != isoform_ids count ({len(isos)})."
                )
            manifest_lengths_by_gene[gid] = parsed_lens
        else:
            manifest_lengths_by_gene[gid] = None

    # Include same-gene OOV transcripts of retained dev genes only (never confirmation genes).
    for tx_id, gid in tx2gene.items():
        if gid in dev_gene_set:
            dev_tx_names.add(tx_id)
    dev_tx_frozenset = frozenset(dev_tx_names)

    # Stream each BAM once (< 4 GiB RSS), keeping only dev-gene reads.
    settings = FilterSettings()
    canon_transcripts: tuple[str, ...] | None = None
    canon_lengths: np.ndarray | None = None
    canon_index: dict[str, int] = {}

    train_reads_by_sample: dict[str, list[KeptRead]] = {}
    withheld_reads_by_sample: dict[str, list[KeptRead]] = {}

    for spec in specs:
        tx_names, tx_lens, kept_reads = _stream_dev_bam_reads(Path(spec.bam_path), dev_tx_frozenset, settings=settings)
        if canon_transcripts is None:
            canon_transcripts = tx_names
            canon_lengths = tx_lens
            canon_index = {name: idx for idx, name in enumerate(canon_transcripts)}
        elif tx_names != canon_transcripts:
            kept_reads = _remap_reads_to_canonical_header(kept_reads, tx_names, canon_index)

        train_s = [r for r in kept_reads if not is_withheld(r.name, split_seed=seed_int)]
        withheld_s = [r for r in kept_reads if is_withheld(r.name, split_seed=seed_int)]
        train_reads_by_sample[spec.sample_id] = train_s
        withheld_reads_by_sample[spec.sample_id] = withheld_s

    assert canon_transcripts is not None and canon_lengths is not None

    # Build gene_isoforms, isoform_lengths_by_gene, and dev-only transcript_gene map.
    gene_isoforms: dict[str, list[int]] = {}
    isoform_lengths_by_gene: dict[str, tuple[int, ...]] = {}
    for gid in dev_gene_ids:
        isos = isoform_ids_by_gene[gid]
        missing_tx = [t for t in isos if t not in canon_index]
        if missing_tx:
            raise ValueError(f"Gene {gid!r} isoforms missing from BAM header: {missing_tx}.")
        tx_indices = [canon_index[t] for t in isos]
        gene_isoforms[gid] = tx_indices
        if manifest_lengths_by_gene[gid] is not None:
            isoform_lengths_by_gene[gid] = manifest_lengths_by_gene[gid]  # type: ignore[assignment]
        else:
            isoform_lengths_by_gene[gid] = tuple(int(canon_lengths[t]) for t in tx_indices)

    # Map known isoforms and same-gene OOV transcripts for retained dev genes; "" for all other transcripts.
    known_tx_to_gene = {tx: gid for gid, isos in isoform_ids_by_gene.items() for tx in isos}
    transcript_gene: list[str] = []
    for tx_name in canon_transcripts:
        if tx_name in known_tx_to_gene:
            transcript_gene.append(known_tx_to_gene[tx_name])
        else:
            mapped_g = tx2gene.get(tx_name, "")
            transcript_gene.append(mapped_g if mapped_g in dev_gene_set else "")

    # Parse Oarfish abundances & compute Day-0 unk_weights ("day0_mean_num_reads").
    oarfish_stage2_raw: dict[str, dict[str, float]] = {}
    oarfish_abundances: dict[str, dict[str, dict[str, np.ndarray]]] = {"stage2": {}, "truncation": {}}
    for spec in specs:
        if spec.oarfish_stage2_quant is not None:
            q_s2 = _read_oarfish_quant(Path(spec.oarfish_stage2_quant))
            oarfish_stage2_raw[spec.sample_id] = q_s2
            oarfish_abundances["stage2"][spec.sample_id] = {}
            for gid in dev_gene_ids:
                vec = np.array([q_s2.get(t, 0.0) for t in isoform_ids_by_gene[gid]], dtype=np.float64)
                tot = float(vec.sum())
                oarfish_abundances["stage2"][spec.sample_id][gid] = (
                    vec / tot if tot > 0.0 else np.full(vec.shape, np.nan, dtype=np.float64)
                )
        if spec.oarfish_trunc_quant is not None:
            q_tr = _read_oarfish_quant(Path(spec.oarfish_trunc_quant))
            oarfish_abundances["truncation"][spec.sample_id] = {}
            for gid in dev_gene_ids:
                vec = np.array([q_tr.get(t, 0.0) for t in isoform_ids_by_gene[gid]], dtype=np.float64)
                tot = float(vec.sum())
                oarfish_abundances["truncation"][spec.sample_id][gid] = (
                    vec / tot if tot > 0.0 else np.full(vec.shape, np.nan, dtype=np.float64)
                )

    day0_specs = [spec for spec in specs if float(spec.day) == 0.0]
    unk_weights_sum = np.zeros((len(canon_transcripts),), dtype=np.float64)
    for spec in day0_specs:
        if spec.sample_id in oarfish_stage2_raw:
            q_map = oarfish_stage2_raw[spec.sample_id]
            for idx, tx_name in enumerate(canon_transcripts):
                unk_weights_sum[idx] += q_map.get(tx_name, 0.0)
        else:
            # Synthetic BAM without Oarfish quant: Day-0 non-withheld fractional training read counts.
            for read in train_reads_by_sample[spec.sample_id]:
                w_tot = sum(aln.weight for aln in read.alignments)
                if w_tot > 0.0:
                    for aln in read.alignments:
                        unk_weights_sum[aln.transcript] += aln.weight / w_tot
    unk_weights = unk_weights_sum / float(len(day0_specs))

    # Fit P2 & P1 CoverageModel and SpanTruncationModel per sample with split_seed hygiene (M9-D4).
    datasets_all_lists: dict[LayerBObsStage, dict[str, list[ReadLikelihoods]]] = {
        st: {gid: [] for gid in dev_gene_ids} for st in LAYER_B_OBS_STAGES
    }
    datasets_wh_lists: dict[LayerBObsStage, dict[str, list[ReadLikelihoods]]] = {
        st: {gid: [] for gid in dev_gene_ids} for st in LAYER_B_OBS_STAGES
    }
    datasets_unk_all_lists: dict[LayerBObsStage, dict[str, list[ReadLikelihoods]]] = {
        st: {gid: [] for gid in dev_gene_ids} for st in LAYER_B_OBS_STAGES
    }
    datasets_unk_wh_lists: dict[LayerBObsStage, dict[str, list[ReadLikelihoods]]] = {
        st: {gid: [] for gid in dev_gene_ids} for st in LAYER_B_OBS_STAGES
    }
    stage_diagnostics: dict[str, dict[str, object]] = {}

    day0_pooled_train: list[KeptRead] = [r for s0 in day0_specs for r in train_reads_by_sample[s0.sample_id]]
    day0_cov_pooled = CoverageModel.fit(day0_pooled_train, canon_lengths)
    day0_trunc_pooled = SpanTruncationModel.fit(
        day0_pooled_train,
        canon_lengths,
        uncapped_end_gap_tail=True,
        split_seed=seed_int,
    )

    for spec in specs:
        sid = spec.sample_id
        train_s = train_reads_by_sample[sid]
        withheld_s = withheld_reads_by_sample[sid]
        # Deterministic `[train..., withheld...]` row order guarantees trailing `R_wh` rows match
        # `datasets_withheld` / `datasets_unk_withheld` bit-for-bit without changing any likelihood sum.
        all_s = [*train_s, *withheld_s]

        cov_p2 = CoverageModel.fit(train_s, canon_lengths)
        trunc_p2 = SpanTruncationModel.fit(
            train_s,
            canon_lengths,
            uncapped_end_gap_tail=True,
            split_seed=seed_int,
        )

        if float(spec.day) > 0.0:
            cov_p1 = day0_cov_pooled
            trunc_p1 = day0_trunc_pooled
            p1_fallback_reason = "none"
        elif len(day0_specs) >= 2:
            loo_train = [r for other in day0_specs if other.sample_id != sid for r in train_reads_by_sample[other.sample_id]]
            cov_p1 = CoverageModel.fit(loo_train, canon_lengths)
            trunc_p1 = SpanTruncationModel.fit(
                loo_train,
                canon_lengths,
                uncapped_end_gap_tail=True,
                split_seed=seed_int,
            )
            p1_fallback_reason = "none"
        else:
            # Single-Day-0 synthetic fixture fallback (Safeguard M9-D4).
            other_specs = [other for other in specs if other.sample_id != sid]
            if other_specs:
                other_train = [r for other in other_specs for r in train_reads_by_sample[other.sample_id]]
                cov_p1 = CoverageModel.fit(other_train, canon_lengths)
                trunc_p1 = SpanTruncationModel.fit(
                    other_train,
                    canon_lengths,
                    uncapped_end_gap_tail=True,
                    split_seed=seed_int,
                )
                p1_fallback_reason = "single_day0_other_samples_fallback"
            else:
                cov_p1 = cov_p2
                trunc_p1 = trunc_p2
                p1_fallback_reason = "single_sample_self_train_fallback"

        stage_models: dict[LayerBObsStage, CoverageModel | SpanTruncationModel | None] = {
            "stage1": None,
            "stage2_p1": cov_p1,
            "stage2_p2": cov_p2,
            "step3a_p1": trunc_p1,
            "step3a_p2": trunc_p2,
        }

        per_stage_diag: dict[LayerBObsStage, dict[str, object]] = {}
        for st in LAYER_B_OBS_STAGES:
            cov_obj = stage_models[st]
            gl_all = gene_likelihoods(
                all_s,
                gene_isoforms,
                transcript_gene,
                sid,
                float(spec.day),
                int(spec.replicate),
                cov_obj,  # type: ignore[arg-type]
                include_unk=False,
                stage1_fallback=True,
            )
            gl_wh = gene_likelihoods(
                withheld_s,
                gene_isoforms,
                transcript_gene,
                sid,
                float(spec.day),
                int(spec.replicate),
                cov_obj,  # type: ignore[arg-type]
                include_unk=False,
                stage1_fallback=True,
            )
            gl_unk_all = gene_likelihoods(
                all_s,
                gene_isoforms,
                transcript_gene,
                sid,
                float(spec.day),
                int(spec.replicate),
                cov_obj,  # type: ignore[arg-type]
                include_unk=True,
                unk_weights=unk_weights,
                unk_pseudocount=alpha_val,
                stage1_fallback=True,
            )
            gl_unk_wh = gene_likelihoods(
                withheld_s,
                gene_isoforms,
                transcript_gene,
                sid,
                float(spec.day),
                int(spec.replicate),
                cov_obj,  # type: ignore[arg-type]
                include_unk=True,
                unk_weights=unk_weights,
                unk_pseudocount=alpha_val,
                stage1_fallback=True,
            )

            for rec_a, rec_w, rec_ua, rec_uw in zip(
                gl_all.records, gl_wh.records, gl_unk_all.records, gl_unk_wh.records, strict=True
            ):
                datasets_all_lists[st][rec_a.gene_id].append(rec_a)
                datasets_wh_lists[st][rec_w.gene_id].append(rec_w)
                datasets_unk_all_lists[st][rec_ua.gene_id].append(rec_ua)
                datasets_unk_wh_lists[st][rec_uw.gene_id].append(rec_uw)

            st_entry: dict[str, object] = {
                "fallback_reads": int(sum(gl_all.fallback_reads.values())),
                "zero_coverage": int(sum(d["zero_coverage"] for d in gl_all.leaks.values())),
                "emitted_reads": int(sum(d["reads"] for d in gl_all.leaks.values())),
                "withheld_emitted_reads": int(sum(d["reads"] for d in gl_wh.leaks.values())),
                "unk_fallback_reads": int(sum(gl_unk_all.fallback_reads.values())),
                "unk_zero_coverage": int(sum(d["zero_coverage"] for d in gl_unk_all.leaks.values())),
            }
            if isinstance(cov_obj, SpanTruncationModel):
                st_entry["end_gap_decay"] = float(cov_obj.end_gap_decay)
                st_entry["truncation_mean"] = float(cov_obj.truncation_mean)
            per_stage_diag[st] = st_entry

        stage_diagnostics[sid] = {
            "kept_reads": int(len(all_s)),
            "kept_training_reads": int(len(train_s)),
            "kept_withheld_reads": int(len(withheld_s)),
            "p1_fallback_reason": p1_fallback_reason,
            "end_gap_decay": float(trunc_p2.end_gap_decay),
            "eta_hat": float(trunc_p2.end_gap_decay),
            "truncation_mean": float(trunc_p2.truncation_mean),
            "trunc_mean_hat": float(trunc_p2.truncation_mean),
            "fallback_reads": int(
                int(per_stage_diag["stage2_p1"]["fallback_reads"]) + int(per_stage_diag["step3a_p1"]["fallback_reads"])
            ),
            "zero_coverage": int(sum(int(per_stage_diag[st]["zero_coverage"]) for st in LAYER_B_OBS_STAGES)),
            "stages": per_stage_diag,
        }

    datasets_all: dict[LayerBObsStage, dict[str, tuple[ReadLikelihoods, ...]]] = {
        st: {gid: tuple(recs) for gid, recs in by_gene.items()} for st, by_gene in datasets_all_lists.items()
    }
    datasets_withheld: dict[LayerBObsStage, dict[str, tuple[ReadLikelihoods, ...]]] = {
        st: {gid: tuple(recs) for gid, recs in by_gene.items()} for st, by_gene in datasets_wh_lists.items()
    }
    datasets_unk_all: dict[LayerBObsStage, dict[str, tuple[ReadLikelihoods, ...]]] = {
        st: {gid: tuple(recs) for gid, recs in by_gene.items()} for st, by_gene in datasets_unk_all_lists.items()
    }
    datasets_unk_withheld: dict[LayerBObsStage, dict[str, tuple[ReadLikelihoods, ...]]] = {
        st: {gid: tuple(recs) for gid, recs in by_gene.items()} for st, by_gene in datasets_unk_wh_lists.items()
    }

    return RealLayerBPanel(
        sample_specs=specs,
        dev_gene_ids=dev_gene_ids,
        m2_tuning_dev_gene_ids=m2_tuning_dev_gene_ids,
        excluded_confirmation_gene_ids=excluded_conf_ids,
        isoform_ids_by_gene=isoform_ids_by_gene,
        isoform_lengths_by_gene=isoform_lengths_by_gene,
        datasets_all=datasets_all,
        datasets_withheld=datasets_withheld,
        datasets_unk_all=datasets_unk_all,
        datasets_unk_withheld=datasets_unk_withheld,
        stage_diagnostics=stage_diagnostics,
        unk_weights_source="day0_mean_num_reads",
        oarfish_abundances=oarfish_abundances,
    )


def analyze_real_2x2_coordination(
    panel: RealLayerBPanel,
    gene_id: str,
    *,
    gene_name: Literal["HNRNPD", "ACTN4"],
    canonical_perm: tuple[int, int, int, int],
    intervening_exonic_nt: int,
    frozen_predictions_by_model: Mapping[str, GeneForecastPrediction] | None = None,
    layer_a_day_shares: Mapping[float, np.ndarray] | None = None,
    lam_marg: float = 5.5556,
    lam_j: float = 5.5556,
    lam_prior: float = 1.0,
) -> Real2x2CaseStudyResult:
    """Run complete real-read `Layer B` coordination, `SpanTruncationModel`, `ker G`, `Delta ell_prof`, & confounder audit."""
    if gene_name not in ("HNRNPD", "ACTN4"):
        raise ValueError(f"gene_name must be 'HNRNPD' or 'ACTN4', got {gene_name!r}.")
    if gene_id in panel.excluded_confirmation_gene_ids:
        raise ValueError(f"Gene {gene_id!r} is an excluded confirmation gene and cannot be analyzed.")
    if gene_id not in panel.dev_gene_ids:
        raise ValueError(f"Gene {gene_id!r} is not present in panel.dev_gene_ids.")

    perm = tuple(_validate_int("canonical_perm", x) for x in canonical_perm)
    if len(perm) != 4 or set(perm) != {0, 1, 2, 3}:
        raise ValueError(f"canonical_perm must be a permutation of (0, 1, 2, 3), got {canonical_perm!r}.")
    inter_nt = _validate_int("intervening_exonic_nt", intervening_exonic_nt)
    if inter_nt < 0:
        raise ValueError(f"intervening_exonic_nt must be >= 0, got {inter_nt}.")
    lam_m_val = _validate_nonnegative_float("lam_marg", lam_marg)
    lam_j_val = _validate_nonnegative_float("lam_j", lam_j)
    lam_p_val = _validate_nonnegative_float("lam_prior", lam_prior)

    raw_isos = panel.isoform_ids_by_gene[gene_id]
    raw_lens = panel.isoform_lengths_by_gene[gene_id]
    if len(raw_isos) != 4 or len(raw_lens) != 4:
        raise ValueError(
            f"Gene {gene_id!r} must have exactly 4 isoforms for 2x2 coordination analysis, "
            f"got {len(raw_isos)} isoforms and {len(raw_lens)} lengths."
        )

    canonical_isoform_ids = (raw_isos[perm[0]], raw_isos[perm[1]], raw_isos[perm[2]], raw_isos[perm[3]])
    canonical_lengths_nt = (
        int(raw_lens[perm[0]]),
        int(raw_lens[perm[1]]),
        int(raw_lens[perm[2]]),
        int(raw_lens[perm[3]]),
    )
    capture_length_offset = compute_capture_length_j_offset(canonical_lengths_nt)

    per_stage_fits: dict[str, dict[str, object]] = {}
    canon_recs_by_stage: dict[LayerBObsStage, tuple[ReadLikelihoods, ...]] = {}
    canon_wh_by_stage: dict[LayerBObsStage, tuple[ReadLikelihoods, ...]] = {}

    for st in LAYER_B_OBS_STAGES:
        canon_recs = tuple(
            reorder_read_likelihoods(rec, perm, keep_trailing_unk=False) for rec in panel.datasets_all[st][gene_id]
        )
        canon_wh = tuple(
            reorder_read_likelihoods(rec, perm, keep_trailing_unk=False) for rec in panel.datasets_withheld[st][gene_id]
        )
        canon_recs_by_stage[st] = canon_recs
        canon_wh_by_stage[st] = canon_wh

        per_sample_em: dict[str, dict[str, object]] = {}
        gn_by_sample: dict[str, GaussNewtonJDiagnostics] = {}
        n_bridge_total = 0

        for rec in canon_recs:
            n_r = rec.n_reads
            if n_r == 0:
                per_sample_em[rec.sample_id] = {
                    "time": float(rec.time),
                    "replicate": int(rec.replicate),
                    "n_reads": 0,
                    "n_bridging_reads": 0,
                    "pi": [float("nan"), float("nan"), float("nan"), float("nan")],
                    "psi1": float("nan"),
                    "psi2": float("nan"),
                    "j_hat": float("nan"),
                }
                gn_by_sample[rec.sample_id] = compute_gauss_newton_j_diagnostics(
                    np.zeros((0, 4), dtype=np.float64),
                    np.zeros((3,), dtype=np.float64),
                    n_grid=41,
                )
            else:
                a_s = rec.a.toarray()
                row_max = np.max(a_s, axis=1)
                d_dot = np.abs(a_s[:, 0] - a_s[:, 1] - a_s[:, 2] + a_s[:, 3])
                n_bridge_s = int(np.sum(d_dot > 1e-12 * row_max))
                n_bridge_total += n_bridge_s

                em_res = fit_em(rec.a, tol=1e-10, keep_trace=False)
                pi_s = em_res.pi
                psi1_s = float(pi_s[1] + pi_s[3])
                psi2_s = float(pi_s[2] + pi_s[3])
                if bool(np.all(pi_s > 0.0)):
                    j_hat_s = float(math.log((float(pi_s[3]) * float(pi_s[0])) / (float(pi_s[1]) * float(pi_s[2]))))
                else:
                    j_hat_s = float("nan")

                per_sample_em[rec.sample_id] = {
                    "time": float(rec.time),
                    "replicate": int(rec.replicate),
                    "n_reads": int(n_r),
                    "n_bridging_reads": int(n_bridge_s),
                    "pi": [float(x) for x in pi_s],
                    "psi1": psi1_s,
                    "psi2": psi2_s,
                    "j_hat": j_hat_s,
                }
                gn_by_sample[rec.sample_id] = compute_gauss_newton_j_diagnostics(
                    a_s,
                    _pi_to_phi_safe_2x2(pi_s),
                    n_grid=81,
                )

        # CenteredJointObjective fits across the 4 contract modes.
        n_samples = len(canon_recs)
        total_reads = sum(r.n_reads for r in canon_recs)
        unique_times = np.unique(np.array([r.time for r in canon_recs], dtype=np.float64))
        centered_joint: dict[str, dict[str, object]] = {}
        phi_pool_lin = np.zeros((3,), dtype=np.float64)

        if total_reads > 0 and unique_times.size >= 2:
            packed = pack_gene(canon_recs)
            model_specs: tuple[tuple[str, Literal["coord_3d", "independent_choice", "constant_association"], Literal["shared_J", "heterogeneous_r4"]], ...] = (
                ("coord_3d", "coord_3d", "shared_J"),
                ("independent_choice", "independent_choice", "shared_J"),
                ("constant_association", "constant_association", "shared_J"),
                ("heterogeneous_r4", "coord_3d", "heterogeneous_r4"),
            )
            for key_name, sg_mode, dev_mode in model_specs:
                sg_mod = SingleGeneCoordModel(packed.times, mode=sg_mode, kappa=1.0)
                cj_res = fit_centered_joint(
                    packed,
                    sg_mod,
                    deviation_mode=dev_mode,
                    lam_marg=lam_m_val,
                    lam_j=lam_j_val,
                    max_iter=120,
                )
                phi_sample = cj_res.phi_traj[packed.time_index] + cj_res.delta_phi_sample
                j_vals = [float(x) for x in phi_sample[:, 2]]
                centered_joint[key_name] = {
                    "total_ll": float(np.sum(cj_res.loglik_per_sample)),
                    "j_values": j_vals,
                    "j_mean": float(np.mean(phi_sample[:, 2])),
                    "converged": bool(cj_res.converged),
                    "times": [float(t) for t in cj_res.times],
                    "phi_traj": [[float(v) for v in row] for row in cj_res.phi_traj],
                }
                if key_name == "coord_3d":
                    phi_pool_lin = np.mean(cj_res.phi_traj, axis=0)
        else:
            # 0-read gene or single-timepoint fixture: clean NaN / EM fallback without ZeroDivisionError.
            nan_js = [float("nan")] * n_samples
            for key_name in ("coord_3d", "independent_choice", "constant_association", "heterogeneous_r4"):
                centered_joint[key_name] = {
                    "total_ll": float("nan"),
                    "j_values": list(nan_js),
                    "j_mean": float("nan"),
                    "converged": False,
                    "times": [float(t) for t in unique_times],
                    "phi_traj": [],
                }

        nonempty_a = [r.a.toarray() for r in canon_recs if r.n_reads > 0]
        if nonempty_a:
            a_pool = np.concatenate(nonempty_a, axis=0)
            if not np.all(np.isfinite(phi_pool_lin)) or (unique_times.size < 2):
                em_pool = fit_em(sp.csr_array(a_pool), tol=1e-10, keep_trace=False)
                phi_pool_lin = _pi_to_phi_safe_2x2(em_pool.pi)
            gn_pool = compute_gauss_newton_j_diagnostics(a_pool, phi_pool_lin, n_grid=81)
            a_zb = make_zero_bridge_likelihoods(a_pool)
            gn_zb = compute_gauss_newton_j_diagnostics(a_zb, phi_pool_lin, n_grid=41)
        else:
            gn_pool = compute_gauss_newton_j_diagnostics(
                np.zeros((0, 4), dtype=np.float64),
                np.zeros((3,), dtype=np.float64),
                n_grid=41,
            )
            gn_zb = gn_pool

        per_stage_fits[st] = {
            "per_sample_em": per_sample_em,
            "n_bridging_reads_total": int(n_bridge_total),
            "centered_joint": centered_joint,
            "gauss_newton": gn_pool,
            "gauss_newton_by_sample": gn_by_sample,
            "zero_bridge": gn_zb,
        }

    # Bulk-mixture Simpson's paradox bound anchored to observed earliest vs latest day marginals.
    all_days = sorted({float(spec.day) for spec in panel.sample_specs})
    day_early, day_late = all_days[0], all_days[-1]

    def _mean_day_marginals(target_day: float) -> tuple[float, float] | None:
        for st_pref in ("step3a_p2", "stage2_p2", "stage1"):
            ps_map = per_stage_fits[st_pref]["per_sample_em"]
            assert isinstance(ps_map, Mapping)
            p1s = [
                float(entry["psi1"])
                for entry in ps_map.values()
                if float(entry["time"]) == target_day and int(entry["n_reads"]) > 0 and math.isfinite(float(entry["psi1"]))
            ]
            p2s = [
                float(entry["psi2"])
                for entry in ps_map.values()
                if float(entry["time"]) == target_day and int(entry["n_reads"]) > 0 and math.isfinite(float(entry["psi2"]))
            ]
            if p1s and p2s:
                return float(np.mean(p1s)), float(np.mean(p2s))
        return None

    raw_early = _mean_day_marginals(day_early)
    raw_late = _mean_day_marginals(day_late)
    if raw_early is None or raw_late is None:
        bulk_mixture_bound: dict[str, object] = {
            "max_abs_j_bulk_endpoints": float("nan"),
            "w_at_max": float("nan"),
            "cov_at_half": float("nan"),
            "cov_max": float("nan"),
            "j_bulk_at_half": float("nan"),
            "sign_j_bulk": 0,
            "unconstrained_caveat": _UNCONSTRAINED_FRECHET_CAVEAT,
            "boundary_clamped": False,
            "unavailable_reason": "insufficient_nonempty_endpoint_samples",
        }
    else:
        eps_b = 1e-6
        clamped = False

        def _clamp_open(pair: tuple[float, float]) -> tuple[float, float]:
            nonlocal clamped
            out_v: list[float] = []
            for v in pair:
                if v <= 0.0 or v >= 1.0:
                    clamped = True
                    out_v.append(min(1.0 - eps_b, max(eps_b, v)))
                else:
                    out_v.append(v)
            return out_v[0], out_v[1]

        early_open = _clamp_open(raw_early)
        late_open = _clamp_open(raw_late)
        bulk_mixture_bound = compute_bulk_mixture_j_bound(early_open, late_open)
        bulk_mixture_bound["boundary_clamped"] = clamped
        bulk_mixture_bound["raw_psi_early"] = [raw_early[0], raw_early[1]]
        bulk_mixture_bound["raw_psi_late"] = [raw_late[0], raw_late[1]]

    # Frozen-encoder zero-shot & Phase-2 evaluation on withheld reads & vs Oarfish.
    frozen_encoder_eval: dict[str, dict[str, float]] = {}
    if frozen_predictions_by_model is not None:
        # Build strictly non-withheld 90% training ReadLikelihoods so Phase-2 MAP never leaks withheld reads.
        canon_train_step3a = tuple(
            _subtract_withheld_reads(rec_all, rec_wh)
            for rec_all, rec_wh in zip(canon_recs_by_stage["step3a_p2"], canon_wh_by_stage["step3a_p2"], strict=True)
        )
        total_train_step3a_reads = sum(r.n_reads for r in canon_train_step3a)
        unique_t_step3a = np.unique(np.array([r.time for r in canon_train_step3a], dtype=np.float64))
        packed_train_step3a = (
            pack_gene(canon_train_step3a)
            if (total_train_step3a_reads > 0 and unique_t_step3a.size >= 2)
            else None
        )

        # Observed Day-0 canonical share strictly from non-withheld Day-0 training reads.
        d0_train_pis: list[np.ndarray] = []
        for rec_tr in canon_train_step3a:
            if float(rec_tr.time) == 0.0 and rec_tr.n_reads > 0:
                d0_train_pis.append(fit_em(rec_tr.a, tol=1e-10, keep_trace=False).pi)
        pi_d0_ref = np.mean(d0_train_pis, axis=0) if d0_train_pis else np.full((4,), 0.25, dtype=np.float64)

        for model_name, pred in frozen_predictions_by_model.items():
            p3_raw = reorder_isoform_array(np.asarray(pred.pi_day3, dtype=np.float64), perm, keep_trailing_unk=True)
            p5_raw = reorder_isoform_array(np.asarray(pred.pi_day5, dtype=np.float64), perm, keep_trailing_unk=True)
            p3_4 = p3_raw[:4]
            p3_4 = p3_4 / float(p3_4.sum()) if float(p3_4.sum()) > 0.0 else np.full((4,), 0.25, dtype=np.float64)
            p5_4 = p5_raw[:4]
            p5_4 = p5_4 / float(p5_4.sum()) if float(p5_4.sum()) > 0.0 else np.full((4,), 0.25, dtype=np.float64)

            eval_entry: dict[str, float] = {}
            for st in ("stage1", "stage2_p2", "step3a_p2"):
                ll_sum = 0.0
                n_wh = 0
                for rec in canon_wh_by_stage[st]:
                    if rec.time <= 0.0 or rec.n_reads == 0:
                        continue
                    pi_t = p3_4 if abs(rec.time - 3.0) <= abs(rec.time - 5.0) else p5_4
                    ll_sum += _read_mixture_ll_sum(rec.a, pi_t)
                    n_wh += rec.n_reads
                eval_entry[f"zero_shot_withheld_ll_{st}"] = float(ll_sum / n_wh) if n_wh > 0 else float("nan")
            eval_entry["zero_shot_withheld_ll_per_read"] = eval_entry["zero_shot_withheld_ll_step3a_p2"]

            # MAE vs Oarfish (stage2 & truncation) on target days (day > 0).
            for oar_key, suffix in (("stage2", "stage2"), ("truncation", "trunc")):
                oar_by_s = panel.oarfish_abundances.get(oar_key, {})
                maes_zs: list[float] = []
                for spec in panel.sample_specs:
                    if float(spec.day) <= 0.0:
                        continue
                    oar_g = oar_by_s.get(spec.sample_id, {}).get(gene_id)
                    if oar_g is None or not np.all(np.isfinite(oar_g)):
                        continue
                    oar_canon = reorder_isoform_array(oar_g, perm, keep_trailing_unk=False)
                    pi_t = p3_4 if abs(float(spec.day) - 3.0) <= abs(float(spec.day) - 5.0) else p5_4
                    maes_zs.append(float(np.mean(np.abs(pi_t - oar_canon))))
                eval_entry[f"zero_shot_mae_vs_oarfish_{suffix}"] = float(np.mean(maes_zs)) if maes_zs else float("nan")

            # Phase-2 sequence-prior-regularized CenteredJointObjective fit strictly on 90% training reads.
            if packed_train_step3a is not None:
                prior_rows: list[np.ndarray] = []
                for t_val in packed_train_step3a.times:
                    if float(t_val) == 0.0:
                        prior_rows.append(_pi_to_phi_safe_2x2(pi_d0_ref))
                    elif abs(float(t_val) - 3.0) <= abs(float(t_val) - 5.0):
                        prior_rows.append(_pi_to_phi_safe_2x2(p3_4))
                    else:
                        prior_rows.append(_pi_to_phi_safe_2x2(p5_4))
                prior_phi = np.stack(prior_rows, axis=0)
                sg_p2 = SingleGeneCoordModel(
                    packed_train_step3a.times,
                    mode="coord_3d",
                    kappa=1.0,
                    prior_phi_star=prior_phi,
                    lam_prior=lam_p_val,
                )
                res_p2 = fit_centered_joint(
                    packed_train_step3a,
                    sg_p2,
                    deviation_mode="shared_J",
                    lam_marg=lam_m_val,
                    lam_j=lam_j_val,
                    max_iter=120,
                )
                p2_ll_sum = 0.0
                p2_n_wh = 0
                for s_idx, rec in enumerate(canon_wh_by_stage["step3a_p2"]):
                    if rec.time <= 0.0 or rec.n_reads == 0:
                        continue
                    p2_ll_sum += _read_mixture_ll_sum(rec.a, res_p2.pi[s_idx])
                    p2_n_wh += rec.n_reads
                eval_entry["phase2_withheld_ll_per_read"] = float(p2_ll_sum / p2_n_wh) if p2_n_wh > 0 else float("nan")
                eval_entry["phase2_j_mean"] = float(np.mean(res_p2.phi_traj[:, 2]))

                for oar_key, suffix in (("stage2", "stage2"), ("truncation", "trunc")):
                    oar_by_s = panel.oarfish_abundances.get(oar_key, {})
                    maes_p2: list[float] = []
                    for s_idx, spec in enumerate(panel.sample_specs):
                        if float(spec.day) <= 0.0:
                            continue
                        oar_g = oar_by_s.get(spec.sample_id, {}).get(gene_id)
                        if oar_g is None or not np.all(np.isfinite(oar_g)):
                            continue
                        oar_canon = reorder_isoform_array(oar_g, perm, keep_trailing_unk=False)
                        maes_p2.append(float(np.mean(np.abs(res_p2.pi[s_idx] - oar_canon))))
                    eval_entry[f"phase2_mae_vs_oarfish_{suffix}"] = float(np.mean(maes_p2)) if maes_p2 else float("nan")
            else:
                eval_entry["phase2_withheld_ll_per_read"] = float("nan")
                eval_entry["phase2_j_mean"] = float("nan")
                eval_entry["phase2_mae_vs_oarfish_stage2"] = float("nan")
                eval_entry["phase2_mae_vs_oarfish_trunc"] = float("nan")

            frozen_encoder_eval[model_name] = eval_entry

    # Layer A vs Layer B comparison across available days and stages.
    layer_b_by_stage_day: dict[str, dict[str, list[float]]] = {}
    for st in LAYER_B_OBS_STAGES:
        ps_map = per_stage_fits[st]["per_sample_em"]
        assert isinstance(ps_map, Mapping)
        by_day: dict[str, list[float]] = {}
        for day_val in all_days:
            pis = [
                np.asarray(entry["pi"], dtype=np.float64)
                for entry in ps_map.values()
                if float(entry["time"]) == day_val and int(entry["n_reads"]) > 0
            ]
            by_day[f"{day_val:g}"] = [float(x) for x in np.mean(pis, axis=0)] if pis else [float("nan")] * 4
        layer_b_by_stage_day[st] = by_day

    layer_a_comparison: dict[str, object] = {
        "available": layer_a_day_shares is not None,
        "layer_b_canonical_by_stage_and_day": layer_b_by_stage_day,
    }
    if layer_a_day_shares is not None:
        la_canon_by_day: dict[str, list[float]] = {}
        for day_val, share_vec in layer_a_day_shares.items():
            reord = reorder_isoform_array(np.asarray(share_vec, dtype=np.float64), perm, keep_trailing_unk=True)[:4]
            s_tot = float(reord.sum())
            norm = reord / s_tot if s_tot > 0.0 else np.full((4,), np.nan, dtype=np.float64)
            la_canon_by_day[f"{float(day_val):g}"] = [float(x) for x in norm]
        stage_vs_la: dict[str, dict[str, float]] = {}
        for st in LAYER_B_OBS_STAGES:
            diffs: list[np.ndarray] = []
            for d_key, la_vec in la_canon_by_day.items():
                lb_vec = layer_b_by_stage_day[st].get(d_key)
                if lb_vec is None:
                    continue
                la_arr = np.asarray(la_vec, dtype=np.float64)
                lb_arr = np.asarray(lb_vec, dtype=np.float64)
                if np.all(np.isfinite(la_arr)) and np.all(np.isfinite(lb_arr)):
                    diffs.append(np.abs(lb_arr - la_arr))
            if diffs:
                flat = np.concatenate(diffs)
                stage_vs_la[st] = {
                    "mae_vs_layer_a": float(np.mean(flat)),
                    "max_abs_diff_vs_layer_a": float(np.max(flat)),
                }
            else:
                stage_vs_la[st] = {
                    "mae_vs_layer_a": float("nan"),
                    "max_abs_diff_vs_layer_a": float("nan"),
                }
        layer_a_comparison["layer_a_canonical_by_day"] = la_canon_by_day
        layer_a_comparison["stage_vs_layer_a"] = stage_vs_la

    return Real2x2CaseStudyResult(
        gene_id=gene_id,
        gene_name=gene_name,
        canonical_perm=perm,
        canonical_isoform_ids=canonical_isoform_ids,
        canonical_lengths_nt=canonical_lengths_nt,
        intervening_exonic_nt=inter_nt,
        capture_length_offset=capture_length_offset,
        bulk_mixture_bound=bulk_mixture_bound,
        per_stage_fits=per_stage_fits,
        frozen_encoder_eval=frozen_encoder_eval,
        layer_a_vs_layer_b_comparison=layer_a_comparison,
    )


def evaluate_real_layer_b_panel(
    panel: RealLayerBPanel,
    *,
    frozen_predictions_by_model: Mapping[str, Mapping[str, GeneForecastPrediction]],
    layer_a_day_shares_by_gene: Mapping[str, Mapping[float, np.ndarray]] | None = None,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
) -> RealLayerBPanelReport:
    """Evaluate *HNRNPD*, *ACTN4*, `18` `M02` `tuning` dev genes, and `164`-gene dev panel on real `Layer B` reads."""
    # 1. Case studies for HNRNPD and ACTN4 when present in panel.dev_gene_ids.
    case_studies: dict[str, Real2x2CaseStudyResult] = {}
    dev_by_base = {strip_ensembl_version(gid): gid for gid in panel.dev_gene_ids}
    case_specs: tuple[tuple[Literal["HNRNPD", "ACTN4"], str, tuple[int, int, int, int], int], ...] = (
        ("HNRNPD", HNRNPD_GENE_ID, PERM_HNRNPD, 563),
        ("ACTN4", ACTN4_GENE_ID, PERM_ACTN4, 1518),
    )
    for g_name, default_gid, perm, inter_nt in case_specs:
        matched_gid: str | None = None
        if default_gid in panel.dev_gene_ids:
            matched_gid = default_gid
        elif strip_ensembl_version(default_gid) in dev_by_base:
            matched_gid = dev_by_base[strip_ensembl_version(default_gid)]
        if matched_gid is None:
            continue
        gene_preds = {
            m_name: m_map[matched_gid]
            for m_name, m_map in frozen_predictions_by_model.items()
            if matched_gid in m_map
        }
        la_shares = layer_a_day_shares_by_gene.get(matched_gid) if layer_a_day_shares_by_gene is not None else None
        case_studies[g_name] = analyze_real_2x2_coordination(
            panel,
            matched_gid,
            gene_name=g_name,
            canonical_perm=perm,
            intervening_exonic_nt=inter_nt,
            frozen_predictions_by_model=gene_preds or None,
            layer_a_day_shares=la_shares,
        )

    # 2. Per-gene EM fits (cached once per stage, gene, sample) & panel_stage_vs_oarfish.
    em_pi_cache: dict[tuple[LayerBObsStage, str, str], np.ndarray] = {}
    em_pi_unk_cache: dict[tuple[LayerBObsStage, str, str], np.ndarray] = {}
    for st in LAYER_B_OBS_STAGES:
        for gid in panel.dev_gene_ids:
            for rec in panel.datasets_all[st][gid]:
                if rec.n_reads > 0:
                    em_pi_cache[(st, gid, rec.sample_id)] = fit_em(rec.a, tol=1e-8, keep_trace=False).pi
            for rec_u in panel.datasets_unk_all[st][gid]:
                if rec_u.n_reads > 0:
                    em_pi_unk_cache[(st, gid, rec_u.sample_id)] = fit_em(rec_u.a, tol=1e-8, keep_trace=False).pi

    panel_stage_vs_oarfish: dict[str, dict[str, float]] = {}
    for st in LAYER_B_OBS_STAGES:
        for oar_key, suffix in (("stage2", "stage2"), ("truncation", "trunc")):
            oar_by_s = panel.oarfish_abundances.get(oar_key, {})
            ours_list: list[np.ndarray] = []
            theirs_list: list[np.ndarray] = []
            n_pairs = 0
            for spec in panel.sample_specs:
                oar_s = oar_by_s.get(spec.sample_id)
                if not oar_s:
                    continue
                for gid in panel.dev_gene_ids:
                    em_pi = em_pi_cache.get((st, gid, spec.sample_id))
                    oar_pi = oar_s.get(gid)
                    if em_pi is None or oar_pi is None:
                        continue
                    if oar_pi.shape != em_pi.shape or not np.all(np.isfinite(oar_pi)):
                        continue
                    ours_list.append(em_pi)
                    theirs_list.append(oar_pi)
                    n_pairs += 1
            comp_key = f"{st}_vs_oarfish_{suffix}"
            if n_pairs == 0:
                panel_stage_vs_oarfish[comp_key] = {
                    "median_abs_diff": float("nan"),
                    "p95_abs_diff": float("nan"),
                    "pearson_r": float("nan"),
                    "n_gene_samples": 0,
                }
            else:
                a_vec = np.concatenate(ours_list)
                b_vec = np.concatenate(theirs_list)
                diff = np.abs(a_vec - b_vec)
                panel_stage_vs_oarfish[comp_key] = {
                    "median_abs_diff": float(np.median(diff)),
                    "p95_abs_diff": float(np.quantile(diff, 0.95)),
                    "pearson_r": _safe_pearson_r(a_vec, b_vec),
                    "n_gene_samples": int(n_pairs),
                }

    # 3. Frozen-encoder Layer B withheld-read LL/read across subsets & stages.
    subsets: dict[str, tuple[str, ...]] = {
        "all_dev": panel.dev_gene_ids,
        "m2_tuning_dev": panel.m2_tuning_dev_gene_ids,
    }
    model_names = list(frozen_predictions_by_model.keys())

    # Precompute per-(stage, model, gene) withheld LL sums, read counts, EM ceilings, and MAEs.
    gene_ll_by_stage_model: dict[LayerBObsStage, dict[str, dict[str, float]]] = {
        st: {m: {} for m in model_names} for st in LAYER_B_OBS_STAGES
    }
    gene_ae_by_stage_model: dict[LayerBObsStage, dict[str, dict[str, float]]] = {
        st: {m: {} for m in model_names} for st in LAYER_B_OBS_STAGES
    }
    gene_reads_by_stage_model: dict[LayerBObsStage, dict[str, dict[str, int]]] = {
        st: {m: {} for m in model_names} for st in LAYER_B_OBS_STAGES
    }
    gene_ceil_by_stage_model: dict[LayerBObsStage, dict[str, dict[str, float]]] = {
        st: {m: {} for m in model_names} for st in LAYER_B_OBS_STAGES
    }

    for st in LAYER_B_OBS_STAGES:
        for gid in panel.dev_gene_ids:
            wh_k_recs = panel.datasets_withheld[st][gid]
            wh_unk_recs = panel.datasets_unk_withheld[st][gid]
            all_k_recs = panel.datasets_all[st][gid]

            ceil_k_sum = 0.0
            for rec_wh in wh_k_recs:
                if rec_wh.time <= 0.0 or rec_wh.n_reads == 0:
                    continue
                em_pi = em_pi_cache.get((st, gid, rec_wh.sample_id))
                if em_pi is not None:
                    ceil_k_sum += _read_mixture_ll_sum(rec_wh.a, em_pi)

            ceil_unk_sum = 0.0
            for rec_u_wh in wh_unk_recs:
                if rec_u_wh.time <= 0.0 or rec_u_wh.n_reads == 0:
                    continue
                em_pi_u = em_pi_unk_cache.get((st, gid, rec_u_wh.sample_id))
                if em_pi_u is not None:
                    ceil_unk_sum += _read_mixture_ll_sum(rec_u_wh.a, em_pi_u)

            for m_name in model_names:
                pred = frozen_predictions_by_model[m_name].get(gid)
                if pred is None:
                    continue
                k_g = len(panel.isoform_ids_by_gene[gid])
                c_pred = int(np.asarray(pred.pi_day3).shape[0])
                if c_pred == k_g + 1:
                    use_recs = wh_unk_recs
                    gene_ceil_by_stage_model[st][m_name][gid] = ceil_unk_sum
                elif c_pred == k_g:
                    use_recs = wh_k_recs
                    gene_ceil_by_stage_model[st][m_name][gid] = ceil_k_sum
                else:
                    raise ValueError(
                        f"Model {m_name!r} prediction for {gid!r} has length {c_pred}, expected {k_g} or {k_g + 1}."
                    )

                ll_tot = 0.0
                r_tot = 0
                ae_list: list[float] = []
                for s_idx, rec_wh in enumerate(use_recs):
                    if rec_wh.time <= 0.0:
                        continue
                    pi_t = _select_pred_for_day(pred, rec_wh.time)
                    if rec_wh.n_reads > 0:
                        ll_tot += _read_mixture_ll_sum(rec_wh.a, pi_t)
                        r_tot += rec_wh.n_reads
                    em_pi = em_pi_cache.get((st, gid, all_k_recs[s_idx].sample_id))
                    if em_pi is not None:
                        pi_k = pi_t[:k_g]
                        pi_k_sum = float(pi_k.sum())
                        if pi_k_sum > 0.0:
                            ae_list.append(float(np.mean(np.abs((pi_k / pi_k_sum) - em_pi))))
                gene_ll_by_stage_model[st][m_name][gid] = ll_tot
                gene_reads_by_stage_model[st][m_name][gid] = r_tot
                gene_ae_by_stage_model[st][m_name][gid] = float(np.mean(ae_list)) if ae_list else float("nan")

    panel_withheld_ll_by_model: dict[str, dict[str, dict[str, float]]] = {}
    for subset_name, gene_subset in subsets.items():
        panel_withheld_ll_by_model[subset_name] = {}
        for st in LAYER_B_OBS_STAGES:
            panel_withheld_ll_by_model[subset_name][st] = {}
            for m_name in model_names:
                ll_sum = sum(gene_ll_by_stage_model[st][m_name].get(g, 0.0) for g in gene_subset)
                r_sum = sum(gene_reads_by_stage_model[st][m_name].get(g, 0) for g in gene_subset)
                panel_withheld_ll_by_model[subset_name][st][m_name] = (
                    float(ll_sum / r_sum) if r_sum > 0 else float("nan")
                )

    # 4. 2,000-draw paired gene-bootstrap comparisons.
    panel_bootstrap_comparisons: dict[str, PairedBootstrapComparison] = {}
    if len(model_names) >= 2:
        default_ref = "B1" if "B1" in model_names else ("B0" if "B0" in model_names else model_names[0])
        comparison_pairs: list[tuple[str, str]] = []
        for cand in model_names:
            if cand != default_ref:
                comparison_pairs.append((cand, default_ref))
        if "SeqCoordODE_tier0b_lean" in model_names and "A2_shuffled_lean" in model_names:
            comparison_pairs.append(("SeqCoordODE_tier0b_lean", "A2_shuffled_lean"))
        if "SeqCoordODE_tier0a" in model_names and "A2_shuffled" in model_names:
            comparison_pairs.append(("SeqCoordODE_tier0a", "A2_shuffled"))
        if "SeqCoordODE_full" in model_names and "A2_shuffled" in model_names:
            comparison_pairs.append(("SeqCoordODE_full", "A2_shuffled"))

        # Deduplicate while preserving deterministic order.
        seen_pairs: set[tuple[str, str]] = set()
        unique_pairs: list[tuple[str, str]] = []
        for pair in comparison_pairs:
            if pair not in seen_pairs:
                seen_pairs.add(pair)
                unique_pairs.append(pair)

        b0_present = "B0" in model_names
        for subset_name, gene_subset in subsets.items():
            if not gene_subset:
                continue
            for st in ("stage1", "stage2_p2", "step3a_p2"):
                for p_idx, (cand, ref) in enumerate(unique_pairs):
                    comp_key = f"{subset_name}__{st}__{cand}_vs_{ref}"
                    panel_bootstrap_comparisons[comp_key] = _paired_layerb_bootstrap(
                        gene_subset,
                        gene_ll_by_stage_model[st][cand],
                        gene_ll_by_stage_model[st][ref],
                        gene_reads_by_stage_model[st][cand],
                        b0_ll=gene_ll_by_stage_model[st]["B0"] if b0_present else None,
                        ceil_ll=gene_ceil_by_stage_model[st][cand] if b0_present else None,
                        cand_ae=gene_ae_by_stage_model[st][cand],
                        ref_ae=gene_ae_by_stage_model[st][ref],
                        candidate_name=cand,
                        reference_name=ref,
                        n_bootstrap=baseline_cfg.n_bootstrap,
                        seed=baseline_cfg.seed + 100 * p_idx,
                    )

    return RealLayerBPanelReport(
        n_samples=len(panel.sample_specs),
        sample_ids=tuple(spec.sample_id for spec in panel.sample_specs),
        n_dev_genes=len(panel.dev_gene_ids),
        n_m2_tuning_dev_genes=len(panel.m2_tuning_dev_gene_ids),
        n_excluded_confirmation_genes=len(panel.excluded_confirmation_gene_ids),
        case_studies=case_studies,
        panel_stage_vs_oarfish=panel_stage_vs_oarfish,
        panel_withheld_ll_by_model=panel_withheld_ll_by_model,
        panel_bootstrap_comparisons=panel_bootstrap_comparisons,
        stage_diagnostics=panel.stage_diagnostics,
    )
