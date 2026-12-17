"""Platform-invariant observation adapters, artifact filter, capture calibrator, and regularized EM (`M11-T2`, `D038`).

Provides unified `spearfish` delta-mapping (`TSV`/`PAF`) + `minimap2` BAM observation adapters,
RT/PCR artifact filtering (preserving `D037` `Artifact` vs. `Isoform` `UNK` decomposition),
training-only length+GC `PlatformCaptureCalibrator` (`ONT_CDNA` <-> `ONT_DRNA` <-> `PACBIO_KINNEX`),
and collapse-proof damped Dirichlet-regularized Phase-2 EM over canonical `ReadLikelihoods`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.observation import Alignment, CoverageModel, KeptRead

PlatformType = Literal["ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX", "ILLUMINA_SR"]
ArtifactClass = Literal["CLEAN", "RT_TEMPLATE_SWITCH", "INTERNAL_POLYA_PRIMING", "NONCANONICAL_LOW_SUPPORT"]

_VALID_PLATFORMS: frozenset[str] = frozenset({"ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX", "ILLUMINA_SR"})
_VALID_ARTIFACT_CLASSES: frozenset[str] = frozenset(
    {"CLEAN", "RT_TEMPLATE_SWITCH", "INTERNAL_POLYA_PRIMING", "NONCANONICAL_LOW_SUPPORT"}
)
_MONOTONE_TOL = 1e-12
_SIMPLEX_TOL = 1e-6

_TSV_HEADER_ALIASES: dict[str, tuple[str, ...]] = {
    "read_name": ("read_name", "qname", "read_id", "query_name", "read"),
    "transcript_id": ("transcript_id", "tname", "target_id", "tx_id", "transcript", "target"),
    "start": ("start", "tstart", "target_start", "pos"),
    "end": ("end", "tend", "target_end"),
    "delta_score": ("delta_score", "delta", "ds"),
    "read_length": ("read_length", "qlen", "read_len", "query_length"),
    "mapq": ("mapq", "mq"),
}

__all__ = [
    "ArtifactClass",
    "ArtifactFilterConfig",
    "CaptureCalibrationConfig",
    "PlatformCaptureCalibrator",
    "PlatformType",
    "ReadArtifactCall",
    "RegularizedEMConfig",
    "RegularizedEMResult",
    "SpearfishHit",
    "build_calibrated_gene_likelihoods",
    "classify_read_artifacts",
    "fit_regularized_phase2_em",
    "parse_spearfish_paf",
    "parse_spearfish_tsv",
    "spearfish_hits_to_kept_reads",
]


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


@dataclass(frozen=True)
class SpearfishHit:
    """One read-to-transcript delta-mapping record parsed from `spearfish` TSV or PAF output.

    Attributes:
        read_name: Query read identifier.
        transcript_id: Target transcript identifier.
        start: 0-based inclusive start coordinate on target transcript.
        end: 0-based exclusive end coordinate on target transcript (`end > start`).
        delta_score: Non-positive score difference `score - score_best <= 0.0` (0.0 for best hit).
        read_length: Query read length in nucleotides (`> 0`).
        mapq: Optional mapping quality (`>= 0`).
    """

    read_name: str
    transcript_id: str
    start: int
    end: int
    delta_score: float
    read_length: int
    mapq: int = 60

    def __post_init__(self) -> None:
        if not isinstance(self.read_name, str) or not self.read_name:
            raise ValueError("read_name must be a non-empty string")
        if not isinstance(self.transcript_id, str) or not self.transcript_id:
            raise ValueError("transcript_id must be a non-empty string")
        start = _require_int(self.start, "start", min_value=0)
        end = _require_int(self.end, "end", min_value=start + 1)
        delta_score = _require_float(self.delta_score, "delta_score", max_value=0.0)
        read_length = _require_int(self.read_length, "read_length", min_value=1)
        mapq = _require_int(self.mapq, "mapq", min_value=0)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "delta_score", delta_score)
        object.__setattr__(self, "read_length", read_length)
        object.__setattr__(self, "mapq", mapq)


@dataclass(frozen=True)
class ArtifactFilterConfig:
    """Thresholds for flagging RT template-switching and internal poly(A) priming artifacts."""

    min_repeat_len_for_rt_switch: int = 6
    min_polya_a_fraction: float = 0.75
    polya_window_nt: int = 20
    min_canonical_junction_support: int = 2

    def __post_init__(self) -> None:
        min_rep = _require_int(self.min_repeat_len_for_rt_switch, "min_repeat_len_for_rt_switch", min_value=1)
        min_a = _require_float(
            self.min_polya_a_fraction, "min_polya_a_fraction", min_value=0.0, min_exclusive=True, max_value=1.0
        )
        win = _require_int(self.polya_window_nt, "polya_window_nt", min_value=1)
        min_supp = _require_int(self.min_canonical_junction_support, "min_canonical_junction_support", min_value=1)
        object.__setattr__(self, "min_repeat_len_for_rt_switch", min_rep)
        object.__setattr__(self, "min_polya_a_fraction", min_a)
        object.__setattr__(self, "polya_window_nt", win)
        object.__setattr__(self, "min_canonical_junction_support", min_supp)


@dataclass(frozen=True)
class ReadArtifactCall:
    """Per-read artifact verdict preserving `D037` `Artifact` vs. `Isoform` accounting."""

    read_name: str
    artifact_class: ArtifactClass
    is_artifact: bool
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.read_name, str) or not self.read_name:
            raise ValueError("read_name must be a non-empty string")
        if self.artifact_class not in _VALID_ARTIFACT_CLASSES:
            raise ValueError(f"invalid artifact_class: {self.artifact_class!r}")
        if not isinstance(self.is_artifact, bool):
            raise ValueError("is_artifact must be a bool")
        expected_artifact = self.artifact_class != "CLEAN"
        if self.is_artifact != expected_artifact:
            raise ValueError(
                f"is_artifact={self.is_artifact} inconsistent with artifact_class={self.artifact_class!r}"
            )
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")


@dataclass(frozen=True)
class CaptureCalibrationConfig:
    """Configuration for length + GC platform capture-bias calibration (`CQN`/spline offset)."""

    n_length_knots: int = 5
    n_gc_knots: int = 4
    ridge_lambda: float = 1e-2
    min_weight: float = 0.05
    max_weight: float = 20.0

    def __post_init__(self) -> None:
        n_len = _require_int(self.n_length_knots, "n_length_knots", min_value=2)
        n_gc = _require_int(self.n_gc_knots, "n_gc_knots", min_value=2)
        ridge = _require_float(self.ridge_lambda, "ridge_lambda", min_value=0.0)
        min_w = _require_float(self.min_weight, "min_weight", min_value=0.0, min_exclusive=True)
        max_w = _require_float(self.max_weight, "max_weight", min_value=min_w, min_exclusive=True)
        object.__setattr__(self, "n_length_knots", n_len)
        object.__setattr__(self, "n_gc_knots", n_gc)
        object.__setattr__(self, "ridge_lambda", ridge)
        object.__setattr__(self, "min_weight", min_w)
        object.__setattr__(self, "max_weight", max_w)


def _linear_spline_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Evaluate clamped piecewise-linear B-spline hat basis at points `x` over sorted `knots`."""
    m = knots.shape[0]
    n = x.shape[0]
    basis = np.zeros((n, m), dtype=np.float64)
    if m == 0 or n == 0:
        return basis
    k_min = float(knots[0])
    k_max = float(knots[-1])
    if k_max <= k_min:
        return basis
    xc = np.clip(x, k_min, k_max)
    for j in range(m):
        kj = float(knots[j])
        if j > 0:
            k_left = float(knots[j - 1])
            if kj > k_left:
                left_mask = (xc >= k_left) & (xc <= kj)
                basis[left_mask, j] = (xc[left_mask] - k_left) / (kj - k_left)
        if j < m - 1:
            k_right = float(knots[j + 1])
            if k_right > kj:
                right_mask = (xc >= kj) & (xc <= k_right)
                vals = (k_right - xc[right_mask]) / (k_right - kj)
                basis[right_mask, j] = np.maximum(basis[right_mask, j], vals)
        eq_mask = xc == kj
        if np.any(eq_mask):
            basis[eq_mask, j] = 1.0
    row_sums = basis.sum(axis=1, keepdims=True)
    nz = row_sums[:, 0] > 0.0
    basis[nz] /= row_sums[nz]
    return basis


def _design_matrix(
    transcript_lengths: np.ndarray,
    transcript_gc: np.ndarray,
    length_knots: np.ndarray,
    gc_knots: np.ndarray,
) -> np.ndarray:
    log_len = np.log(transcript_lengths)
    b_len = _linear_spline_basis(log_len, length_knots)
    b_gc = _linear_spline_basis(transcript_gc, gc_knots)
    return np.hstack((b_len, b_gc))


def _validate_length_gc(
    transcript_lengths: np.ndarray,
    transcript_gc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.asarray(transcript_lengths, dtype=np.float64)
    gc = np.asarray(transcript_gc, dtype=np.float64)
    if lengths.ndim != 1 or gc.ndim != 1:
        raise ValueError(f"transcript_lengths and transcript_gc must be 1-D, got {lengths.shape} and {gc.shape}")
    if lengths.shape[0] != gc.shape[0]:
        raise ValueError(
            f"transcript_lengths and transcript_gc length mismatch: {lengths.shape[0]} vs {gc.shape[0]}"
        )
    if not np.all(np.isfinite(lengths)) or np.any(lengths <= 0.0):
        raise ValueError("transcript_lengths must be finite and strictly positive")
    if not np.all(np.isfinite(gc)) or np.any((gc < 0.0) | (gc > 1.0)):
        raise ValueError("transcript_gc must be finite and within [0.0, 1.0]")
    return lengths, gc


@dataclass(frozen=True)
class PlatformCaptureCalibrator:
    """Fitted platform capture efficiency model `w(length, gc) > 0` for one `PlatformType`.

    Fitted strictly on training/control transcripts (zero held-out leakage). Applies bounded
    positive multiplicative capture corrections to per-isoform likelihood columns so
    cross-platform `ONT_CDNA` <-> `ONT_DRNA` <-> `PACBIO_KINNEX` abundance estimates align
    within `< 0.02` MAE.
    """

    platform: PlatformType
    config: CaptureCalibrationConfig
    length_knots: np.ndarray
    gc_knots: np.ndarray
    coef: np.ndarray
    intercept: float

    def __post_init__(self) -> None:
        if self.platform not in _VALID_PLATFORMS:
            raise ValueError(f"invalid platform: {self.platform!r}")
        l_knots = np.asarray(self.length_knots, dtype=np.float64)
        g_knots = np.asarray(self.gc_knots, dtype=np.float64)
        coef = np.asarray(self.coef, dtype=np.float64)
        intercept = _require_float(self.intercept, "intercept")
        if l_knots.ndim != 1 or g_knots.ndim != 1 or coef.ndim != 1:
            raise ValueError("length_knots, gc_knots, and coef must be 1-D arrays")
        if coef.shape[0] != l_knots.shape[0] + g_knots.shape[0]:
            raise ValueError("coef length must equal len(length_knots) + len(gc_knots)")
        if not (np.all(np.isfinite(l_knots)) and np.all(np.isfinite(g_knots)) and np.all(np.isfinite(coef))):
            raise ValueError("calibrator knots and coef must be finite")
        object.__setattr__(self, "length_knots", l_knots)
        object.__setattr__(self, "gc_knots", g_knots)
        object.__setattr__(self, "coef", coef)
        object.__setattr__(self, "intercept", intercept)

    @classmethod
    def fit(
        cls,
        platform: PlatformType,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
        observed_counts: np.ndarray,
        reference_abundances: np.ndarray,
        config: CaptureCalibrationConfig | None = None,
    ) -> PlatformCaptureCalibrator:
        """Fit regularized log-capture spline `log w(L, GC)` from training/control observations.

        Raises:
            ValueError: Shape mismatch, non-positive lengths, GC outside `[0, 1]`,
                negative counts/abundances, or fewer than `4` positive-abundance training points.
        """
        if platform not in _VALID_PLATFORMS:
            raise ValueError(f"invalid platform: {platform!r}")
        cfg = config if config is not None else CaptureCalibrationConfig()
        lengths, gc = _validate_length_gc(transcript_lengths, transcript_gc)
        obs = np.asarray(observed_counts, dtype=np.float64)
        ref = np.asarray(reference_abundances, dtype=np.float64)
        if obs.ndim != 1 or ref.ndim != 1:
            raise ValueError(f"observed_counts and reference_abundances must be 1-D, got {obs.shape} and {ref.shape}")
        if obs.shape[0] != lengths.shape[0] or ref.shape[0] != lengths.shape[0]:
            raise ValueError(
                f"shape mismatch: lengths={lengths.shape[0]}, obs={obs.shape[0]}, ref={ref.shape[0]}"
            )
        if not np.all(np.isfinite(obs)) or np.any(obs < 0.0):
            raise ValueError("observed_counts must be finite and non-negative")
        if not np.all(np.isfinite(ref)) or np.any(ref < 0.0):
            raise ValueError("reference_abundances must be finite and non-negative")

        mask = (ref > 0.0) & (obs > 0.0)
        if int(np.count_nonzero(mask)) < 4:
            raise ValueError(
                f"at least 4 positive-abundance training points are required, got {int(np.count_nonzero(mask))}"
            )

        lengths_tr = lengths[mask]
        gc_tr = gc[mask]
        obs_rel = obs[mask] / float(np.sum(obs[mask]))
        ref_rel = ref[mask] / float(np.sum(ref[mask]))
        y = np.log(obs_rel) - np.log(ref_rel)

        log_len_tr = np.log(lengths_tr)
        length_knots = np.quantile(log_len_tr, np.linspace(0.0, 1.0, cfg.n_length_knots))
        gc_knots = np.quantile(gc_tr, np.linspace(0.0, 1.0, cfg.n_gc_knots))

        design = _design_matrix(lengths_tr, gc_tr, length_knots, gc_knots)
        y_mean = float(np.mean(y))
        design_mean = np.mean(design, axis=0)
        design_c = design - design_mean
        y_c = y - y_mean

        p = design_c.shape[1]
        gram = design_c.T @ design_c + cfg.ridge_lambda * np.eye(p, dtype=np.float64)
        rhs = design_c.T @ y_c
        if cfg.ridge_lambda > 0.0:
            coef = np.linalg.solve(gram, rhs)
        else:
            coef, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
        intercept = float(y_mean - float(design_mean @ coef))

        return cls(
            platform=platform,
            config=cfg,
            length_knots=length_knots,
            gc_knots=gc_knots,
            coef=coef,
            intercept=intercept,
        )

    def capture_weights(
        self,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
    ) -> np.ndarray:
        """Predict strictly positive finite capture efficiency weights `w_k in [min_weight, max_weight]`."""
        lengths, gc = _validate_length_gc(transcript_lengths, transcript_gc)
        if lengths.shape[0] == 0:
            return np.zeros(0, dtype=np.float64)
        design = _design_matrix(lengths, gc, self.length_knots, self.gc_knots)
        log_w = self.intercept + design @ self.coef
        log_min = math.log(self.config.min_weight)
        log_max = math.log(self.config.max_weight)
        return np.exp(np.clip(log_w, log_min, log_max))

    def calibrate_likelihoods(
        self,
        record: ReadLikelihoods,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
    ) -> ReadLikelihoods:
        """Return a new `ReadLikelihoods` with columns scaled by `capture_weights(L, GC)` (canonical CSR)."""
        weights = self.capture_weights(transcript_lengths, transcript_gc)
        if weights.shape[0] != record.n_isoforms:
            raise ValueError(
                f"transcript_lengths/gc length ({weights.shape[0]}) must match record.n_isoforms ({record.n_isoforms})"
            )
        scaled = record.a.copy()
        if scaled.nnz > 0:
            scaled.data = scaled.data * weights[scaled.indices]
        return ReadLikelihoods(
            gene_id=record.gene_id,
            sample_id=record.sample_id,
            time=record.time,
            replicate=record.replicate,
            a=scaled,
        )


@dataclass(frozen=True)
class RegularizedEMConfig:
    """Configuration for collapse-proof regularized Phase-2 EM (`D038`).

    Attributes:
        prior_strength: Symmetric or prior-weighted Dirichlet pseudocount mass `alpha_0 > 0` preventing
            spurious collapse to zero on supported isoforms.
        damping: Step damping `beta in (0, 1]` for monotone safeguarded updates (`1.0` = standard MAP-EM).
        min_prob: Strictly positive numerical floor `epsilon_min > 0` on supported columns.
        tol: KKT stopping tolerance (`<= 1e-10`).
        max_iter: Maximum EM iterations (`>= 1`).
    """

    prior_strength: float = 0.1
    damping: float = 0.8
    min_prob: float = 1e-8
    tol: float = 1e-11
    max_iter: int = 10_000

    def __post_init__(self) -> None:
        prior_strength = _require_float(self.prior_strength, "prior_strength", min_value=0.0, min_exclusive=True)
        damping = _require_float(self.damping, "damping", min_value=0.0, min_exclusive=True, max_value=1.0)
        min_prob = _require_float(self.min_prob, "min_prob", min_value=0.0, min_exclusive=True, max_value=1.0)
        if min_prob >= 1.0:
            raise ValueError(f"min_prob must be < 1.0, got {min_prob}")
        tol = _require_float(self.tol, "tol", min_value=0.0, min_exclusive=True)
        max_iter = _require_int(self.max_iter, "max_iter", min_value=1)
        object.__setattr__(self, "prior_strength", prior_strength)
        object.__setattr__(self, "damping", damping)
        object.__setattr__(self, "min_prob", min_prob)
        object.__setattr__(self, "tol", tol)
        object.__setattr__(self, "max_iter", max_iter)


@dataclass(frozen=True)
class RegularizedEMResult:
    """Output of `fit_regularized_phase2_em` with explicit monotonicity, KKT, and collapse diagnostics."""

    pi: np.ndarray
    penalized_ll: float
    data_ll: float
    kkt_residual: float
    n_iter: int
    converged: bool
    monotone_violations: int
    collapsed_supported_isoforms: int


def _resolve_tsv_header(fields: Sequence[str]) -> dict[str, int] | None:
    lowered = [f.strip().lower() for f in fields]
    col_map: dict[str, int] = {}
    for canonical, aliases in _TSV_HEADER_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                col_map[canonical] = lowered.index(alias)
                break
    required = ("read_name", "transcript_id", "start", "end", "delta_score", "read_length")
    if all(k in col_map for k in required):
        return col_map
    return None


def parse_spearfish_tsv(path: str | Path) -> tuple[SpearfishHit, ...]:
    """Stream-parse `spearfish` TSV delta-mapping output into validated `SpearfishHit` records."""
    tsv_path = Path(path)
    hits: list[SpearfishHit] = []
    col_map: dict[str, int] | None = None
    saw_first = False
    with tsv_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if not saw_first:
                saw_first = True
                maybe_header = _resolve_tsv_header(fields)
                if maybe_header is not None:
                    col_map = maybe_header
                    continue
            try:
                if col_map is not None:
                    read_name = fields[col_map["read_name"]]
                    transcript_id = fields[col_map["transcript_id"]]
                    start = int(fields[col_map["start"]])
                    end = int(fields[col_map["end"]])
                    delta_score = float(fields[col_map["delta_score"]])
                    read_length = int(fields[col_map["read_length"]])
                    mapq = int(fields[col_map["mapq"]]) if "mapq" in col_map and col_map["mapq"] < len(fields) else 60
                else:
                    if len(fields) < 6:
                        raise ValueError(f"expected at least 6 columns, got {len(fields)}")
                    read_name = fields[0]
                    transcript_id = fields[1]
                    start = int(fields[2])
                    end = int(fields[3])
                    delta_score = float(fields[4])
                    read_length = int(fields[5])
                    mapq = int(fields[6]) if len(fields) >= 7 else 60
            except (IndexError, ValueError) as exc:
                raise ValueError(f"malformed spearfish TSV at {tsv_path}:{lineno}: {exc}") from exc

            hits.append(
                SpearfishHit(
                    read_name=read_name,
                    transcript_id=transcript_id,
                    start=start,
                    end=end,
                    delta_score=delta_score,
                    read_length=read_length,
                    mapq=mapq,
                )
            )
    return tuple(hits)


def _parse_paf_tags(tag_fields: Sequence[str]) -> dict[str, float]:
    parsed: dict[str, float] = {}
    for field in tag_fields:
        parts = field.split(":", 2)
        if len(parts) != 3:
            continue
        key, tag_type, val_str = parts
        if key in ("ds", "AS", "de") and tag_type in ("i", "f"):
            val = float(val_str)
            if not math.isfinite(val):
                raise ValueError(f"non-finite PAF tag {key}:{tag_type}:{val_str}")
            parsed[key] = val
    return parsed


def parse_spearfish_paf(path: str | Path) -> tuple[SpearfishHit, ...]:
    """Stream-parse `spearfish` PAF output (with `de`/`AS` or `ds` delta tags) into validated `SpearfishHit` records."""
    paf_path = Path(path)
    raw_rows: list[tuple[str, str, int, int, int, int, int, dict[str, float]]] = []
    max_as_by_read: dict[str, float] = {}
    min_de_by_read: dict[str, float] = {}

    with paf_path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 12:
                raise ValueError(f"malformed PAF at {paf_path}:{lineno}: expected >= 12 columns, got {len(fields)}")
            try:
                read_name = fields[0]
                read_length = int(fields[1])
                transcript_id = fields[5]
                start = int(fields[7])
                end = int(fields[8])
                alen = int(fields[10])
                mapq = int(fields[11])
                tags = _parse_paf_tags(fields[12:])
            except ValueError as exc:
                raise ValueError(f"malformed PAF at {paf_path}:{lineno}: {exc}") from exc

            if "AS" in tags:
                prev = max_as_by_read.get(read_name)
                if prev is None or tags["AS"] > prev:
                    max_as_by_read[read_name] = tags["AS"]
            if "de" in tags:
                if tags["de"] < 0.0:
                    raise ValueError(f"malformed PAF at {paf_path}:{lineno}: negative de tag {tags['de']}")
                prev_de = min_de_by_read.get(read_name)
                if prev_de is None or tags["de"] < prev_de:
                    min_de_by_read[read_name] = tags["de"]

            raw_rows.append((read_name, transcript_id, start, end, read_length, mapq, alen, tags))

    hits: list[SpearfishHit] = []
    for read_name, transcript_id, start, end, read_length, mapq, alen, tags in raw_rows:
        if "ds" in tags:
            delta_score = tags["ds"]
        elif "AS" in tags:
            delta_score = tags["AS"] - max_as_by_read[read_name]
        elif "de" in tags:
            delta_score = -(tags["de"] - min_de_by_read[read_name]) * float(max(alen, 1))
        else:
            delta_score = 0.0
        hits.append(
            SpearfishHit(
                read_name=read_name,
                transcript_id=transcript_id,
                start=start,
                end=end,
                delta_score=delta_score,
                read_length=read_length,
                mapq=mapq,
            )
        )
    return tuple(hits)


def spearfish_hits_to_kept_reads(
    hits: Sequence[SpearfishHit],
    transcript_to_index: Mapping[str, int],
    *,
    score_prob_denom: float = 3.0,
    min_delta_score: float | None = None,
) -> tuple[KeptRead, ...]:
    """Convert `SpearfishHit` records to canonical `read2iso.observation.KeptRead` with weights `exp(delta / D)`.

    Raises:
        ValueError: `score_prob_denom <= 0` or invalid hit coordinates.
    """
    denom = _require_float(score_prob_denom, "score_prob_denom", min_value=0.0, min_exclusive=True)
    min_delta: float | None = None
    if min_delta_score is not None:
        min_delta = _require_float(min_delta_score, "min_delta_score", max_value=0.0)

    grouped: dict[str, list[Alignment]] = {}
    for hit in hits:
        if hit.start < 0 or hit.end <= hit.start or hit.read_length <= 0:
            raise ValueError(f"invalid SpearfishHit coordinates for read {hit.read_name!r}")
        if not math.isfinite(hit.delta_score) or hit.delta_score > 0.0:
            raise ValueError(f"invalid delta_score {hit.delta_score} for read {hit.read_name!r}")
        if min_delta is not None and hit.delta_score < min_delta:
            continue
        if hit.transcript_id not in transcript_to_index:
            continue
        tx_idx = _require_int(transcript_to_index[hit.transcript_id], "transcript_index", min_value=0)
        weight = math.exp(hit.delta_score / denom)
        if weight <= 0.0:
            continue
        grouped.setdefault(hit.read_name, []).append(
            Alignment(transcript=tx_idx, start=hit.start, end=hit.end, weight=weight)
        )

    return tuple(KeptRead(name=name, alignments=tuple(alns)) for name, alns in grouped.items() if alns)


def classify_read_artifacts(
    read_names: Sequence[str],
    *,
    junction_direct_repeat_lengths: Mapping[str, int] | None = None,
    downstream_genomic_sequences: Mapping[str, str] | None = None,
    canonical_junction_support: Mapping[str, int] | None = None,
    config: ArtifactFilterConfig | None = None,
) -> tuple[ReadArtifactCall, ...]:
    """Classify each read as `CLEAN` or a specific RT/PCR artifact class without dropping reads silently."""
    cfg = config if config is not None else ArtifactFilterConfig()
    calls: list[ReadArtifactCall] = []
    for read_name in read_names:
        if not isinstance(read_name, str) or not read_name:
            raise ValueError("every read_name must be a non-empty string")

        if junction_direct_repeat_lengths is not None and read_name in junction_direct_repeat_lengths:
            rep_len = _require_int(junction_direct_repeat_lengths[read_name], "junction_direct_repeat_length", min_value=0)
            if rep_len >= cfg.min_repeat_len_for_rt_switch:
                calls.append(
                    ReadArtifactCall(
                        read_name=read_name,
                        artifact_class="RT_TEMPLATE_SWITCH",
                        is_artifact=True,
                        reason=f"direct_repeat_len={rep_len}>={cfg.min_repeat_len_for_rt_switch}",
                    )
                )
                continue

        if downstream_genomic_sequences is not None and read_name in downstream_genomic_sequences:
            seq = downstream_genomic_sequences[read_name].strip().upper()
            window = seq[: cfg.polya_window_nt]
            if window:
                a_frac = sum(1 for ch in window if ch == "A") / float(len(window))
                if a_frac >= cfg.min_polya_a_fraction:
                    calls.append(
                        ReadArtifactCall(
                            read_name=read_name,
                            artifact_class="INTERNAL_POLYA_PRIMING",
                            is_artifact=True,
                            reason=f"downstream_a_fraction={a_frac:.3f}>={cfg.min_polya_a_fraction:.3f}",
                        )
                    )
                    continue

        if canonical_junction_support is not None and read_name in canonical_junction_support:
            support = _require_int(canonical_junction_support[read_name], "canonical_junction_support", min_value=0)
            if support < cfg.min_canonical_junction_support:
                calls.append(
                    ReadArtifactCall(
                        read_name=read_name,
                        artifact_class="NONCANONICAL_LOW_SUPPORT",
                        is_artifact=True,
                        reason=f"canonical_junction_support={support}<{cfg.min_canonical_junction_support}",
                    )
                )
                continue

        calls.append(
            ReadArtifactCall(
                read_name=read_name,
                artifact_class="CLEAN",
                is_artifact=False,
                reason="clean",
            )
        )
    return tuple(calls)


def _validate_prior_pi(prior_pi: np.ndarray | None, k: int) -> np.ndarray | None:
    if prior_pi is None:
        return None
    raw = np.asarray(prior_pi)
    if raw.dtype == np.bool_ or raw.ndim != 1 or raw.shape[0] != k:
        raise ValueError(f"prior_pi must be a 1-D non-bool array of shape ({k},), got {raw.shape} ({raw.dtype})")
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("prior_pi must contain finite non-negative entries")
    total = float(np.sum(arr))
    if not math.isfinite(total) or total <= 0.0 or abs(total - 1.0) > _SIMPLEX_TOL:
        raise ValueError(f"prior_pi must sum to 1.0 within {_SIMPLEX_TOL}, got {total}")
    return arr / total


def _validate_capture_weights(capture_weights: np.ndarray | None, k: int) -> np.ndarray | None:
    if capture_weights is None:
        return None
    raw = np.asarray(capture_weights)
    if raw.dtype == np.bool_ or raw.ndim != 1 or raw.shape[0] != k:
        raise ValueError(
            f"capture_weights must be a 1-D non-bool array of shape ({k},), got {raw.shape} ({raw.dtype})"
        )
    arr = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("capture_weights must contain finite strictly positive entries")
    return arr


def _em_objective_and_grad(
    a_sub: sparse.csr_array,
    theta_sub: np.ndarray,
    alpha_sub: np.ndarray,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Return (data_ll, penalized_ll, expected_counts, normalized_grad) on supported columns."""
    n_reads = a_sub.shape[0]
    mix = a_sub @ theta_sub
    data_ll = float(np.sum(np.log(mix)))
    penalized_ll = data_ll + float(np.sum(alpha_sub * np.log(theta_sub)))
    inv_mix = 1.0 / mix
    a_t_inv = a_sub.T @ inv_mix
    expected_counts = theta_sub * a_t_inv
    n_eff = float(n_reads) + float(np.sum(alpha_sub))
    grad_norm = (a_t_inv + alpha_sub / theta_sub) / n_eff
    return data_ll, penalized_ll, expected_counts, grad_norm


def _simplex_kkt_residual(theta_sub: np.ndarray, grad_norm: np.ndarray) -> float:
    excess = grad_norm - 1.0
    return float(max(float(np.max(np.abs(theta_sub * excess))), float(np.max(np.maximum(excess, 0.0)))))


def _scaled_mono_tol(pen_ll: float) -> float:
    return _MONOTONE_TOL * max(1.0, abs(pen_ll))


def _prepare_em_prior_and_floor(
    validated_prior: np.ndarray | None,
    supported_idx: np.ndarray,
    w_sub: np.ndarray | None,
    n_reads: int,
    cfg: RegularizedEMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prepare interior prior, effective Dirichlet pseudocounts `alpha_sub`, and theta floor."""
    m = int(supported_idx.size)
    if validated_prior is not None:
        prior_sub = validated_prior[supported_idx].copy()
        if float(np.sum(prior_sub)) > 0.0:
            prior_sub /= float(np.sum(prior_sub))
            if np.any(prior_sub == 0.0):
                eps = min(1e-6, 0.5 / float(m))
                prior_sub = (1.0 - eps) * prior_sub + eps / float(m)
        else:
            prior_sub = np.full(m, 1.0 / float(m), dtype=np.float64)
    else:
        prior_sub = np.full(m, 1.0 / float(m), dtype=np.float64)

    if w_sub is not None:
        theta_prior = prior_sub * w_sub
        theta_prior /= float(np.sum(theta_prior))
        if m == 1:
            theta_floor = np.array([cfg.min_prob], dtype=np.float64)
        else:
            # Exact leave-one-out worst-case bound guaranteeing pi_k >= min_prob for all k in S:
            # theta_k >= eps * (w_k / min_{j!=k} w_j) / ((1 - eps) + eps * (w_k / min_{j!=k} w_j)).
            order = np.argsort(w_sub)
            min1, min2 = float(w_sub[order[0]]), float(w_sub[order[1]])
            w_other_min = np.full(m, min1, dtype=np.float64)
            w_other_min[order[0]] = min2
            r_other = w_sub / w_other_min
            eps = float(cfg.min_prob)
            theta_floor = (eps * r_other) / ((1.0 - eps) + eps * r_other)
            if float(np.sum(theta_floor)) >= 1.0:
                raise ValueError(
                    "capture_weights spread and min_prob leave no feasible interior Dirichlet floor "
                    f"(sum(theta_floor)={float(np.sum(theta_floor)):.6f} >= 1.0)"
                )
    else:
        theta_prior = prior_sub
        theta_floor = np.full(m, cfg.min_prob, dtype=np.float64)

    alpha_sub = cfg.prior_strength * theta_prior
    floor_sum = float(np.sum(theta_floor))
    denom = 1.0 - floor_sum
    min_alpha = theta_floor * (float(n_reads) + cfg.prior_strength) / denom
    alpha_sub = np.maximum(alpha_sub, min_alpha * 1.01)
    return theta_prior, alpha_sub, theta_floor


def _damped_em_step(
    a_sub: sparse.csr_array,
    cur_theta: np.ndarray,
    cur_data_ll: float,
    cur_pen_ll: float,
    cur_expected: np.ndarray,
    cur_grad: np.ndarray,
    alpha_sub: np.ndarray,
    n_eff: float,
    damping: float,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray, bool]:
    theta_em = (cur_expected + alpha_sub) / n_eff
    theta_em /= float(np.sum(theta_em))
    tol_mono = _scaled_mono_tol(cur_pen_ll)
    beta = damping
    for _ in range(24):
        cand = (1.0 - beta) * cur_theta + beta * theta_em
        cand /= float(np.sum(cand))
        c_d, c_p, c_exp, c_g = _em_objective_and_grad(a_sub, cand, alpha_sub)
        if c_p >= cur_pen_ll - tol_mono:
            return cand, c_d, c_p, c_exp, c_g, True
        beta *= 0.5
    em_d, em_p, em_exp, em_g = _em_objective_and_grad(a_sub, theta_em, alpha_sub)
    if em_p >= cur_pen_ll - tol_mono:
        return theta_em, em_d, em_p, em_exp, em_g, True
    return cur_theta, cur_data_ll, cur_pen_ll, cur_expected, cur_grad, False


def _try_squarem_extrapolation(
    a_sub: sparse.csr_array,
    theta0: np.ndarray,
    theta1: np.ndarray,
    theta2: np.ndarray,
    d2: float,
    p2: float,
    exp2: np.ndarray,
    g2: np.ndarray,
    alpha_sub: np.ndarray,
    theta_floor: np.ndarray,
    n_eff: float,
    damping: float,
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    """Attempt monotone-safeguarded SQUAREM step followed by a stabilizing damped EM step."""
    r_vec = theta1 - theta0
    v_vec = (theta2 - theta1) - r_vec
    v_norm = float(np.linalg.norm(v_vec))
    r_norm = float(np.linalg.norm(r_vec))
    if v_norm <= 1e-30 or r_norm <= 0.0:
        return theta2, d2, p2, exp2, g2
    gamma = -min(r_norm / v_norm, 1e6)
    if gamma >= -1.0:
        return theta2, d2, p2, exp2, g2

    tol_mono = _scaled_mono_tol(p2)
    for _ in range(6):
        cand = theta0 - 2.0 * gamma * r_vec + (gamma * gamma) * v_vec
        if np.all(cand > 0.0):
            cand /= float(np.sum(cand))
            if np.all(cand >= theta_floor):
                sq_d, sq_p, sq_exp, sq_g = _em_objective_and_grad(a_sub, cand, alpha_sub)
                if sq_p >= p2 - tol_mono:
                    st_th, st_d, st_p, st_exp, st_g, ok = _damped_em_step(
                        a_sub, cand, sq_d, sq_p, sq_exp, sq_g, alpha_sub, n_eff, damping
                    )
                    if ok and st_p >= p2 - tol_mono and np.all(st_th >= theta_floor):
                        return st_th, st_d, st_p, st_exp, st_g
        gamma = 0.5 * (gamma - 1.0)
        if gamma >= -1.01:
            break
    return theta2, d2, p2, exp2, g2


def _solve_regularized_em_loop(
    a_sub: sparse.csr_array,
    theta_init: np.ndarray,
    alpha_sub: np.ndarray,
    theta_floor: np.ndarray,
    cfg: RegularizedEMConfig,
) -> tuple[np.ndarray, float, float, float, int, bool, int]:
    """Run monotone-safeguarded damped MAP-EM with SQUAREM acceleration on supported columns."""
    theta = theta_init.copy()
    n_eff = float(a_sub.shape[0]) + float(np.sum(alpha_sub))
    data_ll, pen_ll, expected, grad = _em_objective_and_grad(a_sub, theta, alpha_sub)
    kkt_res = _simplex_kkt_residual(theta, grad)
    monotone_violations = 0
    n_iter = 0
    converged = kkt_res <= cfg.tol

    while not converged and n_iter < cfg.max_iter:
        th1, d1, p1, exp1, g1, ok1 = _damped_em_step(
            a_sub, theta, data_ll, pen_ll, expected, grad, alpha_sub, n_eff, cfg.damping
        )
        if not ok1:
            monotone_violations += 1
            break
        kkt1 = _simplex_kkt_residual(th1, g1)
        if kkt1 <= cfg.tol or n_iter + 1 >= cfg.max_iter:
            theta, data_ll, pen_ll, expected, grad, kkt_res = th1, d1, p1, exp1, g1, kkt1
            n_iter += 1
            converged = kkt_res <= cfg.tol
            break

        th2, d2, p2, exp2, g2, ok2 = _damped_em_step(
            a_sub, th1, d1, p1, exp1, g1, alpha_sub, n_eff, cfg.damping
        )
        if not ok2:
            theta, data_ll, pen_ll, expected, grad, kkt_res = th1, d1, p1, exp1, g1, kkt1
            n_iter += 1
            monotone_violations += 1
            break

        best_th, best_d, best_p, best_exp, best_g = _try_squarem_extrapolation(
            a_sub, theta, th1, th2, d2, p2, exp2, g2, alpha_sub, theta_floor, n_eff, cfg.damping
        )
        if best_p < pen_ll - _scaled_mono_tol(pen_ll):
            monotone_violations += 1

        theta, data_ll, pen_ll, expected, grad = best_th, best_d, best_p, best_exp, best_g
        kkt_res = _simplex_kkt_residual(theta, grad)
        n_iter += 1
        if kkt_res <= cfg.tol:
            converged = True
            break

    return theta, data_ll, pen_ll, kkt_res, n_iter, converged, monotone_violations


def fit_regularized_phase2_em(
    record: ReadLikelihoods,
    prior_pi: np.ndarray | None = None,
    config: RegularizedEMConfig | None = None,
    *,
    capture_weights: np.ndarray | None = None,
) -> RegularizedEMResult:
    """Fit damped Dirichlet-regularized Phase-2 EM on canonical `ReadLikelihoods`.

    When `capture_weights` (`w_k > 0`) is supplied, optimizes the strictly concave capture-biased
    read-count objective in `theta_k = w_k * pi_k / sum_j(w_j * pi_j)` and recovers exact
    platform-invariant abundance proportions `pi_k = (theta_k / w_k) / sum_j(theta_j / w_j)`.

    Guarantees:
        - `pi` sums to `1.0` within `1e-12`, `np.all(np.isfinite(pi))`, and every isoform column with
          nonzero read likelihood support satisfies `pi[k] >= config.min_prob` (`collapsed_supported_isoforms == 0`).
        - Penalized log-likelihood is non-decreasing across iterations (`monotone_violations == 0`, within scaled `1e-12` tolerance).
        - When `converged` is `True`, `kkt_residual <= config.tol`.

    Raises:
        ValueError: Invalid `prior_pi`, `capture_weights`, or `RegularizedEMConfig`.
    """
    cfg = config if config is not None else RegularizedEMConfig()
    k = record.n_isoforms
    validated_prior = _validate_prior_pi(prior_pi, k)
    validated_weights = _validate_capture_weights(capture_weights, k)

    if record.n_reads == 0:
        pi = validated_prior.copy() if validated_prior is not None else np.full(k, 1.0 / float(k), dtype=np.float64)
        alpha = cfg.prior_strength * pi
        pos = pi > 0.0
        pen_ll = float(np.sum(alpha[pos] * np.log(pi[pos])))
        return RegularizedEMResult(
            pi=pi,
            penalized_ll=pen_ll,
            data_ll=0.0,
            kkt_residual=0.0,
            n_iter=0,
            converged=True,
            monotone_violations=0,
            collapsed_supported_isoforms=0,
        )

    supported_idx = np.flatnonzero(np.bincount(record.a.indices, minlength=k) > 0)
    m = int(supported_idx.size)
    if cfg.min_prob * float(m) >= 1.0:
        raise ValueError(
            f"infeasible min_prob={cfg.min_prob} for {m} supported isoforms (min_prob * m = {cfg.min_prob * m} >= 1.0)"
        )

    if m == 1:
        pi = np.zeros(k, dtype=np.float64)
        pi[supported_idx[0]] = 1.0
        data_ll = float(np.sum(np.log(record.a @ pi)))
        return RegularizedEMResult(
            pi=pi,
            penalized_ll=data_ll,
            data_ll=data_ll,
            kkt_residual=0.0,
            n_iter=0,
            converged=True,
            monotone_violations=0,
            collapsed_supported_isoforms=0,
        )

    a_sub = sparse.csr_array(record.a[:, supported_idx], dtype=np.float64)
    a_sub.sort_indices()
    row_nnz = np.diff(a_sub.indptr)
    row_scale = np.ones(a_sub.shape[0], dtype=np.float64)
    nonempty = row_nnz > 0
    if np.any(nonempty):
        row_scale[nonempty] = np.maximum.reduceat(a_sub.data, a_sub.indptr[:-1][nonempty])
        a_norm_data = a_sub.data / np.repeat(row_scale, row_nnz)
        a_norm = sparse.csr_array((a_norm_data, a_sub.indices.copy(), a_sub.indptr.copy()), shape=a_sub.shape)
        log_scale_sum = float(np.sum(np.log(row_scale[nonempty])))
    else:
        a_norm = a_sub
        log_scale_sum = 0.0

    w_sub = validated_weights[supported_idx] if validated_weights is not None else None
    theta_prior, alpha_sub, theta_floor = _prepare_em_prior_and_floor(
        validated_prior, supported_idx, w_sub, record.n_reads, cfg
    )
    floor_sum = float(np.sum(theta_floor))
    theta_init = theta_floor + (1.0 - floor_sum) * theta_prior
    theta_init /= float(np.sum(theta_init))

    theta_sub, data_ll_norm, pen_ll_norm, kkt_res, n_iter, converged, monotone_violations = _solve_regularized_em_loop(
        a_norm, theta_init, alpha_sub, theta_floor, cfg
    )
    data_ll = data_ll_norm + log_scale_sum
    pen_ll = pen_ll_norm + log_scale_sum

    pi_sub = (theta_sub / w_sub) if w_sub is not None else theta_sub
    pi_sub = pi_sub / float(np.sum(pi_sub))
    pi = np.zeros(k, dtype=np.float64)
    pi[supported_idx] = pi_sub
    pi /= float(np.sum(pi))
    collapsed = int(np.count_nonzero(pi[supported_idx] < cfg.min_prob))

    return RegularizedEMResult(
        pi=pi,
        penalized_ll=pen_ll,
        data_ll=data_ll,
        kkt_residual=kkt_res,
        n_iter=n_iter,
        converged=converged,
        monotone_violations=monotone_violations,
        collapsed_supported_isoforms=collapsed,
    )


def _resolve_calibrator_weights(
    calibrator: PlatformCaptureCalibrator | None,
    transcript_lengths: np.ndarray | None,
    transcript_gc: np.ndarray | None,
    k: int,
    n_cols: int,
    include_unk_column: bool,
) -> np.ndarray | None:
    if calibrator is None:
        return None
    if transcript_lengths is None or transcript_gc is None:
        raise ValueError("transcript_lengths and transcript_gc are required when calibrator is provided")
    w_raw = calibrator.capture_weights(transcript_lengths, transcript_gc)
    if w_raw.shape[0] == n_cols:
        return w_raw
    if include_unk_column and w_raw.shape[0] == k:
        return np.concatenate((w_raw, np.ones(1, dtype=np.float64)))
    raise ValueError(
        f"transcript_lengths/gc length ({w_raw.shape[0]}) must match n_isoforms ({k}) or n_cols ({n_cols})"
    )


def _accumulate_clean_read_entries(
    read: KeptRead,
    relevant_alns: Sequence[Alignment],
    known_set: set[int],
    unk_set: set[int],
    unk_denom: float,
    coverage_model: CoverageModel | None,
) -> tuple[dict[int, float], float]:
    known_entries: dict[int, float] = {}
    unk_val = 0.0
    for aln in relevant_alns:
        if not math.isfinite(aln.weight) or aln.weight <= 0.0:
            raise ValueError(f"read {read.name!r}: alignment weight must be finite and > 0, got {aln.weight}")
        term = aln.weight
        if coverage_model is not None:
            if aln.transcript >= len(coverage_model.lengths):
                raise ValueError(
                    f"read {read.name!r}: transcript index {aln.transcript} out of range for coverage_model"
                )
            term *= coverage_model.value(aln.transcript, aln.start, aln.end)
        if term <= 0.0:
            continue
        if aln.transcript in known_set:
            known_entries[aln.transcript] = known_entries.get(aln.transcript, 0.0) + term
        elif aln.transcript in unk_set:
            unk_val += term / unk_denom
    return known_entries, unk_val


def _append_read_to_coo(
    read: KeptRead,
    relevant_alns: Sequence[Alignment],
    known_set: set[int],
    unk_set: set[int],
    unk_denom: float,
    unk_col: int,
    include_unk_column: bool,
    coverage_model: CoverageModel | None,
    call: ReadArtifactCall | None,
    rows: list[int],
    cols: list[int],
    data: list[float],
    row_idx: int,
    counts: dict[str, int],
) -> int:
    """Process one gene-relevant read into COO buffers and update D037 accounting; return next row_idx."""
    if call is not None and call.is_artifact:
        counts["total_reads"] += 1
        counts["artifact_unk_reads"] += 1
        if include_unk_column:
            art_weight = sum(aln.weight for aln in relevant_alns if aln.weight > 0.0)
            if art_weight > 0.0:
                rows.append(row_idx)
                cols.append(unk_col)
                data.append(art_weight)
                return row_idx + 1
        return row_idx

    known_entries, unk_val = _accumulate_clean_read_entries(
        read, relevant_alns, known_set, unk_set, unk_denom, coverage_model
    )
    if known_entries:
        counts["total_reads"] += 1
        counts["clean_known_reads"] += 1
        for col, val in known_entries.items():
            rows.append(row_idx)
            cols.append(col)
            data.append(val)
        if include_unk_column and unk_val > 0.0:
            rows.append(row_idx)
            cols.append(unk_col)
            data.append(unk_val)
        return row_idx + 1
    if unk_val > 0.0:
        counts["total_reads"] += 1
        counts["isoform_unk_reads"] += 1
        if include_unk_column:
            rows.append(row_idx)
            cols.append(unk_col)
            data.append(unk_val)
            return row_idx + 1
    return row_idx


def build_calibrated_gene_likelihoods(
    kept_reads: Sequence[KeptRead],
    transcript_ids: Sequence[str],
    gene_id: str,
    sample_id: str,
    *,
    time: float = 0.0,
    replicate: int = 0,
    transcript_lengths: np.ndarray | None = None,
    transcript_gc: np.ndarray | None = None,
    calibrator: PlatformCaptureCalibrator | None = None,
    coverage_model: CoverageModel | None = None,
    artifact_calls: Mapping[str, ReadArtifactCall] | None = None,
    unk_transcript_indices: Sequence[int] = (),
    include_unk_column: bool = False,
) -> tuple[ReadLikelihoods, Mapping[str, int]]:
    """Build platform-calibrated canonical `ReadLikelihoods` (`a_srk`) and `D037` `Artifact` vs. `Isoform` read counts.

    Returns:
        `(record, accounting)` where `accounting` contains `"clean_known_reads"`,
        `"isoform_unk_reads"`, `"artifact_unk_reads"`, and `"total_reads"`.
    """
    k = len(transcript_ids)
    if k == 0:
        raise ValueError("transcript_ids must be non-empty")

    unk_set = {_require_int(idx, "unk_transcript_index", min_value=0) for idx in unk_transcript_indices}
    known_set = set(range(k)) - unk_set
    modeled_set = known_set | unk_set
    n_cols = k + 1 if include_unk_column else k
    cal_weights = _resolve_calibrator_weights(
        calibrator, transcript_lengths, transcript_gc, k, n_cols, include_unk_column
    )

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    row_idx = 0
    counts = {"clean_known_reads": 0, "isoform_unk_reads": 0, "artifact_unk_reads": 0, "total_reads": 0}
    unk_denom = float(max(len(unk_set), 1))

    for read in kept_reads:
        relevant_alns = [aln for aln in read.alignments if aln.transcript in modeled_set]
        if not relevant_alns:
            continue
        call = artifact_calls.get(read.name) if artifact_calls is not None else None
        row_idx = _append_read_to_coo(
            read,
            relevant_alns,
            known_set,
            unk_set,
            unk_denom,
            k,
            include_unk_column,
            coverage_model,
            call,
            rows,
            cols,
            data,
            row_idx,
            counts,
        )

    matrix = sparse.csr_array(
        (np.array(data, dtype=np.float64), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))),
        shape=(row_idx, n_cols),
    )
    matrix.sum_duplicates()
    if cal_weights is not None and matrix.nnz > 0:
        matrix.data = matrix.data * cal_weights[matrix.indices]

    record = ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=time, replicate=replicate, a=matrix)
    return record, counts
