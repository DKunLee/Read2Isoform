"""Public interface stub for `read2iso.stage2.encode_perturb` (`M14.5-T1`, `D037`/`D038`/`D042`).

Scales Stage 2-C perturbation supervision beyond 100 RBP knockdowns across:
  1. ENCODE Portal `GRCh38` RBP shRNA/CRISPR RNA-seq transcript quantification `.tsv` files
     with matched isogenic non-targeting controls (`0` BAM/FASTQ downloads).
  2. Persisted local `Longcell` Jurkat (`main.zip`) per-RBP pseudobulk isoform tables (`0` downloads).

Enforces strict multi-axis split disjointness (`HepG2` `train`/`val` with disjoint RBPs,
`K562` held-out cell line + held-out MoA targets `TARDBP`/`SF3B4`/`SRRM4`/`FMR1`/`SRSF1`
in `test`), `D037` gene/chromosome isolation (`chr8`/`chr9`/`chr18` + `20` `M02` reporting genes),
train-only gene panel selection, and control-bound `anchor_logits` (`bind_control_anchors`)
preventing any treated-count leakage into baseline anchor inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage2.data import Stage2Dataset
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

ENCODE_CORPUS_SCHEMA_VERSION: int
DEFAULT_HELD_OUT_TEST_CELL_LINES: frozenset[str]
DEFAULT_HELD_OUT_TEST_RBPS: frozenset[str]
DEFAULT_HELD_OUT_VAL_RBPS: frozenset[str]
RBP_MOA_FAMILY_MAP: Mapping[str, str]


@dataclass(frozen=True)
class EncodeQuantFileSpec:
    """Metadata for one ENCODE `GRCh38` transcript quantification `.tsv` file."""

    accession: str
    experiment_accession: str
    biological_replicate: int
    href: str
    md5sum: str | None
    assembly: str
    output_type: str


@dataclass(frozen=True)
class EncodeExperimentRecord:
    """Normalized ENCODE shRNA/CRISPR RBP perturbation or matched control experiment."""

    experiment_accession: str
    target_rbp: str
    biosample: str
    assay_title: str
    lab: str
    control_experiment_accessions: tuple[str, ...]
    quant_files: tuple[EncodeQuantFileSpec, ...]
    is_control: bool


@dataclass(frozen=True)
class MultiAxisSplitPolicy:
    """Strict multi-axis split policy preventing RBP, cell-line, and `D037` leakage across splits.

    Invariants:
        - `allow_training_on_eval_only_outputs` MUST be `False`.
        - `test_rbps` and `val_rbps` MUST be strictly disjoint (after `normalize_rbp_symbol`).
        - `min_train_rbps >= 1` and `min_val_rbps >= 1`.
    """

    test_cell_lines: frozenset[str] = ...
    test_rbps: frozenset[str] = ...
    val_rbps: frozenset[str] = ...
    min_train_rbps: int = ...
    min_val_rbps: int = ...
    allow_training_on_eval_only_outputs: bool = ...


@dataclass(frozen=True)
class MultiAxisSplitAuditReport:
    """Auditable verification report proving zero RBP, cell-line, and `D037` gene leakage."""

    passed: bool
    train_rbps: tuple[str, ...]
    val_rbps: tuple[str, ...]
    test_rbps: tuple[str, ...]
    train_cell_lines: tuple[str, ...]
    val_cell_lines: tuple[str, ...]
    test_cell_lines: tuple[str, ...]
    overlapping_rbps: tuple[str, ...]
    leaked_cell_lines: tuple[str, ...]
    d037_leaked_genes: tuple[str, ...]
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class EncodeCorpusBuildConfig:
    """Hyperparameters governing gene panel selection and `Stage2Dataset` construction.

    Invariants:
        - `max_genes >= 1`, `min_transcripts_per_gene >= 2`,
          `max_transcripts_per_gene >= min_transcripts_per_gene`.
        - `min_total_count_per_gene > 0.0`, `0.0 <= min_abs_delta_psi_for_panel <= 1.0`.
        - `min_reads_per_gene >= 1`, `cis_in_dim >= 1`, `iso_in_dim >= 1`, `unk_in_dim >= 1`.
    """

    max_genes: int = ...
    min_transcripts_per_gene: int = ...
    max_transcripts_per_gene: int = ...
    min_total_count_per_gene: float = ...
    min_abs_delta_psi_for_panel: float = ...
    max_reads_per_gene: int | None = ...
    min_reads_per_gene: int = ...
    cis_in_dim: int = ...
    iso_in_dim: int = ...
    unk_in_dim: int = ...
    bind_control_anchors: bool = ...
    seed: int = ...


@dataclass(frozen=True)
class LongcellDemuxSummary:
    """Audit summary emitted by `demux_longcell_zip` on persisted local `Longcell` archives."""

    zip_path: str
    n_files_parsed: int
    n_samples: int
    n_contrasts: int
    perturbations: tuple[str, ...]
    cell_contexts: tuple[str, ...]
    d037_filtered_genes: int
    skipped_heldout_rbps: tuple[str, ...]


@dataclass(frozen=True)
class EncodeCorpusManifest:
    """Cryptographically hashed manifest for a built `Stage 2-C` ENCODE + `Longcell` corpus."""

    schema_version: int
    built_utc: str
    split_audit: MultiAxisSplitAuditReport
    selected_gene_ids: tuple[str, ...]
    train_experiment_count: int
    val_experiment_count: int
    test_experiment_count: int
    train_sample_count: int
    train_contrast_count: int
    val_sample_count: int
    val_contrast_count: int
    test_sample_count: int
    test_contrast_count: int
    longcell_summary: LongcellDemuxSummary | None
    corpus_sha256: str


def normalize_rbp_symbol(raw: str) -> str:
    """Normalize an RBP target label (e.g. `'TARDBP-human'`, `'sf3b4_kd'`) to canonical uppercase `'TARDBP'`."""
    ...


def infer_rbp_moa_family(rbp_symbol: str, *, is_control: bool = ...) -> str:
    """Deterministically map a normalized RBP symbol (or control) to its biological MoA family."""
    ...


def assign_experiment_split(
    experiment: EncodeExperimentRecord,
    policy: MultiAxisSplitPolicy,
) -> SplitRole:
    """Deterministically route an `EncodeExperimentRecord` to `'train'`, `'val'`, or `'test'`.

    Precedence (strictly anti-leakage):
        1. `biosample` in `policy.test_cell_lines` -> `'test'`.
        2. Non-control `normalize_rbp_symbol(target_rbp)` in `policy.test_rbps` -> `'test'`.
        3. Non-control `normalize_rbp_symbol(target_rbp)` in `policy.val_rbps` -> `'val'`.
        4. Otherwise -> `'train'`.
    """
    ...


def audit_multi_axis_disjointness(
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    test_dataset: Stage2Dataset,
    *,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
) -> MultiAxisSplitAuditReport:
    """Audit zero RBP overlap, zero `test_cell_lines` in `train`/`val`, and zero `D037` gene leakage."""
    ...


def parse_encode_search_payload(
    payload: Mapping[str, object],
    *,
    allowed_biosamples: frozenset[str] = ...,
) -> tuple[EncodeExperimentRecord, ...]:
    """Parse an ENCODE Portal `/search/?type=Experiment&format=json` payload into normalized records.

    Filters strictly to `GRCh38` transcript quantification `.tsv` files and excludes revoked/archived files.
    """
    ...


def fetch_encode_rbp_experiments(
    *,
    biosamples: Sequence[str] = ...,
    assay_titles: Sequence[str] = ...,
    limit: int = ...,
    timeout_seconds: float = ...,
    fetch_json_fn: Callable[[str], Mapping[str, object]] | None = None,
) -> tuple[EncodeExperimentRecord, ...]:
    """Query ENCODE Portal REST API for released RBP KD experiments and matched controls.

    Supports dependency injection via `fetch_json_fn` for deterministic offline testing.
    """
    ...


def parse_rsem_transcript_quant_tsv(
    tsv_path: str | Path,
    *,
    min_expected_count: float = ...,
    strip_version_suffix: bool = ...,
) -> dict[str, dict[str, float]]:
    """Parse an ENCODE RSEM/kallisto transcript quantification `.tsv` (plain or `.gz`) into `gene -> {tx: count}`."""
    ...


def select_train_splicing_gene_panel(
    train_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    control_sample_ids: frozenset[str],
    split_guard: Stage2SplitGuard,
    config: EncodeCorpusBuildConfig | None = None,
) -> tuple[str, ...]:
    """Select the top `D037`-clean multi-isoform gene panel strictly from `train` counts.

    Ranks genes deterministically by observed treated-vs-control isoform proportion shift
    (`max |Delta PSI|`) and expression support across `train` samples only (never accessing
    `val` or `test` counts).
    """
    ...


def bind_control_anchors(dataset: Stage2Dataset) -> Stage2Dataset:
    """Bind every treated sample's `anchor_logits` to its matched within-platform control's `anchor_logits`.

    Guarantees:
        - Every `(treated, control)` pair in the returned `Stage2Dataset.contrast_pairs` satisfies
          `np.allclose(pair.treated.anchor_logits, pair.control.anchor_logits, atol=1e-12, rtol=0.0)`.
        - Control samples retain their original control-computed `anchor_logits` unchanged.
        - Eliminates treated-count leakage into baseline `anchor_logits` inputs.
    """
    ...


def build_encode_stage2_dataset(
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    *,
    selected_gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    cohort_id: str = ...,
    platform: PlatformType = ...,
    config: EncodeCorpusBuildConfig | None = None,
) -> Stage2Dataset:
    """Assemble a `D037`-audited `Stage2Dataset` over a fixed gene panel with deterministic transcript ordering.

    Applies `bind_control_anchors` automatically whenever `config.bind_control_anchors` is `True`.
    """
    ...


def demux_longcell_zip(
    zip_path: str | Path,
    *,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
    allowed_roles: frozenset[SplitRole] = ...,
    mode: SplitGuardMode = ...,
    cohort_id: str = ...,
    platform: PlatformType = ...,
    config: EncodeCorpusBuildConfig | None = None,
) -> tuple[Stage2Dataset, LongcellDemuxSummary]:
    """Demultiplex persisted `Longcell` Jurkat (`main.zip`) isoform perturbation tables into a `Stage2Dataset`.

    Enforces `Stage2SplitGuard` (`D037` genes dropped) and excludes any RBP perturbation belonging to
    `policy.test_rbps` or `policy.val_rbps` when loading into `'train'`, applying `bind_control_anchors`
    when enabled in `config`.
    """
    ...
