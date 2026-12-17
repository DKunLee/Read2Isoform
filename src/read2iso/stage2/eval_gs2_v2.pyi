"""Public interface stub for `read2iso.stage2.eval_gs2_v2` (`M14.6-T3`, `D037`/`D045`/`D046`).

Upgraded `D045` `Gate G-S2 v2` single-touch evaluation harness composing canonical
`read2iso.stage2.eval_gs2.evaluate_gate_gs2` (`4/4` sub-gates on `> 200` identifiable genes,
cryptographic `SingleTouchTestReceipt`, strictly eval-only `AlphaGenome Atlas` AVI) with:
  1. Explicit **3-Regime Breakdown** (`Transport` [`K562` overlapping RBPs], `Unseen_p`
     [`TARDBP`/`SF3B4` MoA or seen-context unseen RBPs], `Zero_shot_c` [`76` disjoint `K562`
     RBPs + `Schubert`]) reporting both JSD recovery and exact **Systema `Pearson Delta_pert`**
     (where `Perturbed Mean == 0.0000` identically).
  2. **`Zo1IsoOperator` vs. `IsoGemmaCisTransV2` Residual Lift Audit** (paired gene-bootstrap CI
     proving genuine neural residual lift over pure retrieval).
  3. **5-Fold Cross-Fit + PAVA Isotonic Selective-Prediction Reliability Curves** (`AUROC`,
     `Spearman rho`, top-50%/25% retention, alongside single-feature `||pred_res||`).
  4. **Goodarzi In-World Causal-Chain Audit** (`A -> B -> C -> D`) and explicit
     **`unresolved_dimensions` / mapped-uncertainty table**.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import Stage2Dataset
from read2iso.stage2.eval_gs2 import (
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    GateGS2Report,
    GateStatus,
    PairedBootstrapCI,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.retrieval_v2 import DonorRetrievalFeatures
from read2iso.stage3.eval_gs3 import (
    CausalChainAuditReport as CausalChainAudit,
)
from read2iso.stage3.eval_gs3 import (
    UnresolvedDimensionEntry as UnresolvedDimensionRow,
)
from read2iso.stage3.feedback import SelectivePredictionCurve

GATE_GS2_V2_SCHEMA_VERSION: int
RegimeLabel = Literal["Transport", "Unseen_p", "Zero_shot_c"]


@dataclass(frozen=True)
class RegimeSplitMetrics:
    """Quantitative perturbation evaluation for one `D045` generalization regime."""

    regime: RegimeLabel
    n_contrasts: int
    n_genes: int
    n_perturbations: int
    mean_jsd: float
    meanshift_jsd: float
    rhaister_jsd: float
    zo1_jsd: float | None
    normalized_recovery_vs_meanshift: float
    normalized_recovery_vs_rhaister: float
    systema_pearson_delta_pert: float
    perturbed_mean_systema_pearson: float
    zo1_systema_pearson: float | None


@dataclass(frozen=True)
class RetrievalLiftAudit:
    """Paired comparison proving residual lift of `IsoGemmaCisTransV2` over pure `Zo1IsoOperator`."""

    primary_model_name: str
    zo1_model_name: str
    n_genes: int
    primary_contrast_jsd: float
    zo1_contrast_jsd: float
    jsd_lift_over_zo1: float
    primary_systema_pearson: float
    zo1_systema_pearson: float
    systema_lift_over_zo1: float
    paired_jsd_ci: PairedBootstrapCI
    status: GateStatus


@dataclass(frozen=True)
class GateGS2V2Report:
    """Complete, `R03`-honest `M14.6` `Gate G-S2 v2` single-touch report (`D037`/`D045`)."""

    schema_version: int
    overall_status: GateStatus
    identifiable_gene_count: int
    min_identifiable_genes_required: int
    identifiable_power_status: GateStatus
    canonical_gs2_report: GateGS2Report
    regime_metrics: Mapping[RegimeLabel, RegimeSplitMetrics]
    retrieval_lift_audit: RetrievalLiftAudit | None
    selective_prediction: SelectivePredictionCurve | None
    causal_chain_audit: CausalChainAudit | None
    unresolved_dimensions: tuple[UnresolvedDimensionRow, ...]
    transport_included: bool
    include_nuisance_at_eval: bool
    report_sha256: str
    notes: tuple[str, ...]


def classify_contrast_regime(
    *,
    cell_context: str,
    perturbation_id: str,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
) -> RegimeLabel:
    """Classify `(cell_context, perturbation_id)` into `Transport`, `Unseen_p`, or `Zero_shot_c`."""
    ...


def compute_regime_split_metrics(
    dataset: Stage2Dataset,
    *,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    meanshift_predictions: Mapping[tuple[str, str], BaselinePrediction],
    rhaister_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
    transport_dataset: Stage2Dataset | None = None,
    transport_primary_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_meanshift_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_rhaister_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_zo1_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
) -> dict[RegimeLabel, RegimeSplitMetrics]:
    """Compute exact 3-regime JSD, recovery, and Systema `Pearson Delta_pert` (`Perturbed Mean == 0.0`)."""
    ...


def compute_retrieval_lift_audit(
    dataset: Stage2Dataset,
    *,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_predictions: Mapping[tuple[str, str], BaselinePrediction],
    primary_model_name: str,
    zo1_model_name: str = ...,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> RetrievalLiftAudit:
    """Compute paired gene-bootstrap CI and Systema lift of `primary_predictions` over `zo1_predictions`."""
    ...


def build_default_stage2d_unresolved_dimensions(
    *,
    identifiable_gene_count: int,
    transport_n_contrasts: int,
    long_read_n_contrasts: int,
    selective_auroc: float | None,
) -> tuple[UnresolvedDimensionRow, ...]:
    """Construct the explicit `D045` mapped-uncertainty / `unresolved_dimensions` table for `M14.6`."""
    ...


def evaluate_gate_gs2_v2(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
    split_name: str = ...,
    zo1_model_name: str | None = None,
    donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None = None,
    val_dataset: Stage2Dataset | None = None,
    val_primary_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    val_donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None = None,
    transport_dataset: Stage2Dataset | None = None,
    transport_predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None = None,
    alphagenome_records: Sequence[AlphaGenomeEvalRecord] = ...,
    cryptic_exon_loci: Sequence[CrypticExonLocusSpec] = ...,
    causal_chain_audit: CausalChainAudit | None = None,
    min_identifiable_genes: int = ...,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> GateGS2V2Report:
    """Execute single-touch `Gate G-S2 v2` evaluation (`D037`/`D045`) and return an `R03`-honest report.

    Rules:
        - Refuses `confirmation_locked` or `train` samples (`D037`).
        - Enforces `include_nuisance_at_eval == False` unconditionally.
        - `overall_status == "PASS"` requires canonical `Gate G-S2` `4/4` `PASS` AND
          `identifiable_gene_count >= min_identifiable_genes` (default `200`).
    """
    ...


def serialize_gate_gs2_v2_report(report: GateGS2V2Report) -> dict[str, object]:
    """Convert `GateGS2V2Report` into a deterministic JSON-serializable dictionary."""
    ...
