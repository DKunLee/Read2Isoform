"""Lazy public API for `read2iso.stage4` (`M16` `Stage 4-A` Kinetics & Cross-Context Calibration, `D037`/`D038`/`D045`/`D047`/`D048`).

Uses PEP 562 module-level `__getattr__` and `__dir__` so submodules (`kinetics_data`,
`synthesis_decay`, `amplitude`, `eval_gs4a`) can be imported independently while exposing
the full typed surface declared in `src/read2iso/stage4/__init__.pyi`.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULE_EXPORTS: dict[str, tuple[str, ...]] = {
    "read2iso.stage4.amplitude": (
        "AMPLITUDE_SWAP_TOL",
        "ORACLE_DIAGNOSTIC_MARKER",
        "AmplitudeContrastRecord",
        "AmplitudeSplitMetrics",
        "AmplitudeSwapAuditReport",
        "ControlOnlyAmplitudeCalibrator",
        "ControlOnlyAmplitudeConfig",
        "ControlOnlyGeneStats",
        "OracleAmplitudeDiagnostic",
        "audit_amplitude_swap_equivariance",
        "compute_control_only_stats",
        "compute_oracle_amplitude_diagnostic",
        "evaluate_amplitude_predictions",
    ),
    "read2iso.stage4.eval_gs4a": (
        "GATE_GS4A_SCHEMA_VERSION",
        "GateGS4AConfig",
        "GateGS4AReport",
        "KineticsGovernanceAudit",
        "SingleTouchGuardError",
        "build_stage4a_unresolved_dimensions",
        "evaluate_gate_gs4a",
        "gate_gs4a_report_to_dict",
        "write_single_touch_gs4a_report",
    ),
    "read2iso.stage4.kinetics_data": (
        "CHRONOS_PENTA_SEQ_LEN",
        "CHRONOS_TRIA_SEQ_LEN",
        "CORE_EXOSOME_DECAY_RBPS",
        "CORE_NMD_RBPS",
        "D037_CONFIRMATION_CHROMS",
        "GSE268768_PROVENANCE_LABEL",
        "NANONASC_CONDITION_NAMES",
        "NANONASC_PULSE_HOURS",
        "NMD_EXOSOME_RBPS",
        "STAGE4_BUNDLE_SCHEMA_VERSION",
        "VAL_CHROM_SPLIT",
        "ChronosDataset",
        "ChronosUtrRecord",
        "GencodeTranscriptStructure",
        "NanoNascDataset",
        "NanoNascIsoformPairRecord",
        "NanoNascTranscriptRecord",
        "Stage4KineticsBundle",
        "Stage4RawPaths",
        "build_stage4_kinetics_bundle",
        "extract_kmer_motif_features",
        "load_chronos_penta_5utr",
        "load_chronos_tria_3utr",
        "load_d037_reporting_genes",
        "load_gse268768_k562_actd",
        "load_nanonasc_pairwise_contrasts",
        "load_nanonasc_transcripts",
        "load_stage4_kinetics_bundle",
        "parse_gencode_transcript_structures",
        "save_stage4_kinetics_bundle",
    ),
    "read2iso.stage4.synthesis_decay": (
        "ChronosCnnConfig",
        "ChronosEvalSummary",
        "ChronosPositionalCNN",
        "Eq3AnalyticalParams",
        "KineticEvalSummary",
        "NmdDirectionEvalSummary",
        "NmdExosomeConfig",
        "NmdExosomeDecayHead",
        "PlausiblePathAuditReport",
        "ResidualKineticConfig",
        "ResidualKineticMLP",
        "Stage4KineticModel",
        "audit_plausible_intermediate_paths",
        "encode_utr_one_hot_positional",
        "eq3_trajectory",
        "fit_eval_chronos_utr_models",
        "fit_eval_nanonasc_kinetics",
        "fit_predict_nmd_exosome_direction",
        "invert_4su_ntr_steady_state",
    ),
}

_LAZY_EXPORTS: dict[str, str] = {
    symbol: module_name
    for module_name, symbols in _SUBMODULE_EXPORTS.items()
    for symbol in symbols
}

__all__ = [
    "AMPLITUDE_SWAP_TOL",
    "CHRONOS_PENTA_SEQ_LEN",
    "CHRONOS_TRIA_SEQ_LEN",
    "CORE_EXOSOME_DECAY_RBPS",
    "CORE_NMD_RBPS",
    "D037_CONFIRMATION_CHROMS",
    "GATE_GS4A_SCHEMA_VERSION",
    "GSE268768_PROVENANCE_LABEL",
    "NANONASC_CONDITION_NAMES",
    "NANONASC_PULSE_HOURS",
    "NMD_EXOSOME_RBPS",
    "ORACLE_DIAGNOSTIC_MARKER",
    "STAGE4_BUNDLE_SCHEMA_VERSION",
    "VAL_CHROM_SPLIT",
    "AmplitudeContrastRecord",
    "AmplitudeSplitMetrics",
    "AmplitudeSwapAuditReport",
    "ChronosCnnConfig",
    "ChronosDataset",
    "ChronosEvalSummary",
    "ChronosPositionalCNN",
    "ChronosUtrRecord",
    "ControlOnlyAmplitudeCalibrator",
    "ControlOnlyAmplitudeConfig",
    "ControlOnlyGeneStats",
    "Eq3AnalyticalParams",
    "GateGS4AConfig",
    "GateGS4AReport",
    "GencodeTranscriptStructure",
    "KineticEvalSummary",
    "KineticsGovernanceAudit",
    "NanoNascDataset",
    "NanoNascIsoformPairRecord",
    "NanoNascTranscriptRecord",
    "NmdDirectionEvalSummary",
    "NmdExosomeConfig",
    "NmdExosomeDecayHead",
    "OracleAmplitudeDiagnostic",
    "PlausiblePathAuditReport",
    "ResidualKineticConfig",
    "ResidualKineticMLP",
    "SingleTouchGuardError",
    "Stage4KineticModel",
    "Stage4KineticsBundle",
    "Stage4RawPaths",
    "audit_amplitude_swap_equivariance",
    "audit_plausible_intermediate_paths",
    "build_stage4_kinetics_bundle",
    "build_stage4a_unresolved_dimensions",
    "compute_control_only_stats",
    "compute_oracle_amplitude_diagnostic",
    "encode_utr_one_hot_positional",
    "eq3_trajectory",
    "evaluate_amplitude_predictions",
    "evaluate_gate_gs4a",
    "extract_kmer_motif_features",
    "fit_eval_chronos_utr_models",
    "fit_eval_nanonasc_kinetics",
    "fit_predict_nmd_exosome_direction",
    "gate_gs4a_report_to_dict",
    "invert_4su_ntr_steady_state",
    "load_chronos_penta_5utr",
    "load_chronos_tria_3utr",
    "load_d037_reporting_genes",
    "load_gse268768_k562_actd",
    "load_nanonasc_pairwise_contrasts",
    "load_nanonasc_transcripts",
    "load_stage4_kinetics_bundle",
    "parse_gencode_transcript_structures",
    "save_stage4_kinetics_bundle",
    "write_single_touch_gs4a_report",
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(module_name)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
