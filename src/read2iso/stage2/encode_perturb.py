"""Stage 2-C ENCODE `GRCh38` RBP KD ingestion, multi-axis split audit, and `Longcell` zip demux (`M14.5-T1`, `D037`/`D038`/`D042`).

Scales Stage 2-C perturbation supervision beyond 100 RBP knockdowns across ENCODE Portal `GRCh38`
RBP shRNA/CRISPR transcript quantification `.tsv` files (`0` BAM/FASTQ downloads) and persisted
local `Longcell` Jurkat (`main.zip`) per-RBP pseudobulk isoform tables (`0` downloads), enforcing
strict multi-axis split disjointness, `D037` isolation, train-only gene panel selection, and
control-bound `anchor_logits` (`bind_control_anchors`).
"""

from __future__ import annotations

import gzip
import io
import json
import math
import re
import struct
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TextIO, get_args

import numpy as np

from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2.data import (
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    Stage2Dataset,
    build_within_platform_contrasts,
    compute_kappa_weight,
)
from read2iso.stage2.features import (
    _build_default_site_and_isoform_features,
    _compute_anchor_logits_from_likelihoods,
    _counts_to_diagonal_likelihoods,
    _is_unk_transcript,
)
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

ENCODE_CORPUS_SCHEMA_VERSION: int = 1
DEFAULT_HELD_OUT_TEST_CELL_LINES: frozenset[str] = frozenset({"K562"})
DEFAULT_HELD_OUT_TEST_RBPS: frozenset[str] = frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"})
DEFAULT_HELD_OUT_VAL_RBPS: frozenset[str] = frozenset(
    {
        "HNRNPC", "PTBP1", "RBFOX2", "U2AF2", "SF3B1", "PRPF8", "SRSF3", "SRSF7",
        "TIA1", "QKI", "HNRNPA1", "HNRNPK", "HNRNPM", "HNRNPU", "MATR3", "KHSRP",
        "TRA2A", "RBM22", "U2AF1", "SFPQ", "NONO", "EFTUD2", "BUD13", "AQR",
    }
)

_MOA_FAMILY_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SR_splicing_activator", ("SRSF1", "SRSF2", "SRSF3", "SRSF4", "SRSF5", "SRSF6", "SRSF7", "SRSF9", "SRSF10", "SRSF11", "TRA2A", "TRA2B")),
    ("SRRM_microexon_regulator", ("SRRM1", "SRRM2", "SRRM3", "SRRM4")),
    ("HNRNP_repressor", (
        "HNRNPA0", "HNRNPA1", "HNRNPA2B1", "HNRNPC", "HNRNPD", "HNRNPDL", "HNRNPF", "HNRNPH1", "HNRNPK",
        "HNRNPL", "HNRNPLL", "HNRNPM", "HNRNPQ", "HNRNPR", "HNRNPU", "HNRNPUL1", "PTBP1", "PTBP2",
    )),
    ("core_spliceosome", (
        "U2AF1", "U2AF2", "SF3A1", "SF3A3", "SF3B1", "SF3B3", "SF3B4", "SF1", "PRPF4", "PRPF6", "PRPF8",
        "PRPF19", "PRPF31", "EFTUD2", "SNRNP70", "SNRNP200", "SNRPA", "SNRPA1", "SNRPB", "SNRPC", "SNRPD1",
        "SNRPD2", "SNRPD3", "SNRPE", "AQR", "BUD13", "CWC15", "CWC22", "CWC27", "RBM22", "CDC40", "CDC5L",
        "PLRG1", "XAB2", "U2SURP", "CHERP", "PUF60", "SMNDC1", "BUB3",
    )),
    ("cryptic_exon_repressor", ("TARDBP", "MATR3", "FUS", "TAF15", "EWSR1")),
    ("DBHS_splicing_regulator", ("SFPQ", "NONO", "PSPC1")),
    ("TIA_U_rich_regulator", ("TIA1", "TIAL1")),
    ("RBFOX_splicing_regulator", ("RBFOX1", "RBFOX2", "RBFOX3")),
    ("MBNL_splicing_regulator", ("MBNL1", "MBNL2")),
    ("CELF_splicing_regulator", ("CELF1", "CELF2")),
    ("NOVA_splicing_regulator", ("NOVA1", "NOVA2")),
    ("ESRP_splicing_regulator", ("ESRP1", "ESRP2")),
    ("ELAVL_RBP", ("ELAVL1", "ELAVL2", "ELAVL3", "ELAVL4")),
    ("KH_domain_RBP", ("PCBP1", "PCBP2", "QKI", "KHSRP", "KHDRBS1")),
    ("FMR1_RNA_binding", ("FMR1", "FXR1", "FXR2")),
    ("RBM_splicing_regulator", ("RBM4", "RBM5", "RBM10", "RBM15", "RBM17", "RBM20", "RBM25", "RBM39", "RBMX")),
    ("RNA_helicase_EJC_NMD", (
        "DDX3X", "DDX5", "DDX6", "DDX17", "DDX24", "DDX39B", "DHX9", "DHX15", "DHX30", "EIF4A3", "UPF1", "UPF2", "UPF3B", "MAGOH", "RBM8A",
    )),
    ("cleavage_polyadenylation", ("CPSF1", "CPSF2", "CPSF3", "CPSF6", "CPSF7", "CSTF2", "CSTF2T", "NUDT21", "FIP1L1", "PABPN1", "SYMPK")),
    ("RNA_modification_editing", ("ADAR", "ADARB1", "METTL3", "METTL14", "YTHDC1", "YTHDF1", "YTHDF2")),
    ("RNA_decay_exosome", ("EXOSC5", "EXOSC10", "DIS3", "XRN2", "ZFC3H1", "ZC3H14")),
)
RBP_MOA_FAMILY_MAP: Mapping[str, str] = MappingProxyType({sym: fam for fam, syms in _MOA_FAMILY_GROUPS for sym in syms})
_MOA_PREFIX_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("SRSF", "TRA2"), "SR_splicing_activator"), (("SRRM",), "SRRM_microexon_regulator"),
    (("HNRNP", "PTBP"), "HNRNP_repressor"), (("SF3", "PRPF", "SNRP", "U2AF", "CWC"), "core_spliceosome"),
    (("RBFOX",), "RBFOX_splicing_regulator"), (("MBNL",), "MBNL_splicing_regulator"), (("CELF",), "CELF_splicing_regulator"),
    (("DDX", "DHX", "UPF"), "RNA_helicase_EJC_NMD"), (("RBM",), "RBM_splicing_regulator"),
    (("CPSF", "CSTF"), "cleavage_polyadenylation"), (("EXOSC",), "RNA_decay_exosome"),
)

_VALID_PLATFORMS: frozenset[str] = frozenset(get_args(PlatformType))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RBP_PREFIX_RE = re.compile(r"^(?:3XFLAG|FLAG|EGFP|GFP|HA|MYC|V5)[_-]+(?=[A-Z0-9])")
_RBP_SUFFIX_RE = re.compile(
    r"[\s_-]+(?:HUMAN|MOUSE|HOMO[\s_-]+SAPIENS|KD|KO|OE|SHRNA|SIRNA|CRISPR|CRISPRI|CRISPRKO|KNOCKDOWN|KNOCKOUT|DEPLETION)$"
)
_ENCODE_ID_PATH_RE = re.compile(r"^/[a-zA-Z0-9_-]+/([^/]+)/?$")
_ENCODE_SEARCH_BASE_URL: str = "https://www.encodeproject.org/search/"
_ENCODE_SEARCH_FIELDS: tuple[str, ...] = (
    "accession", "status", "target.label", "target.name", "biosample_ontology.term_name", "biosample_summary",
    "assay_title", "lab.title", "possible_controls", "control_type", "files.accession", "files.assembly",
    "files.file_type", "files.file_format", "files.output_type", "files.status", "files.href", "files.md5sum", "files.biological_replicates",
)
_CONTROL_TOKENS_LOWER: frozenset[str] = frozenset(
    {
        "control", "ctrl", "nontarget", "non_targeting", "non-targeting",
        "non-specific target control", "non_specific_target_control", "nt", "wt", "dmso", "scrambled", "fmr1_rescue", "empty",
    }
)
_PERT_COLUMN_ALIASES: tuple[str, ...] = (
    "perturbation_id", "perturbation", "group", "target", "rbp", "rbp_target",
    "guide", "guide_id", "grna", "sgrna", "condition", "sample_group",
)
_GENE_COLUMN_ALIASES: tuple[str, ...] = ("gene_id", "gene", "ensembl_gene_id")
_TX_COLUMN_ALIASES: tuple[str, ...] = ("transcript_id", "isoform", "isoform_id", "transcript")
_COUNT_COLUMN_ALIASES: tuple[str, ...] = ("exprs", "count", "counts", "read_count", "num_reads", "expression", "umi", "expected_count")

__all__ = [
    "DEFAULT_HELD_OUT_TEST_CELL_LINES", "DEFAULT_HELD_OUT_TEST_RBPS", "DEFAULT_HELD_OUT_VAL_RBPS",
    "ENCODE_CORPUS_SCHEMA_VERSION", "RBP_MOA_FAMILY_MAP",
    "EncodeCorpusBuildConfig", "EncodeCorpusManifest", "EncodeExperimentRecord", "EncodeQuantFileSpec",
    "LongcellDemuxSummary", "MultiAxisSplitAuditReport", "MultiAxisSplitPolicy",
    "assign_experiment_split", "audit_multi_axis_disjointness", "bind_control_anchors", "build_encode_stage2_dataset",
    "demux_longcell_zip", "fetch_encode_rbp_experiments", "infer_rbp_moa_family", "normalize_rbp_symbol",
    "parse_encode_search_payload", "parse_rsem_transcript_quant_tsv", "select_train_splicing_gene_panel",
]


def _set_attrs(obj: object, **kwargs: object) -> None:
    for attr, val in kwargs.items():
        object.__setattr__(obj, attr, val)


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_float(value: object, name: str, *, min_value: float | None = None, min_exclusive: bool = False, max_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and ((min_exclusive and out <= min_value) or (not min_exclusive and out < min_value)):
        raise ValueError(f"{name} must be {'>' if min_exclusive else '>='} {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_platform(value: object, name: str) -> PlatformType:
    if not isinstance(value, str) or value not in _VALID_PLATFORMS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PLATFORMS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _normalize_chromosome(chrom: str) -> str:
    cleaned = _require_non_empty_str(chrom, "chromosome")
    body = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    if not body:
        raise ValueError(f"Invalid chromosome name: {chrom!r}")
    return f"chr{body.lower()}"


def _coerce_str_tuple(raw: object, name: str) -> tuple[str, ...]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"{name} must be a sequence of strings, got {type(raw).__name__}")
    return tuple(_require_non_empty_str(item, f"{name}[{idx}]") for idx, item in enumerate(raw))


def _open_text_maybe_gz(path: Path) -> TextIO:
    with path.open("rb") as fh:
        is_gz = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, mode="rt", encoding="utf-8") if is_gz else path.open(mode="r", encoding="utf-8")


def _extract_encode_accession(raw: object) -> str:
    if isinstance(raw, Mapping):
        acc = raw.get("accession")
        if isinstance(acc, str) and acc.strip():
            return acc.strip()
        raw = raw.get("@id")
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    match = _ENCODE_ID_PATH_RE.match(cleaned)
    return match.group(1).strip() if match is not None else cleaned


def normalize_rbp_symbol(raw: str) -> str:
    """Normalize an RBP target label (e.g. `'TARDBP-human'`, `'sf3b4_kd'`) to canonical uppercase `'TARDBP'`."""
    cleaned = _require_non_empty_str(raw, "raw")
    match = _ENCODE_ID_PATH_RE.match(cleaned)
    if match is not None:
        cleaned = match.group(1).strip()
    token = cleaned.upper()
    prefix_stripped = _RBP_PREFIX_RE.sub("", token)
    if prefix_stripped:
        token = prefix_stripped
    while True:
        updated = _RBP_SUFFIX_RE.sub("", token).strip()
        if not updated or updated == token:
            break
        token = updated
    if not token:
        raise ValueError(f"Normalized RBP symbol is empty for input {raw!r}")
    return token


def _is_control_label(raw: str) -> bool:
    low = raw.strip().lower()
    if low in _CONTROL_TOKENS_LOWER or any(tok in low for tok in ("non-targeting", "non_targeting", "non-specific", "nontarget")):
        return True
    return low.startswith("control") or low.endswith(("_control", "-control"))


def infer_rbp_moa_family(rbp_symbol: str, *, is_control: bool = False) -> str:
    """Deterministically map a normalized RBP symbol (or control) to its biological MoA family."""
    if _require_bool(is_control, "is_control"):
        return "control"
    cleaned = _require_non_empty_str(rbp_symbol, "rbp_symbol")
    if _is_control_label(cleaned):
        return "control"
    norm = normalize_rbp_symbol(cleaned)
    if _is_control_label(norm):
        return "control"
    direct = RBP_MOA_FAMILY_MAP.get(norm)
    if direct is not None:
        return direct
    for prefixes, family in _MOA_PREFIX_RULES:
        if norm.startswith(prefixes):
            return family
    return "other_RBP"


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

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            accession=_require_non_empty_str(self.accession, "accession"),
            experiment_accession=_require_non_empty_str(self.experiment_accession, "experiment_accession"),
            biological_replicate=_require_int(self.biological_replicate, "biological_replicate", min_value=1),
            href=_require_non_empty_str(self.href, "href"),
            md5sum=None if self.md5sum is None else _require_non_empty_str(self.md5sum, "md5sum").lower(),
            assembly=_require_non_empty_str(self.assembly, "assembly"),
            output_type=_require_non_empty_str(self.output_type, "output_type"),
        )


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

    def __post_init__(self) -> None:
        if isinstance(self.quant_files, (str, bytes)) or not isinstance(self.quant_files, Sequence):
            raise ValueError("quant_files must be a sequence of EncodeQuantFileSpec")
        qfiles = tuple(self.quant_files)
        for idx, qf in enumerate(qfiles):
            if not isinstance(qf, EncodeQuantFileSpec):
                raise ValueError(f"quant_files[{idx}] must be EncodeQuantFileSpec, got {type(qf).__name__}")
        _set_attrs(
            self,
            experiment_accession=_require_non_empty_str(self.experiment_accession, "experiment_accession"),
            target_rbp=_require_non_empty_str(self.target_rbp, "target_rbp"),
            biosample=_require_non_empty_str(self.biosample, "biosample"),
            assay_title=_require_non_empty_str(self.assay_title, "assay_title"),
            lab=_require_non_empty_str(self.lab, "lab"),
            control_experiment_accessions=_coerce_str_tuple(self.control_experiment_accessions, "control_experiment_accessions"),
            quant_files=qfiles,
            is_control=_require_bool(self.is_control, "is_control"),
        )


@dataclass(frozen=True)
class MultiAxisSplitPolicy:
    """Strict multi-axis split policy preventing RBP, cell-line, and `D037` leakage across splits."""

    test_cell_lines: frozenset[str] = DEFAULT_HELD_OUT_TEST_CELL_LINES
    test_rbps: frozenset[str] = DEFAULT_HELD_OUT_TEST_RBPS
    val_rbps: frozenset[str] = DEFAULT_HELD_OUT_VAL_RBPS
    min_train_rbps: int = 1
    min_val_rbps: int = 1
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        allow_eval = _require_bool(self.allow_training_on_eval_only_outputs, "allow_training_on_eval_only_outputs")
        if allow_eval:
            raise ValueError("allow_training_on_eval_only_outputs=True is unconditionally prohibited (D037/D038)")
        for name, val in (("test_cell_lines", self.test_cell_lines), ("test_rbps", self.test_rbps), ("val_rbps", self.val_rbps)):
            if isinstance(val, (str, bytes)):
                raise ValueError(f"{name} must be a frozenset[str], not a bare string")
        norm_test = frozenset(normalize_rbp_symbol(r) for r in self.test_rbps)
        norm_val = frozenset(normalize_rbp_symbol(r) for r in self.val_rbps)
        overlap = sorted(norm_test & norm_val)
        if overlap:
            raise ValueError(f"test_rbps and val_rbps must be strictly disjoint after normalization; overlap={overlap}")
        _set_attrs(
            self,
            test_cell_lines=frozenset(_require_non_empty_str(c, "test_cell_lines item") for c in self.test_cell_lines),
            test_rbps=norm_test,
            val_rbps=norm_val,
            min_train_rbps=_require_int(self.min_train_rbps, "min_train_rbps", min_value=1),
            min_val_rbps=_require_int(self.min_val_rbps, "min_val_rbps", min_value=1),
            allow_training_on_eval_only_outputs=allow_eval,
        )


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "passed", _require_bool(self.passed, "passed"))
        for fname in (
            "train_rbps", "val_rbps", "test_rbps", "train_cell_lines", "val_cell_lines",
            "test_cell_lines", "overlapping_rbps", "leaked_cell_lines", "d037_leaked_genes", "reasons",
        ):
            object.__setattr__(self, fname, _coerce_str_tuple(getattr(self, fname), fname))


@dataclass(frozen=True)
class EncodeCorpusBuildConfig:
    """Hyperparameters governing gene panel selection and `Stage2Dataset` construction."""

    max_genes: int = 256
    min_transcripts_per_gene: int = 2
    max_transcripts_per_gene: int = 8
    min_total_count_per_gene: float = 20.0
    min_abs_delta_psi_for_panel: float = 0.05
    max_reads_per_gene: int | None = 128
    min_reads_per_gene: int = 8
    cis_in_dim: int = 16
    iso_in_dim: int = 8
    unk_in_dim: int = 8
    bind_control_anchors: bool = True
    seed: int = 1337

    def __post_init__(self) -> None:
        min_tx = _require_int(self.min_transcripts_per_gene, "min_transcripts_per_gene", min_value=2)
        min_r = _require_int(self.min_reads_per_gene, "min_reads_per_gene", min_value=1)
        max_r = None if self.max_reads_per_gene is None else _require_int(self.max_reads_per_gene, "max_reads_per_gene", min_value=1)
        if max_r is not None and max_r < min_r:
            raise ValueError(f"max_reads_per_gene ({max_r}) must be >= min_reads_per_gene ({min_r})")
        _set_attrs(
            self,
            max_genes=_require_int(self.max_genes, "max_genes", min_value=1),
            min_transcripts_per_gene=min_tx,
            max_transcripts_per_gene=_require_int(self.max_transcripts_per_gene, "max_transcripts_per_gene", min_value=min_tx),
            min_total_count_per_gene=_require_float(self.min_total_count_per_gene, "min_total_count_per_gene", min_value=0.0, min_exclusive=True),
            min_abs_delta_psi_for_panel=_require_float(self.min_abs_delta_psi_for_panel, "min_abs_delta_psi_for_panel", min_value=0.0, max_value=1.0),
            max_reads_per_gene=max_r,
            min_reads_per_gene=min_r,
            cis_in_dim=_require_int(self.cis_in_dim, "cis_in_dim", min_value=1),
            iso_in_dim=_require_int(self.iso_in_dim, "iso_in_dim", min_value=1),
            unk_in_dim=_require_int(self.unk_in_dim, "unk_in_dim", min_value=1),
            bind_control_anchors=_require_bool(self.bind_control_anchors, "bind_control_anchors"),
            seed=_require_int(self.seed, "seed"),
        )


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

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            zip_path=_require_non_empty_str(self.zip_path, "zip_path"),
            n_files_parsed=_require_int(self.n_files_parsed, "n_files_parsed", min_value=0),
            n_samples=_require_int(self.n_samples, "n_samples", min_value=0),
            n_contrasts=_require_int(self.n_contrasts, "n_contrasts", min_value=0),
            perturbations=_coerce_str_tuple(self.perturbations, "perturbations"),
            cell_contexts=_coerce_str_tuple(self.cell_contexts, "cell_contexts"),
            d037_filtered_genes=_require_int(self.d037_filtered_genes, "d037_filtered_genes", min_value=0),
            skipped_heldout_rbps=_coerce_str_tuple(self.skipped_heldout_rbps, "skipped_heldout_rbps"),
        )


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

    def __post_init__(self) -> None:
        if not isinstance(self.split_audit, MultiAxisSplitAuditReport):
            raise ValueError(f"split_audit must be MultiAxisSplitAuditReport, got {type(self.split_audit).__name__}")
        if self.longcell_summary is not None and not isinstance(self.longcell_summary, LongcellDemuxSummary):
            raise ValueError(f"longcell_summary must be LongcellDemuxSummary or None, got {type(self.longcell_summary).__name__}")
        sha = _require_non_empty_str(self.corpus_sha256, "corpus_sha256").lower()
        if _SHA256_RE.match(sha) is None:
            raise ValueError(f"corpus_sha256 must be a 64-character lowercase hex digest, got {sha!r}")
        for attr in (
            "train_experiment_count", "val_experiment_count", "test_experiment_count",
            "train_sample_count", "train_contrast_count", "val_sample_count",
            "val_contrast_count", "test_sample_count", "test_contrast_count",
        ):
            object.__setattr__(self, attr, _require_int(getattr(self, attr), attr, min_value=0))
        _set_attrs(
            self,
            schema_version=_require_int(self.schema_version, "schema_version", min_value=1),
            built_utc=_require_non_empty_str(self.built_utc, "built_utc"),
            selected_gene_ids=_coerce_str_tuple(self.selected_gene_ids, "selected_gene_ids"),
            corpus_sha256=sha,
        )


def assign_experiment_split(experiment: EncodeExperimentRecord, policy: MultiAxisSplitPolicy) -> SplitRole:
    """Deterministically route an `EncodeExperimentRecord` to `'train'`, `'val'`, or `'test'`."""
    if not isinstance(experiment, EncodeExperimentRecord) or not isinstance(policy, MultiAxisSplitPolicy):
        raise ValueError("experiment must be EncodeExperimentRecord and policy must be MultiAxisSplitPolicy")
    if experiment.biosample.strip().lower() in {c.strip().lower() for c in policy.test_cell_lines}:
        return "test"
    if not experiment.is_control:
        norm_rbp = normalize_rbp_symbol(experiment.target_rbp)
        if norm_rbp in policy.test_rbps:
            return "test"
        if norm_rbp in policy.val_rbps:
            return "val"
    return "train"


def _extract_split_rbps_and_cells(dataset: Stage2Dataset, name: str) -> tuple[set[str], tuple[str, ...]]:
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"{name} must be Stage2Dataset, got {type(dataset).__name__}")
    return {normalize_rbp_symbol(s.perturbation_id) for s in dataset.samples if not s.is_control}, tuple(sorted({s.cell_context for s in dataset.samples}))


def _collect_rbp_overlap_reasons(
    train_rbps: set[str], val_rbps: set[str], test_rbps: set[str], policy: MultiAxisSplitPolicy
) -> tuple[tuple[str, ...], list[str]]:
    checks = (
        ("train/val RBP overlap detected", train_rbps & val_rbps),
        ("train/test RBP overlap detected", train_rbps & test_rbps),
        ("val/test RBP overlap detected", val_rbps & test_rbps),
        ("policy test_rbps leaked into train", train_rbps & policy.test_rbps),
        ("policy val_rbps leaked into train", train_rbps & policy.val_rbps),
        ("policy test_rbps leaked into val", val_rbps & policy.test_rbps),
    )
    all_overlaps: set[str] = set()
    reasons: list[str] = []
    for label, found in checks:
        if found:
            all_overlaps.update(found)
            reasons.append(f"{label}: {sorted(found)}")
    return tuple(sorted(all_overlaps)), reasons


def audit_multi_axis_disjointness(
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    test_dataset: Stage2Dataset,
    *,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
) -> MultiAxisSplitAuditReport:
    """Audit zero RBP overlap, zero `test_cell_lines` in `train`/`val`, and zero `D037` gene leakage."""
    if not isinstance(split_guard, Stage2SplitGuard) or not isinstance(policy, MultiAxisSplitPolicy):
        raise ValueError("split_guard must be Stage2SplitGuard and policy must be MultiAxisSplitPolicy")
    train_rbps, train_cells = _extract_split_rbps_and_cells(train_dataset, "train_dataset")
    val_rbps, val_cells = _extract_split_rbps_and_cells(val_dataset, "val_dataset")
    test_rbps, test_cells = _extract_split_rbps_and_cells(test_dataset, "test_dataset")

    overlapping_rbps, reasons = _collect_rbp_overlap_reasons(train_rbps, val_rbps, test_rbps, policy)
    test_cells_lower = {c.strip().lower() for c in policy.test_cell_lines}
    leaked_cells = tuple(sorted({c for c in (*train_cells, *val_cells) if c.strip().lower() in test_cells_lower}))
    if leaked_cells:
        reasons.append(f"held-out test_cell_lines leaked into train/val: {list(leaked_cells)}")
    d037_leaked = split_guard.audit_gene_ids_clean([s.gene_id for ds in (train_dataset, val_dataset, test_dataset) for s in ds.samples])
    if d037_leaked:
        reasons.append(f"D037-locked genes detected across datasets: {list(d037_leaked[:10])}")
    if len(train_rbps) < policy.min_train_rbps:
        reasons.append(f"train distinct RBP count ({len(train_rbps)}) < min_train_rbps ({policy.min_train_rbps})")
    if len(val_rbps) < policy.min_val_rbps:
        reasons.append(f"val distinct RBP count ({len(val_rbps)}) < min_val_rbps ({policy.min_val_rbps})")

    return MultiAxisSplitAuditReport(
        passed=len(reasons) == 0,
        train_rbps=tuple(sorted(train_rbps)), val_rbps=tuple(sorted(val_rbps)), test_rbps=tuple(sorted(test_rbps)),
        train_cell_lines=train_cells, val_cell_lines=val_cells, test_cell_lines=test_cells,
        overlapping_rbps=overlapping_rbps, leaked_cell_lines=leaked_cells, d037_leaked_genes=d037_leaked, reasons=tuple(reasons),
    )


def _extract_encode_biosample(item: Mapping[str, object]) -> str:
    bio_ont = item.get("biosample_ontology")
    if isinstance(bio_ont, Mapping) and isinstance(bio_ont.get("term_name"), str) and str(bio_ont["term_name"]).strip():
        return str(bio_ont["term_name"]).strip()
    if isinstance(bio_ont, str) and bio_ont.strip():
        return bio_ont.strip()
    for key in ("biosample", "biosample_summary"):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _extract_encode_lab(item: Mapping[str, object]) -> str:
    lab = item.get("lab")
    if isinstance(lab, Mapping):
        for key in ("title", "name", "@id"):
            val = lab.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(lab, str) and lab.strip():
        return lab.strip()
    return "ENCODE"


def _extract_encode_target_and_control(item: Mapping[str, object]) -> tuple[str, bool]:
    raw_target = item.get("target")
    target_str = ""
    if isinstance(raw_target, Mapping):
        target_str = next((val.strip() for k in ("label", "name", "title", "@id") if isinstance((val := raw_target.get(k)), str) and val.strip()), "")
    elif isinstance(raw_target, str) and raw_target.strip():
        target_str = raw_target.strip()
    explicit_ctrl, control_type = item.get("is_control"), item.get("control_type")
    if isinstance(explicit_ctrl, bool):
        is_ctrl = explicit_ctrl
    elif isinstance(control_type, str) and control_type.strip():
        is_ctrl = True
    else:
        is_ctrl = (not target_str) or _is_control_label(target_str)
    return ("CONTROL", True) if is_ctrl else (normalize_rbp_symbol(target_str), False)


def _extract_encode_control_accessions(item: Mapping[str, object]) -> tuple[str, ...]:
    accs: set[str] = set()
    for key in ("possible_controls", "control_experiments"):
        raw = item.get(key)
        entries = (raw,) if isinstance(raw, (str, bytes)) else (raw if isinstance(raw, Sequence) else ())
        accs.update(acc for entry in entries if (acc := _extract_encode_accession(entry)))
    return tuple(sorted(accs))


def _extract_bio_replicate(fobj: Mapping[str, object]) -> int:
    raw_reps = fobj.get("biological_replicates")
    if isinstance(raw_reps, Sequence) and not isinstance(raw_reps, (str, bytes)) and raw_reps:
        first_rep = raw_reps[0]
        if isinstance(first_rep, int) and not isinstance(first_rep, bool) and first_rep >= 1:
            return first_rep
    raw_rep = fobj.get("biological_replicate")
    return raw_rep if (isinstance(raw_rep, int) and not isinstance(raw_rep, bool) and raw_rep >= 1) else 1


def _parse_single_encode_quant_file(exp_acc: str, fobj: object) -> EncodeQuantFileSpec | None:
    if not isinstance(fobj, Mapping):
        return None
    status, assembly = fobj.get("status"), fobj.get("assembly")
    file_type, output_type = fobj.get("file_type") or fobj.get("file_format"), fobj.get("output_type")
    if not (
        isinstance(status, str) and status.strip().lower() == "released"
        and isinstance(assembly, str) and assembly.strip().upper() == "GRCH38"
        and isinstance(file_type, str) and file_type.strip().lower() == "tsv"
        and isinstance(output_type, str) and output_type.strip().lower() == "transcript quantifications"
    ):
        return None
    file_acc = _extract_encode_accession(fobj)
    if not file_acc:
        return None
    raw_href, raw_md5 = fobj.get("href"), fobj.get("md5sum")
    href = raw_href.strip() if isinstance(raw_href, str) and raw_href.strip() else f"/files/{file_acc}/@@download/{file_acc}.tsv"
    md5sum = raw_md5.strip().lower() if isinstance(raw_md5, str) and raw_md5.strip() else None
    return EncodeQuantFileSpec(file_acc, exp_acc, _extract_bio_replicate(fobj), href, md5sum, "GRCh38", "transcript quantifications")


def _parse_encode_quant_files(exp_acc: str, raw_files: object) -> tuple[EncodeQuantFileSpec, ...]:
    if not isinstance(raw_files, Sequence) or isinstance(raw_files, (str, bytes)):
        return ()
    by_acc: dict[str, EncodeQuantFileSpec] = {}
    for fobj in raw_files:
        spec = _parse_single_encode_quant_file(exp_acc, fobj)
        if spec is not None and spec.accession not in by_acc:
            by_acc[spec.accession] = spec
    return tuple(sorted(by_acc.values(), key=lambda s: (s.biological_replicate, s.accession)))


def _parse_single_encode_experiment(entry: object, allowed_lower: frozenset[str]) -> EncodeExperimentRecord | None:
    if not isinstance(entry, Mapping):
        return None
    status = entry.get("status")
    if status is not None and (not isinstance(status, str) or status.strip().lower() != "released"):
        return None
    exp_acc, biosample = _extract_encode_accession(entry), _extract_encode_biosample(entry)
    if not exp_acc or not biosample or biosample.lower() not in allowed_lower:
        return None
    quant_files = _parse_encode_quant_files(exp_acc, entry.get("files"))
    if not quant_files:
        return None
    target_rbp, is_ctrl = _extract_encode_target_and_control(entry)
    raw_assay = entry.get("assay_title") or entry.get("assay_term_name") or "shRNA RNA-seq"
    assay_title = raw_assay.strip() if isinstance(raw_assay, str) and raw_assay.strip() else "shRNA RNA-seq"
    return EncodeExperimentRecord(
        exp_acc, target_rbp, biosample, assay_title, _extract_encode_lab(entry),
        _extract_encode_control_accessions(entry), quant_files, is_ctrl,
    )


def parse_encode_search_payload(
    payload: Mapping[str, object],
    *,
    allowed_biosamples: frozenset[str] = frozenset({"HepG2", "K562"}),
) -> tuple[EncodeExperimentRecord, ...]:
    """Parse an ENCODE Portal `/search/?type=Experiment&format=json` payload into normalized records."""
    if not isinstance(payload, Mapping):
        raise ValueError(f"payload must be a Mapping, got {type(payload).__name__}")
    if isinstance(allowed_biosamples, (str, bytes)):
        raise ValueError("allowed_biosamples must be a frozenset[str], not a bare string")
    allowed_lower = frozenset(_require_non_empty_str(b, "allowed_biosamples item").lower() for b in allowed_biosamples)
    graph = payload.get("@graph")
    if not isinstance(graph, Sequence) or isinstance(graph, (str, bytes)):
        raise ValueError("ENCODE search payload must contain a '@graph' sequence")
    by_accession: dict[str, EncodeExperimentRecord] = {}
    for entry in graph:
        rec = _parse_single_encode_experiment(entry, allowed_lower)
        if rec is not None:
            by_accession[rec.experiment_accession] = rec
    return tuple(by_accession[acc] for acc in sorted(by_accession))


def _default_encode_fetch_json(url: str, *, timeout_seconds: float) -> Mapping[str, object]:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": f"read2iso-stage2-encode/{ENCODE_CORPUS_SCHEMA_VERSION}"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Expected JSON object from ENCODE Portal {url}, got {type(parsed).__name__}")
    return parsed


def _build_encode_search_url(*, biosamples: Sequence[str], assay_titles: Sequence[str], limit: int, accessions: Sequence[str] | None = None) -> str:
    params: list[tuple[str, str]] = [
        ("type", "Experiment"), ("status", "released"), ("files.assembly", "GRCh38"),
        ("files.output_type", "transcript quantifications"), ("files.file_type", "tsv"), ("format", "json"), ("limit", str(limit)),
    ]
    if accessions is not None:
        params.extend(("accession", acc) for acc in accessions)
    else:
        params.extend(("biosample_ontology.term_name", bio) for bio in biosamples)
        params.extend(("assay_title", assay) for assay in assay_titles)
    params.extend(("field", field_name) for field_name in _ENCODE_SEARCH_FIELDS)
    return f"{_ENCODE_SEARCH_BASE_URL}?{urllib.parse.urlencode(params)}"


def fetch_encode_rbp_experiments(
    *,
    biosamples: Sequence[str] = ("HepG2", "K562"),
    assay_titles: Sequence[str] = ("shRNA RNA-seq", "CRISPR RNA-seq"),
    limit: int = 500,
    timeout_seconds: float = 30.0,
    fetch_json_fn: Callable[[str], Mapping[str, object]] | None = None,
) -> tuple[EncodeExperimentRecord, ...]:
    """Query ENCODE Portal REST API for released RBP KD experiments and matched controls."""
    clean_biosamples, clean_assays = _coerce_str_tuple(biosamples, "biosamples"), _coerce_str_tuple(assay_titles, "assay_titles")
    if not clean_biosamples or not clean_assays:
        raise ValueError("biosamples and assay_titles must both be non-empty")
    clean_limit = _require_int(limit, "limit", min_value=1)
    clean_timeout = _require_float(timeout_seconds, "timeout_seconds", min_value=0.0, min_exclusive=True)
    fetcher: Callable[[str], Mapping[str, object]] = fetch_json_fn or (lambda url: _default_encode_fetch_json(url, timeout_seconds=clean_timeout))
    allowed_bio_set = frozenset(clean_biosamples)

    payload = fetcher(_build_encode_search_url(biosamples=clean_biosamples, assay_titles=clean_assays, limit=clean_limit))
    parsed_all = parse_encode_search_payload(payload, allowed_biosamples=allowed_bio_set)
    all_by_acc: dict[str, EncodeExperimentRecord] = {rec.experiment_accession: rec for rec in parsed_all}
    primary = parsed_all[:clean_limit]
    by_acc: dict[str, EncodeExperimentRecord] = {rec.experiment_accession: rec for rec in primary}

    needed_ctrls = {c for rec in primary for c in rec.control_experiment_accessions if c not in by_acc}
    for acc in list(needed_ctrls):
        if acc in all_by_acc:
            by_acc[acc] = all_by_acc[acc]
            needed_ctrls.discard(acc)

    missing_ctrls = sorted(needed_ctrls)
    for start in range(0, len(missing_ctrls), 50):
        chunk = missing_ctrls[start : start + 50]
        chunk_set = frozenset(chunk)
        ctrl_payload = fetcher(_build_encode_search_url(biosamples=clean_biosamples, assay_titles=clean_assays, limit=len(chunk), accessions=chunk))
        for ctrl_rec in parse_encode_search_payload(ctrl_payload, allowed_biosamples=allowed_bio_set):
            if ctrl_rec.experiment_accession in chunk_set:
                by_acc[ctrl_rec.experiment_accession] = ctrl_rec

    return tuple(by_acc[acc] for acc in sorted(by_acc))


def _find_column(header_map: Mapping[str, int], aliases: Sequence[str]) -> int | None:
    return next((header_map[name] for name in aliases if name in header_map), None)


def _parse_non_negative_float(raw: str, field_name: str) -> float:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"na", "nan", "null", "none", "."}:
        raise ValueError(f"Missing or non-numeric value for {field_name}: {raw!r}")
    val = float(cleaned)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0.0, got {raw!r}")
    return val


def _resolve_rsem_columns(header_line: str, path: Path) -> tuple[str, int, int | None, int, int]:
    delimiter = "\t" if "\t" in header_line else ","
    raw_headers = [h.strip().strip('"') for h in header_line.split(delimiter)]
    header_map = {h.lower(): idx for idx, h in enumerate(raw_headers) if h}
    idx_tx = _find_column(header_map, ("transcript_id", "target_id", "isoform_id", "isoform", "transcript"))
    idx_gene = _find_column(header_map, _GENE_COLUMN_ALIASES)
    idx_val = _find_column(header_map, ("expected_count", "est_counts", "count", "counts", "numreads", "num_reads", "tpm"))
    if idx_tx is None or idx_val is None:
        raise ValueError(f"Unsupported RSEM/kallisto TSV schema in {path}: headers={raw_headers!r}")
    return delimiter, idx_tx, idx_gene, idx_val, max(idx_tx, idx_val, idx_gene if idx_gene is not None else 0) + 1


_KALLISTO_SPIKEIN_PREFIXES: tuple[str, ...] = (
    "ERCC-",
    "ERCC_",
    "GSPIKEIN_",
    "PHIX",
    "SIRV",
)


def _extract_rsem_gene_tx(
    fields: list[str],
    idx_tx: int,
    idx_gene: int | None,
    line_no: int,
    path: Path,
) -> tuple[str, str] | None:
    raw_tx = _require_non_empty_str(fields[idx_tx], f"transcript_id at line {line_no}")
    if idx_gene is not None:
        return _require_non_empty_str(fields[idx_gene], f"gene_id at line {line_no}"), raw_tx
    parts = raw_tx.split("|")
    if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
        return parts[1].strip(), parts[0].strip()
    if raw_tx.upper().startswith(_KALLISTO_SPIKEIN_PREFIXES):
        return None
    raise ValueError(f"Missing gene_id column and non-pipe-delimited target_id {raw_tx!r} at line {line_no} in {path}")


def parse_rsem_transcript_quant_tsv(
    tsv_path: str | Path,
    *,
    min_expected_count: float = 0.0,
    strip_version_suffix: bool = False,
) -> dict[str, dict[str, float]]:
    """Parse an ENCODE RSEM/kallisto transcript quantification `.tsv` (plain or `.gz`) into `gene -> {tx: count}`."""
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Transcript quantification TSV not found: {path}")
    min_cnt = _require_float(min_expected_count, "min_expected_count", min_value=0.0)
    strip_ver = _require_bool(strip_version_suffix, "strip_version_suffix")

    raw_counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    with _open_text_maybe_gz(path) as fh:
        header_line = next((line.rstrip("\r\n") for line in fh if line.strip() and not line.lstrip().startswith("#")), "")
        if not header_line:
            raise ValueError(f"Empty transcript quantification TSV: {path}")
        delimiter, idx_tx, idx_gene, idx_val, min_cols = _resolve_rsem_columns(header_line, path)
        for line_no, raw_line in enumerate(fh, start=2):
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            fields = [f.strip().strip('"') for f in raw_line.rstrip("\r\n").split(delimiter)]
            if len(fields) < min_cols:
                raise ValueError(f"Malformed row at line {line_no} in {path}: expected >= {min_cols} columns")
            val = _parse_non_negative_float(fields[idx_val], f"count at line {line_no}")
            if val < min_cnt:
                continue
            extracted = _extract_rsem_gene_tx(fields, idx_tx, idx_gene, line_no, path)
            if extracted is None:
                continue
            gene_id, tx_id = extracted
            if strip_ver:
                gene_id, tx_id = strip_ensembl_version(gene_id), strip_ensembl_version(tx_id)
            raw_counts[gene_id][tx_id] += val
    return {gid: {tx: float(raw_counts[gid][tx]) for tx in sorted(raw_counts[gid])} for gid in sorted(raw_counts)}


def _collect_gene_psi_vectors(
    sample_ids: Sequence[str],
    train_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    gid: str,
    selected_txs: Sequence[str],
    min_total: float,
) -> tuple[list[np.ndarray], list[float]]:
    psis: list[np.ndarray] = []
    totals: list[float] = []
    for sid in sample_ids:
        tx_map = train_gene_counts[sid].get(gid)
        if not tx_map:
            continue
        vec = np.array([float(tx_map.get(tx, 0.0)) for tx in selected_txs], dtype=np.float64)
        tot = float(np.sum(vec))
        if tot >= min_total:
            psis.append(vec / tot)
            totals.append(tot)
    return psis, totals


def _score_train_panel_gene(
    gid: str,
    sample_ids: Sequence[str],
    ctrl_samples: Sequence[str],
    treated_samples: Sequence[str],
    train_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    cfg: EncodeCorpusBuildConfig,
) -> tuple[float, float, str] | None:
    tx_totals: dict[str, float] = defaultdict(float)
    for sid in sample_ids:
        tx_map = train_gene_counts[sid].get(gid)
        if tx_map:
            for tx_id, raw_cnt in tx_map.items():
                tx_totals[tx_id] += _require_float(raw_cnt, f"train_gene_counts[{sid!r}][{gid!r}][{tx_id!r}]", min_value=0.0)
    expressed_txs = [tx for tx, tot in tx_totals.items() if tot > 0.0]
    if len(expressed_txs) < cfg.min_transcripts_per_gene:
        return None
    expressed_txs.sort(key=lambda tx: (-tx_totals[tx], tx))
    selected_txs = sorted(expressed_txs[: cfg.max_transcripts_per_gene])
    ctrl_psis, ctrl_totals = _collect_gene_psi_vectors(ctrl_samples, train_gene_counts, gid, selected_txs, cfg.min_total_count_per_gene)
    treat_psis, treat_totals = _collect_gene_psi_vectors(treated_samples, train_gene_counts, gid, selected_txs, cfg.min_total_count_per_gene)
    if not ctrl_psis or not treat_psis:
        return None
    ctrl_mean_psi = np.mean(ctrl_psis, axis=0)
    max_abs_dpsi = max(float(np.max(np.abs(psi - ctrl_mean_psi))) for psi in treat_psis)
    if max_abs_dpsi < cfg.min_abs_delta_psi_for_panel:
        return None
    return (-round(max_abs_dpsi, 12), -round(float(np.mean([*ctrl_totals, *treat_totals])), 12), gid)


def select_train_splicing_gene_panel(
    train_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    control_sample_ids: frozenset[str],
    split_guard: Stage2SplitGuard,
    config: EncodeCorpusBuildConfig | None = None,
) -> tuple[str, ...]:
    """Select the top `D037`-clean multi-isoform gene panel strictly from `train` counts."""
    if not isinstance(train_gene_counts, Mapping):
        raise ValueError(f"train_gene_counts must be a Mapping, got {type(train_gene_counts).__name__}")
    if isinstance(control_sample_ids, (str, bytes)):
        raise ValueError("control_sample_ids must be a frozenset[str], not a bare string")
    ctrl_id_set = frozenset(_require_non_empty_str(c, "control_sample_ids item") for c in control_sample_ids)
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    cfg = config if config is not None else EncodeCorpusBuildConfig()
    if not isinstance(cfg, EncodeCorpusBuildConfig):
        raise ValueError(f"config must be EncodeCorpusBuildConfig or None, got {type(config).__name__}")
    if not train_gene_counts:
        return ()

    sample_ids = sorted(train_gene_counts.keys())
    ctrl_samples = [sid for sid in sample_ids if sid in ctrl_id_set]
    treated_samples = [sid for sid in sample_ids if sid not in ctrl_id_set]
    if not ctrl_samples or not treated_samples:
        return ()

    all_genes: set[str] = set()
    for sid in sample_ids:
        gene_map = train_gene_counts[sid]
        if not isinstance(gene_map, Mapping):
            raise ValueError(f"train_gene_counts[{sid!r}] must be a Mapping")
        all_genes.update(gene_map.keys())

    scored = [
        item
        for gid in split_guard.filter_gene_ids(sorted(all_genes))
        if (item := _score_train_panel_gene(gid, sample_ids, ctrl_samples, treated_samples, train_gene_counts, cfg)) is not None
    ]
    scored.sort()
    return tuple(gid for _, _, gid in scored[: cfg.max_genes])


def bind_control_anchors(dataset: Stage2Dataset) -> Stage2Dataset:
    """Bind every treated sample's `anchor_logits` to its matched within-platform control's `anchor_logits`."""
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if not dataset.samples:
        return Stage2Dataset(samples=(), contrast_pairs=())
    matched_anchors = {id(pair.treated): pair.control.anchor_logits.copy() for pair in build_within_platform_contrasts(dataset.samples)}
    updated: list[GeneLayerBSample] = []
    for sample in dataset.samples:
        if sample.is_control:
            updated.append(sample)
        elif id(sample) in matched_anchors:
            updated.append(replace(sample, anchor_logits=matched_anchors[id(sample)].copy()))
        else:
            updated.append(replace(sample, anchor_logits=np.zeros(sample.likelihoods.n_isoforms, dtype=np.float64)))
    return Stage2Dataset(samples=updated, contrast_pairs=build_within_platform_contrasts(updated))


@dataclass(frozen=True)
class _ResolvedSampleMeta:
    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    platform: PlatformType
    batch_id: str
    is_control: bool


def _resolve_sample_metadata(
    sample_id: str,
    raw_meta: Mapping[str, object],
    *,
    default_cohort: str,
    default_platform: PlatformType,
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
) -> _ResolvedSampleMeta:
    if not isinstance(raw_meta, Mapping):
        raise ValueError(f"sample_metadata[{sample_id!r}] must be a Mapping")
    raw_role = raw_meta.get("role")
    if raw_role is not None:
        role_str = _require_non_empty_str(raw_role, f"sample_metadata[{sample_id!r}]['role']")
        split_guard.assert_roles_allowed(frozenset({role_str}), mode=mode)  # type: ignore[arg-type]
        if role_str not in allowed_roles:
            raise ValueError(f"Sample {sample_id!r} role {role_str!r} is not in allowed_roles={sorted(allowed_roles)}")
    is_ctrl = _require_bool(raw_meta.get("is_control", False), f"sample_metadata[{sample_id!r}]['is_control']")
    cell_context = _require_non_empty_str(raw_meta.get("cell_context") or raw_meta.get("biosample"), f"sample_metadata[{sample_id!r}]['cell_context']")
    raw_pert = raw_meta.get("perturbation_id") or raw_meta.get("target_rbp")
    perturbation_id = "CONTROL" if (raw_pert is None and is_ctrl) else _require_non_empty_str(raw_pert, f"sample_metadata[{sample_id!r}]['perturbation_id']")
    raw_cohort, raw_plat = raw_meta.get("cohort_id"), raw_meta.get("platform")
    cohort = _require_non_empty_str(raw_cohort, f"sample_metadata[{sample_id!r}]['cohort_id']") if raw_cohort is not None else default_cohort
    plat = _require_platform(raw_plat, f"sample_metadata[{sample_id!r}]['platform']") if raw_plat is not None else default_platform
    raw_moa, raw_batch = raw_meta.get("moa_family"), raw_meta.get("batch_id") or raw_meta.get("lab")
    moa = raw_moa.strip() if isinstance(raw_moa, str) and raw_moa.strip() else infer_rbp_moa_family(perturbation_id, is_control=is_ctrl)
    batch_id = raw_batch.strip() if isinstance(raw_batch, str) and raw_batch.strip() else f"{cohort}:{plat}"
    return _ResolvedSampleMeta(sample_id, cohort, cell_context, perturbation_id, moa, plat, batch_id, is_ctrl)


def _select_ordered_gene_transcripts(
    gid: str,
    sample_ids: Sequence[str],
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    cfg: EncodeCorpusBuildConfig,
) -> tuple[str, ...]:
    tx_totals: dict[str, float] = defaultdict(float)
    for sid in sample_ids:
        tx_map = sample_gene_counts[sid].get(gid)
        if tx_map:
            for tx_id, raw_cnt in tx_map.items():
                tx_totals[tx_id] += _require_float(raw_cnt, f"count[{sid!r}][{gid!r}][{tx_id!r}]", min_value=0.0)
    expressed = [tx for tx, tot in tx_totals.items() if tot > 0.0]
    if len(expressed) < cfg.min_transcripts_per_gene:
        return ()
    ranked_txs = sorted(expressed, key=lambda tx: (-tx_totals[tx], tx))[: cfg.max_transcripts_per_gene]
    return tuple([*sorted(tx for tx in ranked_txs if not _is_unk_transcript(tx)), *sorted(tx for tx in ranked_txs if _is_unk_transcript(tx))])


def _build_samples_for_gene(
    gid: str,
    sample_ids: Sequence[str],
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    resolved_meta: Mapping[str, _ResolvedSampleMeta],
    cfg: EncodeCorpusBuildConfig,
    ident_cfg: IdentifiabilityWeightConfig,
) -> list[GeneLayerBSample]:
    tx_ids = _select_ordered_gene_transcripts(gid, sample_ids, sample_gene_counts, cfg)
    if len(tx_ids) < cfg.min_transcripts_per_gene:
        return []
    has_unk = len(tx_ids) >= 2 and _is_unk_transcript(tx_ids[-1])
    is_mode_b = any("CRYPTIC" in tx.upper() or tx.upper().startswith("MODEB_") for tx in tx_ids)
    b_tilde, active_pairs, site_c0, site_c1, pair_distances, iso_feat, unk_feat = _build_default_site_and_isoform_features(
        gid, tx_ids, has_unk, is_mode_b, cfg.cis_in_dim, cfg.iso_in_dim, cfg.unk_in_dim
    )
    out: list[GeneLayerBSample] = []
    for sid in sample_ids:
        tx_map = sample_gene_counts[sid].get(gid)
        if not tx_map:
            continue
        record = _counts_to_diagonal_likelihoods(gid, sid, [float(tx_map.get(tx, 0.0)) for tx in tx_ids], cfg.min_reads_per_gene, cfg.max_reads_per_gene)
        if record is None:
            continue
        ident_report = compute_design_identifiability(record, gene_id=gid)
        meta = resolved_meta[sid]
        out.append(
            GeneLayerBSample(
                sample_id=sid, cohort_id=meta.cohort_id, cell_context=meta.cell_context, perturbation_id=meta.perturbation_id,
                moa_family=meta.moa_family, platform=meta.platform, batch_id=meta.batch_id, is_control=meta.is_control,
                gene_id=gid, transcript_ids=tx_ids, has_unk=has_unk, likelihoods=record, identifiability=ident_report,
                identifiability_weight=compute_kappa_weight(ident_report, ident_cfg),
                anchor_logits=_compute_anchor_logits_from_likelihoods(record), b_tilde=b_tilde, active_pairs=active_pairs,
                site_choice0_features=site_c0, site_choice1_features=site_c1, pair_distances=pair_distances,
                isoform_features=iso_feat, unk_features=unk_feat, is_mode_b_expanded=is_mode_b,
            )
        )
    return out


def build_encode_stage2_dataset(
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    *,
    selected_gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    cohort_id: str = "encode_rbp_kd",
    platform: PlatformType = "ILLUMINA_SR",
    config: EncodeCorpusBuildConfig | None = None,
) -> Stage2Dataset:
    """Assemble a `D037`-audited `Stage2Dataset` over a fixed gene panel with deterministic transcript ordering."""
    if not isinstance(sample_gene_counts, Mapping) or not isinstance(sample_metadata, Mapping):
        raise ValueError("sample_gene_counts and sample_metadata must be Mappings")
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    split_guard.assert_roles_allowed(allowed_roles, mode=mode)
    clean_cohort, clean_platform = _require_non_empty_str(cohort_id, "cohort_id"), _require_platform(platform, "platform")
    cfg = config if config is not None else EncodeCorpusBuildConfig()
    if not isinstance(cfg, EncodeCorpusBuildConfig):
        raise ValueError(f"config must be EncodeCorpusBuildConfig or None, got {type(config).__name__}")

    eligible_genes = split_guard.filter_gene_ids(tuple(dict.fromkeys(_coerce_str_tuple(selected_gene_ids, "selected_gene_ids"))))[: cfg.max_genes]
    if not eligible_genes or not sample_gene_counts:
        return Stage2Dataset(samples=(), contrast_pairs=())

    sample_ids = sorted(sample_gene_counts.keys())
    resolved_meta: dict[str, _ResolvedSampleMeta] = {}
    for sid in sample_ids:
        if sid not in sample_metadata:
            raise ValueError(f"Missing sample_metadata entry for sample_id {sid!r}")
        resolved_meta[sid] = _resolve_sample_metadata(
            sid, sample_metadata[sid], default_cohort=clean_cohort, default_platform=clean_platform,
            split_guard=split_guard, allowed_roles=allowed_roles, mode=mode,
        )

    ident_cfg = IdentifiabilityWeightConfig()
    built_samples = [
        sample
        for gid in eligible_genes
        for sample in _build_samples_for_gene(gid, sample_ids, sample_gene_counts, resolved_meta, cfg, ident_cfg)
    ]
    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in built_samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in built ENCODE Stage 2 dataset: {leaked[:10]}")
    dataset = Stage2Dataset(samples=built_samples, contrast_pairs=build_within_platform_contrasts(built_samples))
    return bind_control_anchors(dataset) if cfg.bind_control_anchors else dataset


def _parse_xdr_str_vector(buf: bytes, pos: int) -> tuple[list[str], int]:
    if pos + 8 > len(buf):
        raise ValueError("Truncated R XDR STRSXP header")
    hdr, length = struct.unpack(">II", buf[pos : pos + 8])
    if (hdr & 0xFF) != 16:
        raise ValueError(f"Expected STRSXP (type 16) in R RDS barcode table, got {hdr & 0xFF}")
    pos += 8
    values: list[str] = []
    for _ in range(length):
        if pos + 8 > len(buf):
            raise ValueError("Truncated R XDR CHARSXP header")
        _, clen = struct.unpack(">II", buf[pos : pos + 8])
        pos += 8
        if clen == 0xFFFFFFFF:
            values.append("")
        elif pos + clen > len(buf):
            raise ValueError("Truncated R XDR CHARSXP payload")
        else:
            values.append(buf[pos : pos + clen].decode("utf-8", errors="replace"))
            pos += clen
    return values, pos


def _parse_r_barcode_rds(raw_bytes: bytes) -> dict[str, str]:
    dec = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    vec_pos = dec.find(b"\x00\x00\x03\x13")
    if not dec.startswith(b"X\n") or vec_pos == -1 or vec_pos + 8 > len(dec):
        raise ValueError("Unsupported or truncated R RDS barcode data.frame")
    (ncols,) = struct.unpack(">I", dec[vec_pos + 4 : vec_pos + 8])
    if ncols < 2:
        raise ValueError(f"Expected >= 2 columns in R RDS barcode table, got {ncols}")
    barcodes, pos = _parse_xdr_str_vector(dec, vec_pos + 8)
    targets, _ = _parse_xdr_str_vector(dec, pos)
    if len(barcodes) != len(targets):
        raise ValueError("Mismatched column lengths in R RDS barcode table")
    return {bc.strip(): tgt.strip() for bc, tgt in zip(barcodes, targets, strict=True) if bc.strip() and tgt.strip()}


def _split_zip_tsv_row(raw_line: str, delimiter: str, expected_cols: int) -> list[str] | None:
    fields = [f.strip().strip('"') for f in raw_line.rstrip("\r\n").split(delimiter)]
    if len(fields) == expected_cols + 1:
        fields = fields[1:]
    return fields if len(fields) >= expected_cols else None


def _parse_tsv_barcode_map(text: str) -> dict[str, str]:
    lines = [line.rstrip("\r\n") for line in text.splitlines() if line.strip()]
    if len(lines) < 2:
        return {}
    delim = "\t" if "\t" in lines[0] else ","
    raw_hdr = [h.strip().strip('"') for h in lines[0].split(delim)]
    hmap = {h.lower(): idx for idx, h in enumerate(raw_hdr) if h}
    idx_bc, idx_tgt = _find_column(hmap, ("barcode", "cell", "cell_id", "cell_barcode")), _find_column(hmap, _PERT_COLUMN_ALIASES)
    if idx_bc is None or idx_tgt is None:
        return {}
    return {
        parts[idx_bc]: parts[idx_tgt]
        for line in lines[1:]
        if (parts := _split_zip_tsv_row(line, delim, len(raw_hdr))) is not None and parts[idx_bc] and parts[idx_tgt]
    }


def _is_valid_zip_member(name: str) -> bool:
    return (not name.endswith("/")) and not any(p in {"__MACOSX", ".ipynb_checkpoints"} or p.startswith("._") for p in Path(name).parts)


def _read_zip_member_text_stream(zf: zipfile.ZipFile, member_name: str) -> TextIO:
    raw_stream = zf.open(member_name, "r")
    stream = gzip.GzipFile(fileobj=raw_stream) if member_name.lower().endswith(".gz") else raw_stream
    return io.TextIOWrapper(stream, encoding="utf-8", errors="replace")


def _collect_longcell_barcode_maps(zf: zipfile.ZipFile) -> dict[tuple[str, bool], dict[str, str]]:
    maps: dict[tuple[str, bool], dict[str, str]] = {}
    for info in sorted(zf.infolist(), key=lambda item: item.filename):
        name, base_low = info.filename, Path(info.filename).name.lower()
        if not _is_valid_zip_member(name) or "barcode" not in base_low:
            continue
        parsed: dict[str, str] = {}
        if base_low.endswith(".rds"):
            try:
                parsed = _parse_r_barcode_rds(zf.read(name))
            except ValueError:
                continue
        elif base_low.endswith((".tsv", ".csv", ".txt")):
            parsed = _parse_tsv_barcode_map(zf.read(name).decode("utf-8", errors="replace"))
        if parsed:
            maps[(str(Path(name).parent), "stim" in base_low)] = parsed
    return maps


def _find_matching_barcode_map(member_name: str, barcode_maps: Mapping[tuple[str, bool], dict[str, str]]) -> dict[str, str] | None:
    parent, is_stim = str(Path(member_name).parent), "stim" in Path(member_name).name.lower()
    if (parent, is_stim) in barcode_maps:
        return barcode_maps[(parent, is_stim)]
    if not is_stim and (parent, False) in barcode_maps:
        return barcode_maps[(parent, False)]
    if "jurkat" in member_name.lower():
        matching_stim = [bmap for (_, b_stim), bmap in barcode_maps.items() if b_stim == is_stim]
        if len(matching_stim) == 1:
            return matching_stim[0]
        if len(barcode_maps) == 1:
            return next(iter(barcode_maps.values()))
    return None


def _should_skip_perturbation(
    pert_id: str, is_ctrl: bool, *, mode: SplitGuardMode, allowed_roles: frozenset[SplitRole], policy: MultiAxisSplitPolicy
) -> tuple[bool, str | None]:
    if is_ctrl:
        return False, None
    norm_rbp = normalize_rbp_symbol(pert_id)
    if (mode == "train" or "train" in allowed_roles) and (norm_rbp in policy.test_rbps or norm_rbp in policy.val_rbps):
        return True, norm_rbp
    if mode == "val" and norm_rbp in policy.test_rbps:
        return True, norm_rbp
    return False, None


@dataclass
class _LongcellDemuxState:
    cohort_id: str
    conf_chroms: frozenset[str]
    test_cells_lower: frozenset[str]
    mode: SplitGuardMode
    allowed_roles: frozenset[SplitRole]
    policy: MultiAxisSplitPolicy
    counts: dict[str, dict[str, dict[str, float]]]
    metadata: dict[str, dict[str, object]]
    seen_genes: set[str]
    chrom_blocked: set[str]
    skipped_heldout: set[str]
    covered_ctx_genes: set[tuple[str, str]]

    def register_sample(self, cell_ctx: str, pert_id: str, is_ctrl: bool) -> str:
        sid = f"{self.cohort_id}:{cell_ctx}:{pert_id}"
        if sid not in self.metadata:
            self.metadata[sid] = {
                "cohort_id": self.cohort_id, "cell_context": cell_ctx, "perturbation_id": pert_id,
                "moa_family": infer_rbp_moa_family(pert_id, is_control=is_ctrl),
                "batch_id": f"{self.cohort_id}:{cell_ctx}", "is_control": is_ctrl,
            }
        return sid


@dataclass(frozen=True)
class _ZipMemberSpec:
    kind: str
    name: str
    raw_headers: list[str]
    header_map: dict[str, int]
    delimiter: str
    barcode_map: dict[str, str] | None
    crc_sig: tuple[int, int]


def _classify_single_zip_tsv(zf: zipfile.ZipFile, info: zipfile.ZipInfo, barcode_maps: Mapping[tuple[str, bool], dict[str, str]]) -> _ZipMemberSpec | None:
    name = info.filename
    if not _is_valid_zip_member(name) or not name.lower().endswith((".tsv", ".tsv.gz", ".csv")) or "barcode" in Path(name).name.lower():
        return None
    with _read_zip_member_text_stream(zf, name) as fh:
        header_line = next((line.rstrip("\r\n") for line in fh if line.strip()), "")
    if not header_line:
        return None
    delimiter = "\t" if "\t" in header_line else ","
    raw_headers = [h.strip().strip('"') for h in header_line.split(delimiter)]
    header_map = {h.lower(): idx for idx, h in enumerate(raw_headers) if h}
    crc_sig = (info.CRC, info.file_size)
    if all(col in header_map for col in ("gene", "group1", "group2", "alpha1", "beta1", "alpha2", "beta2")):
        return _ZipMemberSpec("sig", name, raw_headers, header_map, delimiter, None, crc_sig)
    if not all(_find_column(header_map, aliases) is not None for aliases in (_GENE_COLUMN_ALIASES, _TX_COLUMN_ALIASES, _COUNT_COLUMN_ALIASES)):
        return None
    has_pert = _find_column(header_map, _PERT_COLUMN_ALIASES) is not None
    bmap = None if has_pert else _find_matching_barcode_map(name, barcode_maps)
    return _ZipMemberSpec("iso_long", name, raw_headers, header_map, delimiter, bmap, crc_sig) if (has_pert or bmap is not None) else None


def _classify_longcell_zip_members(
    zf: zipfile.ZipFile, barcode_maps: Mapping[tuple[str, bool], dict[str, str]]
) -> tuple[list[_ZipMemberSpec], list[_ZipMemberSpec]]:
    iso_members: list[_ZipMemberSpec] = []
    sig_raw: list[_ZipMemberSpec] = []
    for info in sorted(zf.infolist(), key=lambda item: item.filename):
        spec = _classify_single_zip_tsv(zf, info, barcode_maps)
        if spec is not None:
            (iso_members if spec.kind == "iso_long" else sig_raw).append(spec)
    sig_raw.sort(key=lambda item: (0 if "jurkat" in Path(item.name).name.lower() else 1, item.name))
    dedup_sig: list[_ZipMemberSpec] = []
    seen_crc: set[tuple[int, int]] = set()
    for spec in sig_raw:
        if spec.crc_sig not in seen_crc:
            seen_crc.add(spec.crc_sig)
            dedup_sig.append(spec)
    return iso_members, dedup_sig


@dataclass(frozen=True)
class _IsoLongCols:
    gene: int
    tx: int
    cnt: int
    pert: int | None
    cell: int | None
    ctx: int | None
    chrom: int | None


def _resolve_member_default_context(member_name: str, header_map: Mapping[str, int], state: _LongcellDemuxState) -> tuple[bool, str | None]:
    low_path = member_name.lower()
    tokens = set(re.split(r"[^a-z0-9]+", low_path))
    matched_test = next((c for c in sorted(state.policy.test_cell_lines) if c.lower() in tokens or (len(c) >= 3 and c.lower() in low_path)), None)
    if matched_test is not None:
        return (False, None) if state.mode in {"train", "val"} else (True, matched_test)
    if "jurkat" in low_path:
        return True, ("Jurkat_stim" if "stim" in low_path else "Jurkat")
    has_ctx_col = _find_column(header_map, ("cell_context", "cell_line", "cell_type")) is not None
    return (True, None) if has_ctx_col else (False, None)


def _process_iso_long_row(
    fields: list[str],
    cols: _IsoLongCols,
    barcode_map: Mapping[str, str] | None,
    default_ctx: str | None,
    member_name: str,
    state: _LongcellDemuxState,
) -> bool:
    gene_id, tx_id = fields[cols.gene], fields[cols.tx]
    if not gene_id or not tx_id or tx_id.lower() == "unknown":
        return False
    state.seen_genes.add(gene_id)
    if cols.chrom is not None and fields[cols.chrom] and _normalize_chromosome(fields[cols.chrom]) in state.conf_chroms:
        state.chrom_blocked.add(gene_id)
        return False
    pert_id = fields[cols.pert] if (cols.pert is not None and fields[cols.pert]) else (
        barcode_map.get(fields[cols.cell], "") if (cols.cell is not None and barcode_map is not None) else ""
    )
    cell_ctx = fields[cols.ctx] if (cols.ctx is not None and fields[cols.ctx]) else (default_ctx or "")
    if not pert_id or not cell_ctx or (state.mode in {"train", "val"} and cell_ctx.lower() in state.test_cells_lower):
        return False
    is_ctrl = _is_control_label(pert_id)
    skip_flag, skipped_rbp = _should_skip_perturbation(pert_id, is_ctrl, mode=state.mode, allowed_roles=state.allowed_roles, policy=state.policy)
    if skip_flag:
        if skipped_rbp is not None:
            state.skipped_heldout.add(skipped_rbp)
        return False
    sid = state.register_sample(cell_ctx, pert_id, is_ctrl)
    state.counts[sid][gene_id][tx_id] += _parse_non_negative_float(fields[cols.cnt], f"exprs in {member_name}")
    state.covered_ctx_genes.add((cell_ctx, gene_id))
    return True


def _demux_longcell_iso_long_member(zf: zipfile.ZipFile, spec: _ZipMemberSpec, default_ctx: str | None, state: _LongcellDemuxState) -> bool:
    idx_gene = _find_column(spec.header_map, _GENE_COLUMN_ALIASES)
    idx_tx = _find_column(spec.header_map, _TX_COLUMN_ALIASES)
    idx_cnt = _find_column(spec.header_map, _COUNT_COLUMN_ALIASES)
    if idx_gene is None or idx_tx is None or idx_cnt is None:
        return False
    cols = _IsoLongCols(
        idx_gene, idx_tx, idx_cnt, _find_column(spec.header_map, _PERT_COLUMN_ALIASES),
        _find_column(spec.header_map, ("cell", "barcode", "cell_id", "cell_barcode")),
        _find_column(spec.header_map, ("cell_context", "cell_line", "cell_type")),
        _find_column(spec.header_map, ("chrom", "chromosome", "chr")),
    )
    any_rows = False
    with _read_zip_member_text_stream(zf, spec.name) as fh:
        next((line for line in fh if line.strip()), "")
        for raw_line in fh:
            fields = _split_zip_tsv_row(raw_line, spec.delimiter, len(spec.raw_headers)) if raw_line.strip() else None
            if fields is not None and _process_iso_long_row(fields, cols, spec.barcode_map, default_ctx, spec.name, state):
                any_rows = True
    return any_rows


def _record_sig_group_counts(
    gene_id: str, pert_id: str, a_raw: str, b_raw: str, tx_in: str, tx_out: str, line_no: int, row_ctx: str, state: _LongcellDemuxState
) -> bool:
    if not pert_id:
        return False
    is_ctrl = _is_control_label(pert_id)
    skip_flag, skipped_rbp = _should_skip_perturbation(pert_id, is_ctrl, mode=state.mode, allowed_roles=state.allowed_roles, policy=state.policy)
    if skip_flag:
        if skipped_rbp is not None:
            state.skipped_heldout.add(skipped_rbp)
        return False
    sid = state.register_sample(row_ctx, pert_id, is_ctrl)
    state.counts[sid][gene_id][tx_in] = _parse_non_negative_float(a_raw, f"alpha at line {line_no}")
    state.counts[sid][gene_id][tx_out] = _parse_non_negative_float(b_raw, f"beta at line {line_no}")
    return True


def _process_sig_row(
    fields: list[str], hmap: Mapping[str, int], idx_site: int | None, idx_chrom: int | None, idx_ctx: int | None,
    line_no: int, default_ctx: str | None, state: _LongcellDemuxState,
) -> bool:
    gene_id = fields[hmap["gene"]]
    if not gene_id:
        return False
    state.seen_genes.add(gene_id)
    if idx_chrom is not None and fields[idx_chrom] and _normalize_chromosome(fields[idx_chrom]) in state.conf_chroms:
        state.chrom_blocked.add(gene_id)
        return False
    row_ctx = fields[idx_ctx] if (idx_ctx is not None and fields[idx_ctx]) else (default_ctx or "")
    if not row_ctx or (state.mode in {"train", "val"} and row_ctx.lower() in state.test_cells_lower) or (row_ctx, gene_id) in state.covered_ctx_genes:
        return False
    site_tok = fields[idx_site] if (idx_site is not None and fields[idx_site] and fields[idx_site].upper() != "NA") else f"site_{line_no}"
    tx_in, tx_out = f"{site_tok}:included", f"{site_tok}:excluded"
    ok1 = _record_sig_group_counts(gene_id, fields[hmap["group1"]], fields[hmap["alpha1"]], fields[hmap["beta1"]], tx_in, tx_out, line_no, row_ctx, state)
    ok2 = _record_sig_group_counts(gene_id, fields[hmap["group2"]], fields[hmap["alpha2"]], fields[hmap["beta2"]], tx_in, tx_out, line_no, row_ctx, state)
    return ok1 or ok2


def _demux_longcell_sig_member(zf: zipfile.ZipFile, spec: _ZipMemberSpec, default_ctx: str | None, state: _LongcellDemuxState) -> bool:
    hmap = spec.header_map
    idx_site = hmap.get("site")
    idx_chrom = _find_column(hmap, ("chrom", "chromosome", "chr"))
    idx_ctx = _find_column(hmap, ("cell_context", "cell_line", "cell_type"))
    any_rows = False
    with _read_zip_member_text_stream(zf, spec.name) as fh:
        next((line for line in fh if line.strip()), "")
        for line_no, raw_line in enumerate(fh, start=2):
            fields = _split_zip_tsv_row(raw_line, spec.delimiter, len(spec.raw_headers)) if raw_line.strip() else None
            if fields is not None and _process_sig_row(fields, hmap, idx_site, idx_chrom, idx_ctx, line_no, default_ctx, state):
                any_rows = True
    return any_rows


def _demux_zip_archive(zpath: Path, state: _LongcellDemuxState) -> int:
    n_files_parsed = 0
    with zipfile.ZipFile(zpath, "r") as zf:
        barcode_maps = _collect_longcell_barcode_maps(zf)
        iso_members, sig_members = _classify_longcell_zip_members(zf, barcode_maps)
        if not iso_members and not sig_members:
            raise ValueError(f"No parseable Longcell perturbation TSV files found in {zpath}")
        for spec in iso_members:
            allowed, default_ctx = _resolve_member_default_context(spec.name, spec.header_map, state)
            if allowed and _demux_longcell_iso_long_member(zf, spec, default_ctx, state):
                n_files_parsed += 1
        for spec in sig_members:
            allowed, default_ctx = _resolve_member_default_context(spec.name, spec.header_map, state)
            if allowed and _demux_longcell_sig_member(zf, spec, default_ctx, state):
                n_files_parsed += 1
    return n_files_parsed


def _filter_expressed_panel_genes(
    eligible_genes: Sequence[str], plain_counts: Mapping[str, Mapping[str, Mapping[str, float]]], min_transcripts: int
) -> tuple[str, ...]:
    out: list[str] = []
    for gid in eligible_genes:
        tx_totals: dict[str, float] = defaultdict(float)
        for gmap in plain_counts.values():
            for tx_id, cnt in gmap.get(gid, {}).items():
                tx_totals[tx_id] += cnt
        if sum(1 for tot in tx_totals.values() if tot > 0.0) >= min_transcripts:
            out.append(gid)
    return tuple(out)


def demux_longcell_zip(
    zip_path: str | Path,
    *,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
    allowed_roles: frozenset[SplitRole] = frozenset({"train"}),
    mode: SplitGuardMode = "train",
    cohort_id: str = "longcell_jurkat",
    platform: PlatformType = "ONT_CDNA",
    config: EncodeCorpusBuildConfig | None = None,
) -> tuple[Stage2Dataset, LongcellDemuxSummary]:
    """Demultiplex persisted `Longcell` Jurkat (`main.zip`) isoform perturbation tables into a `Stage2Dataset`."""
    zpath = Path(zip_path)
    if not zpath.is_file():
        raise FileNotFoundError(f"Longcell zip archive not found: {zpath}")
    if not isinstance(split_guard, Stage2SplitGuard) or not isinstance(policy, MultiAxisSplitPolicy):
        raise ValueError("split_guard must be Stage2SplitGuard and policy must be MultiAxisSplitPolicy")
    split_guard.assert_roles_allowed(allowed_roles, mode=mode)
    clean_cohort, clean_platform = _require_non_empty_str(cohort_id, "cohort_id"), _require_platform(platform, "platform")
    cfg = config if config is not None else EncodeCorpusBuildConfig()
    if not isinstance(cfg, EncodeCorpusBuildConfig):
        raise ValueError(f"config must be EncodeCorpusBuildConfig or None, got {type(config).__name__}")

    state = _LongcellDemuxState(
        cohort_id=clean_cohort,
        conf_chroms=frozenset(_normalize_chromosome(c) for c in split_guard.manifest.policy.confirmation_chromosomes),
        test_cells_lower=frozenset(c.strip().lower() for c in policy.test_cell_lines),
        mode=mode, allowed_roles=allowed_roles, policy=policy,
        counts=defaultdict(lambda: defaultdict(lambda: defaultdict(float))), metadata={},
        seen_genes=set(), chrom_blocked=set(), skipped_heldout=set(), covered_ctx_genes=set(),
    )
    n_files_parsed = _demux_zip_archive(zpath, state)
    eligible_genes = split_guard.filter_gene_ids(sorted(state.seen_genes - state.chrom_blocked))
    plain_counts = {sid: {gid: dict(tx_map) for gid, tx_map in gmap.items() if gid not in state.chrom_blocked} for sid, gmap in state.counts.items()}
    selected_genes = _filter_expressed_panel_genes(eligible_genes, plain_counts, cfg.min_transcripts_per_gene)[: cfg.max_genes]
    dataset = build_encode_stage2_dataset(
        plain_counts, state.metadata, selected_gene_ids=selected_genes,
        split_guard=split_guard, allowed_roles=allowed_roles, mode=mode,
        cohort_id=clean_cohort, platform=clean_platform, config=cfg,
    )
    summary = LongcellDemuxSummary(
        zip_path=str(zpath), n_files_parsed=n_files_parsed, n_samples=len(dataset), n_contrasts=len(dataset.contrast_pairs),
        perturbations=tuple(sorted({s.perturbation_id for s in dataset.samples if not s.is_control})),
        cell_contexts=tuple(sorted({s.cell_context for s in dataset.samples})),
        d037_filtered_genes=len(state.seen_genes) - len(eligible_genes),
        skipped_heldout_rbps=tuple(sorted(state.skipped_heldout)),
    )
    return dataset, summary
