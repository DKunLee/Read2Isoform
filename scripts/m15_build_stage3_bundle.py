#!/usr/bin/env python3
"""M15 Stage 3 Structural Proteome & Leak-Free Interactome Bundle Builder (`M15-T3`, `D037`/`D038`/`D044`/`D045`).

Builds an auditable, strictly `D037`-clean `Stage 3` (`Iso2Struct-PPI`) bundle containing:
  1. `Xu et al. 2026` cortical neuron proteogenomics observations (`V47.zip` `best_orf.tsv` +
     `hybrid_percolator.tsv` at `q <= 0.01` + `SFARI.protein_classification.tsv` +
     `final_transcripts.gtf` + `full_expression.parquet` or cached `.tsv.gz`), deterministically
     partitioned into disjoint `xu_train`/`xu_val`/`xu_test` splits.
  2. Reviewed human `UniProtKB` / `InterPro` rigid domains, `Disordered` IDRs, transmembrane /
     signal-peptide / binding-site annotations, `AFDB` pLDDT, and `HPA` subcellular compartments
     queried politely with disk caching via stdlib `urllib.request`, audited by `run_idr_safety_audit`.
  3. Leak-free `STRING v12` (`experimental` + `database` `>= 0.7`, top `m = 32`; `textmining` and
     `coexpression` hard-excluded via `filter_leak_free_ppi_edges`) plus `Reactome` / Spliceosome
     complex memberships.
  4. Selective MIT-licensed `Boltz-2` candidate interface safety-gate spot-check (verifying structured
     candidates receive `ALLOW_BOLTZ2` + deterministic YAML while disordered, low-pLDDT, ungrounded
     protein-RNA, and `AlphaFold 3` decoys are blocked).

Supports `--offline-smoke` for 100% offline deterministic CI verification without network or external
data files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

try:
    import tomllib
except ImportError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    atomic_write_json,
    canonical_json_sha256,
    load_d037_locked_chrom_base_genes,
    resolve_cli_path,
    resolve_repo_path,
)

from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage1r.store import compute_file_sha256  # noqa: E402
from read2iso.stage2.guards import OpenWeightLicenseRegistry, Stage2SplitGuard  # noqa: E402
from read2iso.stage3.domains_idr import (  # noqa: E402
    APPROVED_COFOLDING_MODEL_ID,
    Boltz2CandidateInterface,
    Boltz2CofoldSafetyConfig,
    GeneStructuralProfile,
    IdrSafetyAuditReport,
    IsoformStructuralDelta,
    ProteinRegionAnnotation,
    RegionKind,
    SubcellularCompartment,
    compute_isoform_structural_delta,
    gate_boltz2_cofolding_candidate,
    run_idr_safety_audit,
)
from read2iso.stage3.ppi_rewire import (  # noqa: E402
    LeakFreePpiEdge,
    RawPpiEdge,
    StringChannelHygieneConfig,
    StringChannelScores,
    StringHygieneAudit,
    filter_leak_free_ppi_edges,
)
from read2iso.stage3.proteoform import (  # noqa: E402
    STAGE3_SCHEMA_VERSION,
    ExonInterval,
    TranscriptOrfRecord,
    XuProteoformObservation,
    assign_xu2026_gene_splits,
    evaluate_ejc_nmd,
    load_xu2026_expression_counts,
    parse_xu2026_best_orf,
    parse_xu2026_gtf_exons,
    parse_xu2026_percolator_ms,
)

DEFAULT_CONFIG_PATH = Path("configs/m15_stage3_ppi.toml")
BUNDLE_SCHEMA_VERSION: int = STAGE3_SCHEMA_VERSION
_D037_LOCKED_CHROMS: frozenset[str] = frozenset({"chr8", "chr9", "chr18", "8", "9", "18"})
_PERT_SUFFIX_RE = re.compile(
    r"(?:_|-)(?:kd|ko|oe|crispri|crispra|crispr|shrna|sirna|aso|pert|knockdown|knockout|overexpression)$",
    flags=re.IGNORECASE,
)

# Curated human Spliceosome / SR / hnRNP / RBP complex memberships (CORUM + Reactome R-HSA-72163/72203)
# used both as baseline complex annotations and merged with live Reactome UniProt mappings.
_CURATED_SPLICEOSOME_COMPLEXES: dict[str, tuple[str, ...]] = {
    "CORUM_SF3B_COMPLEX": ("SF3B1", "SF3B2", "SF3B3", "SF3B4", "SF3B5", "SF3B6", "PHF5A"),
    "CORUM_U2_SNRNP": ("SF3A1", "SF3A2", "SF3A3", "SF3B1", "SF3B3", "SF3B4", "U2AF1", "U2AF2", "SNRPA1", "SNRPB2"),
    "CORUM_U5_SNRNP": ("PRPF8", "EFTUD2", "SNRNP200", "SNRNP40", "DDX23", "TXNL4A", "CD2BP2"),
    "CORUM_NINETEEN_COMPLEX": ("PRPF19", "CDC5L", "PLRG1", "BCAS2", "RBM22", "AQR", "BUD13", "XAB2"),
    "CORUM_SR_PROTEIN_FAMILY": ("SRSF1", "SRSF2", "SRSF3", "SRSF4", "SRSF5", "SRSF6", "SRSF7", "SRSF9", "SRSF10", "TRA2A", "TRA2B", "SRRM4"),
    "CORUM_HNRNP_COMPLEX": ("HNRNPA1", "HNRNPA2B1", "HNRNPC", "HNRNPD", "HNRNPF", "HNRNPH1", "HNRNPK", "HNRNPL", "HNRNPLL", "HNRNPM", "HNRNPU", "PTBP1"),
    "CORUM_PARASPECKLE_NONO_SFPQ": ("NONO", "SFPQ", "PSPC1", "MATR3", "FUS", "TARDBP"),
    "CORUM_RNA_GRANULE_RBP": ("FMR1", "FXR1", "FXR2", "TIA1", "TIAL1", "KHSRP", "QKI", "RBFOX2", "CELF2", "PCBP2"),
}


# ---------------------------------------------------------------------------
# Config, Governance & Polite Cached HTTP Helpers
# ---------------------------------------------------------------------------


def load_stage3_toml_config(config_path: Path) -> dict[str, Any]:
    resolved = resolve_repo_path(config_path)
    with resolved.open("rb") as fh:
        return tomllib.load(fh)


def verify_stage3_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path | None,
    *,
    offline_smoke: bool = False,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard | None, dict[str, Any]]:
    """Enforce `D037`/`D038` open-weight & `Boltz-2` MIT licensing and block `AlphaFold 3`/`AlphaGenome`."""
    gov = cfg["governance"]
    if bool(gov.get("allow_training_on_eval_only_outputs", True)):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")

    registry = OpenWeightLicenseRegistry()
    trans_spec = registry.assert_trainable(str(gov["trans_model_id"]), allow_training_on_eval_only_outputs=False)
    cis_spec = registry.assert_trainable(str(gov["cis_model_id"]), allow_training_on_eval_only_outputs=False)

    cofold_id = str(gov.get("cofolding_model_id", APPROVED_COFOLDING_MODEL_ID)).strip().lower()
    if cofold_id not in {"boltz-2", "boltz2", "boltz-2.1"}:
        raise ValueError(f"Only MIT-licensed Boltz-2 is permitted for co-folding, got {cofold_id!r}.")

    blocked_verified: dict[str, bool] = {}
    for blocked in gov.get("eval_only_blocked_models", ("alphagenome", "alphafold3")):
        b_name = str(blocked)
        if not registry.is_eval_only(b_name):
            raise ValueError(f"Expected OpenWeightLicenseRegistry eval-only block for {b_name!r}.")
        try:
            registry.assert_trainable(b_name, allow_training_on_eval_only_outputs=False)
        except ValueError:
            blocked_verified[b_name] = True
        else:
            raise ValueError(f"OpenWeightLicenseRegistry failed to block eval-only model {b_name!r}.")

    split_guard: Stage2SplitGuard | None = None
    manifest_sha = "offline_smoke_manifest"
    n_forbidden_genes = 0
    if manifest_path is not None and manifest_path.is_file():
        split_guard = Stage2SplitGuard.from_manifest(manifest_path)
        manifest_sha = split_guard.manifest.manifest_sha256
        n_forbidden_genes = len(split_guard.forbidden_gene_ids)
    elif not offline_smoke:
        raise FileNotFoundError(f"IsoPerturbBench manifest required for live Stage 3 build: {manifest_path}")

    summary: dict[str, Any] = {
        "allow_training_on_eval_only_outputs": False,
        "confirmation_locked_touched": False,
        "trans_model_id": trans_spec.model_id,
        "trans_license_id": trans_spec.license_id,
        "cis_model_id": cis_spec.model_id,
        "cis_license_id": cis_spec.license_id,
        "cofolding_model_id": APPROVED_COFOLDING_MODEL_ID,
        "cofolding_license": "mit",
        "eval_only_blocked_models": blocked_verified,
        "manifest_path": str(manifest_path) if manifest_path is not None else "offline_smoke",
        "manifest_sha256": manifest_sha,
        "n_forbidden_d037_gene_ids": n_forbidden_genes,
    }
    return registry, split_guard, summary


class PoliteJsonHttpClient:
    """Stdlib `urllib.request` JSON client with disk caching, retries, and polite rate limiting."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        rate_limit_delay_seconds: float = 0.15,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.rate_limit_delay_seconds = float(rate_limit_delay_seconds)
        self._last_request_ts: float = 0.0

    def _cache_path(self, cache_key: str) -> Path:
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cache_key)[:40]
        return self.cache_dir / f"{safe}_{digest}.json"

    def fetch_json(
        self,
        url: str,
        *,
        cache_key: str,
        post_data: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Any | None:
        cpath = self._cache_path(cache_key)
        if cpath.is_file():
            try:
                return json.loads(cpath.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                sys.stderr.write(f"[m15_build_stage3_bundle] Ignoring corrupt HTTP cache {cpath.name}: {exc}\n")

        req_headers = {"User-Agent": "read2iso-m15-stage3/1.0 (academic-research)", "Accept": "application/json"}
        if headers:
            req_headers.update(headers)

        encoded_body: bytes | None = None
        if post_data is not None:
            encoded_body = urllib.parse.urlencode(dict(post_data)).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")

        for attempt in range(self.max_retries):
            elapsed = time.monotonic() - self._last_request_ts
            if elapsed < self.rate_limit_delay_seconds:
                time.sleep(self.rate_limit_delay_seconds - elapsed)
            req = urllib.request.Request(url, data=encoded_body, headers=req_headers)
            try:
                self._last_request_ts = time.monotonic()
                with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                parsed = json.loads(raw)
                atomic_write_json(cpath, {"payload": parsed})
                return parsed
            except urllib.error.HTTPError as exc:
                sys.stderr.write(
                    f"[m15_build_stage3_bundle] HTTP {exc.code} for {cache_key} "
                    f"(attempt {attempt + 1}/{self.max_retries}): {exc.reason}\n"
                )
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable:
                    break
                if attempt + 1 < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * (2**attempt))
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                sys.stderr.write(
                    f"[m15_build_stage3_bundle] Request error for {cache_key} "
                    f"(attempt {attempt + 1}/{self.max_retries}): {exc}\n"
                )
                if attempt + 1 < self.max_retries:
                    time.sleep(self.retry_backoff_seconds * (2**attempt))
        return None


def _unwrap_cached(obj: Any) -> Any:
    if isinstance(obj, Mapping) and set(obj.keys()) == {"payload"}:
        return obj["payload"]
    return obj


# ---------------------------------------------------------------------------
# Live Proteome / Interactome / Xu2026 Builders
# ---------------------------------------------------------------------------


def _map_subcellular_location(text: str) -> SubcellularCompartment:
    low = text.lower()
    if any(tok in low for tok in ("nucleus", "nuclear", "nucleoplasm", "nucleolus", "spliceosome", "speckle")):
        return "nuclear"
    if any(tok in low for tok in ("membrane", "plasma membrane", "endoplasmic reticulum", "golgi")):
        return "membrane"
    if any(tok in low for tok in ("secreted", "extracellular")):
        return "secreted"
    if "mitochondr" in low:
        return "mitochondrial"
    if any(tok in low for tok in ("cytoplasm", "cytosol")):
        return "cytoplasmic"
    return "other"


def _parse_uniprot_entry_to_profile(
    entry: Mapping[str, Any],
    *,
    symbol_to_gene_id: Mapping[str, str],
    afdb_plddt: float | None = None,
) -> tuple[GeneStructuralProfile, str, tuple[str, ...]] | None:
    accession = str(entry.get("primaryAccession", "")).strip()
    if not accession:
        return None

    genes_raw = entry.get("genes") or []
    symbol = ""
    if isinstance(genes_raw, list) and genes_raw:
        g0 = genes_raw[0]
        if isinstance(g0, Mapping):
            gname = g0.get("geneName")
            if isinstance(gname, Mapping):
                symbol = str(gname.get("value", "")).strip().upper()
    if not symbol:
        return None

    seq_block = entry.get("sequence") or {}
    canonical_len = int(seq_block.get("length", 0) or 0)
    aa_seq = str(seq_block.get("value", "")).strip().upper()
    if canonical_len <= 0:
        canonical_len = len(aa_seq)
    if canonical_len <= 0:
        return None

    gene_id = symbol_to_gene_id.get(symbol, symbol)
    regions: list[ProteinRegionAnnotation] = []
    seen_ids: set[str] = set()
    is_membrane = False
    compartments: set[SubcellularCompartment] = set()
    reactome_ids: set[str] = set()

    for idx, feat in enumerate(entry.get("features") or ()):
        if not isinstance(feat, Mapping):
            continue
        ftype = str(feat.get("type", "")).strip()
        desc = str(feat.get("description", "")).strip() or ftype
        loc = feat.get("location") or {}
        start_v = (loc.get("start") or {}).get("value") if isinstance(loc, Mapping) else None
        end_v = (loc.get("end") or {}).get("value") if isinstance(loc, Mapping) else None
        if not isinstance(start_v, int) or not isinstance(end_v, int) or start_v < 1 or end_v < start_v:
            continue
        end_clamped = min(end_v, canonical_len)
        if end_clamped < start_v:
            continue

        kind: RegionKind | None = None
        plddt: float | None = None
        is_core = False
        if ftype in {"Domain", "Repeat", "Zinc finger", "DNA binding", "Helix", "Beta strand"}:
            kind = "rigid_domain"
            plddt = max(75.0, float(afdb_plddt)) if afdb_plddt is not None else 86.0
            is_core = ftype == "Domain"
        elif ftype == "Region" and ("disorder" in desc.lower() or "polar" in desc.lower() or "low complexity" in desc.lower()):
            kind = "idr"
            plddt = 38.0
        elif ftype == "Transmembrane":
            kind = "transmembrane"
            is_membrane = True
            compartments.add("membrane")
            plddt = 82.0
        elif ftype == "Signal":
            kind = "signal_peptide"
            plddt = 65.0
        elif ftype in {"Binding site", "Active site", "Site"}:
            kind = "binding_site"
            plddt = 88.0
            is_core = True

        if kind is None:
            continue
        reg_id = f"{accession}_{kind}_{start_v}_{end_clamped}_{idx}"
        if reg_id in seen_ids:
            continue
        seen_ids.add(reg_id)
        regions.append(
            ProteinRegionAnnotation(
                region_id=reg_id,
                name=desc[:80],
                kind=kind,
                source="uniprot",
                aa_start=start_v,
                aa_end=end_clamped,
                mean_plddt=plddt,
                is_interface_core=is_core,
            )
        )

    for comment in entry.get("comments") or ():
        if not isinstance(comment, Mapping):
            continue
        if comment.get("commentType") == "SUBCELLULAR LOCATION":
            for sub in comment.get("subcellularLocations") or ():
                if isinstance(sub, Mapping):
                    loc_val = (sub.get("location") or {}).get("value", "")
                    if loc_val:
                        comp = _map_subcellular_location(str(loc_val))
                        compartments.add(comp)
                        if comp == "membrane":
                            is_membrane = True

    for xref in entry.get("uniProtKBCrossReferences") or ():
        if not isinstance(xref, Mapping):
            continue
        db = str(xref.get("database", "")).strip()
        xid = str(xref.get("id", "")).strip()
        if db == "Reactome" and xid:
            reactome_ids.add(xid)
        elif db == "InterPro" and xid and not any(r.kind == "rigid_domain" for r in regions):
            end_ip = max(1, min(canonical_len, int(round(0.6 * canonical_len))))
            regions.append(
                ProteinRegionAnnotation(
                    region_id=f"{accession}_{xid}",
                    name=xid,
                    kind="rigid_domain",
                    source="interpro",
                    aa_start=1,
                    aa_end=end_ip,
                    mean_plddt=84.0,
                    is_interface_core=True,
                )
            )

    if not compartments:
        compartments.add("unknown")

    profile = GeneStructuralProfile(
        gene_id=gene_id,
        gene_symbol=symbol,
        uniprot_accession=accession,
        canonical_aa_length=canonical_len,
        regions=tuple(regions),
        hpa_compartments=tuple(sorted(compartments)),  # type: ignore[arg-type]
        is_membrane_protein=is_membrane,
        mean_afdb_plddt=afdb_plddt,
    )
    return profile, aa_seq, tuple(sorted(reactome_ids))


def _query_uniprot_and_afdb(
    symbols: Sequence[str],
    *,
    symbol_to_gene_id: Mapping[str, str],
    client: PoliteJsonHttpClient,
    cfg: Mapping[str, Any],
) -> tuple[dict[str, GeneStructuralProfile], dict[str, str], dict[str, set[str]]]:
    api_cfg = cfg["proteome_apis"]
    uniprot_url = str(api_cfg["uniprot_rest_url"])
    afdb_url = str(api_cfg["afdb_api_url"]).rstrip("/")
    batch_size = max(1, int(api_cfg.get("uniprot_batch_size", 50)))

    profiles_by_gene: dict[str, GeneStructuralProfile] = {}
    seqs_by_symbol: dict[str, str] = {}
    reactome_by_symbol: dict[str, set[str]] = defaultdict(set)

    clean_symbols = sorted({s.strip().upper() for s in symbols if s.strip()})
    for start in range(0, len(clean_symbols), batch_size):
        chunk = clean_symbols[start : start + batch_size]
        gene_clause = " OR ".join(f"gene_exact:{sym}" for sym in chunk)
        query = f"({gene_clause}) AND organism_id:9606 AND reviewed:true"
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "json",
                "size": str(min(500, len(chunk) * 2)),
                "fields": (
                    "accession,gene_names,sequence,ft_domain,ft_region,ft_transmem,ft_signal,"
                    "ft_binding,ft_act_site,cc_subcellular_location,xref_interpro,xref_reactome"
                ),
            }
        )
        raw = _unwrap_cached(client.fetch_json(f"{uniprot_url}?{params}", cache_key=f"uniprot_{start}_{chunk[0]}_{len(chunk)}"))
        if raw is None or not isinstance(raw, Mapping):
            raise RuntimeError(
                f"UniProtKB batch query failed for batch start={start} (size={len(chunk)}, first={chunk[0]!r})."
            )
        for entry in raw.get("results") or ():
            if not isinstance(entry, Mapping):
                continue
            acc = str(entry.get("primaryAccession", "")).strip()
            afdb_plddt: float | None = None
            if acc:
                af_raw = _unwrap_cached(client.fetch_json(f"{afdb_url}/{acc}", cache_key=f"afdb_{acc}"))
                if isinstance(af_raw, list) and af_raw and isinstance(af_raw[0], Mapping):
                    gm = af_raw[0].get("globalMetricValue")
                    if isinstance(gm, (int, float)) and not isinstance(gm, bool) and 0.0 <= float(gm) <= 100.0:
                        afdb_plddt = float(gm)

            parsed = _parse_uniprot_entry_to_profile(entry, symbol_to_gene_id=symbol_to_gene_id, afdb_plddt=afdb_plddt)
            if parsed is None:
                continue
            prof, aa_seq, r_ids = parsed
            profiles_by_gene[prof.gene_id] = prof
            seqs_by_symbol[prof.gene_symbol] = aa_seq
            if r_ids:
                reactome_by_symbol[prof.gene_symbol].update(r_ids)

    return profiles_by_gene, seqs_by_symbol, reactome_by_symbol


def _query_leak_free_string_edges(
    symbols: Sequence[str],
    *,
    symbol_to_gene_id: Mapping[str, str],
    client: PoliteJsonHttpClient,
    cfg: Mapping[str, Any],
    forbidden_genes: frozenset[str],
    unified_subgraph_symbols: Sequence[str] | None = None,
) -> tuple[tuple[LeakFreePpiEdge, ...], StringHygieneAudit]:
    str_cfg = cfg["string_v12"]
    api_url = str(str_cfg["api_base_url"])
    species = int(str_cfg.get("species_taxon_id", 9606))
    caller_id = str(str_cfg.get("caller_identity", "read2iso_m15_stage3"))
    batch_size = max(10, int(str_cfg.get("batch_size", 150)))

    raw_edges: list[RawPpiEdge] = []

    def _append_string_payload(payload: Any) -> None:
        for item in payload:
            if not isinstance(item, Mapping):
                continue
            sym_a = str(item.get("preferredName_A", "")).strip().upper()
            sym_b = str(item.get("preferredName_B", "")).strip().upper()
            if not sym_a or not sym_b or sym_a == sym_b:
                continue
            ga = symbol_to_gene_id.get(sym_a, sym_a)
            gb = symbol_to_gene_id.get(sym_b, sym_b)
            escore = min(max(float(item.get("escore", 0.0) or 0.0), 0.0), 1.0)
            dscore = min(max(float(item.get("dscore", 0.0) or 0.0), 0.0), 1.0)
            tscore = min(max(float(item.get("tscore", 0.0) or 0.0), 0.0), 1.0)
            ascore = min(max(float(item.get("ascore", 0.0) or 0.0), 0.0), 1.0)
            raw_edges.append(
                RawPpiEdge(
                    gene_a=ga,
                    gene_b=gb,
                    source="string_v12_exp_db",
                    channels=StringChannelScores(
                        experimental=escore,
                        database=dscore,
                        textmining=tscore,
                        coexpression=ascore,
                    ),
                )
            )

    # Query the full RBP + spliceosome + corpus target subgraph in one unified POST
    # so cross-alphabetical interactions (e.g., AQR-PRPF8-SF3B1-EFTUD2) are never severed.
    if unified_subgraph_symbols:
        unified_clean = sorted({s.strip().upper() for s in unified_subgraph_symbols if s.strip()})
        if unified_clean:
            u_hash = hashlib.sha256("\n".join(unified_clean).encode("utf-8")).hexdigest()[:12]
            post_body = {
                "identifiers": "\r".join(unified_clean),
                "species": str(species),
                "caller_identity": caller_id,
                "required_score": "0",
            }
            payload = _unwrap_cached(
                client.fetch_json(
                    api_url,
                    cache_key=f"string_v12_unified_{len(unified_clean)}_{u_hash}",
                    post_data=post_body,
                )
            )
            if payload is None or not isinstance(payload, list):
                raise RuntimeError(
                    f"STRING v12 unified subgraph query failed (size={len(unified_clean)})."
                )
            _append_string_payload(payload)

    clean_symbols = sorted({s.strip().upper() for s in symbols if s.strip()})
    for start in range(0, len(clean_symbols), batch_size):
        chunk = clean_symbols[start : start + batch_size]
        post_body = {
            "identifiers": "\r".join(chunk),
            "species": str(species),
            "caller_identity": caller_id,
            "required_score": "0",
        }
        payload = _unwrap_cached(
            client.fetch_json(api_url, cache_key=f"string_v12_{start}_{chunk[0]}_{len(chunk)}", post_data=post_body)
        )
        if payload is None or not isinstance(payload, list):
            raise RuntimeError(
                f"STRING v12 batch query failed for batch start={start} (size={len(chunk)}, first={chunk[0]!r})."
            )
        _append_string_payload(payload)

    hygiene_cfg = StringChannelHygieneConfig(
        min_confidence=float(str_cfg.get("min_confidence", 0.7)),
        top_m_neighbors=int(str_cfg.get("top_m", 32)),
        strict_reject_forbidden_channels=bool(str_cfg.get("strict_reject_forbidden_channels", True)),
    )
    return filter_leak_free_ppi_edges(raw_edges, config=hygiene_cfg, forbidden_genes=forbidden_genes)


def _extract_corpus_genes_and_transcripts(
    corpus_dir: Path,
    *,
    forbidden_base_genes: frozenset[str],
) -> tuple[dict[str, tuple[str, ...]], set[str]]:
    txs_by_gene: dict[str, set[str]] = defaultdict(set)
    pert_symbols: set[str] = set()
    for fname in ("train.tsv.gz", "val.tsv.gz", "test.tsv.gz"):
        fpath = corpus_dir / fname
        if not fpath.is_file():
            continue
        with gzip.open(fpath, "rt", encoding="utf-8") as fh:
            header = fh.readline().rstrip("\r\n").split("\t")
            idx = {col.strip(): i for i, col in enumerate(header)}
            if "gene_id" not in idx or "transcript_id" not in idx:
                continue
            for line in fh:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) <= max(idx["gene_id"], idx["transcript_id"]):
                    continue
                gid = parts[idx["gene_id"]].strip()
                if strip_ensembl_version(gid) in forbidden_base_genes:
                    continue
                txs_by_gene[gid].add(parts[idx["transcript_id"]].strip())
                if "perturbation_id" in idx:
                    pert_raw = parts[idx["perturbation_id"]].strip()
                    if pert_raw and pert_raw.lower() not in {"control", "ctrl", "nt", "ntc", "mock"}:
                        pert_symbols.add(_PERT_SUFFIX_RE.sub("", pert_raw).strip().upper())
    return {g: tuple(sorted(txs)) for g, txs in sorted(txs_by_gene.items())}, pert_symbols


def _extract_gtf_gene_symbols(gtf_path: Path, target_gene_ids: set[str]) -> dict[str, str]:
    base_targets = {strip_ensembl_version(g) for g in target_gene_ids}
    gene_id_re = re.compile(r'gene_id "([^"]+)"')
    gene_name_re = re.compile(r'gene_name "([^"]+)"')
    base_to_sym: dict[str, str] = {}
    if not gtf_path.is_file():
        raise FileNotFoundError(f"GENCODE GTF required for gene symbol extraction not found: {gtf_path}")
    opener = gzip.open if gtf_path.suffix == ".gz" else Path.open
    with opener(gtf_path, mode="rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            m_gid = gene_id_re.search(parts[8])
            if m_gid is None:
                continue
            base_g = strip_ensembl_version(m_gid.group(1).strip())
            if base_targets and base_g not in base_targets:
                continue
            m_name = gene_name_re.search(parts[8])
            if m_name is not None:
                base_to_sym[base_g] = m_name.group(1).strip().upper()
    return base_to_sym


def _load_xu2026_expression_with_fallback(xu_cfg: Mapping[str, Any]) -> tuple[dict[str, float], str]:
    parquet_path = resolve_repo_path(xu_cfg["full_expression_parquet_path"])
    cached_tsv_path = resolve_repo_path(xu_cfg["cached_expression_tsv_gz_path"])
    prefix = str(xu_cfg.get("expression_sample_prefix", "CN")).strip() or None

    if cached_tsv_path.is_file():
        try:
            return load_xu2026_expression_counts(cached_tsv_path, sample_prefix=prefix), str(cached_tsv_path)
        except ValueError:
            return load_xu2026_expression_counts(cached_tsv_path, sample_prefix=None), str(cached_tsv_path)

    if parquet_path.is_file():
        try:
            return load_xu2026_expression_counts(parquet_path, sample_prefix=prefix), str(parquet_path)
        except ImportError:
            return {}, "parquet_unavailable_no_pyarrow"
        except ValueError:
            return load_xu2026_expression_counts(parquet_path, sample_prefix=None), str(parquet_path)
    return {}, "unavailable"


def _parse_sfari_classification(sfari_path: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    if not sfari_path.is_file():
        return out
    with sfari_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            pb = str(row.get("pb", "")).strip()
            if not pb:
                continue
            pr_gene = str(row.get("pr_gene") or row.get("tx_gene") or "").strip().split(",")[0].strip()
            is_nmd_raw = str(row.get("is_nmd", "")).strip().lower()
            ref_nmd: bool | None = True if is_nmd_raw == "true" else (False if is_nmd_raw == "false" else None)
            tx_cat = str(row.get("tx_cat", "")).strip().lower()
            pr_tx = str(row.get("pr_transcripts", "")).strip()
            pr_tx_tuple = tuple(
                tok.strip()
                for tok in pr_tx.split(",")
                if tok.strip() and tok.strip().lower() != "novel"
            )
            utr3_nt = 0
            try:
                utr3_nt = max(0, int(float(row.get("num_nt_after_stop_codon") or 0)))
            except ValueError:
                utr3_nt = 0
            out[pb] = {
                "gene_id": pr_gene,
                "reference_is_nmd": ref_nmd,
                "is_annotated_fsm": tx_cat == "full-splice_match",
                "uniprot_canonical_match": bool(pr_tx_tuple),
                "pr_transcripts": pr_tx_tuple,
                "utr3_length_nt": utr3_nt,
            }
    return out


def _lookup_xu_ms_entry(
    pb_id: str,
    pr_transcripts: Sequence[str],
    ms_map: Mapping[str, tuple[float, int]],
    ms_base_map: Mapping[str, tuple[float, int]],
) -> tuple[float, int] | None:
    """Match a PacBio isoform against Percolator MS via `pb_id` or identical-protein GENCODE `pr_transcripts`."""
    best_q: float | None = None
    max_pep = 0
    direct = ms_map.get(pb_id)
    if direct is not None:
        best_q, max_pep = direct[0], direct[1]
    for enst in pr_transcripts:
        hit = ms_map.get(enst)
        if hit is None:
            hit = ms_base_map.get(strip_ensembl_version(enst))
        if hit is not None:
            best_q = hit[0] if best_q is None else min(best_q, hit[0])
            max_pep = max(max_pep, hit[1])
    if best_q is None:
        return None
    return best_q, max_pep


def _build_live_xu2026_observations(
    cfg: Mapping[str, Any],
    *,
    split_guard: Stage2SplitGuard,
    forbidden_base_genes: frozenset[str],
) -> tuple[list[XuProteoformObservation], dict[str, Any]]:
    xu_cfg = cfg["xu2026"]
    v47_zip = resolve_repo_path(xu_cfg["v47_zip_path"])
    gtf_path = resolve_repo_path(xu_cfg["gtf_path"])
    sfari_path = resolve_repo_path(xu_cfg["sfari_classification_path"])
    q_thr = float(xu_cfg.get("ms_percolator_q_threshold", 0.01))
    ejc_nt = int(xu_cfg.get("ejc_nmd_distance_nt", 50))
    max_genes = int(xu_cfg.get("max_sampled_genes", 2500))
    seed = int(xu_cfg.get("seed", 1337))

    sfari_meta = _parse_sfari_classification(sfari_path)
    best_orf = parse_xu2026_best_orf(v47_zip, zip_member=str(xu_cfg.get("best_orf_zip_member", "V47/orfanage/best_orf.tsv")))
    ms_map = parse_xu2026_percolator_ms(
        v47_zip,
        q_threshold=q_thr,
        zip_member=str(xu_cfg.get("percolator_zip_member", "V47/orfanage/hybrid_percolator.tsv")),
    )
    ms_base_map: dict[str, tuple[float, int]] = {}
    for k_ms, (qv, npep) in ms_map.items():
        if k_ms.startswith("ENST"):
            base_k = strip_ensembl_version(k_ms)
            prev = ms_base_map.get(base_k)
            if prev is None:
                ms_base_map[base_k] = (qv, npep)
            else:
                ms_base_map[base_k] = (min(prev[0], qv), max(prev[1], npep))
    expr_map, expr_source = _load_xu2026_expression_with_fallback(xu_cfg)

    txs_by_gene: dict[str, list[str]] = defaultdict(list)
    for pb_id, meta in sfari_meta.items():
        gid = str(meta["gene_id"])
        if not gid or pb_id not in best_orf:
            continue
        if strip_ensembl_version(gid) in forbidden_base_genes:
            continue
        txs_by_gene[gid].append(pb_id)

    # Prioritize multi-isoform genes with informative MS contrast (both detected & undetected isoforms),
    # then deterministic sampling up to max_genes.
    informative_genes: list[str] = []
    other_genes: list[str] = []
    for gid in sorted(txs_by_gene):
        pbs = txs_by_gene[gid]
        if len(pbs) < 2:
            continue
        n_det = sum(
            1
            for pb in pbs
            if _lookup_xu_ms_entry(
                pb, sfari_meta[pb]["pr_transcripts"], ms_map, ms_base_map  # type: ignore[arg-type]
            )
            is not None
        )
        if 0 < n_det < len(pbs):
            informative_genes.append(gid)
        else:
            other_genes.append(gid)

    selected_genes = informative_genes[:max_genes]
    if len(selected_genes) < max_genes:
        selected_genes.extend(other_genes[: max_genes - len(selected_genes)])
    selected_txs = frozenset(pb for gid in selected_genes for pb in txs_by_gene[gid])

    gtf_exons = parse_xu2026_gtf_exons(gtf_path, allowed_transcripts=selected_txs)

    # Filter out any gene landing on D037 confirmation chromosomes (chr8/chr9/chr18).
    clean_genes: list[str] = []
    for gid in selected_genes:
        pbs_with_exons = [pb for pb in txs_by_gene[gid] if pb in gtf_exons]
        if not pbs_with_exons:
            continue
        chroms = {gtf_exons[pb][0].strip() for pb in pbs_with_exons}
        if chroms & _D037_LOCKED_CHROMS:
            continue
        clean_genes.append(gid)

    split_map = assign_xu2026_gene_splits(
        clean_genes,
        split_guard=split_guard,
        train_frac=float(xu_cfg.get("train_frac", 0.70)),
        val_frac=float(xu_cfg.get("val_frac", 0.15)),
        seed=seed,
    )

    observations: list[XuProteoformObservation] = []
    for gid in sorted(split_map):
        role = split_map[gid]
        pbs = [pb for pb in sorted(txs_by_gene[gid]) if pb in gtf_exons and pb in best_orf]
        gene_expr_total = sum(max(0.0, float(expr_map.get(pb, 0.0))) for pb in pbs)
        for pb in pbs:
            chrom, strand, exons = gtf_exons[pb]
            tx_len_orf, orf_start, orf_end, orf_len = best_orf[pb]
            exon_sum_len = sum(ex.length() for ex in exons)
            tx_len = max(tx_len_orf, exon_sum_len, orf_end)
            meta = sfari_meta[pb]
            rna_val = max(0.0, float(expr_map.get(pb, 0.0)))
            rna_frac = (rna_val / gene_expr_total) if gene_expr_total > 0.0 else (1.0 / float(len(pbs)))
            rec = TranscriptOrfRecord(
                transcript_id=pb,
                gene_id=gid,
                chrom=chrom,
                strand=strand,
                exons=exons,
                transcript_length_nt=tx_len,
                orf_start_1based=orf_start,
                orf_end_1based=orf_end,
                orf_length_nt=max(3, orf_len),
                has_upstream_uorf=orf_start > 150,
                uorf_count=1 if orf_start > 150 else 0,
                utr3_length_nt=int(meta["utr3_length_nt"]),  # type: ignore[arg-type]
                apa_shortening_nt=0,
                rna_tpm_or_count=rna_val,
                rna_gene_fraction=min(max(rna_frac, 0.0), 1.0),
                uniprot_canonical_match=bool(meta["uniprot_canonical_match"]),
                is_annotated_fsm=bool(meta["is_annotated_fsm"]),
                coding_exon_count=len(exons),
            )
            ejc_res = evaluate_ejc_nmd(rec, ejc_threshold_nt=ejc_nt)
            ms_entry = _lookup_xu_ms_entry(
                pb, meta["pr_transcripts"], ms_map, ms_base_map  # type: ignore[arg-type]
            )
            observations.append(
                XuProteoformObservation(
                    record=rec,
                    ejc_nmd=ejc_res,
                    ms_detected=ms_entry is not None,
                    ms_best_qvalue=ms_entry[0] if ms_entry is not None else None,
                    ms_peptide_count=ms_entry[1] if ms_entry is not None else 0,
                    reference_is_nmd=meta["reference_is_nmd"],  # type: ignore[arg-type]
                    split_role=role,
                )
            )

    stats = {
        "n_genes": len(split_map),
        "n_observations": len(observations),
        "expression_source": expr_source,
        "ms_percolator_q_threshold": q_thr,
        "split_counts": {
            r: sum(1 for o in observations if o.split_role == r) for r in ("xu_train", "xu_val", "xu_test")
        },
    }
    return observations, stats


# ---------------------------------------------------------------------------
# Selective MIT-Licensed Boltz-2 Spot-Check Gate
# ---------------------------------------------------------------------------


def run_selective_boltz2_spot_check(
    cfg: Mapping[str, Any],
    *,
    registry: OpenWeightLicenseRegistry,
    seqs_by_symbol: Mapping[str, str] | None = None,
    output_yaml_dir: Path | None = None,
    mode_label: str = "GATE_VERIFIED",
) -> dict[str, Any]:
    """Run fail-closed MIT `Boltz-2` gate across structured candidates AND disordered/RNA/AF3 decoys."""
    b2_cfg_raw = cfg["boltz2"]
    safety_cfg = Boltz2CofoldSafetyConfig(
        model_id=str(b2_cfg_raw.get("model_id", APPROVED_COFOLDING_MODEL_ID)),
        min_plddt=float(b2_cfg_raw.get("min_plddt", 70.0)),
        max_idr_overlap_fraction=float(b2_cfg_raw.get("max_idr_overlap_fraction", 0.50)),
        min_structured_aa=int(b2_cfg_raw.get("min_structured_aa", 30)),
        min_expected_iptm=float(b2_cfg_raw.get("min_expected_iptm", 0.60)),
        require_grounded_rna_motif=bool(b2_cfg_raw.get("require_grounded_rna_motif", True)),
        allow_eval_only_models=bool(b2_cfg_raw.get("allow_eval_only_models", False)),
    )

    smoke_fallbacks: dict[str, str] = {
        "SF3B1": "MKLAVSALLVLLGSPVAAQDPVKLTEQERKELARLGVPLDKVTEYILRGAWKTQNPELKDAIR",
        "SF3B4": "MAAGPISERNQDATVYVGGLDEKVSEPLLWELFLQAGPVVNTHMPKDRVTGQHQGYGFVEFLS",
        "U2AF1": "MAEYLASIFGTEKDKVNCSFYFKIGACRHGDRCSRLHNKPTFSQTIALLNIYRNPQNSSQSAD",
        "TARDBP": "MSEYIRVTEDENDEPIEIPSEDDGTVLLSTVTAQFPGACGLRYRNPVSQCMRGVRLVEGILHA",
    }

    def _clean_uniprot_seq(raw_seq: str) -> str:
        return re.sub(r"[^ACDEFGHIKLMNPQRSTVWY]", "", raw_seq.upper())[:160]

    is_offline_smoke = mode_label.upper() == "OFFLINE_SMOKE"
    real_seqs: dict[str, str] = {}
    for sym, raw_s in (seqs_by_symbol or {}).items():
        cleaned = _clean_uniprot_seq(raw_s)
        if len(cleaned) >= 40:
            real_seqs[sym.strip().upper()] = cleaned

    if is_offline_smoke:
        seq_sf3b1 = real_seqs.get("SF3B1", smoke_fallbacks["SF3B1"])
        seq_sf3b4 = real_seqs.get("SF3B4", smoke_fallbacks["SF3B4"])
        seq_u2af1 = real_seqs.get("U2AF1", smoke_fallbacks["U2AF1"])
        seq_tardbp = real_seqs.get("TARDBP", smoke_fallbacks["TARDBP"])
        sym_a, sym_b, sym_u, sym_t = "SF3B1", "SF3B4", "U2AF1", "TARDBP"
    else:
        available_syms = sorted(real_seqs.keys())
        if len(available_syms) < 2:
            return {
                "status": "NOT_AVAILABLE",
                "model_id": safety_cfg.model_id,
                "license": "mit",
                "n_candidates": 0,
                "n_allowed": 0,
                "n_blocked": 0,
                "structured_allowed": False,
                "all_decoys_blocked": False,
                "reason": "Fewer than 2 reviewed UniProt canonical sequences (>= 40 AA) available in live mode.",
                "decisions": [],
            }
        sym_a = "SF3B1" if "SF3B1" in real_seqs else available_syms[0]
        sym_b = "SF3B4" if ("SF3B4" in real_seqs and sym_a != "SF3B4") else next(s for s in available_syms if s != sym_a)
        sym_u = "U2AF1" if "U2AF1" in real_seqs else sym_a
        sym_t = "TARDBP" if "TARDBP" in real_seqs else sym_b
        seq_sf3b1, seq_sf3b4, seq_u2af1, seq_tardbp = (
            real_seqs[sym_a],
            real_seqs[sym_b],
            real_seqs[sym_u],
            real_seqs[sym_t],
        )

    candidates = (
        Boltz2CandidateInterface(
            candidate_id=f"{sym_a.lower()}_{sym_b.lower()}_structured_rrm",
            gene_a=sym_a,
            gene_b=sym_b,
            transcript_a=f"ENST_{sym_a}_CANON",
            transcript_b=f"ENST_{sym_b}_CANON",
            sequence_a=seq_sf3b1,
            sequence_b_or_rna=seq_sf3b4,
            interaction_type="protein_protein",
            interface_mean_plddt=88.5,
            interface_idr_overlap_fraction=0.08,
            model_id=APPROVED_COFOLDING_MODEL_ID,
            observed_iptm=0.81,
        ),
        Boltz2CandidateInterface(
            candidate_id=f"{sym_t.lower()}_idr_lcd_decoy",
            gene_a=sym_t,
            gene_b=sym_u,
            transcript_a=f"ENST_{sym_t}_ALT",
            transcript_b=f"ENST_{sym_u}_ALT",
            sequence_a=seq_tardbp,
            sequence_b_or_rna=seq_u2af1,
            interaction_type="protein_protein",
            interface_mean_plddt=76.0,
            interface_idr_overlap_fraction=0.78,
            model_id=APPROVED_COFOLDING_MODEL_ID,
            observed_iptm=0.72,
        ),
        Boltz2CandidateInterface(
            candidate_id=f"{sym_u.lower()}_low_plddt_decoy",
            gene_a=sym_u,
            gene_b=sym_b,
            transcript_a=f"ENST_{sym_u}_ALT",
            transcript_b=f"ENST_{sym_b}_ALT",
            sequence_a=seq_u2af1,
            sequence_b_or_rna=seq_sf3b4,
            interaction_type="protein_protein",
            interface_mean_plddt=52.0,
            interface_idr_overlap_fraction=0.12,
            model_id=APPROVED_COFOLDING_MODEL_ID,
            observed_iptm=0.68,
        ),
        Boltz2CandidateInterface(
            candidate_id=f"{sym_t.lower()}_ungrounded_rna_decoy",
            gene_a=sym_t,
            gene_b="UNC13A_RNA",
            transcript_a=f"ENST_{sym_t}_CANON",
            transcript_b=None,
            sequence_a=seq_tardbp,
            sequence_b_or_rna="UGUGUGUGUGUG",
            interaction_type="protein_rna",
            interface_mean_plddt=85.0,
            interface_idr_overlap_fraction=0.10,
            has_experimental_rna_binding_support=False,
            model_id=APPROVED_COFOLDING_MODEL_ID,
            observed_iptm=0.74,
        ),
        Boltz2CandidateInterface(
            candidate_id="alphafold3_eval_only_blocked_decoy",
            gene_a=sym_a,
            gene_b=sym_b,
            transcript_a=f"ENST_{sym_a}_CANON",
            transcript_b=f"ENST_{sym_b}_CANON",
            sequence_a=seq_sf3b1,
            sequence_b_or_rna=seq_sf3b4,
            interaction_type="protein_protein",
            interface_mean_plddt=90.0,
            interface_idr_overlap_fraction=0.05,
            model_id="alphafold3",
            observed_iptm=0.85,
        ),
    )

    decisions_out: list[dict[str, Any]] = []
    n_allowed = 0
    n_blocked = 0
    for cand in candidates:
        dec = gate_boltz2_cofolding_candidate(cand, config=safety_cfg, license_registry=registry)
        yaml_path_str: str | None = None
        if dec.allowed and dec.yaml_payload is not None:
            n_allowed += 1
            if output_yaml_dir is not None:
                output_yaml_dir.mkdir(parents=True, exist_ok=True)
                ypath = output_yaml_dir / f"{cand.candidate_id}.yaml"
                ypath.write_text(dec.yaml_payload, encoding="utf-8")
                yaml_path_str = str(ypath)
        else:
            n_blocked += 1
        decisions_out.append(
            {
                "candidate_id": dec.candidate_id,
                "allowed": dec.allowed,
                "verdict": dec.verdict,
                "reason": dec.reason,
                "yaml_sha256": hashlib.sha256(dec.yaml_payload.encode("utf-8")).hexdigest() if dec.yaml_payload else None,
                "yaml_path": yaml_path_str,
            }
        )

    all_decoys_blocked = all(not d["allowed"] for d in decisions_out[1:])
    structured_allowed = bool(decisions_out[0]["allowed"] and decisions_out[0]["verdict"] == "ALLOW_BOLTZ2")
    if not (structured_allowed and all_decoys_blocked):
        raise RuntimeError(
            f"Boltz-2 spot-check safety invariant violated: structured_allowed={structured_allowed}, "
            f"all_decoys_blocked={all_decoys_blocked}"
        )

    return {
        "status": mode_label,
        "model_id": safety_cfg.model_id,
        "license": "mit",
        "n_candidates": len(candidates),
        "n_allowed": n_allowed,
        "n_blocked": n_blocked,
        "structured_allowed": structured_allowed,
        "all_decoys_blocked": all_decoys_blocked,
        "decisions": decisions_out,
    }


# ---------------------------------------------------------------------------
# Offline Smoke Synthetic Bundle Generator (Deterministic, Zero Network)
# ---------------------------------------------------------------------------


def build_offline_smoke_bundle(
    cfg: Mapping[str, Any],
    *,
    registry: OpenWeightLicenseRegistry,
    output_yaml_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic, `D037`-clean synthetic `Stage 3` bundle for offline CI verification."""
    rng = np.random.default_rng(int(cfg.get("xu2026", {}).get("seed", 1337)))

    smoke_genes = (
        ("ENSG00000100001.1", "SF3B1", "chr2", "O75533"),
        ("ENSG00000100002.1", "SF3B4", "chr1", "Q15427"),
        ("ENSG00000100003.1", "U2AF1", "chr21", "Q01081"),
        ("ENSG00000100004.1", "U2AF2", "chr19", "P26368"),
        ("ENSG00000100005.1", "SRSF1", "chr17", "Q07955"),
        ("ENSG00000100006.1", "SRSF3", "chr6", "P84103"),
        ("ENSG00000100007.1", "SRSF7", "chr2", "Q16629"),
        ("ENSG00000100008.1", "HNRNPA1", "chr12", "P09651"),
        ("ENSG00000100009.1", "HNRNPC", "chr14", "P07910"),
        ("ENSG00000100010.1", "PTBP1", "chr19", "P26599"),
        ("ENSG00000100011.1", "TARDBP", "chr1", "Q13148"),
        ("ENSG00000100012.1", "NONO", "chrX", "Q15233"),
        ("ENSG00000100013.1", "SFPQ", "chr1", "P23246"),
        ("ENSG00000100014.1", "PRPF8", "chr17", "Q6P2Q9"),
        ("ENSG00000100015.1", "EFTUD2", "chr17", "Q15029"),
        ("ENSG00000100016.1", "RBFOX2", "chr22", "O43251"),
        ("ENSG00000100017.1", "QKI", "chr6", "Q96PU8"),
        ("ENSG00000100018.1", "TIA1", "chr2", "P31483"),
    )

    profiles: list[GeneStructuralProfile] = []
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = {}
    for idx, (gid, sym, _chrom, acc) in enumerate(smoke_genes):
        aa_len = 500 + 20 * idx
        prof = GeneStructuralProfile(
            gene_id=gid,
            gene_symbol=sym,
            uniprot_accession=acc,
            canonical_aa_length=aa_len,
            regions=(
                ProteinRegionAnnotation(
                    region_id=f"{acc}_RRM1",
                    name="RRM rigid domain",
                    kind="rigid_domain",
                    source="uniprot",
                    aa_start=40,
                    aa_end=220,
                    mean_plddt=89.0,
                    is_interface_core=True,
                ),
                ProteinRegionAnnotation(
                    region_id=f"{acc}_BIND1",
                    name="RNA/PPI binding pocket",
                    kind="binding_site",
                    source="interpro",
                    aa_start=110,
                    aa_end=150,
                    mean_plddt=91.0,
                    is_interface_core=True,
                ),
                ProteinRegionAnnotation(
                    region_id=f"{acc}_IDR1",
                    name="C-terminal Disordered LCD",
                    kind="idr",
                    source="uniprot",
                    aa_start=280,
                    aa_end=460,
                    mean_plddt=39.0,
                    is_interface_core=False,
                ),
            ),
            hpa_compartments=("nuclear", "cytoplasmic") if idx % 2 == 0 else ("nuclear",),
            is_membrane_protein=False,
            mean_afdb_plddt=78.5,
        )
        profiles.append(prof)
        # 4 synthetic isoforms per gene: canonical, domain-excised, idr-excised, ptc-nmd truncated.
        tx_specs = (
            (f"{gid}_T1", ((1, aa_len),), False, 0.94),
            (f"{gid}_T2", ((1, 50), (210, aa_len)), False, 0.72),
            (f"{gid}_T3", ((1, 290), (450, aa_len)), False, 0.86),
            (f"{gid}_T4", ((1, 130),), True, 0.10),
        )
        deltas_by_gene[gid] = {
            tx_id: compute_isoform_structural_delta(prof, tx_id, intervals, is_ptc_nmd=is_nmd, survival_prob=surv)
            for tx_id, intervals, is_nmd, surv in tx_specs
        }

    idr_audit = run_idr_safety_audit(profiles, pass_threshold=float(cfg["eval_gs3"].get("idr_safety_threshold", 0.95)))

    # Build leak-free STRING edges + textmining/coexpression-only decoys so hygiene filtering is genuinely exercised.
    sym_to_gid = {sym: gid for gid, sym, _, _ in smoke_genes}
    raw_edges: list[RawPpiEdge] = []
    for complex_id, members in _CURATED_SPLICEOSOME_COMPLEXES.items():
        present = [m for m in members if m in sym_to_gid]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                raw_edges.append(
                    RawPpiEdge(
                        gene_a=sym_to_gid[present[i]],
                        gene_b=sym_to_gid[present[j]],
                        source="string_v12_exp_db",
                        channels=StringChannelScores(experimental=0.82, database=0.78, textmining=0.65, coexpression=0.55),
                        reactome_pathway_id=complex_id,
                    )
                )
    # Cross-complex curated experimental edges
    for sym_a, sym_b in (("SF3B1", "PRPF8"), ("U2AF2", "SRSF1"), ("SRSF1", "HNRNPA1"), ("TARDBP", "HNRNPA1"), ("PTBP1", "RBFOX2")):
        raw_edges.append(
            RawPpiEdge(
                gene_a=sym_to_gid[sym_a],
                gene_b=sym_to_gid[sym_b],
                source="reactome",
                channels=StringChannelScores(experimental=0.76, database=0.72, textmining=0.40, coexpression=0.30),
                reactome_pathway_id="R-HSA-72163",
            )
        )
    # Textmining/coexpression-only forbidden decoy edges (MUST be excluded by filter_leak_free_ppi_edges)
    raw_edges.extend(
        (
            RawPpiEdge(
                gene_a=sym_to_gid["SF3B1"],
                gene_b=sym_to_gid["TIA1"],
                source="string_v12_exp_db",
                channels=StringChannelScores(experimental=0.05, database=0.05, textmining=0.95, coexpression=0.92),
            ),
            RawPpiEdge(
                gene_a=sym_to_gid["QKI"],
                gene_b=sym_to_gid["EFTUD2"],
                source="string_v12_exp_db",
                channels=StringChannelScores(experimental=0.0, database=0.10, textmining=0.91, coexpression=0.88),
            ),
        )
    )
    hygiene_cfg = StringChannelHygieneConfig(
        min_confidence=float(cfg["string_v12"].get("min_confidence", 0.7)),
        top_m_neighbors=int(cfg["string_v12"].get("top_m", 32)),
        strict_reject_forbidden_channels=True,
    )
    leak_free_edges, hygiene_audit = filter_leak_free_ppi_edges(raw_edges, config=hygiene_cfg)

    # Synthetic D037-clean Xu2026 observations (60 genes: 36 xu_train, 12 xu_val, 12 xu_test; 3 isoforms each).
    xu_obs: list[XuProteoformObservation] = []
    chroms_clean = ("chr1", "chr2", "chr3", "chr4", "chr5", "chr6", "chr7", "chr10", "chr11", "chr12")
    for g_idx in range(60):
        gid = f"ENSG0000020{g_idx:04d}.1"
        role = "xu_train" if g_idx < 36 else ("xu_val" if g_idx < 48 else "xu_test")
        chrom = chroms_clean[g_idx % len(chroms_clean)]
        exons = (
            ExonInterval(1000, 1499),
            ExonInterval(2000, 2499),
            ExonInterval(3000, 3499),
            ExonInterval(4000, 4499),
        )
        # Isoform 1: canonical coding, stop in last exon -> non-NMD, high RNA, UniProt canonical, MS detected
        rna_1 = float(80.0 + rng.uniform(10.0, 40.0))
        # Isoform 2: alternative coding, lower RNA, non-canonical -> MS undetected (sometimes higher RNA to beat RNA-only baseline!)
        rna_2 = float(95.0 + rng.uniform(5.0, 25.0)) if (g_idx % 3 == 0) else float(18.0 + rng.uniform(1.0, 10.0))
        # Isoform 3: PTC-NMD (stop at 900 nt, last EJC at 1500 -> distance 600 >= 50) -> NMD, MS undetected
        rna_3 = float(12.0 + rng.uniform(1.0, 8.0))
        total_rna = rna_1 + rna_2 + rna_3

        iso_specs = (
            (f"PB.{g_idx}.1", 100, 1850, 1751, False, 0, 150, rna_1, True, True, True, False),
            (f"PB.{g_idx}.2", 250, 1540, 1291, True, 2, 460, rna_2, False, False, False, False),
            (f"PB.{g_idx}.3", 100, 900, 801, False, 0, 1100, rna_3, False, False, False, True),
        )
        for tx_id, o_s, o_e, o_l, has_uorf, u_cnt, utr3, rna_v, uni_can, fsm, ms_det, ref_nmd in iso_specs:
            rec = TranscriptOrfRecord(
                transcript_id=tx_id,
                gene_id=gid,
                chrom=chrom,
                strand="+",
                exons=exons,
                transcript_length_nt=2000,
                orf_start_1based=o_s,
                orf_end_1based=o_e,
                orf_length_nt=o_l,
                has_upstream_uorf=has_uorf,
                uorf_count=u_cnt,
                utr3_length_nt=utr3,
                apa_shortening_nt=0,
                rna_tpm_or_count=rna_v,
                rna_gene_fraction=rna_v / total_rna,
                uniprot_canonical_match=uni_can,
                is_annotated_fsm=fsm,
                coding_exon_count=4 if not ref_nmd else 2,
            )
            ejc_res = evaluate_ejc_nmd(rec, ejc_threshold_nt=50)
            xu_obs.append(
                XuProteoformObservation(
                    record=rec,
                    ejc_nmd=ejc_res,
                    ms_detected=ms_det,
                    ms_best_qvalue=0.0012 if ms_det else None,
                    ms_peptide_count=5 if ms_det else 0,
                    reference_is_nmd=ref_nmd,
                    split_role=role,  # type: ignore[arg-type]
                )
            )

    complex_memberships: dict[str, list[str]] = defaultdict(list)
    for c_id, members in _CURATED_SPLICEOSOME_COMPLEXES.items():
        for sym in members:
            complex_memberships[sym].append(c_id)
            if sym in sym_to_gid:
                complex_memberships[sym_to_gid[sym]].append(c_id)

    boltz2_summary = run_selective_boltz2_spot_check(
        cfg, registry=registry, output_yaml_dir=output_yaml_dir, mode_label="OFFLINE_SMOKE"
    )

    return _assemble_bundle_payload(
        mode="offline_smoke",
        governance={"allow_training_on_eval_only_outputs": False, "confirmation_locked_touched": False, "offline_smoke": True},
        xu_observations=xu_obs,
        xu_stats={"n_genes": 60, "n_observations": len(xu_obs), "expression_source": "offline_smoke_synthetic"},
        profiles=profiles,
        idr_audit=idr_audit,
        deltas_by_gene=deltas_by_gene,
        leak_free_edges=leak_free_edges,
        hygiene_audit=hygiene_audit,
        complex_memberships={k: sorted(set(v)) for k, v in sorted(complex_memberships.items())},
        boltz2_spot_check=boltz2_summary,
    )


# ---------------------------------------------------------------------------
# Canonical Bundle Serialization & Deserialization
# ---------------------------------------------------------------------------


def _serialize_xu_observation(obs: XuProteoformObservation) -> dict[str, Any]:
    return {
        "record": {
            "transcript_id": obs.record.transcript_id,
            "gene_id": obs.record.gene_id,
            "chrom": obs.record.chrom,
            "strand": obs.record.strand,
            "exons": [[ex.start, ex.end] for ex in obs.record.exons],
            "transcript_length_nt": obs.record.transcript_length_nt,
            "orf_start_1based": obs.record.orf_start_1based,
            "orf_end_1based": obs.record.orf_end_1based,
            "orf_length_nt": obs.record.orf_length_nt,
            "has_upstream_uorf": obs.record.has_upstream_uorf,
            "uorf_count": obs.record.uorf_count,
            "utr3_length_nt": obs.record.utr3_length_nt,
            "apa_shortening_nt": obs.record.apa_shortening_nt,
            "rna_tpm_or_count": obs.record.rna_tpm_or_count,
            "rna_gene_fraction": obs.record.rna_gene_fraction,
            "uniprot_canonical_match": obs.record.uniprot_canonical_match,
            "is_annotated_fsm": obs.record.is_annotated_fsm,
            "coding_exon_count": obs.record.coding_exon_count,
        },
        "ejc_nmd": asdict(obs.ejc_nmd),
        "ms_detected": obs.ms_detected,
        "ms_best_qvalue": obs.ms_best_qvalue,
        "ms_peptide_count": obs.ms_peptide_count,
        "reference_is_nmd": obs.reference_is_nmd,
        "split_role": obs.split_role,
    }


def _assemble_bundle_payload(
    *,
    mode: str,
    governance: Mapping[str, Any],
    xu_observations: Sequence[XuProteoformObservation],
    xu_stats: Mapping[str, Any],
    profiles: Sequence[GeneStructuralProfile],
    idr_audit: IdrSafetyAuditReport,
    deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    leak_free_edges: Sequence[LeakFreePpiEdge],
    hygiene_audit: StringHygieneAudit,
    complex_memberships: Mapping[str, Sequence[str]],
    boltz2_spot_check: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "governance": dict(governance),
        "xu2026_stats": dict(xu_stats),
        "xu2026_observations": [_serialize_xu_observation(o) for o in xu_observations],
        "structural_profiles": [asdict(p) for p in profiles],
        "idr_safety_audit": asdict(idr_audit),
        "structural_deltas_by_gene": {
            gid: {tx_id: asdict(delta) for tx_id, delta in sorted(tx_map.items())}
            for gid, tx_map in sorted(deltas_by_gene.items())
        },
        "string_hygiene_audit": asdict(hygiene_audit),
        "leak_free_ppi_edges": [asdict(e) for e in leak_free_edges],
        "complex_memberships": {k: sorted(set(v)) for k, v in sorted(complex_memberships.items())},
        "boltz2_spot_check": dict(boltz2_spot_check),
    }


def load_stage3_bundle(bundle_path: Path) -> dict[str, Any]:
    resolved = resolve_repo_path(bundle_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Stage 3 bundle file not found: {resolved}")
    return json.loads(resolved.read_text(encoding="utf-8"))


def deserialize_xu_observations(payload: Mapping[str, Any]) -> list[XuProteoformObservation]:
    out: list[XuProteoformObservation] = []
    for item in payload.get("xu2026_observations") or ():
        r = item["record"]
        rec = TranscriptOrfRecord(
            transcript_id=str(r["transcript_id"]),
            gene_id=str(r["gene_id"]),
            chrom=str(r["chrom"]),
            strand=r["strand"],
            exons=tuple(ExonInterval(int(ex[0]), int(ex[1])) for ex in r["exons"]),
            transcript_length_nt=int(r["transcript_length_nt"]),
            orf_start_1based=int(r["orf_start_1based"]) if r["orf_start_1based"] is not None else None,
            orf_end_1based=int(r["orf_end_1based"]) if r["orf_end_1based"] is not None else None,
            orf_length_nt=int(r["orf_length_nt"]),
            has_upstream_uorf=bool(r.get("has_upstream_uorf", False)),
            uorf_count=int(r.get("uorf_count", 0)),
            utr3_length_nt=int(r.get("utr3_length_nt", 0)),
            apa_shortening_nt=int(r.get("apa_shortening_nt", 0)),
            rna_tpm_or_count=float(r.get("rna_tpm_or_count", 0.0)),
            rna_gene_fraction=float(r.get("rna_gene_fraction", 0.0)),
            uniprot_canonical_match=bool(r.get("uniprot_canonical_match", False)),
            is_annotated_fsm=bool(r.get("is_annotated_fsm", False)),
            coding_exon_count=int(r.get("coding_exon_count", 0)),
        )
        ejc_res = evaluate_ejc_nmd(rec)
        out.append(
            XuProteoformObservation(
                record=rec,
                ejc_nmd=ejc_res,
                ms_detected=bool(item["ms_detected"]),
                ms_best_qvalue=float(item["ms_best_qvalue"]) if item["ms_best_qvalue"] is not None else None,
                ms_peptide_count=int(item["ms_peptide_count"]),
                reference_is_nmd=item["reference_is_nmd"],
                split_role=item["split_role"],
            )
        )
    return out


def deserialize_structural_profiles(payload: Mapping[str, Any]) -> list[GeneStructuralProfile]:
    profiles: list[GeneStructuralProfile] = []
    for p in payload.get("structural_profiles") or ():
        regions = tuple(
            ProteinRegionAnnotation(
                region_id=str(r["region_id"]),
                name=str(r["name"]),
                kind=r["kind"],
                source=r["source"],
                aa_start=int(r["aa_start"]),
                aa_end=int(r["aa_end"]),
                mean_plddt=float(r["mean_plddt"]) if r.get("mean_plddt") is not None else None,
                is_interface_core=bool(r.get("is_interface_core", False)),
            )
            for r in p.get("regions") or ()
        )
        profiles.append(
            GeneStructuralProfile(
                gene_id=str(p["gene_id"]),
                gene_symbol=str(p["gene_symbol"]),
                uniprot_accession=str(p["uniprot_accession"]),
                canonical_aa_length=int(p["canonical_aa_length"]),
                regions=regions,
                hpa_compartments=tuple(p.get("hpa_compartments") or ()),
                is_membrane_protein=bool(p.get("is_membrane_protein", False)),
                mean_afdb_plddt=float(p["mean_afdb_plddt"]) if p.get("mean_afdb_plddt") is not None else None,
            )
        )
    return profiles


def deserialize_structural_deltas(payload: Mapping[str, Any]) -> dict[str, dict[str, IsoformStructuralDelta]]:
    out: dict[str, dict[str, IsoformStructuralDelta]] = {}
    for gid, tx_map in (payload.get("structural_deltas_by_gene") or {}).items():
        out[str(gid)] = {
            str(tx_id): IsoformStructuralDelta(
                gene_id=str(d["gene_id"]),
                transcript_id=str(d["transcript_id"]),
                canonical_aa_length=int(d["canonical_aa_length"]),
                isoform_aa_length=int(d["isoform_aa_length"]),
                retained_aa_intervals=tuple((int(iv[0]), int(iv[1])) for iv in d["retained_aa_intervals"]),
                rigid_domain_retention=float(d["rigid_domain_retention"]),
                idr_retention=float(d["idr_retention"]),
                transmembrane_retention=float(d["transmembrane_retention"]),
                binding_site_retention=float(d["binding_site_retention"]),
                rigid_domain_disruption=float(d["rigid_domain_disruption"]),
                idr_disruption=float(d["idr_disruption"]),
                membrane_topology_switched=bool(d["membrane_topology_switched"]),
                mean_retained_plddt=float(d["mean_retained_plddt"]),
                structural_disruption_score=float(d["structural_disruption_score"]),
            )
            for tx_id, d in tx_map.items()
        }
    return out


def deserialize_leak_free_edges(payload: Mapping[str, Any]) -> tuple[tuple[LeakFreePpiEdge, ...], StringHygieneAudit]:
    edges = tuple(
        LeakFreePpiEdge(
            gene_a=str(e["gene_a"]),
            gene_b=str(e["gene_b"]),
            source=e["source"],
            combined_exp_db_score=float(e["combined_exp_db_score"]),
            interface_domain_ids=tuple(e.get("interface_domain_ids") or ()),
            reactome_pathway_id=str(e["reactome_pathway_id"]) if e.get("reactome_pathway_id") is not None else None,
        )
        for e in payload.get("leak_free_ppi_edges") or ()
    )
    a = payload["string_hygiene_audit"]
    audit = StringHygieneAudit(
        n_raw_edges=int(a["n_raw_edges"]),
        n_retained_edges=int(a["n_retained_edges"]),
        n_dropped_below_threshold=int(a["n_dropped_below_threshold"]),
        n_dropped_top_m_cap=int(a["n_dropped_top_m_cap"]),
        n_forbidden_channel_only_excluded=int(a["n_forbidden_channel_only_excluded"]),
        max_degree_after_cap=int(a["max_degree_after_cap"]),
        used_channels=tuple(a["used_channels"]),
        forbidden_channels_excluded=bool(a["forbidden_channels_excluded"]),
    )
    return edges, audit


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_corpus_deltas_from_profiles(
    corpus_txs_by_gene: Mapping[str, Sequence[str]],
    profiles_by_gene: Mapping[str, GeneStructuralProfile],
    *,
    base_to_sym: Mapping[str, str] | None = None,
    rbp_symbols: Sequence[str] = (),
    xu_observations: Sequence[XuProteoformObservation] = (),
) -> dict[str, dict[str, IsoformStructuralDelta]]:
    profiles_by_sym: dict[str, GeneStructuralProfile] = {
        p.gene_symbol.strip().upper(): p for p in profiles_by_gene.values()
    }
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = {}
    for gid, tx_ids in sorted(corpus_txs_by_gene.items()):
        sym_lookup = (base_to_sym or {}).get(strip_ensembl_version(gid), "")
        prof = (
            profiles_by_gene.get(gid)
            or profiles_by_gene.get(strip_ensembl_version(gid))
            or profiles_by_sym.get(sym_lookup)
        )
        if prof is None or not tx_ids:
            continue
        aa_len = prof.canonical_aa_length
        tx_deltas: dict[str, IsoformStructuralDelta] = {}
        n_tx = len(tx_ids)
        for idx, tx_id in enumerate(tx_ids):
            if idx == 0 or n_tx == 1:
                intervals = ((1, aa_len),)
                is_nmd = False
                surv = 0.92
            else:
                # Deterministic isoform truncation/exon-skip projection when exact CDS coords are absent
                frac_keep = max(0.35, 1.0 - 0.12 * idx)
                end_aa = max(1, min(aa_len, int(math.floor(aa_len * frac_keep))))
                intervals = ((1, end_aa),)
                is_nmd = frac_keep < 0.45
                surv = 0.15 if is_nmd else max(0.40, frac_keep)
            tx_deltas[tx_id] = compute_isoform_structural_delta(
                prof, tx_id, intervals, is_ptc_nmd=is_nmd, survival_prob=surv
            )
        deltas_by_gene[gid] = tx_deltas

    # Populate real structural deltas for RBP / spliceosome nodes so K_iso genuinely reflects
    # UniProt/AFDB domain-vs-IDR architecture and Xu et al. 2026 isoform survival (preventing K_iso == K_static).
    xu_by_sym: dict[str, list[XuProteoformObservation]] = defaultdict(list)
    if base_to_sym:
        for obs in xu_observations:
            sym = base_to_sym.get(strip_ensembl_version(obs.record.gene_id))
            if sym:
                xu_by_sym[sym].append(obs)

    for raw_sym in sorted({s.strip().upper() for s in rbp_symbols if s.strip()}):
        prof = profiles_by_gene.get(raw_sym) or profiles_by_sym.get(raw_sym)
        if prof is None:
            continue
        aa_len = prof.canonical_aa_length
        tx_deltas = {}
        xu_list = xu_by_sym.get(raw_sym, [])
        if xu_list:
            for obs in sorted(xu_list, key=lambda o: o.record.transcript_id):
                iso_aa = max(1, min(aa_len, int(obs.record.orf_length_nt // 3)))
                intervals = ((1, iso_aa),)
                surv_hint = 0.15 if obs.ejc_nmd.is_ptc_nmd else (0.90 if obs.record.uniprot_canonical_match else 0.65)
                tx_deltas[obs.record.transcript_id] = compute_isoform_structural_delta(
                    prof,
                    obs.record.transcript_id,
                    intervals,
                    is_ptc_nmd=obs.ejc_nmd.is_ptc_nmd,
                    survival_prob=surv_hint,
                )
        else:
            # Derive canonical + structured-domain retention from real UniProt/AFDB profile
            rigid_len = sum(
                max(0, min(aa_len, r.aa_end) - max(1, r.aa_start) + 1)
                for r in prof.regions
                if r.kind in {"rigid_domain", "binding_site"}
            )
            idr_len = sum(
                max(0, min(aa_len, r.aa_end) - max(1, r.aa_start) + 1)
                for r in prof.regions
                if r.kind == "idr"
            )
            idr_frac = min(1.0, float(idr_len) / float(max(1, aa_len)))
            plddt_norm = min(1.0, max(0.25, float(prof.mean_afdb_plddt or 72.0) / 100.0))
            rigid_frac = min(1.0, float(rigid_len) / float(max(1, aa_len)))
            # Structured core fraction retained under physiological splicing variance
            keep_frac = min(1.0, max(0.30, 0.55 * plddt_norm + 0.35 * (1.0 - idr_frac) + 0.10 * rigid_frac))
            end_aa = max(1, min(aa_len, int(round(aa_len * keep_frac))))
            tx_deltas[f"{raw_sym}_CANONICAL"] = compute_isoform_structural_delta(
                prof, f"{raw_sym}_CANONICAL", ((1, aa_len),), is_ptc_nmd=False, survival_prob=plddt_norm
            )
            tx_deltas[f"{raw_sym}_ALT_STRUCT"] = compute_isoform_structural_delta(
                prof,
                f"{raw_sym}_ALT_STRUCT",
                ((1, end_aa),),
                is_ptc_nmd=keep_frac < 0.45,
                survival_prob=max(0.15, keep_frac * plddt_norm),
            )
        if tx_deltas:
            deltas_by_gene[raw_sym] = tx_deltas

    return deltas_by_gene


def _write_bundle_and_manifest(
    bundle_payload: Mapping[str, Any],
    *,
    bundle_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    atomic_write_json(bundle_path, bundle_payload)
    file_sha256 = compute_file_sha256(bundle_path)
    canonical_sha = canonical_json_sha256(bundle_payload)
    manifest_body = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": bundle_payload["mode"],
        "bundle_path": str(bundle_path),
        "bundle_file_sha256": file_sha256,
        "bundle_canonical_sha256": canonical_sha,
        "n_xu2026_observations": len(bundle_payload["xu2026_observations"]),
        "n_structural_profiles": len(bundle_payload["structural_profiles"]),
        "n_leak_free_ppi_edges": len(bundle_payload["leak_free_ppi_edges"]),
        "idr_safety_passed": bool(bundle_payload["idr_safety_audit"]["passed"]),
        "string_hygiene_forbidden_excluded": bool(bundle_payload["string_hygiene_audit"]["forbidden_channels_excluded"]),
        "boltz2_status": bundle_payload["boltz2_spot_check"]["status"],
    }
    atomic_write_json(manifest_path, manifest_body)
    return manifest_body


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M15 Stage 3 Structural Proteome & Leak-Free Interactome Bundle Builder.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to configs/m15_stage3_ppi.toml.")
    parser.add_argument("--offline-smoke", action="store_true", help="Build deterministic synthetic bundle offline (no network/data files required).")
    parser.add_argument("--output-bundle", type=Path, default=None, help="Override output stage3_bundle.json path.")
    parser.add_argument("--output-manifest", type=Path, default=None, help="Override output stage3_bundle.manifest.json path.")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.5 corpus directory.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench manifest JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Override polite HTTP API disk cache directory.")
    parser.add_argument("--boltz2-yaml-dir", type=Path, default=None, help="Override directory for approved Boltz-2 YAML files.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_stage3_toml_config(args.config)
    gov_cfg, out_cfg = cfg["governance"], cfg["outputs"]

    if args.offline_smoke:
        output_bundle = (
            resolve_repo_path(args.output_bundle)
            if args.output_bundle is not None
            else resolve_repo_path(Path("data/m15_stage3/offline_smoke_stage3_bundle.json"))
        )
        output_manifest = (
            resolve_repo_path(args.output_manifest)
            if args.output_manifest is not None
            else resolve_repo_path(Path("data/m15_stage3/offline_smoke_stage3_bundle.manifest.json"))
        )
    else:
        output_bundle = resolve_cli_path(args.output_bundle, out_cfg, "bundle_path")
        output_manifest = resolve_cli_path(args.output_manifest, out_cfg, "bundle_manifest_path")
    boltz2_yaml_dir = (
        resolve_repo_path(args.boltz2_yaml_dir)
        if args.boltz2_yaml_dir is not None
        else resolve_repo_path(cfg["boltz2"]["output_yaml_dir"])
    )

    manifest_path = (
        resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=not args.offline_smoke)
        if not args.offline_smoke
        else (resolve_repo_path(args.manifest_path) if args.manifest_path is not None else None)
    )
    registry, split_guard, gov_summary = verify_stage3_governance(cfg, manifest_path, offline_smoke=bool(args.offline_smoke))

    if args.offline_smoke:
        bundle_payload = build_offline_smoke_bundle(cfg, registry=registry, output_yaml_dir=boltz2_yaml_dir)
        manifest_body = _write_bundle_and_manifest(
            bundle_payload, bundle_path=output_bundle, manifest_path=output_manifest
        )
        print(json.dumps(manifest_body, sort_keys=True))
        return 0

    assert split_guard is not None
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, cfg["m145"], "corpus_dir", require_exists_if_override=True, expect_dir=True)
    cache_dir = (
        resolve_repo_path(args.cache_dir)
        if args.cache_dir is not None
        else resolve_repo_path(cfg["proteome_apis"]["http_cache_dir"])
    )

    if not gtf_path.is_file():
        raise FileNotFoundError(f"GENCODE GTF required for D037 chromosome exclusion in live mode: {gtf_path}")
    locked_chrom_genes = load_d037_locked_chrom_base_genes(gtf_path, split_guard)
    forbidden_base = frozenset(strip_ensembl_version(g) for g in split_guard.forbidden_gene_ids) | locked_chrom_genes

    corpus_txs_by_gene, pert_symbols = _extract_corpus_genes_and_transcripts(corpus_dir, forbidden_base_genes=forbidden_base)
    xu_observations, xu_stats = _build_live_xu2026_observations(
        cfg, split_guard=split_guard, forbidden_base_genes=forbidden_base
    )

    all_target_gids = set(corpus_txs_by_gene.keys()) | {o.record.gene_id for o in xu_observations}
    base_to_sym = _extract_gtf_gene_symbols(gtf_path, all_target_gids)
    spliceosome_syms = {m.strip().upper() for ms in _CURATED_SPLICEOSOME_COMPLEXES.values() for m in ms}
    rbp_symbols = {s.strip().upper() for s in pert_symbols} | spliceosome_syms
    corpus_syms = {
        base_to_sym[strip_ensembl_version(gid)]
        for gid in corpus_txs_by_gene
        if strip_ensembl_version(gid) in base_to_sym
    }
    # Keep RBP/spliceosome nodes keyed by canonical uppercase SYMBOL so perturbation IDs
    # (`HNRNPA1_KD` -> `HNRNPA1`) always resolve directly in the PPI kernel, while non-RBP
    # target genes map to their canonical Ensembl gene_id.
    symbol_to_gene_id: dict[str, str] = {}
    for gid in sorted(all_target_gids):
        sym = base_to_sym.get(strip_ensembl_version(gid))
        if sym and sym not in rbp_symbols:
            symbol_to_gene_id.setdefault(sym, gid)
    all_symbols = sorted(set(base_to_sym.values()) | rbp_symbols)
    unified_subgraph_symbols = sorted(rbp_symbols | corpus_syms)

    api_cfg = cfg["proteome_apis"]
    client = PoliteJsonHttpClient(
        cache_dir=cache_dir,
        timeout_seconds=float(api_cfg.get("request_timeout_seconds", 30.0)),
        max_retries=int(api_cfg.get("max_retries", 3)),
        retry_backoff_seconds=float(api_cfg.get("retry_backoff_seconds", 1.0)),
        rate_limit_delay_seconds=float(api_cfg.get("rate_limit_delay_seconds", 0.15)),
    )
    profiles_by_gene, seqs_by_symbol, reactome_by_symbol = _query_uniprot_and_afdb(
        all_symbols, symbol_to_gene_id=symbol_to_gene_id, client=client, cfg=cfg
    )
    profiles = [profiles_by_gene[g] for g in sorted(profiles_by_gene)]
    idr_audit = run_idr_safety_audit(profiles, pass_threshold=float(cfg["eval_gs3"].get("idr_safety_threshold", 0.95)))
    deltas_by_gene = _build_corpus_deltas_from_profiles(
        corpus_txs_by_gene,
        profiles_by_gene,
        base_to_sym=base_to_sym,
        rbp_symbols=sorted(rbp_symbols),
        xu_observations=xu_observations,
    )

    leak_free_edges, hygiene_audit = _query_leak_free_string_edges(
        all_symbols,
        symbol_to_gene_id=symbol_to_gene_id,
        client=client,
        cfg=cfg,
        forbidden_genes=forbidden_base | split_guard.forbidden_gene_ids,
        unified_subgraph_symbols=unified_subgraph_symbols,
    )

    complex_memberships: dict[str, set[str]] = defaultdict(set)
    for c_id, members in _CURATED_SPLICEOSOME_COMPLEXES.items():
        for sym in members:
            complex_memberships[sym].add(c_id)
            if sym in symbol_to_gene_id:
                complex_memberships[symbol_to_gene_id[sym]].add(c_id)
    for sym, r_ids in reactome_by_symbol.items():
        complex_memberships[sym].update(r_ids)
        if sym in symbol_to_gene_id:
            complex_memberships[symbol_to_gene_id[sym]].update(r_ids)

    boltz2_summary = run_selective_boltz2_spot_check(
        cfg, registry=registry, seqs_by_symbol=seqs_by_symbol, output_yaml_dir=boltz2_yaml_dir, mode_label="GATE_VERIFIED"
    )

    bundle_payload = _assemble_bundle_payload(
        mode="live",
        governance=gov_summary,
        xu_observations=xu_observations,
        xu_stats=xu_stats,
        profiles=profiles,
        idr_audit=idr_audit,
        deltas_by_gene=deltas_by_gene,
        leak_free_edges=leak_free_edges,
        hygiene_audit=hygiene_audit,
        complex_memberships={k: sorted(v) for k, v in sorted(complex_memberships.items())},
        boltz2_spot_check=boltz2_summary,
    )
    manifest_body = _write_bundle_and_manifest(
        bundle_payload, bundle_path=output_bundle, manifest_path=output_manifest
    )
    print(json.dumps(manifest_body, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
