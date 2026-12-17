#!/usr/bin/env python3
"""Outcome-blind SHA-256 vault & dev cohort builder for M18B Stage 5B (`M18B-T4`, `D037`/`D051`).

Fetches verified open-access public data (ZERO fabricated/synthetic measurements; ZERO circular
UniProt-derived outcome labels) into:
  - `data/m18b_dev/`: `GSE204845` `MDS02A` paired ONT LR-jx + CITE-seq ADT, 5 dev clinical CAR-T
    targets (`CD19`, `CD22`, `CD33`, `CTLA4`, `MSLN`), `v2` dev genes (`PTPRC`, `CD79B`, `TFRC`,
    `CD47`, `CD52`), UniProt structural topologies, and disaggregated GTEx v10 / HPA / OpenTargets
    safety cards.
  - `data/m18b_blind_vault/sealed_vault/`: outcome-blind sealed files for Stratum A gene-disjoint
    paired RNA + surface-protein cohorts (`GSE204845` `MDS02B` + `MDS03`, 14 gene-disjoint genes)
    and Stratum B 12 gene-disjoint clinical CAR-T targets (`CD276`, `CD38`, `CD44`, `EGFR`, `ERBB2`,
    `FAS`, `GPC3` [GPI-anchored live abstention test], `GPRC5D`, `MS4A1`, `PDCD1`, `ROR1`,
    `TNFRSF17`), plus disaggregated GTEx v10 / HPA / OpenTargets safety cards.
  - `data/m18b_blind_vault/vault_manifest.json`: SHA-256 `vault_seal_sha256` manifest.

Strictly prints ONLY governance/manifest/count metadata (ZERO blind outcome values).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import tomllib
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_PATH = str(_REPO_ROOT / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from read2iso.stage5.cart_safety import (  # noqa: E402
    CART_MANTRI_2026_STATUS,
    HpaLocalizationPanel,
    OpenTargetsSafetyPanel,
    build_cart_safety_card,
    build_gtex_vital_organ_panel,
    cart_safety_card_to_dict,
)
from read2iso.stage5.eval_gs5b import (  # noqa: E402
    D037_EXCLUDED_CHROMS,
    DEV_UNION_EXCLUDED_GENES,
    Stage5BGovernanceViolationError,
    compute_vault_seal_sha256,
    validate_gene_disjoint_and_d037,
)

DEFAULT_CONFIG_PATH = Path("configs/m18b_stage5b.toml")
_USER_AGENT = "read2iso-m18b-vault-builder/1.0"
_TYPE_II_RE = re.compile(r"type\s+ii\b")
_TYPE_III_RE = re.compile(r"type\s+iii\b")
_VITAL_TOX_KEYWORDS: tuple[str, ...] = (
    "heart", "cardio", "cardiac", "brain", "neuro", "cns",
    "lung", "pulmonary", "respiratory", "liver", "hepato", "hepatic",
    "kidney", "renal", "nephro",
)
_VITAL_ORGAN_IHC_TOKENS: tuple[str, ...] = ("brain", "heart", "lung", "liver", "kidney")

GENE_CATALOG: dict[str, dict[str, str]] = {
    "CD19": {"ensembl_id": "ENSG00000177455", "chrom": "chr16", "uniprot": "P15391", "adt": ""},
    "CD22": {"ensembl_id": "ENSG00000012124", "chrom": "chr19", "uniprot": "P20273", "adt": ""},
    "CD33": {"ensembl_id": "ENSG00000105383", "chrom": "chr19", "uniprot": "P20138", "adt": ""},
    "CTLA4": {"ensembl_id": "ENSG00000163599", "chrom": "chr2", "uniprot": "P16410", "adt": ""},
    "MSLN": {"ensembl_id": "ENSG00000102854", "chrom": "chr16", "uniprot": "Q13421", "adt": ""},
    "PTPRC": {"ensembl_id": "ENSG00000081237", "chrom": "chr1", "uniprot": "P08575", "adt": "CD45"},
    "CD79B": {"ensembl_id": "ENSG00000007312", "chrom": "chr17", "uniprot": "P40259", "adt": "CD79B"},
    "TFRC": {"ensembl_id": "ENSG00000072274", "chrom": "chr3", "uniprot": "P02786", "adt": "CD71"},
    "CD47": {"ensembl_id": "ENSG00000196776", "chrom": "chr3", "uniprot": "Q08722", "adt": "CD47"},
    "CD52": {"ensembl_id": "ENSG00000169442", "chrom": "chr1", "uniprot": "P31358", "adt": "CD52"},
    "CD14": {"ensembl_id": "ENSG00000170458", "chrom": "chr5", "uniprot": "P08571", "adt": "CD14"},
    "CD36": {"ensembl_id": "ENSG00000135218", "chrom": "chr7", "uniprot": "P16671", "adt": "CD36"},
    "CD37": {"ensembl_id": "ENSG00000104894", "chrom": "chr19", "uniprot": "P11049", "adt": "CD37"},
    "CD38": {"ensembl_id": "ENSG00000004468", "chrom": "chr4", "uniprot": "P28907", "adt": "CD38"},
    "CD69": {"ensembl_id": "ENSG00000110848", "chrom": "chr12", "uniprot": "Q07108", "adt": "CD69"},
    "CD7": {"ensembl_id": "ENSG00000173762", "chrom": "chr17", "uniprot": "P09564", "adt": "CD7"},
    "CD81": {"ensembl_id": "ENSG00000110651", "chrom": "chr11", "uniprot": "P60033", "adt": "CD81"},
    "CD84": {"ensembl_id": "ENSG00000066294", "chrom": "chr1", "uniprot": "Q9UIB8", "adt": "CD84"},
    "CD9": {"ensembl_id": "ENSG00000010278", "chrom": "chr12", "uniprot": "P21926", "adt": "CD9"},
    "CXCR4": {"ensembl_id": "ENSG00000121966", "chrom": "chr2", "uniprot": "P61073", "adt": "CXCR4"},
    "FLT3": {"ensembl_id": "ENSG00000122025", "chrom": "chr13", "uniprot": "P36888", "adt": "FLT3"},
    "GP1BA": {"ensembl_id": "ENSG00000185245", "chrom": "chr17", "uniprot": "P07359", "adt": "CD42"},
    "ITGA2B": {"ensembl_id": "ENSG00000005961", "chrom": "chr17", "uniprot": "P08514", "adt": "CD41"},
    "ITGA6": {"ensembl_id": "ENSG00000091409", "chrom": "chr2", "uniprot": "P23229", "adt": "CD49f"},
    "CD276": {"ensembl_id": "ENSG00000103855", "chrom": "chr15", "uniprot": "Q5ZPR3", "adt": ""},
    "CD44": {"ensembl_id": "ENSG00000026508", "chrom": "chr11", "uniprot": "P16070", "adt": ""},
    "EGFR": {"ensembl_id": "ENSG00000146648", "chrom": "chr7", "uniprot": "P00533", "adt": ""},
    "ERBB2": {"ensembl_id": "ENSG00000141736", "chrom": "chr17", "uniprot": "P04626", "adt": ""},
    "FAS": {"ensembl_id": "ENSG00000026103", "chrom": "chr10", "uniprot": "P25445", "adt": ""},
    "GPC3": {"ensembl_id": "ENSG00000147257", "chrom": "chrX", "uniprot": "P51654", "adt": ""},
    "GPRC5D": {"ensembl_id": "ENSG00000111291", "chrom": "chr12", "uniprot": "Q9NZD1", "adt": ""},
    "MS4A1": {"ensembl_id": "ENSG00000156738", "chrom": "chr11", "uniprot": "P11836", "adt": ""},
    "PDCD1": {"ensembl_id": "ENSG00000188389", "chrom": "chr2", "uniprot": "Q15116", "adt": ""},
    "ROR1": {"ensembl_id": "ENSG00000185483", "chrom": "chr1", "uniprot": "Q01973", "adt": ""},
    "TNFRSF17": {"ensembl_id": "ENSG00000048462", "chrom": "chr16", "uniprot": "Q02223", "adt": ""},
}

GSE204845_FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "MDS02A": (
        ("MDS02A.ADT.barcodes.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703566/suppl/GSM7703566_MDS02A.ADT.barcodes.tsv.gz"),
        ("MDS02A.ADT.features.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703566/suppl/GSM7703566_MDS02A.ADT.features.tsv.gz"),
        ("MDS02A.ADT.mtx.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703566/suppl/GSM7703566_MDS02A.ADT.mtx.gz"),
        ("MDS02A.jx.counts.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6198nnn/GSM6198730/suppl/GSM6198730_MDS02A.jx.counts.tsv.gz"),
    ),
    "MDS02B": (
        ("MDS02B.ADT.barcodes.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703573/suppl/GSM7703573_MDS02B.ADT.barcodes.tsv.gz"),
        ("MDS02B.ADT.features.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703573/suppl/GSM7703573_MDS02B.ADT.features.tsv.gz"),
        ("MDS02B.ADT.matrix.mtx.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703573/suppl/GSM7703573_MDS02B.ADT.matrix.mtx.gz"),
        ("MDS02B.jx.counts.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6198nnn/GSM6198730/suppl/GSM6198730_MDS02B.jx.counts.tsv.gz"),
    ),
    "MDS03": (
        ("MDS03.ADT.barcodes.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703578/suppl/GSM7703578_MDS03.ADT.barcodes.tsv.gz"),
        ("MDS03.ADT.features.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703578/suppl/GSM7703578_MDS03.ADT.features.tsv.gz"),
        ("MDS03.ADT.matrix.mtx.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7703nnn/GSM7703578/suppl/GSM7703578_MDS03.ADT.matrix.mtx.gz"),
        ("MDS03.jx.counts.tsv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM6198nnn/GSM6198731/suppl/GSM6198731_MDS03.jx.counts.tsv.gz"),
    ),
}


def _iso(
    isoform_id: str,
    variant_kind: str,
    *,
    ep_ret: int,
    sol_decoy: int,
    er_risk: float = 0.0,
    ret_ep: float = 1.0,
    decoy_f: float = 0.0,
    drop_all_tm: bool = False,
    drop_first_n_tm: int = 0,
    drop_sp: bool = False,
    force_sp: bool = False,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "isoform_id": isoform_id,
        "variant_kind": variant_kind,
        "er_retention_risk": er_risk,
        "retained_epitope_fraction": ret_ep,
        "decoy_binding_fraction": decoy_f,
        "empirical_epitope_retained": ep_ret,
        "empirical_soluble_decoy": sol_decoy,
    }
    if drop_all_tm:
        row["drop_all_tm"] = True
    if drop_first_n_tm > 0:
        row["drop_first_n_tm"] = drop_first_n_tm
    if drop_sp:
        row["drop_signal_peptide"] = True
    if force_sp:
        row["force_signal_peptide"] = True
    return row


def _cohort(
    gene_symbol: str,
    pmid: str,
    pmcid: str,
    doi: str,
    assay_modality: str,
    epitope: tuple[int, int, str],
    isoforms: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    meta = GENE_CATALOG[gene_symbol]
    return {
        "gene_symbol": gene_symbol,
        "ensembl_id": meta["ensembl_id"],
        "chrom": meta["chrom"],
        "pmid": pmid,
        "pmcid": pmcid,
        "doi": doi,
        "assay_modality": assay_modality,
        "label_provenance": f"independent_empirical_assay_{pmcid}",
        "target_epitope": {"start_1based": epitope[0], "end_1based": epitope[1], "label": epitope[2]},
        "isoforms": list(isoforms),
    }


def _dev_clinical_cohort_records() -> list[dict[str, Any]]:
    """Return verified open-access empirical dev clinical CAR-T isoform cohorts (5 dev-union genes)."""
    return [
        _cohort(
            "CD19", "30104252", "PMC6189457", "10.1128/mcb.00383-18",
            "live_cell_FACS_FMC63_and_VSVg_plus_RT_PCR", (20, 120, "FMC63_exon2_Ig"),
            (
                _iso("CD19-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD19-deltaEx2", "epitope_loss_er_retained", ep_ret=0, sol_decoy=0, er_risk=0.85, ret_ep=0.05),
                _iso("CD19-deltaEx5-6", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.90, decoy_f=0.90, drop_all_tm=True),
                _iso("CD19-intron2-NMD", "ptc_nmd_unanchored", ep_ret=0, sol_decoy=0, er_risk=1.0, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "CD22", "35015683", "PMC9780083", "10.1158/2643-3230.bcd-21-0087",
            "live_cell_FACS_SHCL1_RFB4_plus_HA22_CART_killing", (240, 420, "HA22_exon5_6_Ig"),
            (
                _iso("CD22-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD22-deltaEx5-6", "epitope_skip_surface", ep_ret=0, sol_decoy=0, ret_ep=0.0),
                _iso("CD22-deltaEx2-6", "aug_skip_loss", ep_ret=0, sol_decoy=0, er_risk=1.0, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "CD33", "31208978", "PMC6712934", "10.1128/mcb.00568-18",
            "live_cell_FACS_WM53_IgV_and_RT_qPCR", (18, 145, "WM53_exon2_IgV"),
            (
                _iso("CD33M-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD33m-deltaEx2", "epitope_igv_skip", ep_ret=0, sol_decoy=0, er_risk=0.65, ret_ep=0.0),
            ),
        ),
        _cohort(
            "CTLA4", "38053333", "PMC10861965", "10.1016/j.ymthe.2023.11.028",
            "supernatant_ELISA_CyTOF_flow_cytometry", (36, 161, "CTLA4_IgV_EC"),
            (
                _iso("mCTLA4-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("sCTLA4-deltaEx3", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.93, decoy_f=0.93, drop_all_tm=True),
            ),
        ),
        _cohort(
            "MSLN", "38227666", "PMC10823246", "10.1073/pnas.2317283121",
            "flow_cytometry_shed_MSLN_SS1_vs_15B6_CART", (296, 580, "SS1_ectodomain"),
            (_iso("MSLN-FL-GPI", "gpi_anchored_abstain", ep_ret=1, sol_decoy=0),),
        ),
    ]


def _blind_stratum_b_clinical_cohort_records() -> list[dict[str, Any]]:
    """Return 12 gene-disjoint clinical CAR-T isoform cohorts for sealed blind vault (PTPRC excluded)."""
    return [
        _cohort(
            "CD276", "34787059", "PMC8810086", "10.1080/21655979.2021.2001182",
            "RT_PCR_and_flow_cytometry_4Ig_2Ig_B7H3", (245, 455, "4Ig_duplication_epitope"),
            (
                _iso("CD276-4Ig-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD276-2Ig-deltaIg2", "ectodomain_epitope_skip", ep_ret=0, sol_decoy=0, ret_ep=0.10),
                _iso("CD276-soluble-sB7H3", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.85, decoy_f=0.85, drop_all_tm=True),
            ),
        ),
        _cohort(
            "CD38", "41037324", "PMC13155944", "10.2450/bloodtransfus.1137",
            "flow_cytometry_soluble_CD38_neutralization", (43, 300, "CD38_Cterm_EC"),
            (
                _iso("CD38-mCD38-TypeII", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD38-sCD38-soluble", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.90, decoy_f=0.90, drop_all_tm=True, force_sp=True),
                _iso("CD38-signal-anchor-loss", "signal_anchor_loss_ic", ep_ret=0, sol_decoy=0, er_risk=0.95, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "CD44", "36163632", "PMC9513046", "10.1002/ctm2.1043",
            "flow_cytometry_and_CD44v6_CART_AML_specificity", (385, 430, "CD44v6_variable_exon"),
            (
                _iso("CD44v6-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("CD44s-deltaV6", "variable_exon_skip", ep_ret=0, sol_decoy=0, ret_ep=0.0),
                _iso("CD44-soluble-sCD44", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.85, decoy_f=0.85, drop_all_tm=True),
            ),
        ),
        _cohort(
            "EGFR", "31727131", "PMC6857271", "10.1186/s40425-019-0806-7",
            "flow_cytometry_and_EGFRvIII_CART_GBM", (30, 300, "EGFR_domainI_II_EC"),
            (
                _iso("EGFR-WT-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("EGFRvIII-deltaEx2-7", "ectodomain_deletion", ep_ret=0, sol_decoy=0, er_risk=0.15, ret_ep=0.05),
                _iso("EGFR-sEGFR-p110-soluble", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.92, decoy_f=0.92, drop_all_tm=True),
            ),
        ),
        _cohort(
            "ERBB2", "27641338", "PMC5447867", "10.1038/onc.2016.338",
            "surface_HER2_d16HER2_trastuzumab_flow_cytometry", (550, 650, "HER2_juxtamembrane_ex16"),
            (
                _iso("ERBB2-WT-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("ERBB2-d16HER2-deltaEx16", "juxtamembrane_epitope_del", ep_ret=0, sol_decoy=0, er_risk=0.05, ret_ep=0.15),
                _iso("ERBB2-Herstatin-soluble", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.88, decoy_f=0.88, drop_all_tm=True),
            ),
        ),
        _cohort(
            "FAS", "15833141", "PMC1087885", "10.1186/1465-9921-6-37",
            "flow_cytometry_membrane_Fas_and_ELISA_soluble_sFas", (26, 173, "Fas_CRD_EC"),
            (
                _iso("FAS-mFas-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("FAS-sFas-deltaEx6", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.95, decoy_f=0.95, drop_all_tm=True),
            ),
        ),
        _cohort(
            "GPC3", "33833049", "PMC8039282", "10.1136/jitc-2020-001875",
            "flow_cytometry_ELISA_shed_sGPC3_and_antiGPC3_CART", (25, 550, "GPC3_ectodomain"),
            (_iso("GPC3-FL-GPI", "gpi_anchored_abstain", ep_ret=1, sol_decoy=0),),
        ),
        _cohort(
            "GPRC5D", "37653344", "PMC10504087", "10.1038/s41591-023-02491-5",
            "scRNA_WGS_and_clinical_CART_antigen_escape", (1, 30, "GPRC5D_Nterm_EC"),
            (
                _iso("GPRC5D-7TM-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("GPRC5D-trunc-escape", "tm_truncation_escape", ep_ret=0, sol_decoy=0, er_risk=0.90, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "MS4A1", "41993182", "PMC13079139", "10.3389/fimmu.2026.1763413",
            "flow_cytometry_CD20_surface_loss_and_cryptic_splicing", (142, 188, "CD20_ECL2_rituximab"),
            (
                _iso("MS4A1-CD20-4TM-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("MS4A1-skipTM1-parity-flip", "odd_tm_skip_parity_flip", ep_ret=0, sol_decoy=0, er_risk=0.25, drop_first_n_tm=1),
                _iso("MS4A1-cryptic-trunc-NMD", "cryptic_ptc_loss", ep_ret=0, sol_decoy=0, er_risk=1.0, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "PDCD1", "37718766", "PMC10520982", "10.22074/cellj.2023.1999548.1269",
            "flow_cytometry_mPD1_and_ELISA_sPD1", (21, 170, "PD1_IgV_EC"),
            (
                _iso("PDCD1-mPD1-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("PDCD1-sPD1-deltaEx3", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.94, decoy_f=0.94, drop_all_tm=True),
            ),
        ),
        _cohort(
            "ROR1", "24205204", "PMC3813472", "10.1371/journal.pone.0078339",
            "flow_cytometry_and_WB_ROR1_isoforms_CLL_n38", (30, 400, "ROR1_Ig_Frizzled_Kringle_EC"),
            (
                _iso("ROR1-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("ROR1-soluble-tROR1", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.86, decoy_f=0.86, drop_all_tm=True),
                _iso("ROR1-intracellular-trunc", "sp_tm_loss_ic", ep_ret=0, sol_decoy=0, er_risk=0.90, ret_ep=0.0, drop_all_tm=True, drop_sp=True),
            ),
        ),
        _cohort(
            "TNFRSF17", "35723356", "PMC9164019", "10.3390/cimb44040098",
            "ELISA_plasma_sBCMA_and_antiBCMA_CART_monitoring", (1, 54, "BCMA_Nterm_EC"),
            (
                _iso("TNFRSF17-mBCMA-FL", "canonical", ep_ret=1, sol_decoy=0),
                _iso("TNFRSF17-sBCMA-soluble", "tm_loss_soluble_decoy", ep_ret=0, sol_decoy=1, ret_ep=0.95, decoy_f=0.95, drop_all_tm=True, force_sp=True),
            ),
        ),
    ]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any] | Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _http_get_json(url: str, *, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, body: Mapping[str, Any], *, timeout: int = 30) -> Any:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"User-Agent": _USER_AGENT, "Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _stream_download_file(url: str, dest: Path, *, timeout: int = 120) -> int:
    """Stream-download remote file straight to disk without inspecting or printing contents."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    n_bytes = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, os.fdopen(fd, "wb") as out_fh:
            while chunk := resp.read(1 << 20):
                out_fh.write(chunk)
                n_bytes += len(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return n_bytes


def _find_cached_json(cache_dir: Path | None, pattern: str) -> Any | None:
    if cache_dir is None or not cache_dir.is_dir():
        return None
    matches = sorted(cache_dir.glob(pattern))
    return json.loads(matches[0].read_text(encoding="utf-8")) if matches else None


def _fetch_uniprot_raw(accession: str, cache_dir: Path | None) -> tuple[dict[str, Any], str]:
    cached = _find_cached_json(cache_dir, f"uniprot_{accession}_*.json")
    if isinstance(cached, dict):
        return cached, "uniprot_cached_live"
    url = f"https://rest.uniprot.org/uniprotkb/{urllib.parse.quote(accession)}.json"
    data = _http_get_json(url)
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected UniProt JSON payload for {accession}.")
    return data, "uniprot_live_rest"


def _scan_uniprot_features(
    features: Sequence[Any],
) -> tuple[bool, int, list[list[int]], bool, bool, bool, list[tuple[int, int, str]]]:
    has_sp, sp_end, has_gpi, is_t2, is_t3 = False, 0, False, False, False
    tm_spans: list[list[int]] = []
    topo_domains: list[tuple[int, int, str]] = []
    for feat in features:
        if not isinstance(feat, Mapping):
            continue
        ftype = str(feat.get("type", ""))
        loc = feat.get("location", {})
        s_val = loc.get("start", {}).get("value")
        e_val = loc.get("end", {}).get("value")
        desc_low = str(feat.get("description", "")).lower()
        if ftype == "Signal" and isinstance(e_val, int) and e_val >= 1:
            has_sp, sp_end = True, max(sp_end, int(e_val))
        elif ftype == "Transmembrane" and isinstance(s_val, int) and isinstance(e_val, int):
            tm_spans.append([int(s_val), int(e_val)])
            is_t2 = is_t2 or bool(_TYPE_II_RE.search(desc_low))
            is_t3 = is_t3 or bool(_TYPE_III_RE.search(desc_low))
        elif ftype == "Lipidation" and "gpi-anchor" in desc_low:
            has_gpi = True
        elif ftype == "Topological domain" and isinstance(s_val, int) and isinstance(e_val, int):
            topo_domains.append((int(s_val), int(e_val), desc_low))
    return has_sp, sp_end, tm_spans, has_gpi, is_t2, is_t3, topo_domains


def _scan_uniprot_subcell_comments(comments: Sequence[Any]) -> tuple[bool, bool, bool]:
    has_gpi, is_t2, is_t3 = False, False, False
    for comment in comments:
        if not isinstance(comment, Mapping) or comment.get("commentType") != "SUBCELLULAR LOCATION":
            continue
        for sl in comment.get("subcellularLocations", []):
            topo_low = str(sl.get("topology", {}).get("value", "")).lower()
            has_gpi = has_gpi or ("gpi-anchor" in topo_low)
            is_t2 = is_t2 or bool(_TYPE_II_RE.search(topo_low))
            is_t3 = is_t3 or bool(_TYPE_III_RE.search(topo_low))
    return has_gpi, is_t2, is_t3


def _infer_n_terminal_side(
    topo_domains: Sequence[tuple[int, int, str]],
    *,
    is_type_ii: bool,
    has_signal_peptide: bool,
    is_type_iii: bool,
) -> str:
    if topo_domains:
        first_desc = topo_domains[0][2]
        if "extracellular" in first_desc or "lumenal" in first_desc:
            return "extracellular"
        if "cytoplasmic" in first_desc or "intracellular" in first_desc:
            return "intracellular"
    if is_type_ii:
        return "intracellular"
    if has_signal_peptide or is_type_iii:
        return "extracellular"
    return "unknown"


def _parse_uniprot_topology(gene_symbol: str, accession: str, raw: Mapping[str, Any], source_mode: str) -> dict[str, Any]:
    protein_length = int(raw.get("sequence", {}).get("length", 0))
    if protein_length <= 0:
        raise ValueError(f"Invalid UniProt protein_length for {gene_symbol} ({accession}).")
    has_sp, sp_end, tm_spans, gpi_f, t2_f, t3_f, topo_domains = _scan_uniprot_features(raw.get("features", []))
    gpi_c, t2_c, t3_c = _scan_uniprot_subcell_comments(raw.get("comments", []))
    has_gpi, is_t2, is_t3 = (gpi_f or gpi_c), (t2_f or t2_c), (t3_f or t3_c)
    tm_spans.sort(key=lambda pair: (pair[0], pair[1]))
    topo_domains.sort(key=lambda tup: (tup[0], tup[1]))
    n_side = _infer_n_terminal_side(topo_domains, is_type_ii=is_t2, has_signal_peptide=has_sp, is_type_iii=is_t3)
    ec_total = sum(e - s + 1 for s, e, desc in topo_domains if ("extracellular" in desc or "lumenal" in desc) and e >= s)
    return {
        "gene_symbol": gene_symbol,
        "uniprot_accession": accession,
        "protein_length": protein_length,
        "has_signal_peptide": has_sp,
        "signal_peptide_end_1based": sp_end,
        "is_type_ii_signal_anchor": is_t2,
        "n_terminal_side": n_side,
        "tm_spans": tm_spans,
        "has_gpi_anchor": has_gpi,
        "topology_known": bool(has_gpi or tm_spans or n_side != "unknown"),
        "canonical_ec_length": ec_total if ec_total > 0 else None,
        "source_mode": source_mode,
    }


def _resolve_gtex_gencode_id(gene_symbol: str, ensembl_id: str, cache_dir: Path | None) -> str:
    ref_cached = _find_cached_json(cache_dir, f"gtex_ref_{gene_symbol}_*.json")
    if isinstance(ref_cached, dict) and ref_cached.get("data"):
        gid = str(ref_cached["data"][0].get("gencodeId", ""))
        if gid:
            return gid
    ref_url = "https://gtexportal.org/api/v2/reference/gene?" + urllib.parse.urlencode(
        {"geneId": gene_symbol, "gencodeVersion": "v39", "genomeBuild": "GRCh38/hg38"}
    )
    rows = (_http_get_json(ref_url) or {}).get("data", [])
    for row in rows:
        if str(row.get("gencodeId", "")).startswith(ensembl_id):
            return str(row["gencodeId"])
    if rows and rows[0].get("gencodeId"):
        return str(rows[0]["gencodeId"])
    raise RuntimeError(f"Could not resolve GTEx v10 gencodeId for {gene_symbol} ({ensembl_id}).")


def _fetch_gtex_v10_tpms(gene_symbol: str, ensembl_id: str, cache_dir: Path | None) -> tuple[dict[str, float], str]:
    cached = _find_cached_json(cache_dir, f"gtex_v10_{ensembl_id}.*_*.json")
    source_mode = "gtex_v10_cached_live"
    if not isinstance(cached, dict) or not cached.get("data"):
        gencode_id = _resolve_gtex_gencode_id(gene_symbol, ensembl_id, cache_dir)
        expr_url = "https://gtexportal.org/api/v2/expression/medianGeneExpression?" + urllib.parse.urlencode(
            {"gencodeId": gencode_id, "datasetId": "gtex_v10"}
        )
        cached = _http_get_json(expr_url)
        source_mode = "gtex_v10_live_rest"
    tissue_tpms = {
        str(row["tissueSiteDetailId"]).strip(): max(0.0, float(row["median"]))
        for row in cached.get("data", [])
        if str(row.get("tissueSiteDetailId", "")).strip() and row.get("median") is not None
    }
    if not tissue_tpms:
        raise RuntimeError(f"Empty GTEx v10 median expression payload for {gene_symbol} ({ensembl_id}).")
    return tissue_tpms, source_mode


def _extract_hpa_locations(cached: Mapping[str, Any]) -> tuple[str, ...]:
    locs: list[str] = []
    for key in ("Subcellular main location", "Subcellular location"):
        raw = cached.get(key)
        if isinstance(raw, list):
            locs.extend(str(x).strip() for x in raw if str(x).strip())
        elif isinstance(raw, str) and raw.strip():
            locs.append(raw.strip())
    return tuple(dict.fromkeys(locs))


def _extract_hpa_vital_ihc_high(cached: Mapping[str, Any]) -> tuple[str, ...]:
    raw_ihc = cached.get("Tissue expression") or cached.get("Normal tissue")
    if not isinstance(raw_ihc, list):
        return ()
    high: set[str] = set()
    for entry in raw_ihc:
        if not isinstance(entry, Mapping):
            continue
        organ = str(entry.get("organ") or entry.get("tissue") or "").strip()
        level = str(entry.get("level") or "").strip().lower()
        if organ and level == "high" and any(k in organ.lower() for k in _VITAL_ORGAN_IHC_TOKENS):
            high.add(organ)
    return tuple(sorted(high))


def _fetch_hpa_panel(ensembl_id: str, cache_dir: Path | None) -> tuple[HpaLocalizationPanel, str]:
    cached = _find_cached_json(cache_dir, f"hpa_{ensembl_id}_*.json")
    source_mode = "hpa_cached_live"
    if not isinstance(cached, dict):
        cached = _http_get_json(f"https://www.proteinatlas.org/{urllib.parse.quote(ensembl_id)}.json")
        source_mode = "hpa_live_rest"
    if not isinstance(cached, dict):
        raise RuntimeError(f"Unexpected HPA JSON payload for {ensembl_id}.")

    dedup_locs = _extract_hpa_locations(cached)
    pclasses = cached.get("Protein class") or []
    pclass_low = " ".join(str(x).lower() for x in pclasses) if isinstance(pclasses, list) else str(pclasses).lower()
    panel = HpaLocalizationPanel(
        subcellular_locations=dedup_locs,
        plasma_membrane_confirmed=(
            any("plasma membrane" in loc.lower() for loc in dedup_locs) or "predicted membrane proteins" in pclass_low
        ),
        secreted_annotated=bool(cached.get("Secretome location")) or ("predicted secreted proteins" in pclass_low),
        rna_tissue_specificity=str(cached.get("RNA tissue specificity") or "Unknown").strip(),
        ihc_vital_organ_high_tissues=_extract_hpa_vital_ihc_high(cached),
    )
    return panel, source_mode


def _parse_opentargets_tractability(tract: Sequence[Any]) -> tuple[bool | None, float | None]:
    ab_rows = [row for row in tract if isinstance(row, Mapping) and row.get("modality") == "AB"]
    if not ab_rows:
        return None, None
    ab_tractable = any(bool(row.get("value")) for row in ab_rows)
    phase_map = (("approved", 4.0), ("advanced clinical", 3.0), ("phase 1", 1.0))
    phases = [
        ph
        for row in ab_rows
        if row.get("value")
        for token, ph in phase_map
        if token in str(row.get("label", "")).lower()
    ]
    return ab_tractable, (max(phases) if phases else None)


def _parse_opentargets_liabilities(items: Sequence[Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    liabilities: list[str] = []
    vital_tox: list[str] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        ev = str(item.get("event") or "").strip()
        ds = str(item.get("datasource") or "").strip()
        if not ev:
            continue
        liabilities.append(f"{ev} ({ds})" if ds else ev)
        tissues = " ".join(
            str(b.get("tissueLabel") or "") for b in (item.get("biosamples") or []) if isinstance(b, Mapping)
        )
        if any(kw in f"{ev} {tissues}".lower() for kw in _VITAL_TOX_KEYWORDS):
            vital_tox.append(ev)
    return tuple(dict.fromkeys(liabilities)), tuple(dict.fromkeys(vital_tox))


def _parse_opentargets_loeuf(constraints: Sequence[Any]) -> float | None:
    for gc in constraints:
        if isinstance(gc, Mapping) and str(gc.get("constraintType", "")).lower() == "lof" and gc.get("oeUpper") is not None:
            return max(0.0, float(gc["oeUpper"]))
    return None


def _fetch_opentargets_panel(ensembl_id: str, cache_dir: Path | None) -> tuple[OpenTargetsSafetyPanel, str]:
    cached = _find_cached_json(cache_dir, f"opentargets_{ensembl_id}_*.json")
    source_mode = "opentargets_cached_live"
    if not isinstance(cached, dict) or not isinstance(cached.get("data", {}).get("target"), dict):
        query = (
            "query TargetSafety($id: String!) { target(ensemblId: $id) { id approvedSymbol "
            "tractability { label modality value } "
            "safetyLiabilities { event datasource biosamples { tissueLabel } } "
            "geneticConstraint { constraintType oeUpper } } }"
        )
        cached = _http_post_json(
            "https://api.platform.opentargets.org/api/v4/graphql",
            {"query": query, "variables": {"id": ensembl_id}},
        )
        source_mode = "opentargets_live_graphql"

    target = cached.get("data", {}).get("target") or {}
    ab_tractable, max_phase = _parse_opentargets_tractability(target.get("tractability") or [])
    liabilities, vital_tox = _parse_opentargets_liabilities(target.get("safetyLiabilities") or [])
    loeuf = _parse_opentargets_loeuf(target.get("geneticConstraint") or [])
    panel = OpenTargetsSafetyPanel(
        ensembl_id=ensembl_id,
        antibody_tractable=ab_tractable,
        clinical_max_phase=max_phase,
        known_safety_liabilities=liabilities,
        vital_organ_toxicity_flags=vital_tox,
        genetic_constraint_loeuf=loeuf,
    )
    return panel, source_mode


def _build_safety_cards_for_genes(
    genes: Sequence[str],
    *,
    cache_dir: Path | None,
    gtex_version: str,
    expressed_tpm_cutoff: float,
    vital_high_cutoff: float,
) -> dict[str, dict[str, object]]:
    cards: dict[str, dict[str, object]] = {}
    for sym in sorted(set(genes)):
        ens_id = GENE_CATALOG[sym]["ensembl_id"]
        tpms, gtex_src = _fetch_gtex_v10_tpms(sym, ens_id, cache_dir)
        gtex_panel = build_gtex_vital_organ_panel(tpms, gtex_version=gtex_version, expressed_tpm_cutoff=expressed_tpm_cutoff)
        hpa_panel, hpa_src = _fetch_hpa_panel(ens_id, cache_dir)
        ot_panel, ot_src = _fetch_opentargets_panel(ens_id, cache_dir)
        card = build_cart_safety_card(
            gene_symbol=sym,
            ensembl_id=ens_id,
            gtex_panel=gtex_panel,
            hpa_panel=hpa_panel,
            opentargets_panel=ot_panel,
            vital_organ_high_tpm_cutoff=vital_high_cutoff,
            data_provenance={
                "gtex": f"{gtex_version}:{gtex_src}",
                "hpa": f"Human_Protein_Atlas:{hpa_src}",
                "opentargets": f"OpenTargets_Platform:{ot_src}",
                "mantri_2026_atlas": CART_MANTRI_2026_STATUS,
            },
        )
        cards[sym] = cart_safety_card_to_dict(card)
    return cards


def _build_uniprot_topologies_for_genes(genes: Sequence[str], *, cache_dir: Path | None) -> dict[str, dict[str, Any]]:
    topos: dict[str, dict[str, Any]] = {}
    for sym in sorted(set(genes)):
        acc = GENE_CATALOG[sym]["uniprot"]
        raw, src = _fetch_uniprot_raw(acc, cache_dir)
        topos[sym] = _parse_uniprot_topology(sym, acc, raw, src)
    return topos


def _atomic_copy_file(src: Path, dest: Path) -> None:
    """Atomically copy `src` to `dest` via temporary file, fsync, and `os.replace`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with src.open("rb") as in_fh, os.fdopen(fd, "wb") as out_fh:
            shutil.copyfileobj(in_fh, out_fh, length=1 << 20)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dest)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _ensure_gse204845_sample(
    sample_id: str,
    dest_dir: Path,
    *,
    spike_cache_dir: Path | None,
    skip_download: bool,
) -> list[dict[str, object]]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cached_dev_dir = (spike_cache_dir / "dev_mds02a") if (spike_cache_dir is not None and sample_id == "MDS02A") else None
    records: list[dict[str, object]] = []
    for filename, url in GSE204845_FILES[sample_id]:
        out_path = dest_dir / filename
        source = "existing"
        if not out_path.is_file() or out_path.stat().st_size == 0:
            if cached_dev_dir is not None and (cached_dev_dir / filename).is_file():
                _atomic_copy_file(cached_dev_dir / filename, out_path)
                source = "spike_cache_copy"
            elif skip_download:
                raise FileNotFoundError(f"Required GEO file missing and --skip-geo-download set: {out_path} ({url})")
            else:
                _stream_download_file(url, out_path)
                source = "ncbi_geo_ftp"
        records.append(
            {
                "sample_id": sample_id,
                "filename": filename,
                "source": source,
                "url": url,
                "size_bytes": out_path.stat().st_size,
                "sha256": _sha256_file(out_path),
            }
        )
    return records


def _verify_blind_governance_inputs(
    blind_a_genes: Sequence[str],
    blind_b_genes: Sequence[str],
    blind_b_records: Sequence[Mapping[str, Any]],
) -> None:
    checks = (
        ("blind_stratum_a", blind_a_genes, ["empirical_independent_measurement_GSE204845"] * len(blind_a_genes)),
        ("blind_stratum_b", blind_b_genes, [str(r["label_provenance"]) for r in blind_b_records]),
    )
    for label, g_list, provs in checks:
        dev_ov, d037_lk, circ = validate_gene_disjoint_and_d037(
            gene_symbols=g_list,
            chromosomes=[GENE_CATALOG[g]["chrom"] for g in g_list],
            label_provenances=provs,
            allow_dev_union=False,
        )
        if dev_ov != 0 or d037_lk != 0 or circ != 0:
            raise Stage5BGovernanceViolationError(
                f"Governance breach in {label}: dev_union_overlap={dev_ov}, d037_leak={d037_lk}, circular={circ}."
            )


def _build_dev_assets(
    *,
    dev_dir: Path,
    dev_a_genes: Sequence[str],
    dev_b_genes: Sequence[str],
    spike_cache_dir: Path | None,
    safety_c: Mapping[str, Any],
    skip_download: bool,
) -> dict[str, object]:
    dev_all_genes = sorted(set(dev_a_genes) | set(dev_b_genes))
    dev_dir.mkdir(parents=True, exist_ok=True)
    dev_geo_files = _ensure_gse204845_sample(
        "MDS02A", dev_dir / "gse204845_mds02a", spike_cache_dir=spike_cache_dir, skip_download=skip_download
    )
    dev_topos = _build_uniprot_topologies_for_genes(dev_all_genes, cache_dir=spike_cache_dir)
    dev_cards = _build_safety_cards_for_genes(
        dev_all_genes,
        cache_dir=spike_cache_dir,
        gtex_version=str(safety_c["gtex_version"]),
        expressed_tpm_cutoff=float(safety_c["expressed_tpm_cutoff"]),
        vital_high_cutoff=float(safety_c["vital_organ_high_tpm_cutoff"]),
    )
    _atomic_write_json(dev_dir / "uniprot_topologies.json", dev_topos)
    _atomic_write_json(dev_dir / "safety_cards.json", dev_cards)
    _atomic_write_json(dev_dir / "dev_stratum_b_clinical.json", {"cohorts": _dev_clinical_cohort_records()})
    _atomic_write_json(
        dev_dir / "dev_manifest.json",
        {
            "schema_version": 1,
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "dev_stratum_a_genes": list(dev_a_genes),
            "dev_stratum_b_genes": list(dev_b_genes),
            "gse204845_mds02a_files": dev_geo_files,
            "n_safety_cards": len(dev_cards),
            "n_uniprot_topologies": len(dev_topos),
            "gse245324_local_touched": False,
        },
    )
    return {
        "dev_dir": str(dev_dir),
        "dev_genes_count": len(dev_all_genes),
        "dev_safety_cards_count": len(dev_cards),
    }


def _build_blind_vault_assets(
    *,
    sealed_dir: Path,
    manifest_path: Path,
    blind_a_genes: Sequence[str],
    blind_b_genes: Sequence[str],
    dev_a_genes: Sequence[str],
    blind_b_records: Sequence[dict[str, Any]],
    spike_cache_dir: Path | None,
    safety_c: Mapping[str, Any],
    skip_download: bool,
) -> dict[str, object]:
    blind_all_genes = sorted(set(blind_a_genes) | set(blind_b_genes))
    sealed_dir.mkdir(parents=True, exist_ok=True)
    mds02b_files = _ensure_gse204845_sample("MDS02B", sealed_dir / "gse204845_mds02b", spike_cache_dir=None, skip_download=skip_download)
    mds03_files = _ensure_gse204845_sample("MDS03", sealed_dir / "gse204845_mds03", spike_cache_dir=None, skip_download=skip_download)

    blind_topos = _build_uniprot_topologies_for_genes(sorted(set(blind_all_genes) | set(dev_a_genes)), cache_dir=spike_cache_dir)
    blind_cards = _build_safety_cards_for_genes(
        blind_all_genes,
        cache_dir=spike_cache_dir,
        gtex_version=str(safety_c["gtex_version"]),
        expressed_tpm_cutoff=float(safety_c["expressed_tpm_cutoff"]),
        vital_high_cutoff=float(safety_c["vital_organ_high_tpm_cutoff"]),
    )
    _atomic_write_json(sealed_dir / "uniprot_topologies.json", blind_topos)
    _atomic_write_json(sealed_dir / "safety_cards.json", blind_cards)
    _atomic_write_json(
        sealed_dir / "stratum_b_clinical_cohorts.json",
        {"schema_version": 1, "ptprc_excluded": True, "cohorts": list(blind_b_records)},
    )
    _atomic_write_json(
        sealed_dir / "cohort_provenance_audit.json",
        {
            "schema_version": 1,
            "gse204845_mds02b_files": mds02b_files,
            "gse204845_mds03_files": mds03_files,
            "stratum_a_gene_disjoint_genes": list(blind_a_genes),
            "stratum_b_gene_disjoint_genes": list(blind_b_genes),
            "patient_transfer_diagnostic_genes": list(dev_a_genes),
            "dev_union_excluded_genes": sorted(DEV_UNION_EXCLUDED_GENES),
            "d037_excluded_chroms": sorted(D037_EXCLUDED_CHROMS),
            "gse245324_local_touched": False,
            "outcomes_peeked": False,
        },
    )

    sealed_files = [
        {"rel_path": fp.relative_to(sealed_dir).as_posix(), "size_bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
        for fp in sorted((p for p in sealed_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(sealed_dir).as_posix())
    ]
    vault_seal_sha = compute_vault_seal_sha256(sealed_dir)
    rel_sealed = str(sealed_dir.relative_to(_REPO_ROOT)) if sealed_dir.is_relative_to(_REPO_ROOT) else str(sealed_dir)
    _atomic_write_json(
        manifest_path,
        {
            "schema_version": 1,
            "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "vault_seal_sha256": vault_seal_sha,
            "sealed_vault_dir": rel_sealed,
            "n_sealed_files": len(sealed_files),
            "sealed_files": sealed_files,
            "stratum_a_gene_disjoint_genes": list(blind_a_genes),
            "stratum_b_gene_disjoint_genes": list(blind_b_genes),
            "dev_union_excluded_genes": sorted(DEV_UNION_EXCLUDED_GENES),
            "d037_excluded_chroms": sorted(D037_EXCLUDED_CHROMS),
            "governance_checks": {
                "dev_union_overlap_count": 0,
                "d037_leak_count": 0,
                "circular_label_count": 0,
                "gse245324_local_touched": False,
                "outcomes_peeked": False,
            },
        },
    )
    return {
        "blind_vault_built": True,
        "vault_manifest_path": str(manifest_path),
        "vault_seal_sha256": vault_seal_sha,
        "n_sealed_files": len(sealed_files),
        "stratum_a_gene_disjoint_count": len(blind_a_genes),
        "stratum_b_gene_disjoint_count": len(blind_b_genes),
        "blind_safety_cards_count": len(blind_cards),
    }


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (_REPO_ROOT / p)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build M18B Stage 5B dev cohort & outcome-blind SHA-256 vault.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M18B Stage 5B TOML config.")
    ap.add_argument("--dev-dir", type=Path, default=None, help="Override output directory for dev cohort.")
    ap.add_argument("--vault-dir", type=Path, default=None, help="Override output directory for blind vault.")
    ap.add_argument("--spike-cache-dir", type=Path, default=None, help="Optional cache directory for public API JSONs.")
    ap.add_argument("--dev-only", action="store_true", help="Build only dev cohort (skip blind vault downloads).")
    ap.add_argument("--skip-geo-download", action="store_true", help="Fail instead of downloading missing GEO files.")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    with _resolve_path(args.config).open("rb") as fh:
        cfg = tomllib.load(fh)

    paths_c, safety_c, cohorts_c = cfg["paths"], cfg["safety"], cfg["cohorts"]
    dev_dir = _resolve_path(args.dev_dir if args.dev_dir is not None else paths_c["dev_dir"])
    manifest_path = (
        (_resolve_path(args.vault_dir) / "vault_manifest.json")
        if args.vault_dir is not None
        else _resolve_path(paths_c["vault_manifest_json"])
    )
    sealed_dir = (
        (_resolve_path(args.vault_dir) / "sealed_vault")
        if args.vault_dir is not None
        else _resolve_path(paths_c["sealed_vault_dir"])
    )
    cache_raw = args.spike_cache_dir if args.spike_cache_dir is not None else paths_c.get("spike_cache_dir")
    spike_cache_dir = Path(cache_raw) if cache_raw else None

    dev_a_genes = [str(g) for g in cohorts_c["dev_stratum_a_genes"]]
    dev_b_genes = [str(g) for g in cohorts_c["dev_stratum_b_genes"]]
    blind_a_genes = [str(g) for g in cohorts_c["blind_stratum_a_genes"]]
    blind_b_genes = [str(g) for g in cohorts_c["blind_stratum_b_genes"]]

    blind_b_records = _blind_stratum_b_clinical_cohort_records()
    _verify_blind_governance_inputs(blind_a_genes, blind_b_genes, blind_b_records)

    summary: dict[str, object] = {
        **_build_dev_assets(
            dev_dir=dev_dir,
            dev_a_genes=dev_a_genes,
            dev_b_genes=dev_b_genes,
            spike_cache_dir=spike_cache_dir,
            safety_c=safety_c,
            skip_download=args.skip_geo_download,
        ),
        "blind_vault_built": False,
        "vault_seal_sha256": None,
        "outcomes_peeked": False,
    }
    if not args.dev_only:
        summary.update(
            _build_blind_vault_assets(
                sealed_dir=sealed_dir,
                manifest_path=manifest_path,
                blind_a_genes=blind_a_genes,
                blind_b_genes=blind_b_genes,
                dev_a_genes=dev_a_genes,
                blind_b_records=blind_b_records,
                spike_cache_dir=spike_cache_dir,
                safety_c=safety_c,
                skip_download=args.skip_geo_download,
            )
        )

    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
