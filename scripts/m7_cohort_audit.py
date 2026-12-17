"""CLI entry point for M07 Layer A 3,552-gene cohort and 200-gene M06 site feasibility audits.

Exposes two deterministic subcommands per
`docs/m07-tokenizer-and-baselines/interface-contract-tokenizer.md` (v1.1, Safeguard S4):
- `cohort`: Builds `results/m7/layer_a_cohort.npz`, `reports/m7-cohort-summary.tsv`, and
  `results/m7/cohort_summary.json` with `--mask-confirmation-targets` enabled by default and
  `--unmask-confirmation-targets` strictly guarded by `--i-am-m10-oneshot`.
- `m6-audit`: Builds canonical `reports/m7-m6-site-feasibility.tsv` (Safeguard S4) and
  `results/m7/m6_site_feasibility.json`.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    CONFIRMATION_CHROMS,
    HNRNPD_GENE_ID,
    SplicingTokenizer,
    build_layer_a_cohort,
    build_m6_site_feasibility_table,
    parse_gff_structures,
    save_layer_a_cohort,
)

DEFAULT_COUNTS_PATH = Path("data/gse245324/GSE245324_ONT_raw_counts.csv.gz")
DEFAULT_CLASSIFICATION_PATH = Path("data/gse245324/GSE245324_ONT_isoform_classification.txt.gz")
DEFAULT_TX2GENE_PATH = Path("data/gse245324/ref/tx2gene.tsv")
DEFAULT_GFF_PATH = Path("data/gse245324/GSE245324_ONT_annotation.gff.gz")
DEFAULT_M2_SHORTLIST_PATH = Path("reports/m2-shortlist.tsv")
DEFAULT_M6_GENE_SET_PATH = Path("reports/m6-gene-set.tsv")

DEFAULT_COHORT_NPZ = Path("results/m7/layer_a_cohort.npz")
DEFAULT_COHORT_SUMMARY_TSV = Path("reports/m7-cohort-summary.tsv")
DEFAULT_COHORT_SUMMARY_JSON = Path("results/m7/cohort_summary.json")

# Safeguard S4: Canonical 200-gene M06 site/rank feasibility output TSV path
DEFAULT_M6_SITE_FEASIBILITY_TSV = Path("reports/m7-m6-site-feasibility.tsv")
DEFAULT_M6_SITE_FEASIBILITY_JSON = Path("results/m7/m6_site_feasibility.json")


class _GuardedUnmaskParser(argparse.ArgumentParser):
    """Parser enforcing `--i-am-m10-oneshot` when `--unmask-confirmation-targets` is set."""

    def parse_args(  # type: ignore[override]
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        parsed = super().parse_args(args, namespace)
        if (
            getattr(parsed, "command", None) == "cohort"
            and not getattr(parsed, "mask_confirmation_targets", True)
            and not getattr(parsed, "i_am_m10_oneshot", False)
        ):
            self.error(
                "--unmask-confirmation-targets is forbidden outside M10 and requires "
                "explicit --i-am-m10-oneshot."
            )
        return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `cohort` and `m6-audit` subcommands (Safeguard S4)."""
    parser = _GuardedUnmaskParser(
        prog="m7_cohort_audit.py",
        description=(
            "Generate M07 3,552-gene Layer A cohort and 200-gene M06 splicing-site "
            "feasibility tables."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=argparse.ArgumentParser)

    cohort_p = sub.add_parser(
        "cohort",
        help="Build 3,552-gene Layer A cohort with D037 confirmation masking and UNK split.",
    )
    cohort_p.add_argument("--counts", type=Path, default=DEFAULT_COUNTS_PATH)
    cohort_p.add_argument("--classification", type=Path, default=DEFAULT_CLASSIFICATION_PATH)
    cohort_p.add_argument("--tx2gene", type=Path, default=DEFAULT_TX2GENE_PATH)
    cohort_p.add_argument("--gff", type=Path, default=DEFAULT_GFF_PATH)
    cohort_p.add_argument("--m2-shortlist", type=Path, default=DEFAULT_M2_SHORTLIST_PATH)
    cohort_p.add_argument("--output-npz", type=Path, default=DEFAULT_COHORT_NPZ)
    cohort_p.add_argument("--output-tsv", type=Path, default=DEFAULT_COHORT_SUMMARY_TSV)
    cohort_p.add_argument("--output-json", type=Path, default=DEFAULT_COHORT_SUMMARY_JSON)
    cohort_p.add_argument("--min-sample-reads", type=int, default=20)
    cohort_p.add_argument("--min-day0-isoform-share", type=float, default=0.05)
    mask_group = cohort_p.add_mutually_exclusive_group()
    mask_group.add_argument(
        "--mask-confirmation-targets",
        dest="mask_confirmation_targets",
        action="store_true",
        default=True,
        help="Mask confirmation-split Day-3/Day-5 targets with NaN (default, mandatory M07-M09).",
    )
    mask_group.add_argument(
        "--unmask-confirmation-targets",
        dest="mask_confirmation_targets",
        action="store_false",
        help="Unmask confirmation-split targets (strictly requires --i-am-m10-oneshot).",
    )
    cohort_p.add_argument(
        "--i-am-m10-oneshot",
        action="store_true",
        default=False,
        help="Required guard flag to allow --unmask-confirmation-targets during M10 one-shot run.",
    )

    audit_p = sub.add_parser(
        "m6-audit",
        help="Audit splicing sites, design rank, and bridging reads on 200-gene m6-gene-set.tsv.",
    )
    audit_p.add_argument("--m6-gene-set", type=Path, default=DEFAULT_M6_GENE_SET_PATH)
    audit_p.add_argument("--gff", type=Path, default=DEFAULT_GFF_PATH)
    audit_p.add_argument("--m2-shortlist", type=Path, default=DEFAULT_M2_SHORTLIST_PATH)
    audit_p.add_argument("--asrk-npz", type=Path, default=None)
    audit_p.add_argument(
        "--output-tsv",
        type=Path,
        default=DEFAULT_M6_SITE_FEASIBILITY_TSV,
        help="Canonical 200-gene feasibility TSV path (Safeguard S4).",
    )
    audit_p.add_argument("--output-json", type=Path, default=DEFAULT_M6_SITE_FEASIBILITY_JSON)

    return parser


def _safe_fraction(numer: float, denom: float) -> float:
    """Return `numer / denom` or `0.0` when `denom <= 0.0`."""
    return float(numer / denom) if denom > 0.0 else 0.0


def _run_cohort(args: argparse.Namespace) -> int:
    """Execute `cohort` subcommand: build, mask, serialize, and summarize Layer A cohort."""
    cohort = build_layer_a_cohort(
        counts_path=args.counts,
        classification_path=args.classification,
        tx2gene_path=args.tx2gene,
        gff_path=args.gff,
        m2_shortlist_path=args.m2_shortlist,
        min_sample_reads=args.min_sample_reads,
        min_day0_isoform_share=args.min_day0_isoform_share,
        mask_confirmation_targets=args.mask_confirmation_targets,
    )
    save_layer_a_cohort(args.output_npz, cohort)

    target_txs = {tx for g in cohort.genes for tx in g.isoform_ids}
    structures_by_tx = parse_gff_structures(args.gff, target_transcripts=target_txs)
    tokenizer = SplicingTokenizer()

    mode_counts: Counter[str] = Counter()
    tsv_rows: list[dict[str, object]] = []
    for g in cohort.genes:
        tok = tokenizer.tokenize_gene([structures_by_tx[tx] for tx in g.isoform_ids])
        mode_counts[tok.representation_mode] += 1
        day0_total = float(g.day0_pooled_counts.sum())
        day0_unk = float(g.day0_unk_artifact_count + g.day0_unk_isoform_count)
        tsv_rows.append(
            {
                "gene_id": g.gene_id,
                "chrom": g.chrom,
                "strand": g.strand,
                "split": g.split,
                "m2_split": g.m2_split,
                "is_encoder_train_excluded": g.is_encoder_train_excluded,
                "targets_masked": g.targets_masked,
                "k_isoforms": len(g.isoform_ids),
                "has_unk": g.has_unk,
                "c_tokens": len(g.token_names),
                "m_sites": len(tok.sites),
                "m_active_sites": len(tok.active_site_indices),
                "p_active_pairs": len(tok.active_pairs),
                "design_rank": tok.design_rank,
                "representation_mode": tok.representation_mode,
                "day0_total_reads": int(round(day0_total)),
                "day0_unk_total": round(day0_unk, 6),
                "day0_unk_artifact": round(g.day0_unk_artifact_count, 6),
                "day0_unk_isoform": round(g.day0_unk_isoform_count, 6),
                "day0_oov_observed_tx_count": g.day0_oov_observed_tx_count,
            }
        )

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    tsv_fields = list(tsv_rows[0].keys()) if tsv_rows else [
        "gene_id",
        "chrom",
        "strand",
        "split",
        "m2_split",
        "is_encoder_train_excluded",
        "targets_masked",
        "k_isoforms",
        "has_unk",
        "c_tokens",
        "m_sites",
        "m_active_sites",
        "p_active_pairs",
        "design_rank",
        "representation_mode",
        "day0_total_reads",
        "day0_unk_total",
        "day0_unk_artifact",
        "day0_unk_isoform",
        "day0_oov_observed_tx_count",
    ]
    with open(args.output_tsv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=tsv_fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(tsv_rows)

    chr8_9_18_count = sum(1 for g in cohort.genes if g.chrom in CONFIRMATION_CHROMS)
    non_chr8_9_18_count = len(cohort.genes) - chr8_9_18_count
    dev_genes = [g for g in cohort.genes if g.split == "development"]
    conf_genes = [g for g in cohort.genes if g.split == "confirmation"]
    masked_conf_count = sum(
        1
        for g in conf_genes
        if g.targets_masked
        and bool(np.isnan(g.token_counts[3:9, :]).all())
        and bool(np.isnan(g.unk_artifact_counts[3:9]).all())
        and bool(np.isnan(g.unk_isoform_counts[3:9]).all())
    )

    day0_total_reads = float(sum(g.day0_pooled_counts.sum() for g in cohort.genes))
    day0_unk_art = float(sum(g.day0_unk_artifact_count for g in cohort.genes))
    day0_unk_iso = float(sum(g.day0_unk_isoform_count for g in cohort.genes))
    day0_unk_total = day0_unk_art + day0_unk_iso

    unmasked_genes = [g for g in cohort.genes if not g.targets_masked]
    day3_total_reads = float(sum(g.token_counts[3:6, :].sum() for g in unmasked_genes))
    day3_unk_art = float(sum(g.unk_artifact_counts[3:6].sum() for g in unmasked_genes))
    day3_unk_iso = float(sum(g.unk_isoform_counts[3:6].sum() for g in unmasked_genes))
    day3_unk_total = day3_unk_art + day3_unk_iso

    day5_total_reads = float(sum(g.token_counts[6:9, :].sum() for g in unmasked_genes))
    day5_unk_art = float(sum(g.unk_artifact_counts[6:9].sum() for g in unmasked_genes))
    day5_unk_iso = float(sum(g.unk_isoform_counts[6:9].sum() for g in unmasked_genes))
    day5_unk_total = day5_unk_art + day5_unk_iso

    summary = {
        "total_usable_genes": len(cohort.genes),
        "chr8_9_18_genes": chr8_9_18_count,
        "non_chr8_9_18_genes": non_chr8_9_18_count,
        "development_genes": len(dev_genes),
        "confirmation_genes": len(conf_genes),
        "encoder_train_excluded_genes": sum(1 for g in cohort.genes if g.is_encoder_train_excluded),
        "confirmation_targets_masked": cohort.confirmation_targets_masked,
        "confirmation_masked_gene_count": masked_conf_count,
        "site_level_genes": int(mode_counts["site_level"]),
        "isoform_level_genes": int(mode_counts["isoform_level"]),
        "min_sample_reads": cohort.min_sample_reads,
        "min_day0_isoform_share": cohort.min_day0_isoform_share,
        "day0_scope": "all_usable",
        "day0_total_reads": day0_total_reads,
        "day0_unk_total_reads": day0_unk_total,
        "day0_unk_artifact_reads": day0_unk_art,
        "day0_unk_isoform_reads": day0_unk_iso,
        "day0_unk_artifact_frac_of_total": _safe_fraction(day0_unk_art, day0_total_reads),
        "day0_unk_isoform_frac_of_total": _safe_fraction(day0_unk_iso, day0_total_reads),
        "day0_unk_artifact_frac_of_unk": _safe_fraction(day0_unk_art, day0_unk_total),
        "day0_unk_isoform_frac_of_unk": _safe_fraction(day0_unk_iso, day0_unk_total),
        "day3_5_aggregation_scope": "development_only" if cohort.confirmation_targets_masked else "all_usable",
        "day3_5_unmasked_gene_count": len(unmasked_genes),
        "day3_total_reads": day3_total_reads,
        "day3_unk_total_reads": day3_unk_total,
        "day3_unk_artifact_reads": day3_unk_art,
        "day3_unk_isoform_reads": day3_unk_iso,
        "day3_unk_artifact_frac_of_total": _safe_fraction(day3_unk_art, day3_total_reads),
        "day3_unk_isoform_frac_of_total": _safe_fraction(day3_unk_iso, day3_total_reads),
        "day3_unk_artifact_frac_of_unk": _safe_fraction(day3_unk_art, day3_unk_total),
        "day3_unk_isoform_frac_of_unk": _safe_fraction(day3_unk_iso, day3_unk_total),
        "day5_total_reads": day5_total_reads,
        "day5_unk_total_reads": day5_unk_total,
        "day5_unk_artifact_reads": day5_unk_art,
        "day5_unk_isoform_reads": day5_unk_iso,
        "day5_unk_artifact_frac_of_total": _safe_fraction(day5_unk_art, day5_total_reads),
        "day5_unk_isoform_frac_of_total": _safe_fraction(day5_unk_iso, day5_total_reads),
        "day5_unk_artifact_frac_of_unk": _safe_fraction(day5_unk_art, day5_unk_total),
        "day5_unk_isoform_frac_of_unk": _safe_fraction(day5_unk_iso, day5_unk_total),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)
        fh.write("\n")

    print(
        f"cohort: usable={summary['total_usable_genes']} "
        f"(chr8/9/18={chr8_9_18_count}, dev={len(dev_genes)}, conf={len(conf_genes)}, "
        f"masked={masked_conf_count}/{len(conf_genes)}, site_level={mode_counts['site_level']}, "
        f"isoform_level={mode_counts['isoform_level']})"
    )
    return 0


def _run_m6_audit(args: argparse.Namespace) -> int:
    """Execute `m6-audit` subcommand: audit 200-gene M06 site feasibility and bridging."""
    rows = build_m6_site_feasibility_table(
        m6_gene_set_path=args.m6_gene_set,
        gff_path=args.gff,
        m2_shortlist_path=args.m2_shortlist,
        asrk_npz_path=args.asrk_npz,
    )

    args.output_tsv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else [
        "gene_id",
        "gene_name",
        "chrom",
        "strand",
        "split",
        "m2_split",
        "k_isoforms",
        "m_sites",
        "m_active_sites",
        "p_active_pairs",
        "design_rank",
        "representation_mode",
        "event_types",
        "nonbinary_event_types",
        "is_complete_2x2",
        "canonical_perm",
        "intervening_exonic_nt",
        "sim_total_reads",
        "sim_bridging_reads",
    ]
    with open(args.output_tsv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    mode_counts = Counter(str(r["representation_mode"]) for r in rows)
    split_counts = Counter(str(r["split"]) for r in rows)
    complete_2x2_count = sum(1 for r in rows if r["is_complete_2x2"])
    asrk_provided = args.asrk_npz is not None
    total_sim_reads = sum(int(r["sim_total_reads"]) for r in rows) if asrk_provided else None
    total_sim_bridging = sum(int(r["sim_bridging_reads"]) for r in rows) if asrk_provided else None
    row_by_id = {str(r["gene_id"]): r for r in rows}

    summary = {
        "total_genes": len(rows),
        "development_genes": int(split_counts["development"]),
        "confirmation_genes": int(split_counts["confirmation"]),
        "site_level_genes": int(mode_counts["site_level"]),
        "isoform_level_genes": int(mode_counts["isoform_level"]),
        "complete_2x2_genes": complete_2x2_count,
        "asrk_npz_provided": asrk_provided,
        "asrk_npz_path": str(args.asrk_npz) if asrk_provided else None,
        "total_sim_reads": total_sim_reads,
        "total_sim_bridging_reads": total_sim_bridging,
        "hnrnpd": row_by_id.get(HNRNPD_GENE_ID),
        "actn4": row_by_id.get(ACTN4_GENE_ID),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=False)
        fh.write("\n")

    print(
        f"m6-audit: genes={len(rows)} "
        f"(site_level={mode_counts['site_level']}, isoform_level={mode_counts['isoform_level']}, "
        f"complete_2x2={complete_2x2_count}, bridging_reads={total_sim_bridging})"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute `m7_cohort_audit.py` CLI subcommand."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "cohort":
        return _run_cohort(args)
    if args.command == "m6-audit":
        return _run_m6_audit(args)
    parser.error(f"Unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
