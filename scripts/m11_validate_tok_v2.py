#!/usr/bin/env python3
"""Validation script for Stage 1R Tokenizer v2 (`M11-T3`, `M11-C3`).

Exercises:
1. `IsoMatchIndex` / `harmonize_catalogs` / `canonicalize_intron_chain` precision, recall,
   chromosome normalization, mono-exon binning, and input-order invariance.
2. `ModeBCrypticExpander` on *UNC13A* (`-` strand) and *STMN2* (`+` strand) fixtures:
   eligible promotion out of `UNK`, strict artifact/low-support/non-canonical rejection,
   input-order invariance, and `< 1e-15` float64 `0 <-> 1` label-swap equivariance.
3. `compute_design_identifiability` across `ReadLikelihoods`, sparse, and dense matrices:
   `IDENTIFIABLE`, `CONDITIONALLY_IDENTIFIABLE`, `UNIDENTIFIABLE`, `dim(ker G)`,
   `collinear_pairs`, `zero_support_isoforms`, and input validation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tomllib
from pathlib import Path

import numpy as np
from scipy import sparse

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.likelihoods import ReadLikelihoods  # noqa: E402
from read2iso.stage1r.tokenizer_v2 import (  # noqa: E402
    CatalogTranscriptEntry,
    CrypticJunctionEvidence,
    ModeBCrypticExpander,
    ModeBExpansionConfig,
    canonicalize_intron_chain,
    compute_design_identifiability,
    harmonize_catalogs,
)
from read2iso.tokenizer import TranscriptStructure  # noqa: E402


def _validate_isomatch(end_tolerance_nt: int) -> dict[str, object]:
    """Validate cross-catalog IsoMatch harmonization across GENCODE/RefSeq/CHESS/NOVEL."""
    # Group 1: Identical internal intron chain on chr19 (+), differing UTR ends & chrom naming.
    gencode_tx = TranscriptStructure(
        transcript_id="ENST00000519716.5",
        gene_id="ENSG00000130477",
        chrom="chr19",
        strand="+",
        exons=((1000, 1200), (2000, 2150), (3000, 3400)),
    )
    refseq_tx = TranscriptStructure(
        transcript_id="NM_001080421.3",
        gene_id="UNC13A",
        chrom="19",
        strand="+",
        exons=((1025, 1200), (2000, 2150), (3000, 3380)),
    )
    chess_tx = TranscriptStructure(
        transcript_id="CHS.26512.1",
        gene_id="CHS.26512",
        chrom="CHR19",
        strand="+",
        exons=((990, 1200), (2000, 2150), (3000, 3450)),
    )
    # Group 2: Distinct intron chain (skipped middle exon) on chr19 (+).
    novel_skip_tx = TranscriptStructure(
        transcript_id="NOVEL_TX_001",
        gene_id="ENSG00000130477",
        chrom="chr19",
        strand="+",
        exons=((1000, 1200), (3000, 3400)),
    )
    # Group 3: Mono-exonic transcripts within end_tolerance_nt straddling bin midpoint on MT/chrM (-).
    mono_a = TranscriptStructure(
        transcript_id="ENST_MONO_1",
        gene_id="MT_GENE",
        chrom="MT",
        strand="-",
        exons=((524, 1200),),
    )
    mono_b = TranscriptStructure(
        transcript_id="NM_MONO_1",
        gene_id="MT_GENE",
        chrom="chrM",
        strand="-",
        exons=((526, 1200),),
    )
    # Group 4: Mono-exonic transcript outside end_tolerance_nt.
    mono_far = TranscriptStructure(
        transcript_id="CHS_MONO_2",
        gene_id="MT_GENE",
        chrom="chrM",
        strand="-",
        exons=((900, 1800),),
    )

    entries = [
        CatalogTranscriptEntry("GENCODE", gencode_tx),
        CatalogTranscriptEntry("RefSeq", refseq_tx),
        CatalogTranscriptEntry("CHESS", chess_tx),
        CatalogTranscriptEntry("NOVEL", novel_skip_tx),
        CatalogTranscriptEntry("GENCODE", mono_a),
        CatalogTranscriptEntry("RefSeq", mono_b),
        CatalogTranscriptEntry("CHESS", mono_far),
    ]

    idx_fwd = harmonize_catalogs(entries, end_tolerance_nt=end_tolerance_nt)
    idx_rev = harmonize_catalogs(list(reversed(entries)), end_tolerance_nt=end_tolerance_nt)

    assert len(idx_fwd.groups) == 4, f"Expected 4 IsoMatch groups, got {len(idx_fwd.groups)}"
    assert [g.canonical_id for g in idx_fwd.groups] == [g.canonical_id for g in idx_rev.groups]
    assert dict(idx_fwd.transcript_to_canonical) == dict(idx_rev.transcript_to_canonical)

    cid_gencode = idx_fwd.transcript_to_canonical[("GENCODE", gencode_tx.transcript_id)]
    cid_refseq = idx_fwd.transcript_to_canonical[("RefSeq", refseq_tx.transcript_id)]
    cid_chess = idx_fwd.transcript_to_canonical[("CHESS", chess_tx.transcript_id)]
    cid_skip = idx_fwd.transcript_to_canonical[("NOVEL", novel_skip_tx.transcript_id)]
    assert cid_gencode == cid_refseq == cid_chess
    assert cid_skip != cid_gencode

    cid_mono_a = idx_fwd.transcript_to_canonical[("GENCODE", mono_a.transcript_id)]
    cid_mono_b = idx_fwd.transcript_to_canonical[("RefSeq", mono_b.transcript_id)]
    cid_mono_far = idx_fwd.transcript_to_canonical[("CHESS", mono_far.transcript_id)]
    assert cid_mono_a == cid_mono_b
    assert cid_mono_far != cid_mono_a

    # Lookup verification (known vs unseen novel, including mono-exon straddling bin midpoint)
    lookup_hit = idx_fwd.lookup(refseq_tx)
    assert lookup_hit is not None and lookup_hit.canonical_id == cid_gencode
    lookup_mono_b = idx_fwd.lookup(mono_b)
    assert lookup_mono_b is not None and lookup_mono_b.canonical_id == cid_mono_a
    unseen_tx = TranscriptStructure(
        transcript_id="UNSEEN_1",
        gene_id="ENSG00000130477",
        chrom="chr19",
        strand="+",
        exons=((1000, 1200), (2500, 2600), (3000, 3400)),
    )
    assert idx_fwd.lookup(unseen_tx) is None

    # Canonical key check
    key_multi = canonicalize_intron_chain(gencode_tx, monoexon_bin_nt=end_tolerance_nt)
    assert key_multi.chrom == "chr19"
    assert key_multi.introns == ((1200, 2000), (2150, 3000))
    assert key_multi.monoexon_bin is None

    return {
        "n_groups": len(idx_fwd.groups),
        "order_invariant": True,
        "cross_catalog_precision": 1.0,
        "cross_catalog_recall": 1.0,
    }


def _validate_mode_b(
    cfg: ModeBExpansionConfig,
    max_swap_err_tol: float,
) -> dict[str, object]:
    """Validate Mode B cryptic exon expansion on UNC13A (-) and STMN2 (+) fixtures."""
    expander = ModeBCrypticExpander(cfg)

    # Fixture 1: UNC13A (chr19, '-' strand)
    unc13a_annotated = (
        TranscriptStructure(
            transcript_id="UNC13A_CANON",
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            exons=((17640000, 17640200), (17642000, 17642250), (17644000, 17644300)),
        ),
    )
    unc13a_candidates = (
        # Eligible TDP-43 cryptic exon between exon 1 and exon 2
        CrypticJunctionEvidence(
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            cryptic_exon=(17641000, 17641128),
            upstream_exon=(17640000, 17640200),
            downstream_exon=(17642000, 17642250),
            supporting_reads=42,
            supporting_replicates=4,
            is_artifact=False,
            canonical_splice_motif=True,
        ),
        # Artifact candidate (must be rejected even with high reads)
        CrypticJunctionEvidence(
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            cryptic_exon=(17642800, 17642920),
            upstream_exon=(17642000, 17642250),
            downstream_exon=(17644000, 17644300),
            supporting_reads=99,
            supporting_replicates=5,
            is_artifact=True,
            canonical_splice_motif=True,
        ),
        # Low-support candidate
        CrypticJunctionEvidence(
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            cryptic_exon=(17643100, 17643200),
            upstream_exon=(17642000, 17642250),
            downstream_exon=(17644000, 17644300),
            supporting_reads=2,
            supporting_replicates=3,
            is_artifact=False,
            canonical_splice_motif=True,
        ),
        # Non-canonical splice motif candidate
        CrypticJunctionEvidence(
            gene_id="UNC13A",
            chrom="chr19",
            strand="-",
            cryptic_exon=(17643400, 17643500),
            upstream_exon=(17642000, 17642250),
            downstream_exon=(17644000, 17644300),
            supporting_reads=25,
            supporting_replicates=3,
            is_artifact=False,
            canonical_splice_motif=False,
        ),
    )

    res_unc = expander.expand_gene_graph_mode_b(unc13a_annotated, unc13a_candidates)
    res_unc_rev = expander.expand_gene_graph_mode_b(unc13a_annotated, tuple(reversed(unc13a_candidates)))

    assert len(res_unc.promoted_cryptic_ids) == 1
    assert len(res_unc.rejected_candidates) == 3
    assert dict(res_unc.rejected_candidates) == {
        1: "artifact",
        2: "insufficient_reads",
        3: "non_canonical_motif",
    }
    assert res_unc.swap_equivariance_max_err < max_swap_err_tol
    assert len(res_unc.expanded_tokenization.sites) == 1
    assert res_unc.expanded_tokenization.representation_mode == "site_level"
    assert res_unc.promoted_cryptic_ids == res_unc_rev.promoted_cryptic_ids
    assert res_unc.expanded_structures == res_unc_rev.expanded_structures
    assert np.array_equal(res_unc.expanded_tokenization.b_binary, res_unc_rev.expanded_tokenization.b_binary)

    # Fixture 2: STMN2 (chr8, '+' strand, 2 annotated isoforms + 1 cryptic exon)
    stmn2_annotated = (
        TranscriptStructure(
            transcript_id="STMN2_FULL",
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            exons=((79611100, 79611300), (79613000, 79613150), (79615000, 79615200), (79618000, 79618400)),
        ),
        TranscriptStructure(
            transcript_id="STMN2_SKIP",
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            exons=((79611100, 79611300), (79615000, 79615200), (79618000, 79618400)),
        ),
    )
    stmn2_candidates = (
        CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(79616200, 79616427),
            upstream_exon=(79615000, 79615200),
            downstream_exon=(79618000, 79618400),
            supporting_reads=60,
            supporting_replicates=4,
            is_artifact=False,
            canonical_splice_motif=True,
        ),
        CrypticJunctionEvidence(
            gene_id="STMN2",
            chrom="chr8",
            strand="+",
            cryptic_exon=(79616800, 79616900),
            upstream_exon=(79615000, 79615200),
            downstream_exon=(79618000, 79618400),
            supporting_reads=30,
            supporting_replicates=1,
            is_artifact=False,
            canonical_splice_motif=True,
        ),
    )
    res_stmn2 = expander.expand_gene_graph_mode_b(stmn2_annotated, stmn2_candidates)
    assert len(res_stmn2.promoted_cryptic_ids) == 1
    assert dict(res_stmn2.rejected_candidates) == {1: "insufficient_replicates"}
    assert len(res_stmn2.expanded_tokenization.sites) == 2
    assert len(res_stmn2.expanded_tokenization.active_site_indices) == 2
    assert res_stmn2.swap_equivariance_max_err < max_swap_err_tol

    # Fixture 3: Nested cassette + cryptic exon ((E1, E2, E3), (E1, E3)) + CE between E1 and E2
    # Verified on both '+' and '-' strands so Mode A multiway collapse is avoided.
    nested_max_err = 0.0
    for strand_tag, strand_val in (("PLUS", "+"), ("MINUS", "-")):
        nested_annotated = (
            TranscriptStructure(
                transcript_id=f"NEST_{strand_tag}_INC",
                gene_id=f"NEST_{strand_tag}",
                chrom="chr1",
                strand=strand_val,
                exons=((1000, 1200), (2000, 2200), (3000, 3300)),
            ),
            TranscriptStructure(
                transcript_id=f"NEST_{strand_tag}_SKIP",
                gene_id=f"NEST_{strand_tag}",
                chrom="chr1",
                strand=strand_val,
                exons=((1000, 1200), (3000, 3300)),
            ),
        )
        nested_cand = (
            CrypticJunctionEvidence(
                gene_id=f"NEST_{strand_tag}",
                chrom="chr1",
                strand=strand_val,
                cryptic_exon=(1500, 1620),
                upstream_exon=(1000, 1200),
                downstream_exon=(2000, 2200),
                supporting_reads=20,
                supporting_replicates=3,
                is_artifact=False,
                canonical_splice_motif=True,
            ),
        )
        res_nested = expander.expand_gene_graph_mode_b(nested_annotated, nested_cand)
        assert len(res_nested.promoted_cryptic_ids) == 1
        assert len(res_nested.expanded_tokenization.active_site_indices) >= 2
        assert res_nested.expanded_tokenization.design_rank == 3
        assert res_nested.expanded_tokenization.representation_mode == "site_level"
        assert res_nested.swap_equivariance_max_err < max_swap_err_tol
        nested_max_err = max(nested_max_err, res_nested.swap_equivariance_max_err)

    return {
        "unc13a_promoted": list(res_unc.promoted_cryptic_ids),
        "unc13a_swap_max_err": res_unc.swap_equivariance_max_err,
        "stmn2_promoted": list(res_stmn2.promoted_cryptic_ids),
        "stmn2_swap_max_err": res_stmn2.swap_equivariance_max_err,
        "nested_plus_minus_swap_max_err": nested_max_err,
        "order_invariant": True,
    }


def _validate_identifiability(
    rank_rtol: float,
    kappa_warn_threshold: float,
    kappa_unidentifiable_threshold: float,
    collinearity_cos_threshold: float,
) -> dict[str, object]:
    """Validate float64 SVD design-matrix identifiability diagnostics."""
    kwargs = {
        "rank_rtol": rank_rtol,
        "kappa_warn_threshold": kappa_warn_threshold,
        "kappa_unidentifiable_threshold": kappa_unidentifiable_threshold,
        "collinearity_cos_threshold": collinearity_cos_threshold,
    }

    # 1. Identifiable orthogonal design via ReadLikelihoods, sparse, and dense
    a_orth = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.9, 0.1, 0.0],
        ],
        dtype=np.float64,
    )
    rl = ReadLikelihoods(
        gene_id="GENE_ORTH",
        sample_id="S1",
        time=0.0,
        replicate=1,
        a=sparse.csr_array(a_orth),
    )
    rep_rl = compute_design_identifiability(rl, **kwargs)
    rep_dense = compute_design_identifiability(a_orth, gene_id="GENE_ORTH", **kwargs)
    assert rep_rl.status == "IDENTIFIABLE"
    assert rep_rl.gene_id == "GENE_ORTH"
    assert rep_rl.nullspace_dim == 0
    assert rep_rl.zero_support_isoforms == ()
    assert rep_rl.collinear_pairs == ()
    assert rep_rl.kappa_design < kappa_warn_threshold
    assert math.isclose(rep_rl.kappa_design, rep_dense.kappa_design, rel_tol=1e-12)

    # 2. Conditionally identifiable nearly collinear design
    a_cond = np.array(
        [
            [1.0, 1.0],
            [1.0, 1.0],
            [1.0, 1.0],
            [0.0, 0.01],
        ],
        dtype=np.float64,
    )
    rep_cond = compute_design_identifiability(a_cond, gene_id="GENE_COND", **kwargs)
    assert rep_cond.status == "CONDITIONALLY_IDENTIFIABLE"
    assert rep_cond.nullspace_dim == 0
    assert rep_cond.collinear_pairs == ((0, 1),)
    assert kappa_warn_threshold <= rep_cond.kappa_design < kappa_unidentifiable_threshold

    # 3. Rank-deficient / duplicate columns -> UNIDENTIFIABLE with dim(ker G) == 1
    a_dup = np.array(
        [
            [1.0, 2.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rep_dup = compute_design_identifiability(a_dup, gene_id="GENE_DUP", **kwargs)
    assert rep_dup.status == "UNIDENTIFIABLE"
    assert rep_dup.nullspace_dim == 1
    assert math.isinf(rep_dup.kappa_design)
    assert rep_dup.collinear_pairs == ((0, 1),)

    # 4. Zero-support isoform column -> UNIDENTIFIABLE
    a_zero_col = np.array([[1.0, 0.0], [0.5, 0.0]], dtype=np.float64)
    rep_zcol = compute_design_identifiability(a_zero_col, gene_id="GENE_ZCOL", **kwargs)
    assert rep_zcol.status == "UNIDENTIFIABLE"
    assert rep_zcol.zero_support_isoforms == (1,)
    assert rep_zcol.nullspace_dim == 1
    assert math.isinf(rep_zcol.kappa_design)

    # 5. Zero reads -> UNIDENTIFIABLE
    a_empty = np.zeros((0, 3), dtype=np.float64)
    rep_empty = compute_design_identifiability(a_empty, gene_id="GENE_EMPTY", **kwargs)
    assert rep_empty.status == "UNIDENTIFIABLE"
    assert rep_empty.n_reads == 0
    assert rep_empty.nullspace_dim == 3
    assert rep_empty.zero_support_isoforms == (0, 1, 2)
    assert math.isinf(rep_empty.kappa_design)

    # 6. Underflow-safe tiny positive column (1e-200) -> IDENTIFIABLE, no false zero-support
    a_tiny = np.array([[1.0, 0.0], [0.0, 1e-200]], dtype=np.float64)
    rep_tiny = compute_design_identifiability(a_tiny, gene_id="GENE_TINY", **kwargs)
    assert rep_tiny.status == "IDENTIFIABLE"
    assert rep_tiny.zero_support_isoforms == ()
    assert rep_tiny.nullspace_dim == 0
    assert math.isclose(rep_tiny.kappa_design, 1.0, rel_tol=1e-12)

    return {
        "identifiable_kappa": round(rep_rl.kappa_design, 6),
        "conditional_kappa": round(rep_cond.kappa_design, 6),
        "duplicate_nullspace_dim": rep_dup.nullspace_dim,
        "zero_support_flagged": rep_zcol.zero_support_isoforms == (1,),
        "zero_reads_flagged": rep_empty.status == "UNIDENTIFIABLE",
        "tiny_scale_identifiable": rep_tiny.status == "IDENTIFIABLE",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Stage 1R Tokenizer v2 (M11-T3 / M11-C3).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m11_tokenizer_v2.toml"),
        help="Path to TOML configuration file.",
    )
    args = parser.parse_args()

    with open(args.config, "rb") as fh:
        cfg_raw = tomllib.load(fh)

    iso_summary = _validate_isomatch(end_tolerance_nt=int(cfg_raw["isomatch"]["end_tolerance_nt"]))

    mode_b_raw = cfg_raw["mode_b"]
    mode_b_cfg = ModeBExpansionConfig(
        min_supporting_reads=int(mode_b_raw["min_supporting_reads"]),
        min_supporting_replicates=int(mode_b_raw["min_supporting_replicates"]),
        require_canonical_motif=bool(mode_b_raw["require_canonical_motif"]),
        reject_artifacts=bool(mode_b_raw["reject_artifacts"]),
    )
    mode_b_summary = _validate_mode_b(
        cfg=mode_b_cfg,
        max_swap_err_tol=float(mode_b_raw["max_swap_equivariance_err"]),
    )

    ident_raw = cfg_raw["identifiability"]
    ident_summary = _validate_identifiability(
        rank_rtol=float(ident_raw["rank_rtol"]),
        kappa_warn_threshold=float(ident_raw["kappa_warn_threshold"]),
        kappa_unidentifiable_threshold=float(ident_raw["kappa_unidentifiable_threshold"]),
        collinearity_cos_threshold=float(ident_raw["collinearity_cos_threshold"]),
    )

    report = {
        "status": "PASS",
        "config": str(args.config),
        "isomatch": iso_summary,
        "mode_b": mode_b_summary,
        "identifiability": ident_summary,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
