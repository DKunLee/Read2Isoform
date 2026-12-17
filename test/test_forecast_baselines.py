"""Independent blind contract verification suite for ``read2iso.forecast.baselines``."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch
from scipy.special import gammaln
from torch import nn

from read2iso.forecast.baselines import (
    FORECAST_DAYS_GSE245324,
    BaselineFitConfig,
    GateG1Result,
    GeneForecastPrediction,
    HorizonMetrics,
    PairedBootstrapComparison,
    PersistenceBaseline,
    SeqDirectSpline,
    ShrunkPersistenceBaseline,
    assert_confirmation_masked,
    assign_chromosome_cv_folds,
    dirichlet_multinomial_loglik,
    evaluate_oof_predictions,
    is_clearly_changing_gene,
    multinomial_loglik_and_ceiling,
    paired_gene_bootstrap,
    run_m07_chromosome_cv,
)
from read2iso.forecast.features import (
    D_ISO0B,
    SAFE_SQANTI_FEATURE_SOURCE_COLUMNS,
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
)
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    HNRNPD_GENE_ID,
    SAMPLE_COLUMNS_GSE245324,
    SAMPLE_REPLICATES_GSE245324,
    SAMPLE_TIMES_GSE245324,
    CohortSplit,
    GeneCohortRecord,
    GeneTokenization,
    LayerACohort,
    SplicingTokenizer,
    TranscriptStructure,
)


def _make_synthetic_dna(*, length: int = 2600, plant_rbfox: bool = False) -> str:
    """Build neutral ACGT background sequence with canonical GT/AG splice sites and optional RBFOX motifs."""
    bases = list(("ACGT" * ((length // 4) + 1))[:length])
    for donor in (350, 800, 1100, 1250, 1700):
        bases[donor : donor + 2] = list("GT")
    for acceptor in (698, 998, 1098, 1598, 2048):
        bases[acceptor : acceptor + 2] = list("AG")
    if plant_rbfox:
        for pos in (1120, 1140, 1160):
            bases[pos : pos + 6] = list("TGCATG")
    return "".join(bases)


def _make_sqanti_rows(structures: list[TranscriptStructure]) -> dict[str, dict[str, str]]:
    """Build safe SQANTI3 structural annotation rows matching ``SAFE_SQANTI_FEATURE_SOURCE_COLUMNS``."""
    rows: dict[str, dict[str, str]] = {}
    for st in structures:
        row = {
            "isoform": st.transcript_id,
            "length": str(st.spliced_length),
            "exons": str(len(st.exons)),
            "structural_category": "full-splice_match",
            "coding": "coding",
            "CDS_length": "240",
            "CDS_start": "30",
            "CDS_end": "270",
            "predicted_NMD": "FALSE",
            "within_CAGE_peak": "TRUE",
            "within_polyA_site": "TRUE",
            "polyA_motif_found": "TRUE",
            "filter_result": "Isoform",
        }
        assert tuple(row.keys()) == SAFE_SQANTI_FEATURE_SOURCE_COLUMNS
        rows[st.transcript_id] = row
    return rows


def _make_gene_record(
    *,
    gene_id: str,
    chrom: str,
    isoform_ids: tuple[str, ...],
    counts: np.ndarray,
    split: CohortSplit = "development",
    m2_split: str = "none",
    is_encoder_train_excluded: bool = False,
    has_unk: bool = True,
    unk_artifact_counts: np.ndarray | None = None,
    unk_isoform_counts: np.ndarray | None = None,
    targets_masked: bool = False,
) -> GeneCohortRecord:
    """Create a schema-valid ``GeneCohortRecord`` from explicit 9-sample token counts."""
    counts_arr = np.asarray(counts, dtype=np.float64)
    if has_unk:
        token_names = isoform_ids + ("UNK",)
        u_tx_ids: tuple[str, ...] = (f"{gene_id}_U0",)
        if unk_artifact_counts is None:
            art = 0.8 * counts_arr[:, -1]
        else:
            art = np.asarray(unk_artifact_counts, dtype=np.float64)
        if unk_isoform_counts is None:
            iso = 0.2 * counts_arr[:, -1]
        else:
            iso = np.asarray(unk_isoform_counts, dtype=np.float64)
        oov_count = int(np.sum(counts_arr[:3, -1]) > 0.0)
    else:
        token_names = isoform_ids
        u_tx_ids = ()
        art = np.zeros(9, dtype=np.float64)
        iso = np.zeros(9, dtype=np.float64)
        if targets_masked:
            art[3:9] = np.nan
            iso[3:9] = np.nan
        oov_count = 0

    day0_pooled = counts_arr[:3].sum(axis=0)
    return GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,
        m2_split=m2_split,  # type: ignore[arg-type]
        is_encoder_train_excluded=is_encoder_train_excluded,
        isoform_ids=isoform_ids,
        has_unk=has_unk,
        token_names=token_names,
        u_transcript_ids=u_tx_ids,
        token_counts=counts_arr,
        unk_artifact_counts=art,
        unk_isoform_counts=iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=float(art[:3].sum()),
        day0_unk_isoform_count=float(iso[:3].sum()),
        day0_oov_observed_tx_count=oov_count,
        targets_masked=targets_masked,
    )


def _make_cohort(
    records: list[GeneCohortRecord],
    *,
    confirmation_targets_masked: bool = True,
) -> LayerACohort:
    """Assemble a deterministically sorted ``LayerACohort``."""
    sorted_records = tuple(sorted(records, key=lambda rec: rec.gene_id))
    return LayerACohort(
        sample_ids=SAMPLE_COLUMNS_GSE245324,
        sample_times=np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64),
        sample_replicates=np.asarray(SAMPLE_REPLICATES_GSE245324, dtype=np.int64),
        genes=sorted_records,
        confirmation_targets_masked=confirmation_targets_masked,
        min_sample_reads=20,
        min_day0_isoform_share=0.05,
    )


def _build_cassette_gene(
    *,
    gene_id: str,
    chrom: str,
    counts: np.ndarray,
    plant_rbfox: bool = False,
    split: CohortSplit = "development",
    is_encoder_train_excluded: bool = False,
    has_unk: bool = True,
    targets_masked: bool = False,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a 1-site cassette-exon gene with tokenization and Tier 0a/0b feature bundle."""
    tok_engine = SplicingTokenizer()
    s0 = TranscriptStructure(f"{gene_id}_T0", gene_id, chrom, "+", ((200, 350), (1600, 1750)))
    s1 = TranscriptStructure(f"{gene_id}_T1", gene_id, chrom, "+", ((200, 350), (1000, 1100), (1600, 1750)))
    structures = [s0, s1]
    tok = tok_engine.tokenize_gene(structures)
    rec = _make_gene_record(
        gene_id=gene_id,
        chrom=chrom,
        isoform_ids=tok.isoform_ids,
        counts=counts,
        split=split,
        is_encoder_train_excluded=is_encoder_train_excluded,
        has_unk=has_unk,
        targets_masked=targets_masked,
    )
    fasta = IndexedFasta.from_dict({chrom: _make_synthetic_dna(plant_rbfox=plant_rbfox)})
    bundle = build_gene_feature_bundle(rec, tok, structures, _make_sqanti_rows(structures), fasta)
    return rec, tok, bundle


def _build_two_site_gene(
    *,
    gene_id: str,
    chrom: str = "chr1",
    incomplete: bool = False,
    has_unk: bool = True,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a 2-site gene (complete 2x2 or incomplete K=3) for swap/rank tests."""
    tok_engine = SplicingTokenizer()
    t00 = TranscriptStructure(f"{gene_id}_T00", gene_id, chrom, "+", ((200, 350), (1100, 1250), (2050, 2200)))
    t10 = TranscriptStructure(f"{gene_id}_T01", gene_id, chrom, "+", ((200, 350), (700, 800), (1100, 1250), (2050, 2200)))
    t01 = TranscriptStructure(f"{gene_id}_T02", gene_id, chrom, "+", ((200, 350), (1100, 1250), (1600, 1700), (2050, 2200)))
    t11 = TranscriptStructure(f"{gene_id}_T03", gene_id, chrom, "+", ((200, 350), (700, 800), (1100, 1250), (1600, 1700), (2050, 2200)))
    structures = [t00, t10, t01] if incomplete else [t00, t10, t01, t11]
    tok = tok_engine.tokenize_gene(structures)
    c_g = len(tok.isoform_ids) + (1 if has_unk else 0)
    counts = np.full((9, c_g), 40.0, dtype=np.float64)
    counts[3:6, 0] = 60.0
    counts[6:9, 1] = 75.0
    rec = _make_gene_record(
        gene_id=gene_id,
        chrom=chrom,
        isoform_ids=tok.isoform_ids,
        counts=counts,
        has_unk=has_unk,
    )
    fasta = IndexedFasta.from_dict({chrom: _make_synthetic_dna(plant_rbfox=True)})
    bundle = build_gene_feature_bundle(rec, tok, structures, _make_sqanti_rows(structures), fasta)
    return rec, tok, bundle


def _build_zero_site_gene(
    *,
    gene_id: str,
    chrom: str = "chr1",
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a terminal-5'UTR-only gene with M_g == 0 binary internal sites."""
    tok_engine = SplicingTokenizer()
    s0 = TranscriptStructure(f"{gene_id}_T0", gene_id, chrom, "+", ((200, 350), (600, 750)))
    s1 = TranscriptStructure(f"{gene_id}_T1", gene_id, chrom, "+", ((220, 350), (600, 750)))
    structures = [s0, s1]
    tok = tok_engine.tokenize_gene(structures)
    counts = np.full((9, 3), 40.0, dtype=np.float64)
    rec = _make_gene_record(gene_id=gene_id, chrom=chrom, isoform_ids=tok.isoform_ids, counts=counts, has_unk=True)
    fasta = IndexedFasta.from_dict({chrom: _make_synthetic_dna(plant_rbfox=False)})
    bundle = build_gene_feature_bundle(rec, tok, structures, _make_sqanti_rows(structures), fasta)
    return rec, tok, bundle


def _swap_site_in_bundle(bundle: GeneFeatureBundle, site_index: int) -> GeneFeatureBundle:
    """Swap Choice 0 <-> 1 at ``site_index`` in a ``GeneFeatureBundle`` per Safeguard S2."""
    swapped_windows = tuple(
        win.swapped() if idx == site_index else win
        for idx, win in enumerate(bundle.site_windows)
    )
    swapped_delta = bundle.site_motif_delta.copy()
    swapped_delta[site_index] = -swapped_delta[site_index]
    return replace(bundle, site_windows=swapped_windows, site_motif_delta=swapped_delta)


# ---------------------------------------------------------------------------
# 1. Public API & Config Defaults
# ---------------------------------------------------------------------------


def test_public_api_symbols_and_config_defaults() -> None:
    """Contract §1.1 & Safeguard S1: public constants, frozen dataclasses, and defaults."""
    assert FORECAST_DAYS_GSE245324 == (3.0, 5.0)
    assert D_ISO0B == 16

    cfg = BaselineFitConfig()
    assert cfg.n_folds == 5
    assert cfg.seed == 20261118
    assert cfg.b0_boundary_pseudocount == 0.5
    assert cfg.embed_dim == 16
    assert cfg.hidden_dim == 24
    assert cfg.lr == pytest.approx(3e-3)
    assert cfg.weight_decay == pytest.approx(1e-3)
    assert cfg.max_epochs == 250
    assert cfg.patience == 30
    assert cfg.batch_genes == 256
    assert cfg.n_bootstrap == 2000
    assert cfg.changing_tv_min == pytest.approx(0.10)
    assert cfg.changing_rep_mult == pytest.approx(2.0)
    assert cfg.direction_delta_min == pytest.approx(0.10)
    assert cfg.boundary_pi_tol == pytest.approx(1e-6)

    with pytest.raises(FrozenInstanceError):
        cfg.n_folds = 3  # type: ignore[misc]

    pred = GeneForecastPrediction(
        gene_id="G1",
        fold=0,
        pi_day3=np.array([0.5, 0.5], dtype=np.float64),
        pi_day5=np.array([0.5, 0.5], dtype=np.float64),
    )
    with pytest.raises(FrozenInstanceError):
        pred.fold = 1  # type: ignore[misc]

    assert HorizonMetrics is not None
    assert PairedBootstrapComparison is not None
    assert GateG1Result is not None


# ---------------------------------------------------------------------------
# 2. D037 Confirmation Masking & Chromosome Fold Hygiene
# ---------------------------------------------------------------------------


def test_assert_confirmation_masked_passes_valid_cohort() -> None:
    """D037: confirmation genes with NaN Day-3/5 rows and masked flag pass validation."""
    dev_counts = np.full((9, 3), 30.0, dtype=np.float64)
    dev_rec, _, _ = _build_cassette_gene(gene_id="G_DEV", chrom="chr1", counts=dev_counts)

    conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
    conf_counts[:3] = 30.0
    conf_rec, _, _ = _build_cassette_gene(
        gene_id="G_CONF",
        chrom="chr8",
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )

    cohort = _make_cohort([dev_rec, conf_rec], confirmation_targets_masked=True)
    assert_confirmation_masked(cohort)


def test_assert_confirmation_masked_rejects_unmasked_flag() -> None:
    """D037: confirmation_targets_masked=False raises ValueError immediately."""
    conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
    conf_counts[:3] = 30.0
    conf_rec, _, _ = _build_cassette_gene(
        gene_id="G_CONF",
        chrom="chr8",
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )
    cohort = _make_cohort([conf_rec], confirmation_targets_masked=False)
    with pytest.raises(ValueError):
        assert_confirmation_masked(cohort)


@pytest.mark.parametrize("field_name", ["token_counts", "unk_artifact_counts", "unk_isoform_counts"])
def test_assert_confirmation_masked_rejects_finite_token_or_unk_cells(field_name: str) -> None:
    """D037: even a single finite Day-3/5 value on a confirmation gene raises ValueError."""
    conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
    conf_counts[:3] = 30.0
    conf_rec, _, _ = _build_cassette_gene(
        gene_id="G_CONF",
        chrom="chr9",
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )

    if field_name == "token_counts":
        bad_arr = conf_rec.token_counts.copy()
        bad_arr[3, 0] = 0.0
        bad_rec = replace(conf_rec, token_counts=bad_arr)
    elif field_name == "unk_artifact_counts":
        bad_arr = conf_rec.unk_artifact_counts.copy()
        bad_arr[6] = 1.0
        bad_rec = replace(conf_rec, unk_artifact_counts=bad_arr)
    else:
        bad_arr = conf_rec.unk_isoform_counts.copy()
        bad_arr[8] = 0.0
        bad_rec = replace(conf_rec, unk_isoform_counts=bad_arr)

    cohort = _make_cohort([bad_rec], confirmation_targets_masked=True)
    with pytest.raises(ValueError):
        assert_confirmation_masked(cohort)


def test_assign_chromosome_cv_folds_disjoint_and_deterministic() -> None:
    """D037: confirmation gets -1, development chromosomes map disjointly into 0..n_folds-1."""
    records: list[GeneCohortRecord] = []
    dev_counts = np.full((9, 3), 30.0, dtype=np.float64)
    for chrom_idx in range(1, 8):
        chrom = f"chr{chrom_idx}"
        for g_idx in range(3):
            rec, _, _ = _build_cassette_gene(gene_id=f"G_{chrom}_{g_idx}", chrom=chrom, counts=dev_counts)
            records.append(rec)

    # Reporting gene on chr1 must still get -1 without pulling chr1 dev genes into -1
    conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
    conf_counts[:3] = 30.0
    rep_rec, _, _ = _build_cassette_gene(
        gene_id="G_REP_CHR1",
        chrom="chr1",
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )
    rep_rec = replace(rep_rec, m2_split="reporting")
    chr8_rec, _, _ = _build_cassette_gene(
        gene_id="G_CONF_CHR8",
        chrom="chr8",
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )
    records.extend([rep_rec, chr8_rec])

    cohort = _make_cohort(records, confirmation_targets_masked=True)
    folds_first = assign_chromosome_cv_folds(cohort, n_folds=5)
    folds_second = assign_chromosome_cv_folds(cohort, n_folds=5)

    assert folds_first == folds_second
    assert folds_first["G_REP_CHR1"] == -1
    assert folds_first["G_CONF_CHR8"] == -1

    chrom_to_folds: dict[str, set[int]] = {}
    used_folds: set[int] = set()
    for rec in cohort.genes:
        if rec.split == "development":
            f = folds_first[rec.gene_id]
            assert 0 <= f < 5
            chrom_to_folds.setdefault(rec.chrom, set()).add(f)
            used_folds.add(f)

    assert used_folds == {0, 1, 2, 3, 4}
    assert all(len(fold_set) == 1 for fold_set in chrom_to_folds.values())


def test_assign_chromosome_cv_folds_error_boundaries() -> None:
    """Contract §4: ValueError when n_folds < 2 or fewer than n_folds dev chromosomes exist."""
    dev_counts = np.full((9, 3), 30.0, dtype=np.float64)
    conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
    conf_counts[:3] = 30.0
    records = [
        _build_cassette_gene(gene_id="G_1", chrom="chr1", counts=dev_counts)[0],
        _build_cassette_gene(gene_id="G_2", chrom="chr2", counts=dev_counts)[0],
        _build_cassette_gene(gene_id="G_3", chrom="chr3", counts=dev_counts)[0],
        _build_cassette_gene(
            gene_id="G_C1",
            chrom="chr8",
            counts=conf_counts,
            split="confirmation",
            is_encoder_train_excluded=True,
            targets_masked=True,
        )[0],
        _build_cassette_gene(
            gene_id="G_C2",
            chrom="chr9",
            counts=conf_counts,
            split="confirmation",
            is_encoder_train_excluded=True,
            targets_masked=True,
        )[0],
    ]
    cohort = _make_cohort(records, confirmation_targets_masked=True)

    with pytest.raises(ValueError):
        assign_chromosome_cv_folds(cohort, n_folds=1)
    with pytest.raises(ValueError):
        assign_chromosome_cv_folds(cohort, n_folds=0)
    with pytest.raises(ValueError):
        assign_chromosome_cv_folds(cohort, n_folds=4)


# ---------------------------------------------------------------------------
# 3. Dirichlet-Multinomial, Multinomial Ceiling, & Changing-Gene Predicate
# ---------------------------------------------------------------------------


def test_dirichlet_multinomial_loglik_single_read_identity_numpy_and_torch() -> None:
    """R12 check 3 / M07-C3: N=1 => DM LL equals log(pi_{c*}) to < 1e-15 across phi_DM."""
    probs_np = np.array([0.15, 0.55, 0.30], dtype=np.float64)
    for phi in (0.1, 1.0, 50.0, 1e4):
        for target_idx in range(3):
            one_hot = np.zeros(3, dtype=np.float64)
            one_hot[target_idx] = 1.0
            expected = float(np.log(probs_np[target_idx]))

            ll_np = dirichlet_multinomial_loglik(one_hot, probs_np, phi)
            assert isinstance(ll_np, (float, np.floating, np.ndarray))
            assert abs(float(ll_np) - expected) < 1e-15

            counts_t = torch.tensor(one_hot, dtype=torch.float64)
            probs_t = torch.tensor(probs_np, dtype=torch.float64, requires_grad=True)
            phi_t = torch.tensor(phi, dtype=torch.float64, requires_grad=True)
            ll_t = dirichlet_multinomial_loglik(counts_t, probs_t, phi_t)
            assert isinstance(ll_t, torch.Tensor)
            assert abs(float(ll_t.item()) - expected) < 1e-15
            ll_t.backward()
            assert probs_t.grad is not None and torch.all(torch.isfinite(probs_t.grad))
            assert phi_t.grad is not None and torch.isfinite(phi_t.grad)


def test_dirichlet_multinomial_loglik_multinomial_limit_and_exact_formula() -> None:
    """R12 check 3: phi=1e8 -> multinomial LL/read within < 1e-6; batch rows & N=0 match gammaln."""
    counts = np.array([[0.0, 15.0, 35.0], [10.0, 20.0, 30.0]], dtype=np.float64)
    probs = np.array([0.2, 0.3, 0.5], dtype=np.float64)

    ll_large_phi = float(np.sum(dirichlet_multinomial_loglik(counts, probs, 1e8)))
    total_n = float(counts.sum())
    multinom_ll = float(np.sum(counts * np.log(probs)))
    assert abs(ll_large_phi / total_n - multinom_ll / total_n) < 1e-6

    phi = 12.5
    alpha = phi * probs
    n_row = counts.sum(axis=1)
    expected_rows = (
        gammaln(phi)
        - gammaln(n_row + phi)
        + np.sum(gammaln(counts + alpha[None, :]) - gammaln(alpha[None, :]), axis=1)
    )
    ll_np = dirichlet_multinomial_loglik(counts, probs, phi)
    assert np.allclose(ll_np, expected_rows, atol=1e-12)

    ll_t = dirichlet_multinomial_loglik(
        torch.tensor(counts, dtype=torch.float64),
        torch.tensor(probs, dtype=torch.float64),
        phi,
    )
    assert isinstance(ll_t, torch.Tensor)
    assert np.allclose(ll_t.detach().numpy(), expected_rows, atol=1e-12)

    zero_counts = np.zeros(3, dtype=np.float64)
    assert abs(float(dirichlet_multinomial_loglik(zero_counts, probs, phi))) < 1e-15


def test_dirichlet_multinomial_loglik_error_boundaries() -> None:
    """Contract §4 & R16: negative counts, concentration <= 0, and non-simplex probs raise ValueError."""
    valid_counts = np.array([5.0, 5.0], dtype=np.float64)
    valid_probs = np.array([0.4, 0.6], dtype=np.float64)

    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(valid_counts, valid_probs, 0.0)
    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(valid_counts, valid_probs, -2.0)
    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(np.array([-1.0, 5.0]), valid_probs, 10.0)
    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(valid_counts, np.array([0.0, 1.0]), 10.0)
    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(valid_counts, np.array([0.3, 0.3]), 10.0)
    with pytest.raises(ValueError):
        dirichlet_multinomial_loglik(
            torch.tensor(valid_counts, dtype=torch.float64),
            torch.tensor([0.3, 0.3], dtype=torch.float64),
            10.0,
        )


def test_multinomial_loglik_and_ceiling_zero_log_and_properties() -> None:
    """Verify 0*log(p)==0.0, ceiling >= model LL, exact equality on identical rows, and error guards."""
    counts = np.array([[0.0, 20.0, 80.0], [0.0, 20.0, 80.0]], dtype=np.float64)
    probs_exact = np.array([1e-12, 0.2, 0.8 - 1e-12], dtype=np.float64)
    model_ll, ceiling_ll, total_reads = multinomial_loglik_and_ceiling(counts, probs_exact)

    assert np.isfinite(model_ll) and np.isfinite(ceiling_ll)
    assert total_reads == pytest.approx(200.0)
    assert ceiling_ll >= model_ll - 1e-12

    counts_pos = np.array([[20.0, 80.0], [20.0, 80.0]], dtype=np.float64)
    model_pos, ceiling_pos, total_pos = multinomial_loglik_and_ceiling(
        counts_pos, np.array([0.2, 0.8], dtype=np.float64)
    )
    assert total_pos == pytest.approx(200.0)
    assert abs(ceiling_pos - model_pos) < 1e-12

    with pytest.raises(ValueError):
        multinomial_loglik_and_ceiling(np.array([[-1.0, 10.0]]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        multinomial_loglik_and_ceiling(np.array([[5.0, 5.0]]), np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        multinomial_loglik_and_ceiling(np.array([[5.0, 5.0]]), np.array([0.3, 0.3]))


def test_is_clearly_changing_gene_boundaries() -> None:
    """Check tv_min and rep_mult boundaries at Day 3 and Day 5."""
    # Clean signal at Day 5 only (Day 0: [80, 20], Day 3: [80, 20], Day 5: [20, 80])
    counts_day5_only = np.array(
        [
            [80.0, 20.0],
            [81.0, 19.0],
            [79.0, 21.0],
            [80.0, 20.0],
            [79.0, 21.0],
            [81.0, 19.0],
            [20.0, 80.0],
            [21.0, 79.0],
            [19.0, 81.0],
        ],
        dtype=np.float64,
    )
    rec_day5 = _make_gene_record(
        gene_id="G_D5",
        chrom="chr1",
        isoform_ids=("T0",),
        counts=counts_day5_only,
        has_unk=True,
    )
    assert is_clearly_changing_gene(rec_day5, 3, tv_min=0.10, rep_mult=2.0) is False
    assert is_clearly_changing_gene(rec_day5, 5, tv_min=0.10, rep_mult=2.0) is True

    # Sub-threshold shift (TV = 0.05 < 0.10) even with zero replicate variance
    counts_small = np.array(
        [[50.0, 50.0]] * 3 + [[55.0, 45.0]] * 3 + [[55.0, 45.0]] * 3,
        dtype=np.float64,
    )
    rec_small = _make_gene_record(
        gene_id="G_SMALL",
        chrom="chr1",
        isoform_ids=("T0",),
        counts=counts_small,
        has_unk=True,
    )
    assert is_clearly_changing_gene(rec_small, 3, tv_min=0.10, rep_mult=2.0) is False

    # Large mean shift (TV = 0.25) drowned by noisy replicates (rep TV ~ 0.25 -> 0.25 < 2 * 0.25)
    counts_noisy = np.array(
        [
            [90.0, 10.0],
            [50.0, 50.0],
            [85.0, 15.0],
            [20.0, 80.0],
            [80.0, 20.0],
            [50.0, 50.0],
            [50.0, 50.0],
            [50.0, 50.0],
            [50.0, 50.0],
        ],
        dtype=np.float64,
    )
    rec_noisy = _make_gene_record(
        gene_id="G_NOISY",
        chrom="chr1",
        isoform_ids=("T0",),
        counts=counts_noisy,
        has_unk=True,
    )
    assert is_clearly_changing_gene(rec_noisy, 3, tv_min=0.10, rep_mult=2.0) is False


# ---------------------------------------------------------------------------
# 4. Baselines B0, B1 (Safeguard S3), & SeqDirectSpline (Safeguards S1 & S2)
# ---------------------------------------------------------------------------


def test_persistence_baseline_b0_strictly_positive_and_day0_only() -> None:
    """B0: strictly positive simplex shares with boundary_pseudocount=0.5 and zero Day-3/5 peeking."""
    counts = np.array([[40.0, 0.0, 10.0]] * 3 + [[10.0, 30.0, 10.0]] * 6, dtype=np.float64)
    rec, _, _ = _build_cassette_gene(gene_id="G_B0", chrom="chr1", counts=counts)
    b0 = PersistenceBaseline(boundary_pseudocount=0.5).fit([rec])

    pred = b0.predict_gene(rec, fold=2)
    assert pred.gene_id == "G_B0"
    assert pred.fold == 2
    assert pred.pi_day3.dtype == np.float64 and pred.pi_day5.dtype == np.float64
    assert pred.pi_day3.shape == (3,) and pred.pi_day5.shape == (3,)
    assert np.all(pred.pi_day3 > 0.0) and np.all(pred.pi_day5 > 0.0)
    assert abs(float(pred.pi_day3.sum()) - 1.0) < 1e-12
    assert np.allclose(pred.pi_day3, pred.pi_day5, atol=1e-15)

    # Mask target days with NaN and verify identical prediction
    masked_counts = counts.copy()
    masked_counts[3:9] = np.nan
    rec_masked = replace(rec, token_counts=masked_counts)
    pred_masked = b0.predict_gene(rec_masked, fold=2)
    assert np.allclose(pred.pi_day3, pred_masked.pi_day3, atol=1e-15)


def test_shrunk_persistence_b1_safeguard_s3_non_collapsing_kappa0() -> None:
    """Safeguard S3: B1 & B1_uniform learn non-collapsing kappa_0 > 0 from Day-3/5 forecast loss."""
    rng = np.random.default_rng(7)
    train_records: list[GeneCohortRecord] = []
    train_features: dict[str, GeneFeatureBundle] = {}

    for idx in range(20):
        # Day-0 has zero count on token 1; Day-3/5 replicates receive substantial token-1 reads
        counts = np.zeros((9, 3), dtype=np.float64)
        counts[:3, 0] = 70.0
        counts[:3, 1] = 0.0
        counts[:3, 2] = 10.0
        for row in range(3, 9):
            shift = int(rng.integers(-5, 6))
            counts[row, 0] = 35.0 + shift
            counts[row, 1] = 35.0 - shift
            counts[row, 2] = 10.0
        rec, _, bundle = _build_cassette_gene(gene_id=f"G_TR_{idx:02d}", chrom="chr1", counts=counts)
        train_records.append(rec)
        train_features[rec.gene_id] = bundle

    cfg = BaselineFitConfig(max_epochs=60, patience=20, n_bootstrap=200)
    heldout_counts = np.zeros((9, 3), dtype=np.float64)
    heldout_counts[:3] = [70.0, 0.0, 10.0]
    heldout_counts[3:9] = [35.0, 35.0, 10.0]
    heldout_rec, _, heldout_feat = _build_cassette_gene(gene_id="G_HO", chrom="chr2", counts=heldout_counts)

    masked_counts = heldout_counts.copy()
    masked_counts[3:9] = np.nan
    heldout_masked = replace(heldout_rec, token_counts=masked_counts)

    for use_prior in (False, True):
        model = ShrunkPersistenceBaseline(use_feature_prior=use_prior, iso_feature_dim=14)
        model.fit_fold(train_records, train_features, cfg)
        pred = model.predict_gene(heldout_rec, heldout_feat, fold=1)
        pred_masked = model.predict_gene(heldout_masked, heldout_feat, fold=1)

        assert pred.pi_day3.shape == (3,) and pred.pi_day3.dtype == np.float64
        assert np.all(pred.pi_day3 > 0.0) and abs(float(pred.pi_day3.sum()) - 1.0) < 1e-12
        assert np.allclose(pred.pi_day3, pred.pi_day5, atol=1e-15)
        # Non-collapsing kappa_0 shrinks zero-count Day-0 token strictly away from 0.0
        assert pred.pi_day3[1] > 1e-3
        assert np.allclose(pred.pi_day3, pred_masked.pi_day3, atol=1e-15)
        assert np.allclose(pred.pi_day5, pred_masked.pi_day5, atol=1e-15)


def test_shrunk_persistence_b1_handles_no_unk_genes() -> None:
    """Verify B1 & B1_uniform handle mixed has_unk=True and has_unk=False genes cleanly."""
    counts_unk = np.full((9, 3), 30.0, dtype=np.float64)
    counts_no_unk = np.full((9, 2), 30.0, dtype=np.float64)
    r1, _, f1 = _build_cassette_gene(gene_id="G_UNK", chrom="chr1", counts=counts_unk, has_unk=True)
    r2, _, f2 = _build_cassette_gene(gene_id="G_NOUNK", chrom="chr1", counts=counts_no_unk, has_unk=False)

    cfg = BaselineFitConfig(max_epochs=30, patience=10, n_bootstrap=100)
    for use_prior in (False, True):
        model = ShrunkPersistenceBaseline(use_feature_prior=use_prior, iso_feature_dim=14)
        model.fit_fold([r1, r2], {r1.gene_id: f1, r2.gene_id: f2}, cfg)
        p1 = model.predict_gene(r1, f1, fold=0)
        p2 = model.predict_gene(r2, f2, fold=0)
        assert p1.pi_day3.shape == (3,) and p2.pi_day3.shape == (2,)
        assert np.all(p2.pi_day3 > 0.0) and abs(float(p2.pi_day3.sum()) - 1.0) < 1e-12


def test_seq_direct_spline_safeguard_s1_default_dim_and_epoch0_limit() -> None:
    """Safeguard S1 & Contract §6.3: tier0b_iso_dim defaults to D_ISO0B=16 and epoch-0 has zero drift."""
    counts = np.full((9, 3), 40.0, dtype=np.float64)
    rec, tok, bundle = _build_cassette_gene(gene_id="G_EP0", chrom="chr1", counts=counts, plant_rbfox=True)
    assert bundle.tier0b_iso_centered.shape[1] == D_ISO0B == 16

    m_unk = SeqDirectSpline(variant="B1_UNK")
    m_0a = SeqDirectSpline(variant="B2_tier0a")
    m_b2 = SeqDirectSpline(variant="B2")

    outputs: list[tuple[np.ndarray, np.ndarray]] = []
    for model in (m_unk, m_0a, m_b2):
        t3, t5 = model.forward_gene(rec, tok, bundle)
        assert t3.dtype == torch.float64 and t5.dtype == torch.float64
        assert t3.shape == (3,) and t5.shape == (3,)
        assert torch.all(t3 > 0.0) and torch.all(t5 > 0.0)
        assert abs(float(t3.sum().item()) - 1.0) < 1e-12
        assert torch.max(torch.abs(t3 - t5)).item() < 1e-15

        pred = model.predict_gene(rec, tok, bundle, fold=0)
        assert np.max(np.abs(pred.pi_day3 - pred.pi_day5)) < 1e-15
        assert np.max(np.abs(pred.pi_day3 - t3.detach().numpy())) < 1e-15
        outputs.append((pred.pi_day3, pred.pi_day5))

    for pi3, pi5 in outputs[1:]:
        assert np.max(np.abs(pi3 - outputs[0][0])) < 1e-15
        assert np.max(np.abs(pi5 - outputs[0][1])) < 1e-15


def test_seq_direct_spline_b2_random_weights_label_swap_invariance() -> None:
    """Safeguard S2 (M07-C3): < 1e-15 0 <-> 1 label-swap invariance under random B2 weights."""
    torch.manual_seed(42)
    model = SeqDirectSpline(variant="B2")
    with torch.no_grad():
        for param in model.parameters():
            nn.init.normal_(param, mean=0.0, std=0.5)

    tok_engine = SplicingTokenizer()
    fixtures = [
        _build_two_site_gene(gene_id="G_2X2", incomplete=False, has_unk=True),
        _build_two_site_gene(gene_id="G_INC", incomplete=True, has_unk=True),
        _build_cassette_gene(
            gene_id="G_1S_UNK",
            chrom="chr1",
            counts=np.full((9, 3), 40.0, dtype=np.float64),
            plant_rbfox=True,
            has_unk=True,
        ),
        _build_cassette_gene(
            gene_id="G_1S_NOUNK",
            chrom="chr1",
            counts=np.full((9, 2), 40.0, dtype=np.float64),
            plant_rbfox=True,
            has_unk=False,
        ),
    ]

    for rec, tok, bundle in fixtures:
        t3_orig, t5_orig = model.forward_gene(rec, tok, bundle)
        pred_orig = model.predict_gene(rec, tok, bundle, fold=0)

        for site_idx in range(len(tok.sites)):
            tok_sw = tok_engine.swap_site_label(tok, site_idx)
            bundle_sw = _swap_site_in_bundle(bundle, site_idx)

            t3_sw, t5_sw = model.forward_gene(rec, tok_sw, bundle_sw)
            pred_sw = model.predict_gene(rec, tok_sw, bundle_sw, fold=0)

            assert torch.max(torch.abs(t3_sw - t3_orig)).item() < 1e-15
            assert torch.max(torch.abs(t5_sw - t5_orig)).item() < 1e-15
            assert np.max(np.abs(pred_sw.pi_day3 - pred_orig.pi_day3)) < 1e-15
            assert np.max(np.abs(pred_sw.pi_day5 - pred_orig.pi_day5)) < 1e-15


def test_seq_direct_spline_b2_trained_label_swap_invariance() -> None:
    """Safeguard S2 (M07-C3): < 1e-15 0 <-> 1 label-swap invariance after B2 fit_fold."""
    train_records: list[GeneCohortRecord] = []
    train_toks: dict[str, GeneTokenization] = {}
    train_feats: dict[str, GeneFeatureBundle] = {}

    for idx in range(12):
        has_motif = idx % 2 == 0
        counts = np.zeros((9, 3), dtype=np.float64)
        counts[:3] = [100.0, 100.0, 15.0]
        if has_motif:
            counts[3:6] = [40.0, 160.0, 15.0]
            counts[6:9] = [20.0, 180.0, 15.0]
        else:
            counts[3:6] = [160.0, 40.0, 15.0]
            counts[6:9] = [180.0, 20.0, 15.0]
        rec, tok, feat = _build_cassette_gene(
            gene_id=f"G_FT_{idx:02d}",
            chrom="chr1",
            counts=counts,
            plant_rbfox=has_motif,
        )
        train_records.append(rec)
        train_toks[rec.gene_id] = tok
        train_feats[rec.gene_id] = feat

    val_records = train_records[:2]
    fit_records = train_records[2:]
    cfg = BaselineFitConfig(max_epochs=25, patience=10, batch_genes=16, n_bootstrap=100)
    model = SeqDirectSpline(variant="B2")
    history = model.fit_fold(fit_records, val_records, train_toks, train_feats, cfg)
    assert isinstance(history, dict)

    tok_engine = SplicingTokenizer()
    for test_fixture in (
        _build_cassette_gene(
            gene_id="G_EVAL_1S",
            chrom="chr2",
            counts=np.full((9, 3), 50.0, dtype=np.float64),
            plant_rbfox=True,
        ),
        _build_two_site_gene(gene_id="G_EVAL_2S", chrom="chr2", incomplete=False, has_unk=True),
    ):
        rec, tok, feat = test_fixture
        pred_orig = model.predict_gene(rec, tok, feat, fold=1)
        for site_idx in range(len(tok.sites)):
            tok_sw = tok_engine.swap_site_label(tok, site_idx)
            feat_sw = _swap_site_in_bundle(feat, site_idx)
            pred_sw = model.predict_gene(rec, tok_sw, feat_sw, fold=1)
            assert np.max(np.abs(pred_sw.pi_day3 - pred_orig.pi_day3)) < 1e-15
            assert np.max(np.abs(pred_sw.pi_day5 - pred_orig.pi_day5)) < 1e-15


def test_seq_direct_spline_variant_ablation_isolation_and_m0_fallback() -> None:
    """Verify B1_UNK / B2_tier0a feature pathway isolation and M_g==0 handling in B2."""
    rec_1s, tok_1s, feat_1s = _build_cassette_gene(
        gene_id="G_ISO",
        chrom="chr1",
        counts=np.full((9, 3), 50.0, dtype=np.float64),
        plant_rbfox=True,
    )
    perturbed_0b_only = replace(
        feat_1s,
        tier0b_iso_centered=feat_1s.tier0b_iso_centered * -3.0,
        site_motif_delta=feat_1s.site_motif_delta * -3.0,
    )

    m_unk = SeqDirectSpline(variant="B1_UNK")
    with torch.no_grad():
        for p in m_unk.parameters():
            nn.init.normal_(p, std=0.2)
    p_unk_a = m_unk.predict_gene(rec_1s, tok_1s, feat_1s)
    p_unk_b = m_unk.predict_gene(rec_1s, tok_1s, perturbed_0b_only)
    assert np.max(np.abs(p_unk_a.pi_day3 - p_unk_b.pi_day3)) < 1e-15
    assert np.max(np.abs(p_unk_a.pi_day5 - p_unk_b.pi_day5)) < 1e-15
    # With w_iso=0 and w_site=0, conditional shares among known isoforms stay constant across horizons
    k_g = len(tok_1s.isoform_ids)
    iso_cond_day3 = p_unk_a.pi_day3[:k_g] / p_unk_a.pi_day3[:k_g].sum()
    iso_cond_day5 = p_unk_a.pi_day5[:k_g] / p_unk_a.pi_day5[:k_g].sum()
    assert np.max(np.abs(iso_cond_day3 - iso_cond_day5)) < 1e-15

    m_0a = SeqDirectSpline(variant="B2_tier0a")
    with torch.no_grad():
        for p in m_0a.parameters():
            nn.init.normal_(p, std=0.2)
    p_0a_a = m_0a.predict_gene(rec_1s, tok_1s, feat_1s)
    p_0a_b = m_0a.predict_gene(rec_1s, tok_1s, perturbed_0b_only)
    assert np.max(np.abs(p_0a_a.pi_day3 - p_0a_b.pi_day3)) < 1e-15
    assert np.max(np.abs(p_0a_a.pi_day5 - p_0a_b.pi_day5)) < 1e-15

    # M_g == 0 gene must run cleanly in full B2 without dropping the gene
    rec_m0, tok_m0, feat_m0 = _build_zero_site_gene(gene_id="G_M0")
    assert len(tok_m0.sites) == 0
    m_b2 = SeqDirectSpline(variant="B2")
    pred_m0 = m_b2.predict_gene(rec_m0, tok_m0, feat_m0, fold=0)
    assert pred_m0.pi_day3.shape == (3,)
    assert np.all(pred_m0.pi_day3 > 0.0) and abs(float(pred_m0.pi_day3.sum()) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 5. Synthetic 5-Chromosome Gate G1 Oracle & HNRNPD/ACTN4 Holdout (D037)
# ---------------------------------------------------------------------------


def _build_planted_motif_cohort(
    *,
    outlier_case_study: bool = False,
) -> tuple[LayerACohort, dict[str, GeneTokenization], dict[str, GeneFeatureBundle]]:
    """Construct a compact 5-chromosome synthetic cohort with planted RBFOX motif signal."""
    records: list[GeneCohortRecord] = []
    tokenizations: dict[str, GeneTokenization] = {}
    features: dict[str, GeneFeatureBundle] = {}

    for chrom_idx in range(1, 6):
        chrom = f"chr{chrom_idx}"
        for local_idx in range(12):
            has_motif = local_idx % 2 == 0
            counts = np.zeros((9, 3), dtype=np.float64)
            counts[:3] = [200.0, 200.0, 20.0]
            if has_motif:
                counts[3:6] = [90.0, 310.0, 20.0]
                counts[6:9] = [40.0, 360.0, 20.0]
            else:
                counts[3:6] = [310.0, 90.0, 20.0]
                counts[6:9] = [360.0, 40.0, 20.0]

            rec, tok, feat = _build_cassette_gene(
                gene_id=f"G_{chrom}_{local_idx:02d}",
                chrom=chrom,
                counts=counts,
                plant_rbfox=has_motif,
            )
            records.append(rec)
            tokenizations[rec.gene_id] = tok
            features[rec.gene_id] = feat

    # D037 case-study holdouts (development split, is_encoder_train_excluded=True)
    for gene_id, chrom in ((HNRNPD_GENE_ID, "chr4"), (ACTN4_GENE_ID, "chr5")):
        cs_counts = np.zeros((9, 3), dtype=np.float64)
        cs_counts[:3] = [200.0, 200.0, 20.0]
        if outlier_case_study:
            cs_counts[3:9] = [100_000.0, 0.0, 0.0]
        else:
            cs_counts[3:6] = [100.0, 300.0, 20.0]
            cs_counts[6:9] = [50.0, 350.0, 20.0]
        rec, tok, feat = _build_cassette_gene(
            gene_id=gene_id,
            chrom=chrom,
            counts=cs_counts,
            plant_rbfox=True,
            is_encoder_train_excluded=True,
        )
        records.append(rec)
        tokenizations[rec.gene_id] = tok
        features[rec.gene_id] = feat

    # 5 masked confirmation genes on chr8 (must never be touched or included in OOF metrics)
    for conf_idx in range(5):
        conf_counts = np.full((9, 3), np.nan, dtype=np.float64)
        conf_counts[:3] = [100.0, 100.0, 15.0]
        rec, tok, feat = _build_cassette_gene(
            gene_id=f"G_CONF_{conf_idx:02d}",
            chrom="chr8",
            counts=conf_counts,
            plant_rbfox=False,
            split="confirmation",
            is_encoder_train_excluded=True,
            targets_masked=True,
        )
        records.append(rec)
        tokenizations[rec.gene_id] = tok
        features[rec.gene_id] = feat

    cohort = _make_cohort(records, confirmation_targets_masked=True)
    return cohort, tokenizations, features


def test_synthetic_5chrom_planted_motif_gate_g1_recovery() -> None:
    """M07-C4 Gate G1 oracle: B2 recovers planted RBFOX signal across 5-fold chromosome CV."""
    cohort, tokenizations, features = _build_planted_motif_cohort(outlier_case_study=False)
    cfg = BaselineFitConfig(
        n_folds=5,
        seed=20261118,
        lr=1e-2,
        weight_decay=1e-4,
        max_epochs=60,
        patience=20,
        batch_genes=64,
        n_bootstrap=200,
    )
    result = run_m07_chromosome_cv(cohort, tokenizations, features, cfg)

    assert result.passed is True
    assert result.b2_vs_b1_combined.passes_strictly_positive_ll is True
    assert result.b2_vs_b1_day5.passes_strictly_positive_ll is True
    assert result.b2_vs_b2_tier0a_combined.delta_multinomial_ll_per_read > 0.0

    expected_models = {"B0", "B1_uniform", "B1", "B1_UNK", "B2_tier0a", "B2"}
    assert set(result.metrics_by_model.keys()) == expected_models
    for model_name in expected_models:
        assert set(result.metrics_by_model[model_name].keys()) == {"day3", "day5", "combined"}
        assert result.metrics_by_model[model_name]["combined"].n_genes == 62


def test_hnrnpd_actn4_excluded_from_cv_training() -> None:
    """D037: HNRNPD/ACTN4 Day-3/5 outliers are excluded from fit_fold yet still scored OOF."""
    cohort_a, toks_a, feats_a = _build_planted_motif_cohort(outlier_case_study=False)
    cohort_b, toks_b, feats_b = _build_planted_motif_cohort(outlier_case_study=True)
    cohort_c = replace(
        cohort_b,
        genes=tuple(
            replace(g, is_encoder_train_excluded=False)
            if g.gene_id in {HNRNPD_GENE_ID, ACTN4_GENE_ID}
            else g
            for g in cohort_b.genes
        ),
    )
    cfg = BaselineFitConfig(
        n_folds=5,
        seed=20261118,
        lr=1e-2,
        weight_decay=1e-4,
        max_epochs=30,
        patience=10,
        batch_genes=64,
        n_bootstrap=100,
    )

    res_a = run_m07_chromosome_cv(cohort_a, toks_a, feats_a, cfg)
    res_b = run_m07_chromosome_cv(cohort_b, toks_b, feats_b, cfg)
    res_c = run_m07_chromosome_cv(cohort_c, toks_b, feats_b, cfg)

    fold_map = assign_chromosome_cv_folds(cohort_a, n_folds=5)
    assert fold_map[HNRNPD_GENE_ID] >= 0 and fold_map[ACTN4_GENE_ID] >= 0

    for model_name in ("B0", "B1_uniform", "B1", "B1_UNK", "B2_tier0a", "B2"):
        assert res_a.metrics_by_model[model_name]["combined"].n_genes == 62
        assert res_b.metrics_by_model[model_name]["combined"].n_genes == 62
        assert res_c.metrics_by_model[model_name]["combined"].n_genes == 62

    # End-to-end: ignoring is_encoder_train_excluded lets 100k-read outliers corrupt B2 CV fits
    assert (
        abs(
            res_c.metrics_by_model["B2"]["day5"].multinomial_ll_per_read
            - res_b.metrics_by_model["B2"]["day5"].multinomial_ll_per_read
        )
        > 1e-4
    )

    # Direct fold-level training-pool check: excluding HNRNPD/ACTN4 yields < 1e-12 identical
    # val_chr1 predictions across cohort_a vs cohort_b, whereas cohort_c shifts > 1e-4.
    non_val_a = [
        g for g in cohort_a.genes if g.split == "development" and g.chrom != "chr1" and not g.is_encoder_train_excluded
    ]
    non_val_b = [
        g for g in cohort_b.genes if g.split == "development" and g.chrom != "chr1" and not g.is_encoder_train_excluded
    ]
    non_val_c = [
        g for g in cohort_c.genes if g.split == "development" and g.chrom != "chr1" and not g.is_encoder_train_excluded
    ]
    assert HNRNPD_GENE_ID not in {g.gene_id for g in non_val_a}
    assert ACTN4_GENE_ID not in {g.gene_id for g in non_val_a}
    assert HNRNPD_GENE_ID in {g.gene_id for g in non_val_c}
    assert ACTN4_GENE_ID in {g.gene_id for g in non_val_c}
    val_chr1 = [g for g in cohort_a.genes if g.split == "development" and g.chrom == "chr1"]

    torch.manual_seed(cfg.seed)
    m_a = SeqDirectSpline(variant="B2")
    m_a.fit_fold(non_val_a[:-6], non_val_a[-6:], toks_a, feats_a, cfg)

    torch.manual_seed(cfg.seed)
    m_b = SeqDirectSpline(variant="B2")
    m_b.fit_fold(non_val_b[:-6], non_val_b[-6:], toks_b, feats_b, cfg)

    torch.manual_seed(cfg.seed)
    m_c = SeqDirectSpline(variant="B2")
    m_c.fit_fold(non_val_c[:-6], non_val_c[-6:], toks_b, feats_b, cfg)

    max_diff_ab = 0.0
    max_diff_bc = 0.0
    for g in val_chr1:
        pa = m_a.predict_gene(g, toks_a[g.gene_id], feats_a[g.gene_id], fold=0)
        pb = m_b.predict_gene(g, toks_b[g.gene_id], feats_b[g.gene_id], fold=0)
        pc = m_c.predict_gene(g, toks_b[g.gene_id], feats_b[g.gene_id], fold=0)
        max_diff_ab = max(
            max_diff_ab,
            float(np.max(np.abs(pa.pi_day3 - pb.pi_day3))),
            float(np.max(np.abs(pa.pi_day5 - pb.pi_day5))),
        )
        max_diff_bc = max(
            max_diff_bc,
            float(np.max(np.abs(pc.pi_day3 - pb.pi_day3))),
            float(np.max(np.abs(pc.pi_day5 - pb.pi_day5))),
        )
    assert max_diff_ab < 1e-12
    assert max_diff_bc > 1e-4


def test_run_m07_chromosome_cv_rejects_unmasked_confirmation() -> None:
    """Contract §3.1 & Oracle 3: run_m07_chromosome_cv raises ValueError if confirmation unmasked."""
    cohort, toks, feats = _build_planted_motif_cohort(outlier_case_study=False)
    unmasked_cohort = replace(cohort, confirmation_targets_masked=False)
    cfg = BaselineFitConfig(max_epochs=10, patience=5, n_bootstrap=50)
    with pytest.raises(ValueError):
        run_m07_chromosome_cv(unmasked_cohort, toks, feats, cfg)

    # Also test single finite cell on confirmation gene while flag=True
    bad_genes = list(cohort.genes)
    for idx, g in enumerate(bad_genes):
        if g.split == "confirmation":
            bad_tc = g.token_counts.copy()
            bad_tc[3, 0] = 5.0
            bad_genes[idx] = replace(g, token_counts=bad_tc)
            break
    bad_cohort = replace(cohort, genes=tuple(bad_genes))
    with pytest.raises(ValueError):
        run_m07_chromosome_cv(bad_cohort, toks, feats, cfg)


# ---------------------------------------------------------------------------
# 6. R16 Metric & Error Boundaries
# ---------------------------------------------------------------------------


def test_evaluate_oof_metrics_exact_calculations_and_unk_decomposition() -> None:
    """Verify exact OOF metrics, changing-gene stratification, boundary rate, and UNK decomposition."""
    # Gene 1: clearly changing on both Day 3 and Day 5; Gene 2: constant
    c1 = np.array(
        [[80.0, 10.0, 10.0]] * 3 + [[20.0, 60.0, 20.0]] * 3 + [[10.0, 70.0, 20.0]] * 3,
        dtype=np.float64,
    )
    c2 = np.array([[50.0, 30.0, 20.0]] * 9, dtype=np.float64)
    g1 = _make_gene_record(
        gene_id="G1",
        chrom="chr1",
        isoform_ids=("T0", "T1"),
        counts=c1,
        has_unk=True,
        unk_artifact_counts=np.full(9, 15.0, dtype=np.float64),
        unk_isoform_counts=np.full(9, 5.0, dtype=np.float64),
    )
    g2 = _make_gene_record(
        gene_id="G2",
        chrom="chr2",
        isoform_ids=("T0", "T1"),
        counts=c2,
        has_unk=True,
        unk_artifact_counts=np.full(9, 12.0, dtype=np.float64),
        unk_isoform_counts=np.full(9, 8.0, dtype=np.float64),
    )
    # Fix G1 Day-0 unk_artifact/unk_isoform to sum to 10.0
    g1 = replace(
        g1,
        unk_artifact_counts=np.array([8.0] * 3 + [15.0] * 6, dtype=np.float64),
        unk_isoform_counts=np.array([2.0] * 3 + [5.0] * 6, dtype=np.float64),
    )

    b0_preds = {
        "G1": GeneForecastPrediction(
            "G1",
            0,
            np.array([0.8, 0.1, 0.1], dtype=np.float64),
            np.array([0.8, 0.1, 0.1], dtype=np.float64),
        ),
        "G2": GeneForecastPrediction(
            "G2",
            1,
            np.array([0.5, 0.3, 0.2], dtype=np.float64),
            np.array([0.5, 0.3, 0.2], dtype=np.float64),
        ),
    }
    cand_preds = {
        "G1": GeneForecastPrediction(
            "G1",
            0,
            np.array([0.2, 0.6, 0.2], dtype=np.float64),
            np.array([0.1, 0.7, 0.2], dtype=np.float64),
        ),
        "G2": GeneForecastPrediction(
            "G2",
            1,
            np.array([0.5 - 5e-7, 0.3, 0.2 + 5e-7], dtype=np.float64),
            np.array([0.5, 0.3, 0.2], dtype=np.float64),
        ),
    }
    # Add one extreme boundary gene prediction (< 1e-6) to verify boundary_estimate_rate > 0
    cand_preds_boundary = {
        "G1": cand_preds["G1"],
        "G2": GeneForecastPrediction(
            "G2",
            1,
            np.array([5e-7, 0.5 - 5e-7, 0.5], dtype=np.float64),
            np.array([0.5, 0.3, 0.2], dtype=np.float64),
        ),
    }

    cfg = BaselineFitConfig(n_bootstrap=100)
    metrics = evaluate_oof_predictions(
        [g1, g2],
        cand_preds,
        b0_predictions=b0_preds,
        dm_concentration=50.0,
        cfg=cfg,
    )
    assert metrics["day3"].n_genes == 2
    assert metrics["day3"].n_changing_genes == 1
    assert metrics["day5"].n_changing_genes == 1
    assert metrics["day3"].total_reads == pytest.approx(600.0)
    assert metrics["day5"].total_reads == pytest.approx(600.0)
    assert metrics["combined"].total_reads == pytest.approx(1200.0)
    assert metrics["day3"].gap_closed == pytest.approx(1.0, abs=1e-12)
    assert metrics["day5"].gap_closed == pytest.approx(1.0, abs=1e-12)
    assert metrics["day3"].mean_ae_changing == pytest.approx(0.0, abs=1e-12)
    assert metrics["day3"].direction_accuracy == pytest.approx(1.0, abs=1e-12)
    assert metrics["day3"].n_direction_tokens >= 2
    assert metrics["day3"].mean_jsd_all < 1e-6

    # Mandatory UNK decomposition conservation
    for h in ("day3", "day5", "combined"):
        m = metrics[h]
        assert m.observed_unk_artifact_mean_share + m.observed_unk_isoform_mean_share == pytest.approx(
            m.observed_unk_mean_share,
            abs=1e-12,
        )
        assert 0.0 <= m.observed_unk_artifact_read_fraction <= 1.0

    assert metrics["day3"].boundary_estimate_rate == pytest.approx(0.0, abs=1e-12)
    metrics_b = evaluate_oof_predictions(
        [g1, g2],
        cand_preds_boundary,
        b0_predictions=b0_preds,
        dm_concentration=50.0,
        cfg=cfg,
    )
    assert metrics_b["day3"].boundary_estimate_rate > 0.0


def test_evaluate_oof_unk_calibration_slope_nan_when_zero_variance() -> None:
    """R16: unk_calibration_slope returns np.nan when predicted UNK variance < 1e-12."""
    c1 = np.array([[70.0, 30.0]] * 3 + [[60.0, 40.0]] * 6, dtype=np.float64)
    c2 = np.array([[80.0, 20.0]] * 3 + [[50.0, 50.0]] * 6, dtype=np.float64)
    g1 = _make_gene_record(gene_id="G1", chrom="chr1", isoform_ids=("T0",), counts=c1, has_unk=True)
    g2 = _make_gene_record(gene_id="G2", chrom="chr2", isoform_ids=("T0",), counts=c2, has_unk=True)

    b0_preds = {
        "G1": GeneForecastPrediction("G1", 0, np.array([0.7, 0.3]), np.array([0.7, 0.3])),
        "G2": GeneForecastPrediction("G2", 1, np.array([0.8, 0.2]), np.array([0.8, 0.2])),
    }
    # Identical predicted UNK share (0.30) across both genes -> Var < 1e-12
    const_preds = {
        "G1": GeneForecastPrediction("G1", 0, np.array([0.7, 0.3]), np.array([0.7, 0.3])),
        "G2": GeneForecastPrediction("G2", 1, np.array([0.7, 0.3]), np.array([0.7, 0.3])),
    }
    metrics = evaluate_oof_predictions(
        [g1, g2],
        const_preds,
        b0_predictions=b0_preds,
        dm_concentration=50.0,
        cfg=BaselineFitConfig(n_bootstrap=100),
    )
    assert np.isnan(metrics["day3"].unk_calibration_slope)
    assert np.isnan(metrics["day5"].unk_calibration_slope)
    assert np.isnan(metrics["combined"].unk_calibration_slope)


def test_evaluate_oof_and_bootstrap_error_boundaries() -> None:
    """Contract §4 & R16: ValueError on LL_ceiling <= LL_B0, empty records, confirmation genes, missing IDs."""
    exact_counts = np.full((9, 2), 50.0, dtype=np.float64)
    g1 = _make_gene_record(gene_id="G1", chrom="chr1", isoform_ids=("T0",), counts=exact_counts, has_unk=True)
    exact_pred = {"G1": GeneForecastPrediction("G1", 0, np.array([0.5, 0.5]), np.array([0.5, 0.5]))}
    cfg = BaselineFitConfig(n_bootstrap=50)

    # Zero-denominator guard: LL_ceiling == LL_B0
    with pytest.raises(ValueError):
        evaluate_oof_predictions([g1], exact_pred, b0_predictions=exact_pred, dm_concentration=20.0, cfg=cfg)

    # Empty records
    with pytest.raises(ValueError):
        evaluate_oof_predictions([], exact_pred, b0_predictions=exact_pred, dm_concentration=20.0, cfg=cfg)

    # Confirmation gene passed to evaluate_oof_predictions / paired_gene_bootstrap
    conf_counts = np.full((9, 2), np.nan, dtype=np.float64)
    conf_counts[:3] = 50.0
    g_conf = _make_gene_record(
        gene_id="G_CONF",
        chrom="chr8",
        isoform_ids=("T0",),
        counts=conf_counts,
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )
    conf_pred = {"G_CONF": GeneForecastPrediction("G_CONF", -1, np.array([0.5, 0.5]), np.array([0.5, 0.5]))}
    with pytest.raises(ValueError):
        evaluate_oof_predictions([g_conf], conf_pred, b0_predictions=conf_pred, dm_concentration=20.0, cfg=cfg)

    # Non-degenerate gene for remaining checks
    c_shifted = np.array([[80.0, 20.0]] * 3 + [[40.0, 60.0]] * 6, dtype=np.float64)
    g_dev = _make_gene_record(gene_id="G_DEV", chrom="chr1", isoform_ids=("T0",), counts=c_shifted, has_unk=True)
    b0_dev = {"G_DEV": GeneForecastPrediction("G_DEV", 0, np.array([0.8, 0.2]), np.array([0.8, 0.2]))}
    cand_dev = {"G_DEV": GeneForecastPrediction("G_DEV", 0, np.array([0.4, 0.6]), np.array([0.4, 0.6]))}

    with pytest.raises(ValueError):
        evaluate_oof_predictions([g_dev], {}, b0_predictions=b0_dev, dm_concentration=20.0, cfg=cfg)
    with pytest.raises(ValueError):
        evaluate_oof_predictions([g_dev], cand_dev, b0_predictions=b0_dev, dm_concentration=0.0, cfg=cfg)
    with pytest.raises(ValueError):
        paired_gene_bootstrap(
            [g_conf],
            conf_pred,
            conf_pred,
            b0_preds=conf_pred,
            candidate_name="B2",
            reference_name="B1",
            dm_concentration=20.0,
            cfg=cfg,
        )
    with pytest.raises(ValueError):
        paired_gene_bootstrap(
            [g_dev],
            {},
            cand_dev,
            b0_preds=b0_dev,
            candidate_name="B2",
            reference_name="B1",
            dm_concentration=20.0,
            cfg=cfg,
        )


def test_paired_gene_bootstrap_self_comparison_and_determinism() -> None:
    """Verify paired_gene_bootstrap determinism and zero-delta self-comparison."""
    c1 = np.array([[80.0, 20.0]] * 3 + [[40.0, 60.0]] * 6, dtype=np.float64)
    c2 = np.array([[60.0, 40.0]] * 3 + [[30.0, 70.0]] * 6, dtype=np.float64)
    g1 = _make_gene_record(gene_id="G1", chrom="chr1", isoform_ids=("T0",), counts=c1, has_unk=True)
    g2 = _make_gene_record(gene_id="G2", chrom="chr2", isoform_ids=("T0",), counts=c2, has_unk=True)

    b0_preds = {
        "G1": GeneForecastPrediction("G1", 0, np.array([0.8, 0.2]), np.array([0.8, 0.2])),
        "G2": GeneForecastPrediction("G2", 1, np.array([0.6, 0.4]), np.array([0.6, 0.4])),
    }
    cand_preds = {
        "G1": GeneForecastPrediction("G1", 0, np.array([0.4, 0.6]), np.array([0.4, 0.6])),
        "G2": GeneForecastPrediction("G2", 1, np.array([0.3, 0.7]), np.array([0.3, 0.7])),
    }
    cfg = BaselineFitConfig(n_bootstrap=200, seed=12345)

    cmp_self = paired_gene_bootstrap(
        [g1, g2],
        cand_preds,
        cand_preds,
        b0_preds=b0_preds,
        candidate_name="B2",
        reference_name="B2",
        dm_concentration=30.0,
        cfg=cfg,
    )
    assert set(cmp_self.keys()) == {"day3", "day5", "combined"}
    for h in ("day3", "day5", "combined"):
        item = cmp_self[h]
        assert item.delta_multinomial_ll_per_read == pytest.approx(0.0, abs=1e-15)
        assert item.ci95_multinomial_ll_per_read[0] == pytest.approx(0.0, abs=1e-15)
        assert item.ci95_multinomial_ll_per_read[1] == pytest.approx(0.0, abs=1e-15)
        assert item.passes_strictly_positive_ll is False

    cmp_a = paired_gene_bootstrap(
        [g1, g2],
        cand_preds,
        b0_preds,
        b0_preds=b0_preds,
        candidate_name="B2",
        reference_name="B0",
        dm_concentration=30.0,
        cfg=cfg,
    )
    cmp_b = paired_gene_bootstrap(
        [g1, g2],
        cand_preds,
        b0_preds,
        b0_preds=b0_preds,
        candidate_name="B2",
        reference_name="B0",
        dm_concentration=30.0,
        cfg=cfg,
    )
    for h in ("day3", "day5", "combined"):
        assert cmp_a[h].ci95_multinomial_ll_per_read == cmp_b[h].ci95_multinomial_ll_per_read
        assert cmp_a[h].delta_multinomial_ll_per_read > 0.0
