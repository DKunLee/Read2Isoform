import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods, load_dataset, save_dataset


def _random_record(rng, gene, sample, k, n_reads, time, rep):
    dense = rng.uniform(0.05, 1.0, size=(n_reads, k)) * (rng.random((n_reads, k)) < 0.6)
    for r in range(n_reads):
        if not dense[r].any():
            dense[r, rng.integers(k)] = rng.uniform(0.05, 1.0)
    return ReadLikelihoods(gene, sample, time, rep, sparse.csr_array(dense))


def test_round_trip_preserves_every_field(tmp_path):
    rng = np.random.default_rng(0)
    n_isoforms = {"g1": 2, "g2": 3, "g3": 4}
    records = [
        _random_record(rng, "g1", "s0", 2, 15, 0.0, 0),
        _random_record(rng, "g1", "s1", 2, 40, 1.5, 1),
        _random_record(rng, "g2", "s0", 3, 1, 0.0, 0),
        _random_record(rng, "g3", "s0", 4, 300, 0.0, 0),
        ReadLikelihoods("g3", "s1", 1.5, 1, sparse.csr_array((0, 4))),
    ]
    path = tmp_path / "likelihoods.npz"
    save_dataset(path, records, n_isoforms)
    loaded, loaded_k = load_dataset(path)

    assert loaded_k == n_isoforms
    assert len(loaded) == len(records)
    for want, got in zip(records, loaded, strict=True):
        assert (got.gene_id, got.sample_id, got.time, got.replicate) == (
            want.gene_id,
            want.sample_id,
            want.time,
            want.replicate,
        )
        assert got.a.shape == want.a.shape
        assert got.a.dtype == np.float64
        assert np.array_equal(got.a.indptr, want.a.indptr)
        assert np.array_equal(got.a.indices, want.a.indices)
        assert np.array_equal(got.a.data, want.a.data)


def test_canonical_form_drops_explicit_zeros_and_casts_to_float64():
    a = sparse.csr_array(
        (np.array([1, 0, 2], dtype=np.int32), np.array([1, 0, 0]), np.array([0, 2, 3])),
        shape=(2, 2),
    )
    rec = ReadLikelihoods("g", "s", 0.0, 0, a)
    assert rec.a.dtype == np.float64
    assert rec.a.nnz == 2
    assert np.array_equal(rec.a.toarray(), [[0.0, 1.0], [2.0, 0.0]])


@pytest.mark.parametrize(
    "dense, message",
    [
        ([[1.0, np.nan]], "non-finite"),
        ([[1.0, np.inf]], "non-finite"),
        ([[1.0, -0.1]], "negative"),
        ([[1.0, 0.5], [0.0, 0.0]], "zero likelihood"),
    ],
)
def test_invalid_likelihoods_are_rejected(dense, message):
    with pytest.raises(ValueError, match=message):
        ReadLikelihoods("g", "s", 0.0, 0, sparse.csr_array(np.array(dense)))


def test_dense_input_is_rejected():
    with pytest.raises(TypeError):
        ReadLikelihoods("g", "s", 0.0, 0, np.ones((2, 2)))


def test_isoform_count_mismatch_is_rejected(tmp_path):
    rec = ReadLikelihoods("g", "s", 0.0, 0, sparse.csr_array(np.ones((3, 2))))
    with pytest.raises(ValueError, match="K=2"):
        save_dataset(tmp_path / "x.npz", [rec], {"g": 3})


def test_duplicate_sample_is_rejected(tmp_path):
    rec = ReadLikelihoods("g", "s", 0.0, 0, sparse.csr_array(np.ones((3, 2))))
    with pytest.raises(ValueError, match="duplicate"):
        save_dataset(tmp_path / "x.npz", [rec, rec], {"g": 2})
