"""Shared per-read likelihood format `a_srk` (one CSR matrix per gene and sample).

Row r of `a` holds a_rk = p(read r | isoform k) for the K isoforms of one gene in one sample.
Rows are individual reads (no equivalence-class collapsing), so read identity is kept for
withheld-read scoring. A zero entry means the read is incompatible with that isoform.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class ReadLikelihoods:
    """Per-read isoform likelihoods for one gene in one sample.

    Attributes:
        gene_id: Gene identifier.
        sample_id: Sample identifier, unique within a dataset for a given gene.
        time: Sampling time of the sample.
        replicate: Replicate index at that time.
        a: R×K CSR array, float64, finite, non-negative, every row with a positive entry.
            Stored in canonical form (sorted indices, no duplicates, no explicit zeros).
            R may be 0 (a sample with no reads for this gene).
    """

    gene_id: str
    sample_id: str
    time: float
    replicate: int
    a: sparse.csr_array

    def __post_init__(self) -> None:
        if not self.gene_id or not self.sample_id:
            raise ValueError("gene_id and sample_id must be non-empty")
        if not np.isfinite(self.time):
            raise ValueError(f"time must be finite, got {self.time}")
        a = _canonical_csr(self.a)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "time", float(self.time))
        object.__setattr__(self, "replicate", int(self.replicate))

    @property
    def n_reads(self) -> int:
        return self.a.shape[0]

    @property
    def n_isoforms(self) -> int:
        return self.a.shape[1]


def _canonical_csr(a) -> sparse.csr_array:
    if not sparse.issparse(a):
        raise TypeError(f"a must be a scipy sparse matrix or array, got {type(a).__name__}")
    if a.ndim != 2:
        raise ValueError(f"a must be 2-D, got shape {a.shape}")
    out = sparse.csr_array(a, dtype=np.float64, copy=True)
    out.sum_duplicates()
    if not np.all(np.isfinite(out.data)):
        raise ValueError("a contains non-finite values")
    if np.any(out.data < 0):
        raise ValueError("a contains negative values")
    out.eliminate_zeros()
    out.sort_indices()
    empty_rows = np.flatnonzero(np.diff(out.indptr) == 0)
    if empty_rows.size:
        raise ValueError(
            f"{empty_rows.size} read(s) have zero likelihood under every isoform "
            f"(first row {empty_rows[0]})"
        )
    if out.shape[1] == 0:
        raise ValueError("a must have at least one isoform column")
    return out


def validate_dataset(
    records: Sequence[ReadLikelihoods], n_isoforms: Mapping[str, int]
) -> None:
    """Check that records form a consistent dataset.

    Raises:
        ValueError: A gene is missing from `n_isoforms`, a record's K differs from its gene's
            K, or a (gene_id, sample_id) pair repeats.
    """
    seen: set[tuple[str, str]] = set()
    for rec in records:
        if rec.gene_id not in n_isoforms:
            raise ValueError(f"gene {rec.gene_id!r} has no isoform count")
        if rec.n_isoforms != n_isoforms[rec.gene_id]:
            raise ValueError(
                f"gene {rec.gene_id!r} sample {rec.sample_id!r}: a has K={rec.n_isoforms}, "
                f"gene has K={n_isoforms[rec.gene_id]}"
            )
        key = (rec.gene_id, rec.sample_id)
        if key in seen:
            raise ValueError(f"duplicate record for gene {key[0]!r} sample {key[1]!r}")
        seen.add(key)


def save_dataset(
    path: str | Path, records: Sequence[ReadLikelihoods], n_isoforms: Mapping[str, int]
) -> None:
    """Write a whole dataset to one compressed npz file (no pickled objects)."""
    validate_dataset(records, n_isoforms)
    genes = sorted(n_isoforms)
    rows = np.array([rec.n_reads for rec in records], dtype=np.int64)
    nnz = np.array([rec.a.nnz for rec in records], dtype=np.int64)
    np.savez_compressed(
        path,
        gene_names=np.array(genes, dtype=str),
        gene_n_isoforms=np.array([n_isoforms[g] for g in genes], dtype=np.int64),
        gene_id=np.array([rec.gene_id for rec in records], dtype=str),
        sample_id=np.array([rec.sample_id for rec in records], dtype=str),
        time=np.array([rec.time for rec in records], dtype=np.float64),
        replicate=np.array([rec.replicate for rec in records], dtype=np.int64),
        n_rows=rows,
        nnz=nnz,
        indptr=_concat([rec.a.indptr for rec in records], np.int64),
        indices=_concat([rec.a.indices for rec in records], np.int64),
        data=_concat([rec.a.data for rec in records], np.float64),
    )


def load_dataset(path: str | Path) -> tuple[list[ReadLikelihoods], dict[str, int]]:
    """Read a dataset written by `save_dataset`.

    Returns:
        The records in their saved order, and the gene → K map.
    """
    with np.load(path, allow_pickle=False) as f:
        n_isoforms = {
            str(g): int(k) for g, k in zip(f["gene_names"], f["gene_n_isoforms"], strict=True)
        }
        indptr_all, indices_all, data_all = f["indptr"], f["indices"], f["data"]
        records = []
        ptr_start = 0
        nnz_start = 0
        for i in range(len(f["gene_id"])):
            gene = str(f["gene_id"][i])
            n_rows = int(f["n_rows"][i])
            nnz = int(f["nnz"][i])
            indptr = indptr_all[ptr_start : ptr_start + n_rows + 1]
            a = sparse.csr_array(
                (
                    data_all[nnz_start : nnz_start + nnz],
                    indices_all[nnz_start : nnz_start + nnz],
                    indptr,
                ),
                shape=(n_rows, n_isoforms[gene]),
            )
            records.append(
                ReadLikelihoods(
                    gene_id=gene,
                    sample_id=str(f["sample_id"][i]),
                    time=float(f["time"][i]),
                    replicate=int(f["replicate"][i]),
                    a=a,
                )
            )
            ptr_start += n_rows + 1
            nnz_start += nnz
    validate_dataset(records, n_isoforms)
    return records, n_isoforms


def _concat(parts: list[np.ndarray], dtype) -> np.ndarray:
    if not parts:
        return np.zeros(0, dtype=dtype)
    return np.concatenate([np.asarray(p, dtype=dtype) for p in parts])
