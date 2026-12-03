"""Independent FP64 reference: scatter *forward* creation/annihilation operations."""

import numpy as np
from scipy.sparse import csr_matrix

from mattercu.quantum.matrix_free_fock import _parity_below
from .base import ResidentOperator, sector_pair


def _forward_indices(keys, src, dst):
    chunks = []
    for t, (i, j, a, b, axis) in enumerate(keys):
        ops = ((i, True), (a, False)) if j < 0 else ((i, True), (j, True), (b, False), (a, False))
        masks = src.bitstrings
        cols = np.arange(src.dim)
        signs = np.ones(src.dim, np.int8)
        for orbital, annihilate in ops:
            bit = np.uint64(1 << orbital)
            mask = ((masks & bit) != 0) == annihilate
            masks, cols, signs = masks[mask], cols[mask], signs[mask]
            signs *= _parity_below(masks, orbital).astype(np.int8)
            masks ^= bit
        found, rows = dst.index_of(masks)
        chunks.append((rows[found], cols[found], np.full(found.sum(), t, np.int64), signs[found]))
    if chunks:
        row, col, term, sign = (np.concatenate(items) for items in zip(*chunks))
        order = np.argsort(row, kind="stable")
        ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=dst.dim))]
        return col[order], ptr, term[order], sign[order]
    return np.empty(0, np.int64), np.zeros(dst.dim+1, np.int64), np.empty(0, np.int64), np.empty(0, np.int8)


class NumPyReference(ResidentOperator):
    def prepare_table(self, name, values, changed):
        src, dst = sector_pair(self.problem, name)
        matrices = self.tables.setdefault(name, {})
        for axis in range(3 if name in ("absorption", "emission") else 1):
            key = ("forward", name, axis)
            if key not in self.topology.edges:
                terms = tuple(k for k in sorted(values) if k[4] == axis)
                self.topology.edges[key] = (terms, *_forward_indices(terms, src, dst))
            terms, col, ptr, term, sign = self.topology.edges[key]
            data = np.asarray([values[k] for k in terms], np.complex128)[term] * sign
            if changed:
                matrices[axis] = csr_matrix((data, col, ptr), shape=(dst.dim, src.dim))
            else:
                matrices[axis].data[:] = data

    def apply(self, name, x, out, pol):
        matrices = self.tables[name]
        if pol is None:
            out[...] = matrices[0] @ x
            return
        if name == "emission":
            pol = pol.conj()
        out.fill(0)
        for axis, mat in matrices.items():
            out += (mat @ x) * pol[:, axis]
