"""CPU bitstring gather. Each Numba worker owns all RHS entries of one output row."""

from functools import lru_cache
from time import perf_counter

import numpy as np

from .base import ResidentOperator, sector_pair


@lru_cache(maxsize=1)
def _kernel():
    try:
        from numba import njit, prange
    except ImportError as exc:
        raise ImportError("The Numba Fock backend requires numba") from exc

    @njit(parallel=True)
    def gather(dst, src, rules, axes, values, diagonal, x, out, pol, dipole, adjoint):
        for row in prange(len(dst)):
            mask = dst[row]
            for lane in range(x.shape[1]):
                if dipole:
                    out[row, lane] = 0.
                else:
                    out[row, lane] = diagonal[row] * x[row, lane]
            for t in range(len(values)):
                if mask & rules[t, 0] != rules[t, 1]:
                    continue
                source = mask ^ rules[t, 2]
                col = np.searchsorted(src, source)
                if col == len(src) or src[col] != source:
                    continue
                parity = mask & rules[t, 3]
                sign = 1
                while parity:
                    sign = -sign
                    parity &= parity - np.uint64(1)
                value = sign * values[t]
                for lane in range(x.shape[1]):
                    scale = value
                    if dipole:
                        p = pol[0 if len(pol) == 1 else lane, axes[t]]
                        scale *= p.conjugate() if adjoint else p
                    out[row, lane] += scale * x[col, lane]
    return gather


class NumbaOperator(ResidentOperator):
    def __init__(self, execution):
        super().__init__(execution)
        self.kernel = _kernel()
        self._unit = np.ones((1, 3), complex)
        self._zero = np.zeros(1, complex)

    def apply(self, name, x, out, pol):
        src, dst = sector_pair(self.problem, name)
        t = self.tables[name]
        compiled = len(self.kernel.signatures)
        start = perf_counter()
        self.kernel(dst.bitstrings, src.bitstrings, t["bits"], t["axes"], t["values"],
                    t.get("diagonal", self._zero), x, out, self._unit if pol is None else pol,
                    pol is not None, name == "emission")
        if len(self.kernel.signatures) != compiled:
            self.profile.jit_s = (self.profile.jit_s or 0.) + perf_counter()-start
