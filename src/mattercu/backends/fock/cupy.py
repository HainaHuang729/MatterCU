"""CuPy RawKernel implementation. CUDA contexts and NVRTC are opened only on selection."""

from functools import lru_cache
from math import comb
from time import perf_counter

import numpy as np

from .base import CapabilityError, ResidentOperator, sector_pair
from .plan import device_index


CUDA_SOURCE = r"""
#if __has_include(<cuComplex.h>)
#include <cuComplex.h>
#else
// NVRTC provides the CUDA vector types even on runtime-only installations.
typedef double2 cuDoubleComplex;
typedef float2 cuFloatComplex;
#endif
static_assert(sizeof(cuDoubleComplex) == 16 && sizeof(cuFloatComplex) == 8, "complex buffer ABI");
typedef unsigned long long Mask;
typedef long long Index;

__device__ Index colex(Mask mask, const Mask *choose) {
    Index rank = 0;
    for (int h = 1; mask; ++h) {
        int bit = __ffsll((long long)mask) - 1;
        rank += choose[65 * bit + h];
        mask &= mask - 1;
    }
    return rank;
}

__device__ Mask unrank(Index rank, int n, int h, const Mask *choose) {
    Mask mask = 0;
    for (; h > 0; --h) {
        int low = h-1, high = n-1;
        while (low < high) {
            int mid = (low + high + 1) / 2;
            if (choose[mid*65+h] <= (Mask)rank) low = mid;
            else high = mid-1;
        }
        mask |= 1ULL << low;
        rank -= choose[low*65+h];
        n = low;
    }
    return mask;
}

extern "C" __global__ void make_masks(Mask *out, Index rows, int v, int h, int c, int hc,
                                      const Mask *choose) {
    Index nv = choose[v*65+h];
    for (Index r = (Index)blockIdx.x*blockDim.x + threadIdx.x; r < rows;
         r += (Index)gridDim.x*blockDim.x) {
        Mask val = unrank(r % nv, v, h, choose);
        out[r] = hc ? val | (unrank(r / nv, c, hc, choose) << v) : val;
    }
}

__device__ Index lookup(Mask mask, const Mask *sorted, Index size, int complete,
                        int v, int h, int c, int hc, const Mask *choose) {
    if (complete) {
        Mask core = v == 64 ? 0 : mask >> v;
        Mask val = v == 64 ? mask : mask & ((1ULL << v)-1);
        if ((c < 64 && (core >> c)) || __popcll(core) != hc || __popcll(val) != h) return -1;
        return colex(core, choose)*(Index)choose[65*v+h] + colex(val, choose);
    }
    Index low=0, high=size;
    while (low < high) {
        Index mid = low + (high-low)/2;
        if (sorted[mid] < mask) low = mid+1;
        else high = mid;
    }
    return low < size && sorted[low] == mask ? low : -1;
}

extern "C" __global__ void make_diag(const Mask *masks, Index rows, const Mask *rules,
                                     const cuDoubleComplex *values, Index count, cuDoubleComplex *out) {
    for (Index r = (Index)blockIdx.x*blockDim.x+threadIdx.x; r < rows; r += (Index)gridDim.x*blockDim.x) {
        double re=0, im=0;
        for (Index t=0; t<count; ++t) {
            if ((masks[r] & rules[2*t]) == rules[2*t+1]) { re+=values[t].x; im+=values[t].y; }
        }
        out[r].x=re; out[r].y=im;
    }
}

#define ARGS(C) const Mask *dst, const Mask *src, const Mask *choose, const Mask *rules, \
    const Index *offsets, const int *axes, const cuDoubleComplex *values, const cuDoubleComplex *diag, \
    const cuDoubleComplex *pol, const C *x, C *out, Index rows, Index cols, Index lanes, \
    Index xr, Index xl, Index yr, Index yl, Index pr, Index pa, int complete, int v, int h, \
    int c, int hc, int dipole, int adjoint
#define PASS dst,src,choose,rules,offsets,axes,values,diag,pol,x,out,rows,cols,lanes, \
    xr,xl,yr,yl,pr,pa,complete,v,h,c,hc,dipole,adjoint

template<typename Real, typename C> __device__ void gather(ARGS(C)) {
    for (Index r=(Index)blockIdx.x*blockDim.x+threadIdx.x; r<rows; r+=(Index)gridDim.x*blockDim.x) {
        Mask mask=dst[r];
        for (Index lane=blockIdx.y; lane<lanes; lane+=gridDim.y) {
            Real re=0, im=0;
            if (!dipole) {
                C z=x[r*xr+lane*xl];
                Real dr=(Real)diag[r].x, di=(Real)diag[r].y;
                re=dr*z.x-di*z.y; im=dr*z.y+di*z.x;
            }
            Mask pivots=mask;
            for (;;) {
                int bucket = pivots ? __ffsll((long long)pivots)-1 : 64;
                for (Index t=offsets[bucket]; t<offsets[bucket+1]; ++t) {
                    const Mask *rule = rules+4*t;
                    if ((mask & rule[0]) != rule[1]) continue;
                    Index s=lookup(mask^rule[2],src,cols,complete,v,h,c,hc,choose);
                    if (s<0) continue;
                    Real ar=(Real)values[t].x, ai=(Real)values[t].y;
                    if (dipole) {
                        cuDoubleComplex p=pol[lane*pr+(Index)axes[t]*pa];
                        Real br=(Real)p.x, bi=adjoint ? -(Real)p.y : (Real)p.y;
                        Real temp=ar*br-ai*bi; ai=ar*bi+ai*br; ar=temp;
                    }
                    if (__popcll(mask & rule[3]) & 1) { ar=-ar; ai=-ai; }
                    C z=x[s*xr+lane*xl];
                    re += ar*z.x-ai*z.y; im += ar*z.y+ai*z.x;
                }
                if (!pivots) break;
                pivots &= pivots-1;
            }
            out[r*yr+lane*yl].x=re; out[r*yr+lane*yl].y=im;
        }
    }
}
extern "C" __global__ void fock128(ARGS(cuDoubleComplex)) { gather<double,cuDoubleComplex>(PASS); }
extern "C" __global__ void fock64(ARGS(cuFloatComplex)) { gather<float,cuFloatComplex>(PASS); }
"""


@lru_cache(maxsize=1)
def binomials():
    return np.array([[comb(n, k) if k <= n else 0 for k in range(65)] for n in range(65)], np.uint64)


def _grid(rows, lanes=1):
    return (min(65535, (rows+127)//128), min(65535, lanes))


def _sector_args(b):
    return tuple(np.int32(i) for i in (b.n_orbitals-b.core_orbitals, b.n_particles, b.core_orbitals,
                                       b.n_core_particles))


class CuPyOperator(ResidentOperator):
    gpu = True

    def __init__(self, execution):
        super().__init__(execution)
        import cupy as cp
        self.xp = cp
        self.device = cp.cuda.Device(device_index(execution.device))
        with self.scope():
            if int(self.device.compute_capability) < 13:
                raise CapabilityError("Selected CUDA device lacks double precision")
        self.kernels = {}

    def initialize(self):
        if self.kernels:
            return
        start = perf_counter()
        kernels = {s: self.xp.RawKernel(CUDA_SOURCE, s, options=("--std=c++17",))
                   for s in ("make_masks", "make_diag", "fock128", "fock64")}
        for kernel in kernels.values():
            kernel.compile()
        self.profile.jit_s = perf_counter()-start
        self.choose = self.array(binomials())
        self.unit = self.array(np.ones((1,3), np.complex128))
        self.kernels = kernels

    def scope(self):
        return self.device

    def events(self):
        return self.xp.cuda.Event(), self.xp.cuda.Event()

    def elapsed(self, start, end):
        return self.xp.cuda.get_elapsed_time(start, end)*.001

    def synchronize(self):
        self.xp.cuda.get_current_stream().synchronize()

    def array(self, host, dtype=None):
        if isinstance(host, self.xp.ndarray):
            if host.device.id != self.device.id:
                raise ValueError("Fock tensor is on another CUDA device")
            return self.xp.asarray(host, dtype=dtype)
        host = np.asarray(host, dtype=dtype)
        with self.scope(), self.timed("h2d_s"):
            value = self.xp.asarray(host, blocking=True)
        self.profile.h2d_bytes += host.nbytes
        return value

    def host(self, x):
        with self.scope(), self.timed("d2h_s"):
            result = self.xp.asnumpy(x)
        self.profile.d2h_bytes += result.nbytes
        if len(self._events) >= 256:
            self.synchronize_profile()
        return result

    def sample_memory(self):
        pool = self.xp.get_default_memory_pool()
        key = str(self.device.id)
        self.profile.device_used_bytes = {key: pool.used_bytes()}
        reserved = pool.total_bytes()
        self.profile.device_reserved_bytes = {key: reserved}
        self.profile.peak_vram_bytes = {key: max(reserved, (self.profile.peak_vram_bytes or {}).get(key, 0))}

    def make_masks(self):
        masks = {}
        for name, b in (("initial", self.problem.init_basis), ("intermediate", self.problem.inter_basis)):
            if b.explicit or b.sz_twice is not None:
                masks[name] = self.array(b.bitstrings)
            else:
                masks[name] = self.empty(b.dim, "uint64")
                self.kernels["make_masks"](_grid(b.dim), (128,), (masks[name], np.int64(b.dim),
                                                                  *_sector_args(b), self.choose))
        return masks

    def prepare_table(self, name, values, changed):
        rules = self.topology.rules[name]
        table = self.tables.setdefault(name, {})
        if changed:
            table.update(self.shared(name, lambda: self.prepare_indices(name, rules, *sector_pair(self.problem, name))))
        self.store_array(table, "values", np.array([values[k] for k in rules.keys], complex)*rules.phases)
        if name in self.masks:
            n = len(self.masks[name])
            if changed:
                checks = np.array([(c, o) for _, c, o, _ in rules.diagonal], np.uint64).reshape(-1, 2)
                table["checks"] = self.shared(("diagonal", name), lambda: self.array(checks))
                table["diagonal"] = self.empty(n, "complex128")
            self.store_array(table, "diag_values", np.array([values[k]*s for k, _, _, s in rules.diagonal], complex))
            self.kernels["make_diag"](_grid(n), (128,), (self.masks[name], np.int64(n), table["checks"],
                                      table["diag_values"], np.int64(len(rules.diagonal)), table["diagonal"]))

    def apply(self, name, x, out, pol):
        if not all(isinstance(a, self.xp.ndarray) and a.device.id == self.device.id for a in (x, out)):
            raise ValueError("CuPy actions require buffers resident on the prepared CUDA device")
        src, dst = sector_pair(self.problem, name)
        src_masks = self.masks["initial" if name in ("initial", "absorption") else "intermediate"]
        dst_masks = self.masks["initial" if name in ("initial", "emission") else "intermediate"]
        t = self.tables[name]
        p = self.unit if pol is None else pol
        strides = [s//a.itemsize for a in (x, out) for s in a.strides]
        strides += [0 if len(p) == 1 else p.strides[0]//p.itemsize, p.strides[1]//p.itemsize]
        args = (dst_masks, src_masks, self.choose, t["bits"], t["offsets"], t["axes"], t["values"],
                t.get("diagonal", self.unit), p, x, out, *map(np.int64, (dst.dim, src.dim, x.shape[1], *strides)),
                np.int32(not src.explicit and src.sz_twice is None), *_sector_args(src),
                np.int32(pol is not None), np.int32(name == "emission"))
        self.kernels["fock128" if x.itemsize == 16 else "fock64"](_grid(dst.dim, x.shape[1]), (128,), args)
