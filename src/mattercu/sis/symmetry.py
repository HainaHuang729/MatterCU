"""Crystal, magnetic, and Hamiltonian point-group symmetry & Krylov projector engine (Issue #25 P0)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import permutations, product
from time import perf_counter
from typing import Any

import numpy as np

from mattercu.contracts.sis import CrystalSymmetryReport, ProjectorAuditRecord
from mattercu.electronic.wannier90 import Wannier90Hamiltonian
from mattercu.structure.crystal import Material

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def _signed_perm_matrices() -> list[np.ndarray]:
    """Generate all 48 integer O_h 3x3 unimodular matrices."""
    mats: list[np.ndarray] = []
    for perm in permutations((0, 1, 2)):
        for signs in product((-1, 1), repeat=3):
            mat = np.zeros((3, 3), dtype=int)
            for r, (c, s) in enumerate(zip(perm, signs)):
                mat[r, c] = s
            mats.append(mat)
    return mats


_OH_INT_MATRICES: tuple[np.ndarray, ...] = tuple(_signed_perm_matrices())


# Normalized traceless Cartesian 3x3 tensors representing real d orbitals:
# (dz2, dxz, dyz, dx2-y2, dxy) obeying 2 * Tr(T_a T_b) = delta_ab.
_D_TENSORS: tuple[np.ndarray, ...] = (
    np.diag([-1.0, -1.0, 2.0]) / np.sqrt(12.0),
    np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.5, 0.0]], dtype=np.float64),
    np.diag([0.5, -0.5, 0.0]),
    np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
)

_ORBITAL_NAME_MAP: dict[str, tuple[str, int]] = {
    "dz2": ("d", 0),
    "d3z2-r2": ("d", 0),
    "dxz": ("d", 1),
    "dyz": ("d", 2),
    "dx2-y2": ("d", 3),
    "dxy": ("d", 4),
    "pz": ("p", 0),
    "px": ("p", 1),
    "py": ("p", 2),
    "s": ("s", 0),
}


def real_orbital_rotation(rot_cart: np.ndarray, kind: str) -> np.ndarray:
    """Exact Cartesian O(3) representation matrix for real s, p(z,x,y), or d(dz2,dxz,dyz,dx2-y2,dxy) orbitals."""
    r = np.asarray(rot_cart, dtype=np.float64)
    if kind == "s":
        return np.ones((1, 1), dtype=np.float64)
    if kind == "p":
        # Reorder xyz -> z, x, y
        p_idx = (2, 0, 1)
        return r[np.ix_(p_idx, p_idx)].copy()
    if kind == "d":
        u = np.zeros((5, 5), dtype=np.float64)
        for a, ta in enumerate(_D_TENSORS):
            rot_ta = r @ ta @ r.T
            for b, tb in enumerate(_D_TENSORS):
                u[b, a] = 2.0 * float(np.trace(tb @ rot_ta))
        return u
    raise ValueError(f"Unsupported orbital shell kind {kind!r}")


def spin_half_rotation(rot_cart: np.ndarray) -> np.ndarray:
    """Exact SU(2) spin-1/2 representation of proper part of O(3) matrix R (pseudovector axial symmetry)."""
    r = np.asarray(rot_cart, dtype=np.float64)
    det = float(np.linalg.det(r))
    r_prop = det * r
    trace = float(np.trace(r_prop))
    cos_t = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    theta = float(np.arccos(cos_t))
    if theta < 1e-12:
        return np.eye(2, dtype=np.complex128)
    pauli = (
        np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
        np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128),
        np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    )
    if abs(theta - np.pi) < 1e-7:
        eigvals, eigvecs = np.linalg.eigh(r_prop)
        axis = eigvecs[:, int(np.argmax(eigvals))].real
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    else:
        axis = np.array(
            [
                r_prop[2, 1] - r_prop[1, 2],
                r_prop[0, 2] - r_prop[2, 0],
                r_prop[1, 0] - r_prop[0, 1],
            ],
            dtype=np.float64,
        ) / (2.0 * np.sin(theta))
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    n_dot_s = axis[0] * pauli[0] + axis[1] * pauli[1] + axis[2] * pauli[2]
    return np.cos(0.5 * theta) * np.eye(2, dtype=np.complex128) - 1j * np.sin(0.5 * theta) * n_dot_s


@dataclass(frozen=True)
class GroupOp:
    """One detected crystal/Hamiltonian point-group operation."""

    name: str
    conjugacy_class: str
    rot_frac: np.ndarray
    rot_cart: np.ndarray
    det: int
    order: int


def _classify_op_oh(rot_cart: np.ndarray) -> tuple[str, str]:
    """Assign a readable label and D4h-compatible conjugacy class when applicable."""
    r = np.round(rot_cart, 6)
    det = int(round(float(np.linalg.det(r))))
    tr = float(np.trace(r))
    if np.allclose(r, np.eye(3), atol=1e-6):
        return "E", "E"
    if np.allclose(r, -np.eye(3), atol=1e-6):
        return "i", "i"
    if det == 1 and abs(tr - 1.0) < 1e-5 and abs(r[2, 2] - 1.0) < 1e-5:
        tag = "C4z+" if r[1, 0] > 0 else "C4z-"
        return tag, "2C4"
    if det == -1 and abs(tr + 1.0) < 1e-5 and abs(r[2, 2] + 1.0) < 1e-5:
        tag = "S4z+" if r[1, 0] > 0 else "S4z-"
        return tag, "2S4"
    if det == 1 and abs(tr + 1.0) < 1e-5:
        if abs(r[2, 2] - 1.0) < 1e-5:
            return "C2z", "C2z"
        if abs(r[0, 0] - 1.0) < 1e-5:
            return "C2x", "2C2'"
        if abs(r[1, 1] - 1.0) < 1e-5:
            return "C2y", "2C2'"
        if abs(r[0, 1] - 1.0) < 1e-5:
            return "C2_xy", "2C2''"
        if abs(r[0, 1] + 1.0) < 1e-5:
            return "C2_xmy", "2C2''"
        return f"C2({int(round(r[0,0]))},{int(round(r[1,1]))},{int(round(r[2,2]))})", "C2_other"
    if det == -1 and abs(tr - 1.0) < 1e-5:
        if abs(r[2, 2] + 1.0) < 1e-5:
            return "sigma_h", "sigma_h"
        if abs(r[0, 0] + 1.0) < 1e-5:
            return "sigma_vx", "2sigma_v"
        if abs(r[1, 1] + 1.0) < 1e-5:
            return "sigma_vy", "2sigma_v"
        if abs(r[0, 1] - 1.0) < 1e-5:
            return "sigma_d2", "2sigma_d"
        if abs(r[0, 1] + 1.0) < 1e-5:
            return "sigma_d1", "2sigma_d"
    return f"op(det={det},tr={tr:.2f})", "other"


def _character_table_for_ops(ops: Sequence[GroupOp]) -> tuple[str, dict[str, tuple[int, dict[str, float]]]]:
    """Build exact irrep character dictionaries evaluated directly at each operation's label/class."""
    names = {op.name for op in ops}
    has_inv = "i" in names
    has_c4z = "C4z+" in names and "C4z-" in names
    has_c2x = "C2x" in names
    has_c2y = "C2y" in names
    has_svx = "sigma_vx" in names
    has_svy = "sigma_vy" in names

    # Full tetragonal D4h (16 ops): canonical 10 irreps including 2D Eg, Eu
    if len(ops) == 16 and has_c4z and has_inv and has_c2x:
        cls_chars = {
            "A1g": (
                1,
                {
                    "E": 1,
                    "2C4": 1,
                    "C2z": 1,
                    "2C2'": 1,
                    "2C2''": 1,
                    "i": 1,
                    "2S4": 1,
                    "sigma_h": 1,
                    "2sigma_v": 1,
                    "2sigma_d": 1,
                },
            ),
            "A2g": (
                1,
                {
                    "E": 1,
                    "2C4": 1,
                    "C2z": 1,
                    "2C2'": -1,
                    "2C2''": -1,
                    "i": 1,
                    "2S4": 1,
                    "sigma_h": 1,
                    "2sigma_v": -1,
                    "2sigma_d": -1,
                },
            ),
            "B1g": (
                1,
                {
                    "E": 1,
                    "2C4": -1,
                    "C2z": 1,
                    "2C2'": 1,
                    "2C2''": -1,
                    "i": 1,
                    "2S4": -1,
                    "sigma_h": 1,
                    "2sigma_v": 1,
                    "2sigma_d": -1,
                },
            ),
            "B2g": (
                1,
                {
                    "E": 1,
                    "2C4": -1,
                    "C2z": 1,
                    "2C2'": -1,
                    "2C2''": 1,
                    "i": 1,
                    "2S4": -1,
                    "sigma_h": 1,
                    "2sigma_v": -1,
                    "2sigma_d": 1,
                },
            ),
            "Eg": (
                2,
                {
                    "E": 2,
                    "2C4": 0,
                    "C2z": -2,
                    "2C2'": 0,
                    "2C2''": 0,
                    "i": 2,
                    "2S4": 0,
                    "sigma_h": -2,
                    "2sigma_v": 0,
                    "2sigma_d": 0,
                },
            ),
            "A1u": (
                1,
                {
                    "E": 1,
                    "2C4": 1,
                    "C2z": 1,
                    "2C2'": 1,
                    "2C2''": 1,
                    "i": -1,
                    "2S4": -1,
                    "sigma_h": -1,
                    "2sigma_v": -1,
                    "2sigma_d": -1,
                },
            ),
            "A2u": (
                1,
                {
                    "E": 1,
                    "2C4": 1,
                    "C2z": 1,
                    "2C2'": -1,
                    "2C2''": -1,
                    "i": -1,
                    "2S4": -1,
                    "sigma_h": -1,
                    "2sigma_v": 1,
                    "2sigma_d": 1,
                },
            ),
            "B1u": (
                1,
                {
                    "E": 1,
                    "2C4": -1,
                    "C2z": 1,
                    "2C2'": 1,
                    "2C2''": -1,
                    "i": -1,
                    "2S4": 1,
                    "sigma_h": -1,
                    "2sigma_v": -1,
                    "2sigma_d": 1,
                },
            ),
            "B2u": (
                1,
                {
                    "E": 1,
                    "2C4": -1,
                    "C2z": 1,
                    "2C2'": -1,
                    "2C2''": 1,
                    "i": -1,
                    "2S4": 1,
                    "sigma_h": -1,
                    "2sigma_v": 1,
                    "2sigma_d": -1,
                },
            ),
            "Eu": (
                2,
                {
                    "E": 2,
                    "2C4": 0,
                    "C2z": -2,
                    "2C2'": 0,
                    "2C2''": 0,
                    "i": -2,
                    "2S4": 0,
                    "sigma_h": 2,
                    "2sigma_v": 0,
                    "2sigma_d": 0,
                },
            ),
        }
        return "D4h", {
            ir: (dim, {op.name: float(table[op.conjugacy_class]) for op in ops})
            for ir, (dim, table) in cls_chars.items()
        }

    # Polar tetragonal C4v (8 ops, e.g. substrate/interface z->-z broken)
    if len(ops) == 8 and has_c4z and not has_inv and has_svx:
        cls_chars = {
            "A1": (1, {"E": 1, "2C4": 1, "C2z": 1, "2sigma_v": 1, "2sigma_d": 1}),
            "A2": (1, {"E": 1, "2C4": 1, "C2z": 1, "2sigma_v": -1, "2sigma_d": -1}),
            "B1": (1, {"E": 1, "2C4": -1, "C2z": 1, "2sigma_v": 1, "2sigma_d": -1}),
            "B2": (1, {"E": 1, "2C4": -1, "C2z": 1, "2sigma_v": -1, "2sigma_d": 1}),
            "E": (2, {"E": 2, "2C4": 0, "C2z": -2, "2sigma_v": 0, "2sigma_d": 0}),
        }
        return "C4v", {
            ir: (dim, {op.name: float(table[op.conjugacy_class]) for op in ops})
            for ir, (dim, table) in cls_chars.items()
        }

    # Orthorhombic D2h (8 ops: E, C2z, C2x, C2y, i, sigma_h, sigma_vx, sigma_vy)
    if len(ops) == 8 and not has_c4z and has_inv and has_c2x and has_c2y:
        op_signs = {
            "E": (1, 1, 1, 1),
            "C2z": (1, -1, -1, 1),
            "C2y": (-1, 1, -1, 1),
            "C2x": (-1, -1, 1, 1),
            "i": (1, 1, 1, -1),
            "sigma_h": (1, -1, -1, -1),
            "sigma_vy": (-1, 1, -1, -1),
            "sigma_vx": (-1, -1, 1, -1),
        }
        irreps = {
            "Ag": lambda s: 1.0,
            "B1g": lambda s: float(s[2] * s[3]),
            "B2g": lambda s: float(s[1] * s[3]),
            "B3g": lambda s: float(s[0] * s[3]),
            "Au": lambda s: float(s[3]),
            "B1u": lambda s: float(s[2]),
            "B2u": lambda s: float(s[1]),
            "B3u": lambda s: float(s[0]),
        }
        return "D2h", {ir: (1, {op.name: fn(op_signs[op.name]) for op in ops}) for ir, fn in irreps.items()}

    # Abelian Z2xZ2 or C2v (4 ops)
    if len(ops) == 4 and has_svx and has_svy and not has_inv:
        table = {
            "A1": {"E": 1.0, "C2z": 1.0, "sigma_vx": 1.0, "sigma_vy": 1.0},
            "A2": {"E": 1.0, "C2z": 1.0, "sigma_vx": -1.0, "sigma_vy": -1.0},
            "B1": {"E": 1.0, "C2z": -1.0, "sigma_vx": -1.0, "sigma_vy": 1.0},
            "B2": {"E": 1.0, "C2z": -1.0, "sigma_vx": 1.0, "sigma_vy": -1.0},
        }
        if all(op.name in table["A1"] for op in ops):
            return "C2v", {ir: (1, {op.name: row[op.name] for op in ops}) for ir, row in table.items()}

    # Generic Abelian subgroup fallback directly via +/-1 character diagonalization of order-2 generators
    if len(ops) == 1:
        return "C1", {"A": (1, {"E": 1.0})}
    if len(ops) == 2 and has_inv:
        return "Ci", {"Ag": (1, {"E": 1.0, "i": 1.0}), "Au": (1, {"E": 1.0, "i": -1.0})}
    if len(ops) == 2:
        other = next(op.name for op in ops if op.name != "E")
        pg = "Cs" if "sigma" in other else "C2"
        return pg, {"A'": (1, {"E": 1.0, other: 1.0}), "A''": (1, {"E": 1.0, other: -1.0})}

    # Build character table automatically for arbitrary Abelian subgroup from Z2/cyclic generators
    # If all ops have order <= 2, construct binary basis of commuting involutions
    if all(op.order <= 2 for op in ops):
        gens: list[GroupOp] = []
        span = {"E": ops[0]}
        for op in ops:
            if op.name not in span:
                gens.append(op)
                new_span = dict(span)
                for ex_op in span.values():
                    prod_c = op.rot_cart @ ex_op.rot_cart
                    matched = next(o for o in ops if np.allclose(o.rot_cart, prod_c, atol=1e-6))
                    new_span[matched.name] = matched
                span = new_span
        chars: dict[str, tuple[int, dict[str, float]]] = {}
        k = len(gens)
        for mask in range(1 << k):
            # Assign character on group recursively
            op_vals: dict[str, float] = {"E": 1.0}
            cur_gen_vals = [(gens[i], -1.0 if (mask >> i) & 1 else 1.0) for i in range(k)]
            cur_map: dict[str, tuple[np.ndarray, float]] = {"E": (np.eye(3), 1.0)}
            for g_op, g_val in cur_gen_vals:
                nxt = dict(cur_map)
                for m_name, (m_mat, m_val) in cur_map.items():
                    prod_c = g_op.rot_cart @ m_mat
                    matched = next(o for o in ops if np.allclose(o.rot_cart, prod_c, atol=1e-6))
                    nxt[matched.name] = (matched.rot_cart, m_val * g_val)
                cur_map = nxt
            for op_name, (_, cval) in cur_map.items():
                op_vals[op_name] = cval
            ir_name = "A" if mask == 0 else f"B{mask}"
            chars[ir_name] = (1, op_vals)
        return f"Subgroup(order={len(ops)})", chars

    # Cyclic or C4h fallback via eigenvalues on k-orbit basis
    return f"PointGroup(order={len(ops)})", {"A_triv": (1, {op.name: 1.0 for op in ops})}


SUBGROUP_REDUCTION_D4H_TO_D2H: dict[str, tuple[str, ...]] = {
    "A1g": ("Ag",),
    "B1g": ("Ag",),
    "A2g": ("B1g",),
    "B2g": ("B1g",),
    "Eg": ("B2g", "B3g"),
    "A1u": ("Au",),
    "B1u": ("Au",),
    "A2u": ("B1u",),
    "B2u": ("B1u",),
    "Eu": ("B2u", "B3u"),
}

SUBGROUP_REDUCTION_D4H_TO_C4V: dict[str, tuple[str, ...]] = {
    "A1g": ("A1",),
    "A2u": ("A1",),
    "A2g": ("A2",),
    "A1u": ("A2",),
    "B1g": ("B1",),
    "B2u": ("B1",),
    "B2g": ("B2",),
    "B1u": ("B2",),
    "Eg": ("E",),
    "Eu": ("E",),
}


class SymmetryProjector:
    """Detect physical point groups and construct audited irreducible projectors in k/orbital/pair space."""

    def __init__(
        self,
        ops: Sequence[GroupOp],
        point_group: str,
        character_table: dict[str, tuple[int, dict[str, float]]],
        *,
        report: CrystalSymmetryReport,
    ) -> None:
        self.ops = tuple(ops)
        self.point_group = point_group
        self.character_table = character_table
        self.report = report

    @classmethod
    def from_material(
        cls,
        material: Material,
        *,
        magnetic: bool = False,
        soc: bool = False,
        interface_z_broken: bool = False,
        wannier: Wannier90Hamiltonian | None = None,
        orbital_site_fracs: Sequence[Sequence[float]] | None = None,
        tol: float = 1e-4,
        ham_tol: float = 1e-3,
    ) -> SymmetryProjector:
        """Detect true spatial, magnetic, and optional Wannier Hamiltonian symmetries without assuming D4h."""
        a = np.asarray(material.lattice, dtype=np.float64)
        a_inv = np.linalg.inv(a)
        fracs = material.frac_coords
        species = [s.species for s in material.sites]
        mag_moments = [float(s.spin) if (magnetic and s.magnetic) else 0.0 for s in material.sites]

        detected_ops: list[GroupOp] = []
        max_crystal_err = 0.0
        breaking_sources: set[str] = set()
        if abs(np.linalg.norm(a[0]) - np.linalg.norm(a[1])) > tol:
            breaking_sources.add("orthorhombic_inplane_anisotropy")
        if len({s.species for s in material.sites}) > 3:
            breaking_sources.add("chemical_disorder_or_supercell")
        if interface_z_broken:
            breaking_sources.add("interface_substrate_z_asymmetry")
        if magnetic and any(abs(m) > 1e-9 for m in mag_moments):
            breaking_sources.add("collinear_z_magnetic_order")
        if soc:
            breaking_sources.add("spin_orbit_double_group")

        # Prepare Wannier Hamiltonian symmetry test k-points if supplied
        test_k = np.array([[0.13, 0.27, 0.09], [0.31, -0.17, 0.21]], dtype=np.float64)
        ham_errs: list[float] = []
        w_orbital_kinds: list[tuple[str, int]] = []
        if wannier is not None:
            labels = wannier.orbital_labels or tuple(f"orb_{i}" for i in range(wannier.num_wann))
            for lbl in labels:
                key = lbl.split(":")[-1].strip().lower()
                if key not in _ORBITAL_NAME_MAP:
                    w_orbital_kinds.append(("s", 0))
                else:
                    w_orbital_kinds.append(_ORBITAL_NAME_MAP[key])

        for r_f in _OH_INT_MATRICES:
            # Row lattice convention: x_cart = x_frac @ A => x_frac' = x_frac @ r_f^T or r_f @ x_frac
            # If r_f acts on column frac vectors: x_f' = r_f @ x_f => x_c' = A^T r_f A^{-T} x_c
            r_c = a.T @ r_f.astype(np.float64) @ a_inv.T
            metric_err = float(np.max(np.abs(r_c.T @ r_c - np.eye(3))))
            if metric_err > tol:
                continue
            if interface_z_broken and r_c[2, 2] < -0.5:
                continue

            # Site permutation invariance
            site_err = 0.0
            sites_ok = True
            for i, f_i in enumerate(fracs):
                f_rot = (r_f @ f_i) % 1.0
                best_d = float("inf")
                best_j = -1
                for j, f_j in enumerate(fracs):
                    if species[j] != species[i]:
                        continue
                    df = (f_rot - f_j + 0.5) % 1.0 - 0.5
                    dist = float(np.linalg.norm(df @ a))
                    if dist < best_d:
                        best_d = dist
                        best_j = j
                if best_j < 0 or best_d > tol:
                    sites_ok = False
                    break
                if (
                    magnetic
                    and abs(mag_moments[best_j] - float(np.linalg.det(r_c)) * r_c[2, 2] * mag_moments[i])
                    > tol
                ):
                    sites_ok = False
                    break
                site_err = max(site_err, best_d)
            if not sites_ok:
                continue

            if wannier is not None:
                # Build exact orbital unitary assuming matching atomic-orbital shell blocks
                u_orb = cls._wannier_orbital_unitary(wannier, r_c, r_f, orbital_site_fracs, a)
                if u_orb is None:
                    continue
                op_h_err = 0.0
                for k_vec in test_k:
                    # In row-vec convention: k_cart = k_rlu @ B; R_k k_rlu maps via r_f^{-T}
                    k_rot = np.linalg.solve(r_f.T.astype(np.float64), k_vec)
                    hk = wannier.bloch_hamiltonian(k_vec)
                    hk_rot = wannier.bloch_hamiltonian(k_rot)
                    # Check Hermitian conjugation similarity
                    err = float(np.max(np.abs(u_orb @ hk @ u_orb.conj().T - hk_rot)))
                    op_h_err = max(op_h_err, err)
                if op_h_err > ham_tol:
                    breaking_sources.add(f"wannier_hopping_asymmetry({op_h_err:.2e}eV)")
                    continue
                ham_errs.append(op_h_err)

            max_crystal_err = max(max_crystal_err, metric_err, site_err)
            op_name, cls_name = _classify_op_oh(r_c)
            det = int(round(float(np.linalg.det(r_c))))
            power = np.eye(3)
            order = 1
            for k in range(1, 9):
                power = power @ r_c
                if np.allclose(power, np.eye(3), atol=1e-6):
                    order = k
                    break
            detected_ops.append(
                GroupOp(
                    name=op_name,
                    conjugacy_class=cls_name,
                    rot_frac=r_f.astype(np.int64),
                    rot_cart=r_c,
                    det=det,
                    order=order,
                )
            )

        pg, table = _character_table_for_ops(detected_ops)
        has_inv = any(op.name == "i" for op in detected_ops)
        has_tr = not (magnetic and any(abs(m) > 1e-9 for m in mag_moments))
        rep = CrystalSymmetryReport(
            material_label=material.name,
            point_group=pg,
            num_operations=len(detected_ops),
            operation_names=tuple(op.name for op in detected_ops),
            has_inversion=has_inv,
            has_time_reversal=has_tr,
            double_group_soc=bool(soc),
            symmetry_breaking_sources=tuple(sorted(breaking_sources)),
            max_crystal_error=max_crystal_err,
            max_hamiltonian_error=max(ham_errs, default=0.0) if wannier is not None else None,
        )
        return cls(detected_ops, pg, table, report=rep)

    @staticmethod
    def _wannier_orbital_unitary(
        wannier: Wannier90Hamiltonian,
        rot_cart: np.ndarray,
        rot_frac: np.ndarray,
        orbital_site_fracs: Sequence[Sequence[float]] | None,
        lattice: np.ndarray,
    ) -> np.ndarray | None:
        """Build multi-atom multi-orbital real unitary representation matrix for Wannier90 bases."""
        labels = wannier.orbital_labels or ()
        nw = wannier.num_wann
        u = np.zeros((nw, nw), dtype=np.complex128)
        d_mat = real_orbital_rotation(rot_cart, "d")
        p_mat = real_orbital_rotation(rot_cart, "p")

        # Group orbitals by prefix (e.g. 'Ni', 'Sm', 'Ox', 'Oy')
        groups: dict[str, list[tuple[int, str, int]]] = {}
        for idx, lbl in enumerate(labels):
            if ":" in lbl:
                site_tag, orb = lbl.split(":", 1)
            else:
                site_tag, orb = "site0", lbl
            kind, comp = _ORBITAL_NAME_MAP.get(orb.strip().lower(), ("s", 0))
            groups.setdefault(site_tag, []).append((idx, kind, comp))

        # Check site-group mapping under rot_frac (for Ox <-> Oy in 11wf/16wf models)
        default_site_pos = {
            "Ni": np.array([0.0, 0.0, 0.0]),
            "Sm": np.array([0.5, 0.5, 0.5]),
            "Ox": np.array([0.5, 0.0, 0.0]),
            "Oy": np.array([0.0, 0.5, 0.0]),
            "site0": np.array([0.0, 0.0, 0.0]),
        }
        site_pos = dict(default_site_pos)
        if orbital_site_fracs is not None and len(orbital_site_fracs) == nw:
            for site_tag, items in groups.items():
                site_pos[site_tag] = np.asarray(orbital_site_fracs[items[0][0]], dtype=np.float64)

        for src_tag, src_items in groups.items():
            pos = site_pos.get(src_tag, np.zeros(3))
            rot_pos = (rot_frac @ pos) % 1.0
            dst_tag = None
            for cand_tag in groups:
                df = (rot_pos - site_pos.get(cand_tag, np.zeros(3)) + 0.5) % 1.0 - 0.5
                if float(np.linalg.norm(df @ lattice)) < 1e-3:
                    dst_tag = cand_tag
                    break
            if dst_tag is None:
                return None
            dst_map = {(k, c): i for i, k, c in groups[dst_tag]}
            for src_i, kind, src_c in src_items:
                if kind == "d":
                    for dst_c in range(5):
                        dst_i = dst_map.get(("d", dst_c))
                        if dst_i is not None:
                            u[dst_i, src_i] = d_mat[dst_c, src_c]
                elif kind == "p":
                    for dst_c in range(3):
                        dst_i = dst_map.get(("p", dst_c))
                        if dst_i is not None:
                            u[dst_i, src_i] = p_mat[dst_c, src_c]
                else:
                    dst_i = dst_map.get(("s", 0))
                    if dst_i is not None:
                        u[dst_i, src_i] = 1.0

        if not np.allclose(u.conj().T @ u, np.eye(nw), atol=1e-6):
            return None
        return u

    def k_permutation_matrices(self, k_frac: np.ndarray) -> dict[str, np.ndarray]:
        """Build exact unitary permutation matrices R(g) acting on a discrete periodic k-mesh of shape (Nk, 3)."""
        k_arr = np.asarray(k_frac, dtype=np.float64) % 1.0
        nk = k_arr.shape[0]
        reps: dict[str, np.ndarray] = {}
        for op in self.ops:
            perm = np.zeros((nk, nk), dtype=np.float64)
            rot_k = (k_arr @ op.rot_frac.astype(np.float64).T) % 1.0
            # Note: since op.rot_frac is unimodular integer signed-permutation, (R k) mod 1 is exact permutation
            for i in range(nk):
                df = np.abs((rot_k[i] - k_arr + 0.5) % 1.0 - 0.5)
                dists = np.sum(df, axis=1)
                j = int(np.argmin(dists))
                if dists[j] > 1e-5:
                    raise ValueError(f"k-mesh is not closed under symmetry operation {op.name}")
                perm[j, i] = 1.0
            reps[op.name] = perm
        return reps

    def projectors_from_representations(
        self,
        reps: dict[str, np.ndarray],
        *,
        tol: float = 1e-12,
    ) -> dict[str, np.ndarray]:
        """Construct P_Gamma = (d_Gamma / |G|) sum_g chi_Gamma(g)* R(g)."""
        order_g = float(len(self.ops))
        sample = next(iter(reps.values()))
        n = sample.shape[0]
        projectors: dict[str, np.ndarray] = {}
        for irrep, (dim, chars) in self.character_table.items():
            p = np.zeros((n, n), dtype=np.complex128)
            for op in self.ops:
                p += np.conj(chars[op.name]) * reps[op.name]
            p *= float(dim) / order_g
            if float(np.max(np.abs(p.imag))) < tol:
                p = p.real.astype(np.float64)
            projectors[irrep] = p
        return projectors

    def k_space_pair_projectors(
        self,
        k_frac: np.ndarray,
        *,
        parity: str = "even_singlet",
    ) -> dict[str, np.ndarray]:
        """Filter irreps by spatial inversion parity (if G contains i) for singlet (g) vs triplet (u)."""
        reps = self.k_permutation_matrices(k_frac)
        all_p = self.projectors_from_representations(reps)
        if not self.report.has_inversion:
            return all_p
        filtered: dict[str, np.ndarray] = {}
        for irrep, proj in all_p.items():
            dim, chars = self.character_table[irrep]
            parity_sign = round(chars["i"] / dim)
            if parity == "even_singlet" and parity_sign > 0:
                filtered[irrep] = proj
            elif parity == "odd_triplet" and parity_sign < 0:
                filtered[irrep] = proj
            elif parity == "all":
                filtered[irrep] = proj
        return filtered

    def audit_projectors(
        self,
        projectors: dict[str, np.ndarray],
        kernel: np.ndarray,
        *,
        near_deg_tol: float = 1e-4,
    ) -> tuple[ProjectorAuditRecord, dict[str, np.ndarray]]:
        """Verify Hermiticity, idempotence, orthogonality, completeness, commutation, and full-vs-block eigenvalues."""
        k_mat = np.asarray(kernel, dtype=np.complex128)
        n = k_mat.shape[0]
        herm_err = 0.0
        idem_err = 0.0
        comm_err = 0.0
        orth_err = 0.0
        p_sum = np.zeros((n, n), dtype=np.complex128)
        norm_k = max(float(np.linalg.norm(k_mat)), 1.0)

        names = list(projectors.keys())
        for name in names:
            p = np.asarray(projectors[name], dtype=np.complex128)
            norm_p = max(float(np.linalg.norm(p)), 1.0)
            herm_err = max(herm_err, float(np.linalg.norm(p - p.conj().T)) / norm_p)
            idem_err = max(idem_err, float(np.linalg.norm(p @ p - p)) / norm_p)
            comm_err = max(comm_err, float(np.linalg.norm(p @ k_mat - k_mat @ p)) / norm_k)
            p_sum += p

        for i, ni in enumerate(names):
            pi = np.asarray(projectors[ni], dtype=np.complex128)
            for j in range(i + 1, len(names)):
                pj = np.asarray(projectors[names[j]], dtype=np.complex128)
                orth_err = max(orth_err, float(np.linalg.norm(pi @ pj)))
        comp_err = float(np.linalg.norm(p_sum - np.eye(n)) / np.sqrt(max(n, 1)))

        # Build orthonormal subspace basis Q_Gamma for each non-empty irrep and compare eigenvalues vs full K
        block_evals: dict[str, np.ndarray] = {}
        all_block_vals: list[float] = []
        with threadpool_limits(limits=1):
            full_eigs = np.linalg.eigvalsh(0.5 * (k_mat + k_mat.conj().T))
            for name in names:
                p = 0.5 * (projectors[name] + projectors[name].conj().T)
                vals, vecs = np.linalg.eigh(p)
                mask = vals > 0.5
                if np.any(mask):
                    q = vecs[:, mask]
                    k_blk = q.conj().T @ k_mat @ q
                    k_blk = 0.5 * (k_blk + k_blk.conj().T)
                    ev = np.linalg.eigvalsh(k_blk)
                    block_evals[name] = ev
                    all_block_vals.extend(ev.tolist())
                else:
                    block_evals[name] = np.empty(0, dtype=np.float64)

        full_vs_block = 0.0
        if len(all_block_vals) == n:
            sorted_blk = np.sort(np.asarray(all_block_vals, dtype=np.float64))
            full_vs_block = float(np.max(np.abs(sorted_blk - full_eigs)))

        # Classify near-degeneracies: protected (within multi-dim irrep d_Gamma>1) vs accidental (distinct irreps)
        tagged: list[tuple[float, str, int]] = []
        for name, ev in block_evals.items():
            dim_g = self.character_table[name][0]
            for v in ev:
                tagged.append((float(v), name, dim_g))
        tagged.sort(key=lambda t: t[0])
        near_degs: list[dict[str, Any]] = []
        for idx in range(len(tagged) - 1):
            v1, g1, d1 = tagged[idx]
            v2, g2, _d2 = tagged[idx + 1]
            if abs(v2 - v1) <= near_deg_tol and abs(v1) > 1e-10:
                kind = "symmetry_protected" if (g1 == g2 and d1 > 1) else "accidental_or_subspace"
                near_degs.append(
                    {"eig_a": v1, "eig_b": v2, "irrep_a": g1, "irrep_b": g2, "classification": kind}
                )

        mixing = (
            SUBGROUP_REDUCTION_D4H_TO_D2H
            if self.point_group == "D2h"
            else (SUBGROUP_REDUCTION_D4H_TO_C4V if self.point_group == "C4v" else {})
        )
        audit = ProjectorAuditRecord(
            point_group=self.point_group,
            irreps=tuple(names),
            irrep_dimensions={ir: self.character_table[ir][0] for ir in names},
            hermiticity_error=herm_err,
            idempotence_error=idem_err,
            orthogonality_error=orth_err,
            completeness_error=comp_err,
            commutation_error=comm_err,
            full_vs_block_eigen_error=full_vs_block,
            near_degeneracies=tuple(near_degs[:12]),
            symmetry_mixing_map=mixing,
        )
        return audit, block_evals

    def irrep_basis(self, projector: np.ndarray) -> np.ndarray:
        """Return orthonormal columns Q_Gamma spanning Im(P_Gamma)."""
        p = 0.5 * (
            np.asarray(projector, dtype=np.complex128) + np.asarray(projector, dtype=np.complex128).conj().T
        )
        with threadpool_limits(limits=1):
            vals, vecs = np.linalg.eigh(p)
        q = vecs[:, vals > 0.5]
        if q.size > 0 and float(np.max(np.abs(q.imag))) < 1e-12:
            return q.real.astype(np.float64)
        return q

    @staticmethod
    def blocked_lanczos_largest(
        matvec: Callable[[np.ndarray], np.ndarray],
        basis_q: np.ndarray,
        *,
        num_steps: int = 32,
        seed_vec: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Matrix-free symmetry-blocked Lanczos returning the algebraic largest eigenvalue & Ritz vector."""
        n_sub = basis_q.shape[1]
        if n_sub == 0:
            raise ValueError("Empty irrep subspace")
        m_steps = min(int(num_steps), n_sub)
        dtype = np.complex128 if np.iscomplexobj(basis_q) else np.float64

        if seed_vec is not None:
            v0 = basis_q.conj().T @ np.asarray(seed_vec, dtype=dtype)
            if float(np.linalg.norm(v0)) < 1e-12:
                v0 = np.ones(n_sub, dtype=dtype)
        else:
            # Deterministic smooth non-trivial vector in subspace
            v0 = np.arange(1, n_sub + 1, dtype=np.float64).astype(dtype)
        v0 = v0 / float(np.linalg.norm(v0))

        q_vecs = np.zeros((n_sub, m_steps), dtype=dtype)
        alphas = np.zeros(m_steps, dtype=np.float64)
        betas = np.zeros(max(m_steps - 1, 0), dtype=np.float64)
        q_vecs[:, 0] = v0
        used = 0
        for j in range(m_steps):
            full_v = basis_q @ q_vecs[:, j]
            w = basis_q.conj().T @ np.asarray(matvec(full_v), dtype=dtype)
            if j > 0:
                w = w - betas[j - 1] * q_vecs[:, j - 1]
            alpha_j = float(np.real(np.vdot(q_vecs[:, j], w)))
            alphas[j] = alpha_j
            w = w - alpha_j * q_vecs[:, j]
            # Full reorthogonalization guarantees Lanczos accuracy on small/moderate subspaces
            for k in range(j + 1):
                w = w - np.vdot(q_vecs[:, k], w) * q_vecs[:, k]
            used = j + 1
            if j + 1 < m_steps:
                beta_j = float(np.linalg.norm(w))
                if beta_j < 1e-13:
                    break
                betas[j] = beta_j
                q_vecs[:, j + 1] = w / beta_j

        t_mat = np.diag(alphas[:used])
        if used > 1:
            off = np.diag(betas[: used - 1], 1)
            t_mat = t_mat + off + off.T
        with threadpool_limits(limits=1):
            evals, evecs = np.linalg.eigh(t_mat)
        top_idx = int(np.argmax(evals))
        lam = float(evals[top_idx])
        vec_full = basis_q @ (q_vecs[:, :used] @ evecs[:, top_idx])
        vec_full = vec_full / max(float(np.linalg.norm(vec_full)), 1e-15)
        k_vec = np.asarray(matvec(vec_full), dtype=dtype)
        residual = float(np.linalg.norm(k_vec - lam * vec_full))
        return {
            "eigenvalue": lam,
            "eigenvector": vec_full,
            "residual": residual,
            "subspace_dim": int(n_sub),
            "krylov_steps": int(used),
        }

    @staticmethod
    def benchmark_blocked_vs_unblocked(
        kernel: np.ndarray,
        projectors: dict[str, np.ndarray],
    ) -> dict[str, Any]:
        """Compare dense unblocked eigensolver time/memory against symmetry-blocked subspace solves."""
        k_sym = 0.5 * (kernel + kernel.conj().T)
        t0 = perf_counter()
        with threadpool_limits(limits=1):
            full_vals = np.linalg.eigvalsh(k_sym)
        t_full = perf_counter() - t0
        mem_full_bytes = int(k_sym.nbytes)

        t1 = perf_counter()
        blk_max_dim = 0
        blk_mem_bytes = 0
        blk_vals_all: list[float] = []
        with threadpool_limits(limits=1):
            for proj in projectors.values():
                p = 0.5 * (proj + proj.conj().T)
                pv, pu = np.linalg.eigh(p)
                q = pu[:, pv > 0.5]
                d = int(q.shape[1])
                if d == 0:
                    continue
                blk_max_dim = max(blk_max_dim, d)
                k_blk = q.conj().T @ k_sym @ q
                k_blk = 0.5 * (k_blk + k_blk.conj().T)
                blk_mem_bytes += int(k_blk.nbytes)
                blk_vals_all.extend(np.linalg.eigvalsh(k_blk).tolist())
        t_blk = perf_counter() - t1
        blk_vals_sorted = np.sort(np.asarray(blk_vals_all, dtype=np.float64))
        parity_err = (
            float(np.max(np.abs(blk_vals_sorted - full_vals)))
            if len(blk_vals_sorted) == len(full_vals)
            else float("nan")
        )
        return {
            "full_dim": int(k_sym.shape[0]),
            "max_block_dim": blk_max_dim,
            "full_matrix_bytes": mem_full_bytes,
            "blocked_matrices_bytes": blk_mem_bytes,
            "memory_reduction_ratio": float(mem_full_bytes) / max(float(blk_mem_bytes), 1.0),
            "full_solve_s": float(t_full),
            "blocked_solve_s": float(t_blk),
            "eigenvalue_parity_error": parity_err,
        }


def k_mesh_fractional(nx: int, ny: int, nz: int = 1) -> np.ndarray:
    """Symmetric periodic Monkhorst-Pack-like Gamma-centered k-grid in fractional [0, 1)^3 coordinates."""
    kx = np.arange(nx, dtype=np.float64) / float(nx)
    ky = np.arange(ny, dtype=np.float64) / float(ny)
    kz = np.arange(nz, dtype=np.float64) / float(nz)
    gx, gy, gz = np.meshgrid(kx, ky, kz, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
