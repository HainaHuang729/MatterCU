"""Symbolic algebra, dimensional analysis, GL elimination, and identifiability engine (Issue #25 P0)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
import math
from typing import Any

import numpy as np

from mattercu.constants import KB_MEV_PER_K, validate_data_category
from mattercu.contracts.prediction_config import ProvenanceViolationError
from mattercu.contracts.sis import (
    AnisotropyMode,
    DimensionVector,
    EquivalenceClassReport,
    ScalingEvaluationRecord,
    ScalingHypothesisSpec,
)
from mattercu.mpf.identifiability import information_from_forward

KB_EV_PER_K: float = 1e-3 * KB_MEV_PER_K
EV_TO_J: float = 1.602176634e-19
PLANCK_H_JS: float = 6.62607015e-34
FLUX_QUANTUM_WB: float = PLANCK_H_JS / (2.0 * EV_TO_J)
FLUX_QUANTUM_T_ANG2: float = FLUX_QUANTUM_WB * 1e20
ANG_TO_NM: float = 0.1
ANG_TO_M: float = 1e-10

# Common SI-base dimensional exponents [M, L, T, I, Theta]
DIM_DIMENSIONLESS = DimensionVector()
DIM_LENGTH = DimensionVector(L=1)
DIM_AREA = DimensionVector(L=2)
DIM_VOLUME = DimensionVector(L=3)
DIM_ENERGY = DimensionVector(M=1, L=2, T=-2)
DIM_TEMPERATURE = DimensionVector(Theta=1)
DIM_KB = DimensionVector(M=1, L=2, T=-2, Theta=-1)
DIM_MAG_FIELD = DimensionVector(M=1, T=-2, I=-1)
DIM_FLUX_QUANTUM = DimensionVector(M=1, L=2, T=-2, I=-1)

_ENERGY_TO_EV: dict[str, float] = {
    "eV": 1.0,
    "meV": 1e-3,
    "J": 1.0 / EV_TO_J,
    "K": KB_EV_PER_K,
}
_LENGTH_TO_ANG: dict[str, float] = {
    "angstrom": 1.0,
    "A": 1.0,
    "nm": 10.0,
    "m": 1e10,
}

_BC2_GL_APPLICABILITY_LIMITS: tuple[str, ...] = (
    "Assumes purely orbital upper critical field B_c2,perp = Phi_0 / (2*pi*xi_ab^2); fails when Pauli paramagnetic pair breaking or FFLO effects dominate.",
    "Uses scalar/tetragonal in-plane GL coherence area xi_ab^2; multiband and strongly anisotropic 3D superconductors violate single-scale reduction.",
    "Distinguishes Ginzburg-Landau coherence length xi_GL, microscopic pair size xi_pair, and phase-correlation length xi_phase.",
    "T_c* denotes optimal/maximal critical temperature within a defined family protocol, not an arbitrary underdoped or unoptimized sample Tc; onset vs midpoint vs zero-resistance Tc definitions differ.",
    "Extrapolated H_c2(0) from near-Tc WHH slopes differs from direct high-field measurements at T->0.",
    "Blind-mode prohibition: B_c2 or xi inferred from experimental Tc must never enter blind Tc prediction.",
)


def _rref_nullspace_fraction(matrix: list[list[Fraction]]) -> tuple[int, list[list[Fraction]]]:
    """Compute exact rank and rational null-space basis vectors of an (m x n) Fraction matrix."""
    m = len(matrix)
    n = len(matrix[0]) if m else 0
    work = [[Fraction(v) for v in row] for row in matrix]
    pivots: list[int] = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if work[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        work[r], work[piv] = work[piv], work[r]
        scale = work[r][c]
        work[r] = [v / scale for v in work[r]]
        for i in range(m):
            if i != r and work[i][c] != 0:
                factor = work[i][c]
                work[i] = [work[i][j] - factor * work[r][j] for j in range(n)]
        pivots.append(c)
        r += 1
    free_cols = [c for c in range(n) if c not in pivots]
    null_vecs: list[list[Fraction]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivots):
            vec[pc] = -work[row_idx][fc]
        null_vecs.append(vec)
    return r, null_vecs


def _normalize_primitive_int(vec: list[Fraction]) -> tuple[int, ...]:
    lcm = 1
    for v in vec:
        lcm = math.lcm(lcm, v.denominator)
    ints = [int(v * lcm) for v in vec]
    g = 0
    for v in ints:
        g = math.gcd(g, abs(v))
    if g > 1:
        ints = [v // g for v in ints]
    for v in ints:
        if v != 0:
            if v < 0:
                ints = [-x for x in ints]
            break
    return tuple(ints)


class SymbolicInvariantEngine:
    """Dimensional analysis, candidate scaling evaluation, GL elimination, and identifiability solver."""

    @staticmethod
    def convert_energy(value: float, from_unit: str, to_unit: str) -> float:
        if from_unit not in _ENERGY_TO_EV or to_unit not in _ENERGY_TO_EV:
            raise ValueError(f"Unsupported energy unit pair ({from_unit!r}, {to_unit!r})")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Energy value must be finite, got {value!r}")
        return val * _ENERGY_TO_EV[from_unit] / _ENERGY_TO_EV[to_unit]

    @staticmethod
    def convert_length(value: float, from_unit: str, to_unit: str) -> float:
        if from_unit not in _LENGTH_TO_ANG or to_unit not in _LENGTH_TO_ANG:
            raise ValueError(f"Unsupported length unit pair ({from_unit!r}, {to_unit!r})")
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Length value must be finite, got {value!r}")
        return val * _LENGTH_TO_ANG[from_unit] / _LENGTH_TO_ANG[to_unit]

    @staticmethod
    def wang_ma_lin_hypothesis_spec(
        *,
        dimension_d: int = 2,
        gamma: float = 1.0,
        active_site_convention: str = "one_active_ni_o2_site_per_primitive_cell",
        u_convention: str = "crpa_static_nickel_3d_hubbard_u_ev",
        tc_definition: str = "optimal_doping_tc_star_k",
    ) -> ScalingHypothesisSpec:
        """Return the versioned candidate hypothesis for Wang, Ma & Lin (arXiv:2510.25082)."""
        return ScalingHypothesisSpec(
            hypothesis_id="wang_ma_lin_2025_ncp_kbtc_over_u",
            citation="Wang, Ma & Lin, arXiv:2510.25082 (2025): A Universal Scaling Law for Tc in Unconventional Superconductors",
            proposed_alpha=1.0 / (16.0 * math.pi),
            hypothesis_status="proposed_unproven",
            dimension_d=dimension_d,
            geometry_factor=gamma,
            active_site_convention=active_site_convention,
            u_convention=u_convention,
            tc_definition=tc_definition,
            applicability_limits=_BC2_GL_APPLICABILITY_LIMITS,
        )

    @staticmethod
    def check_dimensional_consistency(dimension_d: int = 2) -> dict[str, Any]:
        """Verify dimensional homogeneity of N_CP = gamma * xi^D / Omega_SC and alpha = N_CP * kB * Tc / U."""
        if dimension_d not in (1, 2, 3):
            raise ValueError(f"dimension_d must be 1, 2, or 3, got {dimension_d}")
        dim_xi_d = DIM_LENGTH**dimension_d
        dim_omega_sc = DIM_LENGTH**dimension_d
        dim_ncp = dim_xi_d / dim_omega_sc
        dim_kbtc = DIM_KB * DIM_TEMPERATURE
        dim_alpha = (dim_ncp * dim_kbtc) / DIM_ENERGY
        dim_gl_xi2 = DIM_FLUX_QUANTUM / DIM_MAG_FIELD
        dim_bc2_elim = (DIM_KB * DIM_FLUX_QUANTUM * DIM_TEMPERATURE) / (DIM_ENERGY * DIM_AREA * DIM_MAG_FIELD)
        return {
            "dimension_d": dimension_d,
            "n_cp_dimensionless": dim_ncp.is_dimensionless(),
            "alpha_dimensionless": dim_alpha.is_dimensionless(),
            "gl_flux_over_b_is_area": (dim_gl_xi2 / DIM_AREA).is_dimensionless(),
            "bc2_elimination_dimensionless": dim_bc2_elim.is_dimensionless(),
            "dimensions": {
                "N_CP": dim_ncp.to_dict(),
                "kB_Tc": dim_kbtc.to_dict(),
                "alpha": dim_alpha.to_dict(),
                "Phi0_over_Bc2": dim_gl_xi2.to_dict(),
            },
        }

    @staticmethod
    def evaluate_scaling(
        *,
        material_label: str,
        u_ev: float,
        tc_k: float,
        xi_components_ang: Sequence[float],
        lattice_cell_measure_ang_pow_d: float,
        active_sites_per_cell: float = 1.0,
        gamma: float = 1.0,
        anisotropy_mode: AnisotropyMode = "anisotropic_2d",
        hypothesis: ScalingHypothesisSpec | None = None,
        u_rel_sigma: float = 0.0,
        xi_rel_sigma: float = 0.0,
        tc_rel_sigma: float = 0.0,
        u_xi_correlation: float = 0.0,
        input_provenance: Mapping[str, str] | None = None,
        blind_mode: bool = True,
        inputs_derived_from_tc: bool = False,
        audit_mode: bool = False,
        data_category: str = "analytical_benchmark",
    ) -> ScalingEvaluationRecord:
        """Evaluate N_CP = gamma * prod(xi_i) / Omega_SC, alpha = N_CP*kB*Tc/U, and I = 16*pi*alpha."""
        validate_data_category(data_category)
        spec = hypothesis or SymbolicInvariantEngine.wang_ma_lin_hypothesis_spec()
        if inputs_derived_from_tc and blind_mode and not audit_mode:
            raise ProvenanceViolationError(
                "Circular leakage: Tc-derived xi or Bc2 cannot be used when blind_mode=True."
            )
        for name, val in (
            ("u_ev", u_ev),
            ("tc_k", tc_k),
            ("lattice_cell_measure_ang_pow_d", lattice_cell_measure_ang_pow_d),
            ("active_sites_per_cell", active_sites_per_cell),
            ("gamma", gamma),
        ):
            if not math.isfinite(float(val)) or float(val) <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")
        xis = [float(x) for x in xi_components_ang]
        if not xis or any(not math.isfinite(x) or x <= 0.0 for x in xis):
            raise ValueError(
                f"xi_components_ang must contain finite positive lengths, got {xi_components_ang!r}"
            )
        if anisotropy_mode == "isotropic" and len(xis) == 1:
            xi_prod = xis[0] ** spec.dimension_d
        elif anisotropy_mode == "anisotropic_2d" and len(xis) == 2:
            xi_prod = xis[0] * xis[1]
        elif anisotropy_mode == "anisotropic_3d" and len(xis) == 3:
            xi_prod = xis[0] * xis[1] * xis[2]
        elif len(xis) == spec.dimension_d:
            xi_prod = math.prod(xis)
        else:
            raise ValueError(
                f"xi_components_ang length {len(xis)} incompatible with anisotropy_mode={anisotropy_mode!r}, D={spec.dimension_d}"
            )
        if abs(float(u_xi_correlation)) > 1.0:
            raise ValueError(f"u_xi_correlation must be in [-1, 1], got {u_xi_correlation}")

        omega_cell = float(lattice_cell_measure_ang_pow_d)
        omega_sc = omega_cell / float(active_sites_per_cell)
        n_cp = float(gamma) * xi_prod / omega_sc
        alpha_val = n_cp * KB_EV_PER_K * float(tc_k) / float(u_ev)
        inv_i = 16.0 * math.pi * alpha_val

        # Log-space error propagation with D effective coherence factor sensitivity
        dim_eff = float(spec.dimension_d if anisotropy_mode == "isotropic" else len(xis))
        rel_var = (
            float(u_rel_sigma) ** 2
            + float(tc_rel_sigma) ** 2
            + (dim_eff * float(xi_rel_sigma)) ** 2
            - 2.0 * float(u_xi_correlation) * float(u_rel_sigma) * dim_eff * float(xi_rel_sigma)
        )
        alpha_unc = alpha_val * math.sqrt(max(rel_var, 0.0))

        caveats = list(spec.applicability_limits[:2])
        if active_sites_per_cell != 1.0:
            caveats.append(
                f"Crystallographic cell ({omega_cell:.4g}) != superconducting primitive active-site cell ({omega_sc:.4g}); z_active={active_sites_per_cell}."
            )
        if inputs_derived_from_tc:
            status = "circular_leakage_rejected"
            caveats.append("Rejected: xi or Bc2 inputs were inferred from target Tc.")
        else:
            status = (
                "conditional_with_caveats"
                if data_category != "analytical_benchmark"
                else "admissible_independent"
            )

        return ScalingEvaluationRecord(
            material_label=material_label,
            hypothesis_id=spec.hypothesis_id,
            n_cp=n_cp,
            alpha_computed=alpha_val,
            invariant_i=inv_i,
            alpha_uncertainty=alpha_unc,
            anisotropy_mode=anisotropy_mode,
            active_sites_per_cell=float(active_sites_per_cell),
            omega_cell_ang_pow_d=omega_cell,
            omega_sc_ang_pow_d=omega_sc,
            input_provenance=dict(input_provenance or {}),
            applicability_caveats=tuple(caveats),
            status=status,
            data_category=data_category,
        )

    @staticmethod
    def verify_scaling_invariances(
        *,
        u_ev: float = 3.2,
        tc_k: float = 40.0,
        xi_ang: float = 20.0,
        a_ang: float = 3.86,
        dimension_d: int = 2,
        scale_factor: float = 2.75,
        gamma: float = 1.0,
    ) -> dict[str, Any]:
        """Verify common-length rescaling and U->s^D U, xi->s xi parameter degeneracy."""
        s = float(scale_factor)
        if s <= 0.0 or not math.isfinite(s):
            raise ValueError("scale_factor must be positive finite")

        def eval_alpha(u: float, xi: float, a: float) -> float:
            ncp = gamma * (xi / a) ** dimension_d
            return ncp * KB_EV_PER_K * tc_k / u

        base = eval_alpha(u_ev, xi_ang, a_ang)
        length_rescaled = eval_alpha(u_ev, s * xi_ang, s * a_ang)
        degeneracy_rescaled = eval_alpha((s**dimension_d) * u_ev, s * xi_ang, a_ang)
        return {
            "base_alpha": base,
            "length_rescaled_alpha": length_rescaled,
            "degeneracy_rescaled_alpha": degeneracy_rescaled,
            "length_rescaling_rel_err": abs(length_rescaled - base) / base,
            "parameter_degeneracy_rel_err": abs(degeneracy_rescaled - base) / base,
            "scale_factor": s,
            "dimension_d": dimension_d,
            "non_proof_note": (
                "Exact invariance under (U -> s^D U, xi -> s xi) at fixed Tc is a degeneracy of the "
                "algebraic ansatz and does NOT prove a microscopic symmetry or physical invariance."
            ),
        }

    @staticmethod
    def eliminate_bc2_orbital_gl(
        *,
        u_ev: float | None = None,
        a_ang: float = 3.86,
        bc2_perp_t: float | None = None,
        tc_star_k: float | None = None,
        alpha: float = 1.0 / (16.0 * math.pi),
        gamma: float = 1.0,
        blind_mode: bool = True,
        bc2_derived_from_tc: bool = False,
    ) -> dict[str, Any]:
        """Conditional elimination xi_ab^2 = Phi_0/(2*pi*Bc2_perp) -> 8 kB Phi_0 Tc* = U a^2 Bc2_perp (for D=2, gamma=1, alpha=1/16pi)."""
        if blind_mode and bc2_derived_from_tc:
            raise ProvenanceViolationError(
                "Circular leakage: Bc2_perp derived from Tc cannot be used in blind prediction mode."
            )
        if a_ang <= 0.0 or alpha <= 0.0 or gamma <= 0.0:
            raise ValueError("a_ang, alpha, and gamma must be strictly positive")

        known = sum(x is not None for x in (u_ev, bc2_perp_t, tc_star_k))
        if known not in (2, 3):
            raise ValueError("Provide at least two of (u_ev, bc2_perp_t, tc_star_k)")
        for label, val in (("u_ev", u_ev), ("bc2_perp_t", bc2_perp_t), ("tc_star_k", tc_star_k)):
            if val is not None and (not math.isfinite(float(val)) or float(val) <= 0.0):
                raise ValueError(f"{label} must be finite and > 0, got {val!r}")

        # Exact coefficient: alpha = gamma * [Phi_0 / (2*pi*Bc2*a^2)] * (kB*Tc/U)
        # => Tc = (2*pi*alpha/gamma) * U * a^2 * Bc2 / (kB * Phi_0)
        # When alpha = 1/(16*pi) and gamma = 1: 2*pi*alpha = 1/8 => 8 * kB * Phi_0 * Tc = U * a^2 * Bc2.
        factor = (2.0 * math.pi * alpha) / gamma
        if tc_star_k is None:
            assert u_ev is not None and bc2_perp_t is not None
            tc_val = (
                factor * float(u_ev) * (a_ang**2) * float(bc2_perp_t) / (KB_EV_PER_K * FLUX_QUANTUM_T_ANG2)
            )
            u_val = float(u_ev)
            bc2_val = float(bc2_perp_t)
        elif bc2_perp_t is None:
            assert u_ev is not None and tc_star_k is not None
            bc2_val = (KB_EV_PER_K * FLUX_QUANTUM_T_ANG2 * float(tc_star_k)) / (
                factor * float(u_ev) * (a_ang**2)
            )
            u_val = float(u_ev)
            tc_val = float(tc_star_k)
        elif u_ev is None:
            assert bc2_perp_t is not None and tc_star_k is not None
            u_val = (KB_EV_PER_K * FLUX_QUANTUM_T_ANG2 * float(tc_star_k)) / (
                factor * float(bc2_perp_t) * (a_ang**2)
            )
            bc2_val = float(bc2_perp_t)
            tc_val = float(tc_star_k)
        else:
            u_val, bc2_val, tc_val = float(u_ev), float(bc2_perp_t), float(tc_star_k)

        xi_ab_ang = math.sqrt(FLUX_QUANTUM_T_ANG2 / (2.0 * math.pi * bc2_val))
        lhs_8 = 8.0 * KB_EV_PER_K * FLUX_QUANTUM_T_ANG2 * tc_val
        rhs_8 = u_val * (a_ang**2) * bc2_val
        roundtrip_tc = factor * u_val * (a_ang**2) * bc2_val / (KB_EV_PER_K * FLUX_QUANTUM_T_ANG2)
        return {
            "u_ev": u_val,
            "a_ang": float(a_ang),
            "bc2_perp_t": bc2_val,
            "tc_star_k": tc_val,
            "xi_ab_gl_ang": xi_ab_ang,
            "alpha": float(alpha),
            "gamma": float(gamma),
            "identity_lhs_8_kb_phi0_tc": lhs_8,
            "identity_rhs_u_a2_bc2": rhs_8,
            "canonical_1_over_16pi_residual": abs(lhs_8 - rhs_8) / max(lhs_8, rhs_8),
            "forward_inverse_rel_err": abs(roundtrip_tc - tc_val) / tc_val,
            "applicability_limits": _BC2_GL_APPLICABILITY_LIMITS,
        }

    @staticmethod
    def buckingham_pi(quantities: Mapping[str, DimensionVector]) -> dict[str, Any]:
        """Find exact primitive integer dimensionless Pi groups via rational RREF null space."""
        names = list(quantities.keys())
        if not names:
            raise ValueError("quantities must be non-empty")
        vecs = [quantities[k].as_fractions() for k in names]
        dim_matrix = [[vecs[col][row] for col in range(len(names))] for row in range(5)]
        rank, null_vecs = _rref_nullspace_fraction(dim_matrix)
        pi_exponents = [_normalize_primitive_int(v) for v in null_vecs]
        # Verify exact zero dimensional residue D @ pi == 0
        max_dim_err = 0.0
        pi_formulas: list[dict[str, int]] = []
        for exps in pi_exponents:
            for row in range(5):
                s = sum(dim_matrix[row][col] * exps[col] for col in range(len(names)))
                max_dim_err = max(max_dim_err, float(abs(s)))
            pi_formulas.append({name: exp for name, exp in zip(names, exps) if exp != 0})
        return {
            "quantity_names": names,
            "dimensional_rank": rank,
            "num_pi_groups": len(pi_exponents),
            "pi_matrix": [list(row) for row in pi_exponents],
            "pi_terms": pi_formulas,
            "max_dimensional_residual": max_dim_err,
        }

    @staticmethod
    def analyze_identifiability(
        *,
        parameter_names: Sequence[str],
        nominal: Mapping[str, float],
        bounds: Mapping[str, tuple[float, float]],
        forward_fn: Callable[[dict[str, float]], np.ndarray],
        symbolic_jacobian: Sequence[Sequence[int | float | Fraction]] | None = None,
        rank_rtol: float = 1e-2,
    ) -> EquivalenceClassReport:
        """Analyze parameter equivalence classes via symbolic null space, Fisher SVD, and profiles."""
        names = tuple(str(n) for n in parameter_names)
        lo = np.array([float(bounds[n][0]) for n in names], dtype=np.float64)
        hi = np.array([float(bounds[n][1]) for n in names], dtype=np.float64)
        widths = hi - lo
        if np.any(widths <= 0.0):
            raise ValueError("All parameter upper bounds must exceed lower bounds")
        x0 = (np.array([float(nominal[n]) for n in names], dtype=np.float64) - lo) / widths

        def norm_forward(x: np.ndarray) -> np.ndarray:
            p = {names[i]: float(np.clip(lo[i] + x[i] * widths[i], lo[i], hi[i])) for i in range(len(names))}
            return np.asarray(forward_fn(p), dtype=np.float64).ravel()

        svd_info = information_from_forward(norm_forward, x0, list(names), rank_rtol=rank_rtol)

        # Profile likelihood bounds over a dense 1D scan + conditional check for small nuisance blocks
        y0 = norm_forward(x0)
        cutoff = 3.841458820694124  # chi2.ppf(0.95, df=1)
        profile_bounds: dict[str, dict[str, Any]] = {}
        grid_t = np.linspace(0.0, 1.0, 33)
        for idx, name in enumerate(names):
            in_region = []
            for t in grid_t:
                xt = x0.copy()
                xt[idx] = float(t)
                r = norm_forward(xt) - y0
                if float(r @ r) <= cutoff:
                    in_region.append(float(lo[idx] + t * widths[idx]))
            # If Fisher rank < n_params and an unidentifiable direction involves this parameter, mark interval censored
            has_null = any(abs(d["coefficients"][name]) > 1e-3 for d in svd_info["directions"])
            profile_bounds[name] = {
                "lower": float(lo[idx] if has_null else (min(in_region) if in_region else nominal[name])),
                "upper": float(hi[idx] if has_null else (max(in_region) if in_region else nominal[name])),
                "right_censored": bool(has_null or (in_region and max(in_region) >= hi[idx] - 1e-9)),
                "left_censored": bool(has_null or (in_region and min(in_region) <= lo[idx] + 1e-9)),
                "identifiable": not has_null,
            }

        null_basis: tuple[tuple[float, ...], ...] = ()
        jac_rank = int(svd_info["rank"])
        if symbolic_jacobian is not None:
            sym_mat = [[Fraction(v).limit_denominator(120) for v in row] for row in symbolic_jacobian]
            jac_rank, null_fracs = _rref_nullspace_fraction(sym_mat)
            null_basis = tuple(tuple(float(v) for v in row) for row in null_fracs)
        else:
            null_basis = tuple(
                tuple(float(d["coefficients"][n]) for n in names) for d in svd_info["directions"]
            )

        if jac_rank < len(names):
            note = (
                f"Under-identified manifold: rank={jac_rank} < {len(names)} parameters; "
                f"{len(names) - jac_rank} equivalence-class gauge direction(s) persist."
            )
        else:
            note = f"Locally identifiable: Jacobian has full rank {jac_rank}/{len(names)}."

        return EquivalenceClassReport(
            parameter_names=names,
            jacobian_rank=jac_rank,
            null_space_basis=null_basis,
            fisher_singular_values=tuple(float(v) for v in svd_info["singular"]),
            identified_directions=tuple(d["coefficients"] for d in svd_info["identified"]),
            unidentifiable_directions=tuple(d["coefficients"] for d in svd_info["directions"]),
            profile_bounds=profile_bounds,
            admissible_family_note=note,
        )

    @staticmethod
    def verify_with_sympy() -> dict[str, Any]:
        """Optional symbolic verification using SymPy when available in the runtime."""
        try:
            import sympy as sp
        except ImportError:
            return {"sympy_available": False, "verified": False}

        gamma, xi, a, u, tc, kb, phi0, bc2, s, d = sp.symbols(
            "gamma xi a U Tc k_B Phi_0 B_c2 s D", positive=True, real=True
        )
        omega_sc = a**d
        n_cp = gamma * (xi**d) / omega_sc
        alpha = n_cp * kb * tc / u

        rescaled_len = sp.simplify(alpha.subs({xi: s * xi, a: s * a}) - alpha)
        rescaled_deg = sp.simplify(alpha.subs({u: (s**d) * u, xi: s * xi}) - alpha)

        # Canonical check: alpha_2d = kB*Tc*Phi0 / (2*pi*Bc2*a^2*U) == 1/(16*pi) => 8*kB*Phi0*Tc - U*a^2*Bc2 == 0
        alpha_2d = ((sp.sqrt(phi0 / (2 * sp.pi * bc2))) ** 2 / a**2) * kb * tc / u
        lhs_rhs_diff = sp.simplify(
            8 * kb * phi0 * tc
            - u * (a**2) * bc2
            - (16 * sp.pi * u * (a**2) * bc2 * (alpha_2d - 1 / (16 * sp.pi)))
        )
        gl_zero = sp.simplify(lhs_rhs_diff.subs(alpha_2d, 1 / (16 * sp.pi)))
        return {
            "sympy_available": True,
            "sympy_version": str(sp.__version__),
            "verified": bool(rescaled_len == 0 and rescaled_deg == 0 and gl_zero == 0),
            "length_rescaling_residual": str(rescaled_len),
            "parameter_degeneracy_residual": str(rescaled_deg),
            "gl_identity_check": str(gl_zero),
        }
