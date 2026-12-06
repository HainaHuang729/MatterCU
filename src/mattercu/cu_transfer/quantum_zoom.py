"""M3 QuantumZoom: Retarded Feshbach-Schur downfolding, ICU memory plans, ED dimer & finite-size stiffness."""

from __future__ import annotations

from hashlib import sha256
import math
import tracemalloc

import numpy as np

from mattercu.contracts.cu_transfer import QuantumZoomReport
from mattercu.hamiltonian.hubbard import MultiOrbitalHubbardModel
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.schur_embedding import FeshbachSchurSolver
from mattercu.sis.coherence import PhaseCoherenceSolver
from mattercu.sis.pairing import TightBindingBand

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


def counter_rng_uniform(seed: int, *coords: int) -> float:
    """Deterministic coordinate-indexed uniform [0, 1) PRNG (ICU counter pattern)."""
    tag = ":".join([str(int(seed)), *(str(int(c)) for c in coords)])
    val = int.from_bytes(sha256(tag.encode()).digest()[:8], "big")
    return val / float(2**64)


class QuantumZoom:
    """Controlled downfolding + complement feedback + finite-cluster vs continuum sanity audit."""

    @staticmethod
    def run_bilayer_zoom_audit(*, omega_ev: float = 854.2, gamma_ev: float = 0.30) -> QuantumZoomReport:
        """Execute Feshbach-Schur vs full resolvent + static O-drop + Kanamori dimer ED + L-scaling stiffness."""
        model = NiOClusterRIXSModel(
            model_type="bilayer_ni2o_ct",
            t_perp_ev=0.65,
            delta_apical_ev=2.0,
            edge_energy_ev=853.0,
            gamma_ev=gamma_ev,
            data_category="synthetic",
            parameter_source="literature_baseline_frozen",
        )
        solver = FeshbachSchurSolver.from_cluster_model(model, strategy="ligand_hole")
        part_inter = solver.inter_partition
        p_idx, q_idx = part_inter.p_indices, part_inter.q_indices
        p_dim, q_dim = int(len(p_idx)), int(len(q_idx))
        h_inter = model._H_inter

        # ICU pre-run workspace memory estimation (explicitly NOT claiming O(N) scaling)
        nnz_h = int(h_inter.nnz) if hasattr(h_inter, "nnz") else int(np.count_nonzero(h_inter))
        workspace_bytes = nnz_h * 16 + (p_dim * p_dim * 16) + (q_dim * p_dim * 16) + (q_dim * q_dim * 16)

        owns_trace = not tracemalloc.is_tracing()
        if owns_trace:
            tracemalloc.start()
        try:
            with threadpool_limits(limits=1):
                schur_res = solver.compute_self_energy_exact(omega_in_ev=omega_ev, gamma_ev=gamma_ev)
                g_pp_schur = schur_res.g_pp

                # Compare in the shifted intermediate frame used by FeshbachSchurSolver
                rel_z = complex(float(omega_ev), float(gamma_ev)) - float(solver.e_inter_shift)

                # Naive static truncation (dropping O 2p / Q complement feedback completely)
                h_pp_static = (
                    solver._hpp.toarray().astype(np.complex128)
                    if hasattr(solver._hpp, "toarray")
                    else np.asarray(solver._hpp, dtype=np.complex128)
                )
                g_pp_naive = np.linalg.inv(rel_z * np.eye(p_dim, dtype=np.complex128) - h_pp_static)

                # Full Hilbert resolvent G(z)_PP
                h_dense = (
                    h_inter.toarray().astype(np.complex128)
                    if hasattr(h_inter, "toarray")
                    else np.asarray(h_inter, dtype=np.complex128)
                )
                g_full = np.linalg.inv(rel_z * np.eye(h_dense.shape[0], dtype=np.complex128) - h_dense)
                g_pp_full = g_full[np.ix_(p_idx, p_idx)]

                norm_full = max(float(np.linalg.norm(g_pp_full)), 1e-12)
                schur_err = float(np.linalg.norm(g_pp_schur - g_pp_full) / norm_full)
                naive_drop_err = float(np.linalg.norm(g_pp_naive - g_pp_full) / norm_full)
                comp_norm = float(np.linalg.norm(schur_res.sigma_p))
        finally:
            _, peak_bytes = tracemalloc.get_traced_memory()
            if owns_trace:
                tracemalloc.stop()

        # Exploratory finite-cluster 2-site 2-orbital Kanamori dimer ED (n_sites * n_orb = 4 <= 6)
        # Reuses MultiOrbitalHubbardModel cleanly without duplicating ED code
        t_hop = np.zeros((4, 4), dtype=np.float64)
        # Site 0 modes (0=dz2, 1=dx2-y2), Site 1 modes (2=dz2, 3=dx2-y2)
        t_hop[0, 2] = t_hop[2, 0] = -0.58724
        t_hop[1, 3] = t_hop[3, 1] = -0.05
        cf_ev = (0.36785, 0.0)
        dimer = MultiOrbitalHubbardModel(
            U=3.2,
            JH=0.5,
            n_sites=2,
            orbitals=("dz2", "dx2-y2"),
            t_hopping=t_hop,
            crystal_field_ev=cf_ev,
            data_category="synthetic",
            reference="La3Ni2O7 2-site 2-eg Kanamori dimer exploratory ED diagnostic",
        )
        with threadpool_limits(limits=1):
            ed_n2 = dimer.solve(n_up=1, n_down=1)
            ed_n4 = dimer.solve(n_up=2, n_down=2)
            ed_n6 = dimer.solve(n_up=3, n_down=3)
        pair_binding_ev = float(
            ed_n6.ground_state_energy + ed_n2.ground_state_energy - 2.0 * ed_n4.ground_state_energy
        )
        sz_corr_dz2 = float(ed_n4.spin_correlations[0, 2])

        # Reused #25 PhaseCoherenceSolver finite-size scaling across L = (16, 24, 32) at T = 40 K
        band = TightBindingBand.from_square_layered(
            model_id="quantum_zoom_stiffness_scaling",
            t_ev=0.4432,
            t_prime_ev=-0.09,
            u_ev=3.2,
            target_filling=0.82,
        )
        rho_by_l: dict[str, float] = {}
        for lx in (16, 24, 32):
            pcs = PhaseCoherenceSolver(band, mesh_shape=(lx, lx, 1))
            f_b1g = np.cos(2.0 * math.pi * pcs.k_frac[:, 0]) - np.cos(2.0 * math.pi * pcs.k_frac[:, 1])
            _, _, rho_l = pcs.current_response_stiffness(0.035, f_b1g, 40.0, axis=0)
            rho_by_l[f"L_{lx}"] = float(rho_l)
        rho_vals = list(rho_by_l.values())
        finite_size_drift = abs(rho_vals[-1] - rho_vals[0]) / max(abs(rho_vals[-1]), 1e-12)

        return QuantumZoomReport(
            model_id=model.model_type,
            partition_label=part_inter.label,
            p_dim=p_dim,
            q_dim=q_dim,
            schur_vs_full_max_rel_err=schur_err,
            naive_static_drop_err=naive_drop_err,
            complement_feedback_norm=comp_norm,
            workspace_plan_bytes=workspace_bytes,
            measured_peak_traced_mb=float(peak_bytes) / (1024.0 * 1024.0),
            finite_size_stiffness={
                "rho_s_by_mesh_ev": rho_by_l,
                "l16_to_l32_rel_drift": float(finite_size_drift),
            },
            finite_cluster_ed_diagnostic={
                "e_gs_n2_ev": float(ed_n2.ground_state_energy),
                "e_gs_n4_ev": float(ed_n4.ground_state_energy),
                "e_gs_n6_ev": float(ed_n6.ground_state_energy),
                "exploratory_pair_binding_ev": pair_binding_ev,
                "dz2_interlayer_spin_corr_n4": sz_corr_dz2,
            },
            external_solver_status="native_ed_and_rpa_only_external_dca_deferred",
            cluster_to_tc_warning=(
                "Finite-cluster 2-site Kanamori pair binding and Feshbach Schur resolvents do NOT establish "
                "thermodynamic superconductivity and are never converted to macroscopic Tc."
            ),
        )
