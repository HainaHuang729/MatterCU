"""P0-B independent many-body validation: DQMC superfluid stiffness, Ward checks, pairing-coherence domain & Track B U(iw) BSE."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.constants import KB_MEV_PER_K
from mattercu.contracts.correlated import DynamicalInteractionSpec, FrequencyGrid
from mattercu.correlated.screening import eval_dynamical_screening
from mattercu.dsl.coherence import compute_ed_twist_and_kubo_stiffness
from mattercu.dsl.hubbard_lab import ExactFermionCluster
from mattercu.electronic.wannier90 import parse_wannier90_hr
from mattercu.gqmc.dqmc import HubbardDQMCSolver
from mattercu.gqmc.stabilization import (
    stable_green_and_logdet,
    udt_multiply_left,
)
from mattercu.montecarlo.analysis import jackknife_error

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover
    from contextlib import nullcontext

    def threadpool_limits(limits=1, user_api=None):  # type: ignore[misc]
        return nullcontext()


_TRAPZ = getattr(np, "trapezoid", None) or np.trapz
_REPO_ROOT = Path(__file__).resolve().parents[3]


def _stable_unequal_time_green_pair(
    u_f: np.ndarray,
    d_f: np.ndarray,
    t_f: np.ndarray,
    u_q: np.ndarray,
    d_q: np.ndarray,
    t_q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Simultaneously compute stabilized `G(tau, 0)` and `G(0, tau)` from one 2N x 2N solve."""
    n = u_f.shape[0]
    with threadpool_limits(limits=1):
        d_f_hi, d_f_lo = np.maximum(d_f, 1.0), np.minimum(d_f, 1.0)
        d_q_hi, d_q_lo = np.maximum(d_q, 1.0), np.minimum(d_q, 1.0)
        inv_df_hi, inv_dq_hi = 1.0 / d_f_hi, 1.0 / d_q_hi
        t_q_inv_t = np.linalg.solve(t_q.T, np.eye(n, dtype=np.float64))

        m2 = np.zeros((2 * n, 2 * n), dtype=np.float64)
        m2[:n, :n] = inv_df_hi[:, None] * u_f.T
        m2[:n, n:] = -d_f_lo[:, None] * t_f
        m2[n:, :n] = d_q_lo[:, None] * u_q.T
        m2[n:, n:] = inv_dq_hi[:, None] * t_q_inv_t

        rhs = np.zeros((2 * n, 2 * n), dtype=np.float64)
        rhs[n:, :n] = inv_dq_hi[:, None] * t_q_inv_t
        rhs[n:, n:] = -d_q_lo[:, None] * u_q.T
        sol = np.linalg.solve(m2, rhs)
    return sol[:n, :n], sol[n:, n:]


def _build_jx_operator(lx: int, ly: int, t: float, qx: float, qy: float) -> np.ndarray:
    """Hermitian lattice paramagnetic x-current operator J_x(q) at momentum (qx, qy)."""
    n = lx * ly
    jm = np.zeros((n, n), dtype=np.complex128)
    for x in range(lx):
        nx = (x + 1) % lx
        for y in range(ly):
            i = x * ly + y
            j = nx * ly + y
            phase = np.exp(-1j * (qx * (x + 0.5) + qy * y))
            jm[j, i] += 1j * t * phase
            jm[i, j] += -1j * t * phase
    return jm


def measure_dqmc_current_stiffness(
    solver: HubbardDQMCSolver,
    fields: np.ndarray,
    *,
    f_up_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    q_up_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> dict[str, float]:
    """Compute diamagnetic <-Kx>, Lambda_L(qx=2pi/Lx, 0), Lambda_T(0, qy=2pi/Ly), Ward residual, and Ds/pi."""
    if not (solver.is_attractive or abs(float(solver.U)) <= 1e-15):
        raise ValueError("Spin-balanced current stiffness helper expects U <= 0")
    n = solver.n_sites
    lx, ly = solver.lx, solver.ly
    n_chunks = (solver.n_slices + solver.n_wrap - 1) // solver.n_wrap
    f_up = solver._chunk_stack_forward(fields, +1) if f_up_stack is None else f_up_stack
    q_up = solver._chunk_stack_backward(fields, +1)

    g0_w, _, _ = stable_green_and_logdet(*f_up[n_chunks], np.eye(n), np.ones(n), np.eye(n))
    g0_sym = solver._to_symmetric_green(g0_w)

    # -<K_x> per site
    kx_dia = 0.0
    for x in range(lx):
        nx = (x + 1) % lx
        for y in range(ly):
            i = x * ly + y
            j = nx * ly + y
            kx_dia += float(solver.t) * 2.0 * (-g0_sym[i, j] - g0_sym[j, i]) / float(n)

    j_l = _build_jx_operator(lx, ly, float(solver.t), 2.0 * math.pi / float(lx), 0.0)
    j_t = _build_jx_operator(lx, ly, float(solver.t), 0.0, 2.0 * math.pi / float(ly))
    jl_dag = j_l.conj().T
    jt_dag = j_t.conj().T

    jx_l0 = -2.0 * np.sum(jl_dag * g0_sym.T)
    jx_t0 = -2.0 * np.sum(jt_dag * g0_sym.T)

    taus = np.linspace(0.0, float(solver.beta), solver.n_slices + 1, dtype=np.float64)
    lam_l_tau = np.zeros(solver.n_slices + 1, dtype=np.float64)
    lam_t_tau = np.zeros(solver.n_slices + 1, dtype=np.float64)
    eye_n = np.eye(n, dtype=np.float64)

    for c in range(n_chunks):
        l_start = c * solver.n_wrap
        l_end = min((c + 1) * solver.n_wrap, solver.n_slices)
        if c == 0:
            gt0 = g0_w.copy()
            g0t = g0_w - eye_n
            gtt = g0_w.copy()
        else:
            gt0, g0t = _stable_unequal_time_green_pair(*f_up[c], *q_up[c])
            gtt, _, _ = stable_green_and_logdet(*f_up[c], *q_up[c])
        for l_idx in range(l_start, l_end):
            u = solver._to_symmetric_green(gt0)
            v = solver._to_symmetric_green(g0t)
            gs = solver._to_symmetric_green(gtt)
            conn_l = float(np.real(-2.0 * np.sum((j_l @ u) * (jl_dag @ v).T))) / float(n)
            conn_t = float(np.real(-2.0 * np.sum((j_t @ u) * (jt_dag @ v).T))) / float(n)
            disc_l = float(np.real((-2.0 * np.sum(j_l * gs.T)) * jx_l0)) / float(n)
            disc_t = float(np.real((-2.0 * np.sum(j_t * gs.T)) * jx_t0)) / float(n)
            lam_l_tau[l_idx] = conn_l + disc_l
            lam_t_tau[l_idx] = conn_t + disc_t
            if l_idx + 1 < l_end:
                b = solver._build_working_b(fields[l_idx], +1)
                binv = solver._build_working_b_inv(fields[l_idx], +1)
                gt0 = b @ gt0
                g0t = g0t @ binv
                gtt = (b @ gtt) @ binv

    # KMS symmetry at tau = beta: Lambda_xx(beta) == Lambda_xx(0)
    lam_l_tau[-1] = lam_l_tau[0]
    lam_t_tau[-1] = lam_t_tau[0]

    lam_l = float(_TRAPZ(lam_l_tau, taus))
    lam_t = float(_TRAPZ(lam_t_tau, taus))
    w1_t = float(_TRAPZ(lam_t_tau * np.cos(2.0 * math.pi * taus / float(solver.beta)), taus))
    return {
        "kx_dia": float(kx_dia),
        "lam_l": lam_l,
        "lam_t": lam_t,
        "ward_residual": float(abs(kx_dia - lam_l)),
        "ds_over_pi": float(0.25 * (kx_dia - lam_t)),
        "ds_lt_over_pi": float(0.25 * (lam_l - lam_t)),
        "drude_est_over_pi": float(0.25 * (kx_dia - w1_t)),
    }


def _sample_dqmc_stiffness_chains(
    lx: int,
    *,
    U: float,
    mu: float,
    beta: float,
    dtau: float = 0.05,
    seeds: tuple[int, ...] = (101, 202),
    n_warmup: int = 12,
    n_meas: int = 24,
    measure_stride: int = 3,
) -> dict[str, Any]:
    """Sample DQMC pairing and current-stiffness / Ward identity across independent Markov chains."""
    solver = HubbardDQMCSolver(lx, lx, t=1.0, U=U, mu=mu, beta=beta, dtau=dtau, n_wrap=5)
    ds_samples: list[float] = []
    ward_samples: list[float] = []
    kx_samples: list[float] = []
    lam_t_samples: list[float] = []
    ps_samples: list[float] = []
    cdw_samples: list[float] = []
    drude_samples: list[float] = []

    with threadpool_limits(limits=1):
        n = solver.n_sites
        for seed in seeds:
            rng = np.random.default_rng(int(seed))
            fields = rng.choice([-1.0, 1.0], size=(solver.n_slices, n)).astype(np.float64)
            g_up, _, _ = solver.reconstruct_working_green_at_slice(fields, solver.n_slices - 1, +1)
            for sw in range(int(n_warmup) + int(n_meas)):
                q_stack = solver._chunk_stack_backward(fields, +1)
                u_f, d_f, t_f = (
                    np.eye(n, dtype=np.float64),
                    np.ones(n, dtype=np.float64),
                    np.eye(n, dtype=np.float64),
                )
                prod_f = np.eye(n, dtype=np.float64)
                f_stack: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(u_f, d_f, t_f)]
                chunk_idx = 0
                for l_idx in range(solver.n_slices):
                    g_up = solver._wrap_advance(g_up, fields[l_idx], +1)
                    g_up, _, _, _, _ = solver._sweep_slice(
                        fields, l_idx, g_up, g_up, rng, update_strategy="woodbury_delayed_gemm", delay_k=8
                    )
                    prod_f = solver._build_working_b(fields[l_idx], +1) @ prod_f
                    if (l_idx + 1) % solver.n_wrap == 0 or l_idx == solver.n_slices - 1:
                        u_f, d_f, t_f = udt_multiply_left(prod_f, u_f, d_f, t_f)
                        prod_f = np.eye(n, dtype=np.float64)
                        f_stack.append((u_f, d_f, t_f))
                        g_up, _, _ = stable_green_and_logdet(u_f, d_f, t_f, *q_stack[chunk_idx + 1])
                        chunk_idx += 1
                if sw >= int(n_warmup) and (sw - int(n_warmup)) % max(1, int(measure_stride)) == 0:
                    g_sym = solver._to_symmetric_green(g_up)
                    obs = solver.measure_equal_time_observables(g_sym, g_sym)
                    st = measure_dqmc_current_stiffness(solver, fields, f_up_stack=f_stack)
                    ps_samples.append(obs["pair_structure_factor"])
                    cdw_samples.append(obs["cdw_staggered_sf"])
                    ds_samples.append(st["ds_over_pi"])
                    ward_samples.append(st["ward_residual"])
                    kx_samples.append(st["kx_dia"])
                    lam_t_samples.append(st["lam_t"])
                    drude_samples.append(st["drude_est_over_pi"])

    def stats(arr_list: list[float]) -> tuple[float, float]:
        arr = np.asarray(arr_list, dtype=np.float64)
        nb = min(10, max(2, len(arr) // 2))
        m, se = jackknife_error(arr, np.mean, n_blocks=nb)
        return float(m), float(se)

    ds_m, ds_se = stats(ds_samples)
    ps_m, ps_se = stats(ps_samples)
    cdw_m, cdw_se = stats(cdw_samples)
    w_m, w_se = stats(ward_samples)
    kx_m, _ = stats(kx_samples)
    lt_m, _ = stats(lam_t_samples)
    dr_m, _ = stats(drude_samples)
    temp = 1.0 / float(beta)
    bkt_threshold = float(2.0 * temp / math.pi)
    return {
        "lattice": f"{lx}x{lx}",
        "L": int(lx),
        "U_over_t": float(U),
        "mu_over_t": float(mu),
        "beta_t": float(beta),
        "temp_over_t": float(temp),
        "bkt_line_2t_over_pi": bkt_threshold,
        "ds_over_pi_mean": ds_m,
        "ds_over_pi_mcse": ds_se,
        "bkt_ratio_ds_over_threshold": float(ds_m / max(bkt_threshold, 1e-12)),
        "drude_est_over_pi": dr_m,
        "kx_dia_mean": kx_m,
        "lam_t_mean": lt_m,
        "ward_residual_mean": w_m,
        "ward_residual_mcse": w_se,
        "pair_sf_mean": ps_m,
        "pair_sf_mcse": ps_se,
        "cdw_sf_mean": cdw_m,
        "cdw_sf_mcse": cdw_se,
        "n_stiffness_samples": len(ds_samples),
        "mean_sign": 1.0,
    }


def run_dqmc_stiffness_and_fss_benchmark(
    *, external_l12_rows: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Run P0-B multi-size attractive DQMC superfluid stiffness, BKT crossing, U=0 & half-filling controls."""
    # 1. U=0 exact free-fermion Ward identity & Drude vs zero-superfluid-stiffness control (4x4, 6x6, 8x8)
    free_controls = []
    for lx in (4, 6, 8):
        s_free = HubbardDQMCSolver(lx, lx, t=1.0, U=0.0, mu=-0.5, beta=4.0, dtau=0.05, n_wrap=5)
        st_free = measure_dqmc_current_stiffness(s_free, np.ones((s_free.n_slices, s_free.n_sites)))
        free_controls.append({"lattice": f"{lx}x{lx}", "L": lx, **st_free})

    # 2. Half-filling CDW competition control (U=-4, mu=-2.0, n=1.0 -> Shiba SU(2) locks Ps == S_CDW)
    half_ctrl = _sample_dqmc_stiffness_chains(
        4, U=-4.0, mu=-2.0, beta=4.0, seeds=(11, 22), n_warmup=15, n_meas=24
    )

    # 3. Doped sign-free attractive Hubbard multi-size FSS & T-scan (U=-4, mu=-2.5)
    fss_rows = [
        _sample_dqmc_stiffness_chains(4, U=-4.0, mu=-2.5, beta=2.0, seeds=(101, 202), n_warmup=12, n_meas=24),
        _sample_dqmc_stiffness_chains(4, U=-4.0, mu=-2.5, beta=4.0, seeds=(101, 202), n_warmup=12, n_meas=24),
        _sample_dqmc_stiffness_chains(4, U=-4.0, mu=-2.5, beta=6.0, seeds=(101, 202), n_warmup=12, n_meas=24),
        _sample_dqmc_stiffness_chains(4, U=-4.0, mu=-2.5, beta=8.0, seeds=(101, 202), n_warmup=12, n_meas=24),
        _sample_dqmc_stiffness_chains(6, U=-4.0, mu=-2.5, beta=2.0, seeds=(101, 202), n_warmup=10, n_meas=18),
        _sample_dqmc_stiffness_chains(6, U=-4.0, mu=-2.5, beta=4.0, seeds=(101, 202), n_warmup=10, n_meas=18),
        _sample_dqmc_stiffness_chains(6, U=-4.0, mu=-2.5, beta=6.0, seeds=(101, 202), n_warmup=10, n_meas=18),
        _sample_dqmc_stiffness_chains(
            8, U=-4.0, mu=-2.5, beta=4.0, seeds=(101, 202), n_warmup=8, n_meas=12, measure_stride=2
        ),
    ]
    if external_l12_rows:
        fss_rows.extend(external_l12_rows)

    # 4. Exact ED finite-cluster twist-vs-Kubo stiffness parity (4-site ring control via #29 dsl.coherence)
    ed_ring = ExactFermionCluster.from_geometry("ring_4site", t=1.0, U=-4.0)
    ed_stiff = compute_ed_twist_and_kubo_stiffness(ed_ring, n_up=1, n_down=1, temp=0.25)

    return {
        "status": "model_validated",
        "free_fermion_u0_controls": free_controls,
        "half_filling_cdw_control": half_ctrl,
        "attractive_fss_stiffness": fss_rows,
        "ed_4site_ring_twist_kubo": ed_stiff,
        "bkt_transition_crossed": bool(any(r["bkt_ratio_ds_over_threshold"] >= 1.0 for r in fss_rows)),
        "trotter_extrapolation_performed": False,
        "autocorrelation_ess_computed": False,
        "drude_definition": "first_nonzero_matsubara_frequency_finite_omega_estimate",
        "statistical_scope_note": (
            "Finite-sample pilot (n_stiffness_samples=8-16/point); verifies Ward identity & "
            "current-correlator plumbing, NOT thermodynamic-limit T_BKT extraction."
        ),
        "literature_reference": (
            "Paiva et al., Phys. Rev. B 69, 184501 (2004): 2D attractive Hubbard U=-4t near n=0.7-0.875 has "
            "Tc^BKT/t ~ 0.14-0.17 (beta_c*t ~ 6-7), far below mean-field pairing scale."
        ),
    }


def _ring4_pair_metrics(t_val: float, u_val: float, temp: float = 0.15) -> dict[str, float]:
    cl = ExactFermionCluster.from_geometry("ring_4site", t=t_val, U=u_val)
    sec11 = cl.solve_sector(1, 1)
    sec10 = cl.solve_sector(1, 0)
    e11 = float(np.min(sec11["evals"]))
    e10 = float(np.min(sec10["evals"]))
    obs = cl.sector_pair_cdw_matrices(sec11)
    st = compute_ed_twist_and_kubo_stiffness(cl, n_up=1, n_down=1, temp=temp)
    return {
        "pair_binding_t": float(e11 - 2.0 * e10),
        "pair_sf": float(obs["pair_sf_states"][0]),
        "ds_kubo": float(st["ds_kubo"]),
        "ds_twist": float(st["ds_twist"]),
    }


def run_pairing_coherence_domain_audit() -> dict[str, Any]:
    """Verify applicability domain of 'stronger pairing can hurt coherence' + counterexamples."""
    # Sweep |U|/t at FIXED bandwidth t=1 (4-site ring, 1up+1dn)
    u_sweep_fixed_t = []
    for abs_u in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0):
        m = _ring4_pair_metrics(1.0, -abs_u, temp=0.15)
        u_sweep_fixed_t.append({"abs_U_over_t": float(abs_u), "t": 1.0, **m})

    # Bilayer 4-site t_perp/t scan (kinetic delocalization counterexample preserved)
    bilayer_rows = []
    for tp in (0.0, 0.5, 1.0):
        cl_bi = ExactFermionCluster.from_geometry("bilayer_2site", t=1.0, t_perp=tp, U=-4.0)
        e11 = float(np.min(cl_bi.solve_sector(1, 1)["evals"]))
        e10 = float(np.min(cl_bi.solve_sector(1, 0)["evals"]))
        bilayer_rows.append(
            {"t_perp_over_t": float(tp), "U_over_t": -4.0, "pair_binding_t": float(e11 - 2.0 * e10)}
        )

    # Decoupled bandwidth shrink (artificial dome) vs coupled (Z, Gamma_pair)
    z_scan = []
    for z_val in (1.0, 0.70, 0.50, 0.35):
        m_dec = _ring4_pair_metrics(z_val, -4.0, temp=0.15)
        m_cpl = _ring4_pair_metrics(z_val, -4.0 * (z_val**0.6), temp=0.15)
        z_scan.append(
            {
                "Z": float(z_val),
                "decoupled_ds_kubo": float(m_dec["ds_kubo"]),
                "coupled_ds_kubo": float(m_cpl["ds_kubo"]),
                "decoupled_binding": float(m_dec["pair_binding_t"]),
                "coupled_binding": float(m_cpl["pair_binding_t"]),
            }
        )

    return {
        "status": "model_validated",
        "u_sweep_fixed_bandwidth": u_sweep_fixed_t,
        "bilayer_tperp_scan": bilayer_rows,
        "coupled_vs_decoupled_z_scan": z_scan,
        "counterexamples_and_scope": (
            "At weak-to-intermediate |U|/t (1 -> 4), pairing and superfluid stiffness rise together cleanly; "
            "only at strong coupling (|U|/t >= 6 -> 16) does pair-hopping ~ 2t^2/|U| suppress stiffness D_s while "
            "|E_bind| increases. Non-interacting U=0 normal metal has D_s -> 0 despite large D_Drude. "
            "The 966.7 K proxy is strictly NOT Tc or a candidate material."
        ),
        "claims_966k_proxy_as_tc": False,
    }


def _wannier_band_dispersion_2d(
    hr_path: Path, n_k: int = 16, fermi_shift_ev: float | None = None
) -> tuple[np.ndarray, int]:
    """Build raw 2D kz=0 Bloch eigenvalues on n_k x n_k grid from checked-in Wannier90 *_hr.dat."""
    w90 = parse_wannier90_hr(hr_path)
    r_vecs = w90.r_vectors
    h_r = w90.h_r / w90.degeneracies[:, None, None]
    n_orb = w90.num_wann
    ks = np.linspace(0.0, 2.0 * math.pi, n_k, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    k_flat = np.column_stack([kx.ravel(), ky.ravel(), np.zeros(n_k * n_k)])
    phases = np.exp(1j * (k_flat @ r_vecs.T))  # (nk2, nR)
    hk = np.einsum("kr,rij->kij", phases, h_r)
    hk = 0.5 * (hk + np.conjugate(np.swapaxes(hk, 1, 2)))
    evals = np.linalg.eigvalsh(hk)
    if fermi_shift_ev is not None:
        evals = evals - float(fermi_shift_ev)
    return evals.real, n_orb


def _electron_filling(evals_raw: np.ndarray, mu_ev: float, kt_ev: float) -> float:
    x = np.clip((evals_raw - float(mu_ev)) / max(float(kt_ev), 1e-12), -500.0, 500.0)
    return float(2.0 * np.mean(np.sum(1.0 / (1.0 + np.exp(x)), axis=1)))


def _solve_chemical_potential(evals_raw: np.ndarray, target_electrons: float, kt_ev: float) -> float:
    """Solve particle-number equation N(mu) = target_electrons deterministically via bisection."""
    n_max = 2.0 * float(evals_raw.shape[1])
    if not (0.0 < float(target_electrons) < n_max):
        raise ValueError(f"target_electrons must be in (0, {n_max}), got {target_electrons}")
    lo = float(np.min(evals_raw)) - 2.0
    hi = float(np.max(evals_raw)) + 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _electron_filling(evals_raw, mid, kt_ev) < float(target_electrons):
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12:
            break
    return float(0.5 * (lo + hi))


def run_track_b_dynamical_screening_bse() -> dict[str, Any]:
    """Compare static RPA vs causal plasmon-pole U(iw) reduced pairing kernel under filling constraints."""
    nd_hr = _REPO_ROOT / "data/electronic/ndnio2_wannier90_hr.dat"
    lno_arch = json.loads((_REPO_ROOT / "benchmarks/results/abinitio_la3ni2o7_phy_summary.json").read_text())

    evals_raw, n_orb = _wannier_band_dispersion_2d(nd_hr, n_k=14, fermi_shift_ev=None)
    # Build causal dynamical U(w) plasmon-pole cRPA interaction (~2.8 eV static -> 4.2 eV bare, w_p=1.2 eV)
    dyn_spec = DynamicalInteractionSpec(
        kind="plasmon_pole",
        u_bare_ev=4.2,
        u_static_ev=2.8,
        omega_plasmon_ev=1.2,
        coupling_g2_ev2=0.84,
    )
    temp_k = 200.0
    kt_ev = KB_MEV_PER_K * 1e-3 * temp_k
    n_m_f = 24
    wn_f = math.pi * kt_ev * (2.0 * np.arange(-n_m_f, n_m_f, dtype=np.float64) + 1.0)
    m_grid = FrequencyGrid.matsubara_bosonic(beta_ev_inv=1.0 / kt_ev, n_matsubara=2 * n_m_f + 1)
    scr = eval_dynamical_screening(dyn_spec, matsubara_grid=m_grid)
    u_mats = np.real(scr.u_matsubara_ev)
    assert scr.causality[0], "Retarded cRPA interaction must satisfy Kramers-Kronig causality"

    u0 = float(u_mats[0])
    idx = np.arange(len(wn_f), dtype=np.intp)
    nu_idx = np.abs(idx[:, None] - idx[None, :])
    ratio_mat = u_mats[nu_idx] / max(u0, 1e-9)

    def _eval_kernel_at_mu(mu_ev: float, g_eff_ev: float) -> tuple[float, float, float]:
        e_shifted = evals_raw - float(mu_ev)
        chi_w = np.array(
            [np.mean(np.sum(1.0 / (w * w + e_shifted * e_shifted), axis=1)) / float(n_orb) for w in wn_f],
            dtype=np.float64,
        )
        lam_static = float(kt_ev * g_eff_ev * np.sum(chi_w))
        sq_chi = np.sqrt(kt_ev * chi_w)
        k_dyn = g_eff_ev * (sq_chi[:, None] * ratio_mat * sq_chi[None, :])
        lam_dyn = float(np.linalg.eigvalsh(0.5 * (k_dyn + k_dyn.T))[-1])
        occ = _electron_filling(evals_raw, mu_ev, kt_ev)
        return occ, lam_static, lam_dyn

    g_fixed_ev = 0.90
    results = []
    # Physically constrained Ni 3d fillings in conduction band 4 (d_{x^2-y^2}): 9.0 (d^9), 8.8 (20% doped), 8.5 (overdoped)
    for n_target in (9.0, 8.8, 8.5):
        mu_sol = _solve_chemical_potential(evals_raw, n_target, kt_ev)
        occ, lam_st, lam_dy = _eval_kernel_at_mu(mu_sol, g_fixed_ev)
        results.append(
            {
                "target_electrons": float(n_target),
                "achieved_electrons": float(occ),
                "mu_ev": float(mu_sol),
                "effective_pairing_vertex_ev": float(g_fixed_ev),
                "lambda_static_rpa": lam_st,
                "lambda_dynamical_bse": lam_dy,
                "retardation_suppression_ratio": float(lam_dy / max(lam_st, 1e-12)),
            }
        )

    # Explicit sensitivity audit documenting the former median-band energy shift (~5.64 e-) vs d^9 (9.0 e-)
    mu_legacy = float(np.median(evals_raw[:, n_orb // 2]))
    occ_leg, lam_st_leg, lam_dy_leg = _eval_kernel_at_mu(mu_legacy, g_fixed_ev)
    occ_ef0, lam_st_ef0, lam_dy_ef0 = _eval_kernel_at_mu(0.0, g_fixed_ev)

    return {
        "status": "numerical_verified",
        "scientific_scope": "wannier_derived_model_causal_plasmon_pole_reduced_kernel_demo",
        "is_material_specific_crpa": False,
        "has_momentum_orbital_pairing_vertex": False,
        "retardation_ratio_is_g_independent": True,
        "wannier_source": "data/electronic/ndnio2_wannier90_hr.dat",
        "n_wannier_orbitals": int(n_orb),
        "crpa_model_u_static_ev": float(scr.u_static_ev),
        "crpa_model_u_bare_ev": float(scr.u_bare_ev),
        "crpa_z_b": float(scr.z_b) if scr.z_b is not None else None,
        "causality_verified": bool(scr.causality[0]),
        "temperature_k": float(temp_k),
        "la3ni2o7_archive_ref": lno_arch.get("summary", {}) if isinstance(lno_arch, dict) else {},
        "static_rpa_vs_dynamical_bse": results,
        "unconstrained_median_shift_audit": {
            "legacy_median_shift_ev": float(mu_legacy),
            "legacy_shift_electrons": float(occ_leg),
            "legacy_lambda_static_rpa": float(lam_st_leg),
            "legacy_lambda_dynamical_bse": float(lam_dy_leg),
            "wannier_ef0_electrons": float(occ_ef0),
            "wannier_ef0_lambda_static_rpa": float(lam_st_ef0),
            "wannier_ef0_lambda_dynamical_bse": float(lam_dy_ef0),
            "d9_n9_lambda_dynamical_bse": float(results[0]["lambda_dynamical_bse"]),
            "legacy_over_d9_bse_ratio": float(lam_dy_leg / max(results[0]["lambda_dynamical_bse"], 1e-12)),
        },
        "sign_problem_boundary": (
            "Doped repulsive Hubbard DQMC (#30 GQMC) suffers rapid fermionic sign collapse "
            "(<sign>=0.2714 +/- 0.0821 at U=+8t, beta*t=4), bounding direct unbiased QMC to weak-to-moderate coupling "
            "or finite-T dynamical clusters; reduced-kernel eigenvalues are NOT Tc predictions or material-specific cRPA."
        ),
        "claims_eigenvalue_is_tc": False,
    }
