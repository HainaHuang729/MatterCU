"""Wave 2 S2 (#11) closure analysis, parameter-difference propagation, and provenance summary builder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from mattercu.electronic.abinitio_params import (
    AbInitioCacheManifest,
    audit_ndnio2_chpc_archive,
    get_atomic_edge_reference,
)
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.matrix_free_fock import MatrixFreeKrylovRIXSSolver

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "benchmarks" / "results" / "abinitio_s2_closure_summary.json"


def _top_dd_peaks(eloss: np.ndarray, spectrum: np.ndarray, *, min_e: float = 0.25, n_top: int = 3) -> list[dict[str, float]]:
    mask = eloss >= min_e
    e_sub = eloss[mask]
    s_sub = spectrum[mask]
    peaks: list[dict[str, float]] = []
    for i in range(1, len(s_sub) - 1):
        if s_sub[i] > s_sub[i - 1] and s_sub[i] >= s_sub[i + 1] and s_sub[i] > 0.02 * float(np.max(s_sub)):
            peaks.append({"energy_ev": float(e_sub[i]), "intensity": float(s_sub[i])})
    peaks.sort(key=lambda r: r["intensity"], reverse=True)
    return peaks[:n_top]


def compute_parameter_propagation(raw: dict[str, Any]) -> dict[str, Any]:
    """Propagate real DFT/Wannier/hp.x parameter differences into RIXS spectra without tuning."""
    cu_ref = get_atomic_edge_reference("Cu_L3")
    ni_ref = get_atomic_edge_reference("Ni_L3")

    el_cu = np.linspace(0.0, 3.2, 641)
    om_cu = np.array([cu_ref.atomic_edge_energy_ev], dtype=np.float64)
    eps_in_cu = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    eps_out_cu = np.array([0.0, 1.0, 0.0], dtype=np.complex128)

    cf_src = np.asarray(raw["srcuo2"]["wannier_5wf"]["cf_hole_diag_ev"], dtype=np.float64)
    cf_slco_mat = (
        np.asarray(raw["slco_x025"]["wannier_20wf"]["cf_hole_matrix_real_ev"], dtype=np.float64)
        + 1j * np.asarray(raw["slco_x025"]["wannier_20wf"]["cf_hole_matrix_imag_ev"], dtype=np.float64)
    )
    cf_slco_diag = np.asarray(raw["slco_x025"]["wannier_20wf"]["cf_hole_diag_ev"], dtype=np.float64)

    m_src = NiOClusterRIXSModel(
        model_type="atomic_3d9",
        crystal_field_ev=cf_src,
        zeta_3d_ev=cu_ref.zeta_3d_ev,
        zeta_2p_ev=cu_ref.zeta_2p_ev,
        edge_energy_ev=cu_ref.atomic_edge_energy_ev,
        gamma_ev=cu_ref.core_hole_gamma_ev,
        data_category="dft_computed",
        parameter_source="ab_initio",
    )
    m_slco_diag = NiOClusterRIXSModel(
        model_type="atomic_3d9",
        crystal_field_ev=cf_slco_diag,
        zeta_3d_ev=cu_ref.zeta_3d_ev,
        zeta_2p_ev=cu_ref.zeta_2p_ev,
        edge_energy_ev=cu_ref.atomic_edge_energy_ev,
        gamma_ev=cu_ref.core_hole_gamma_ev,
        data_category="dft_computed",
        parameter_source="ab_initio",
    )
    m_slco_full = NiOClusterRIXSModel(
        model_type="atomic_3d9",
        crystal_field_ev=cf_slco_mat,
        zeta_3d_ev=cu_ref.zeta_3d_ev,
        zeta_2p_ev=cu_ref.zeta_2p_ev,
        edge_energy_ev=cu_ref.atomic_edge_energy_ev,
        gamma_ev=cu_ref.core_hole_gamma_ev,
        data_category="dft_computed",
        parameter_source="ab_initio",
    )

    s_src = m_src.compute_rixs_2d(om_cu, el_cu, eps_in_cu, eps_out_cu, intrinsic_fwhm_ev=0.04)[0]
    s_slco_diag = m_slco_diag.compute_rixs_2d(om_cu, el_cu, eps_in_cu, eps_out_cu, intrinsic_fwhm_ev=0.04)[0]
    s_slco_full = m_slco_full.compute_rixs_2d(om_cu, el_cu, eps_in_cu, eps_out_cu, intrinsic_fwhm_ev=0.04)[0]

    # The staged archive has the high-U SCF convergence note. The original hp.x number is in §21.1.
    hp_source = DEFAULT_OUT.with_name("abinitio_la3ni2o7_phy_summary.json")
    hp_result = json.loads(hp_source.read_text(encoding="utf-8"))["hp_x"]
    cf_lno_10 = np.asarray(raw["la3ni2o7"]["wannier_10wf"]["cf_hole_diag_ev"], dtype=np.float64)
    el_ni = np.linspace(0.0, 3.0, 301)
    om_ni = np.array([ni_ref.atomic_edge_energy_ev], dtype=np.float64)
    eps_in_ni = np.array([0.342, 0.0, 0.940], dtype=np.complex128)
    eps_out_ni = [np.array([0.0, 1.0, 0.0], dtype=np.complex128), np.array([0.866, 0.0, 0.500], dtype=np.complex128)]

    hf_scale = 0.75
    core_monopole_ratio = 1.15
    delta_ct_ev = 2.5
    v_pd_ev = [1.2, 0.7, 0.7, 1.5, 0.7]
    lno_variants: dict[str, Any] = {}
    for label, u_dd, origin in [
        ("U_4p0_pbe_u", 4.0, "PBE+U magnetic-run input"),
        ("U_6p0_ref", 6.0, "sensitivity reference"),
        ("U_9p47_hp_lr", hp_result["u_ev"], hp_result["origin"]),
    ]:
        mod = NiOClusterRIXSModel(
            model_type="nio6_3d8_ct",
            crystal_field_ev=cf_lno_10,
            zeta_3d_ev=ni_ref.zeta_3d_ev,
            zeta_2p_ev=ni_ref.zeta_2p_ev,
            edge_energy_ev=ni_ref.atomic_edge_energy_ev,
            gamma_ev=ni_ref.core_hole_gamma_ev,
            F0_dd_ev=u_dd,
            F2_dd_ev=hf_scale * ni_ref.F2_dd_hf_ev,
            F4_dd_ev=hf_scale * ni_ref.F4_dd_hf_ev,
            F0_dp_ev=core_monopole_ratio * u_dd,
            F2_dp_ev=hf_scale * ni_ref.F2_dp_hf_ev,
            G1_dp_ev=hf_scale * ni_ref.G1_dp_hf_ev,
            G3_dp_ev=hf_scale * ni_ref.G3_dp_hf_ev,
            delta_ct_ev=delta_ct_ev,
            v_pd_ev=v_pd_ev,
            data_category="dft_computed",
            parameter_source="ab_initio",
        )
        mf = MatrixFreeKrylovRIXSSolver.from_cluster_model(mod, max_krylov_steps=192)
        s_ed = mod.compute_rixs_2d(om_ni, el_ni, eps_in_ni, eps_out_ni, intrinsic_fwhm_ev=0.06)[0]
        s_mf = mf.compute_rixs_2d(om_ni, el_ni, eps_in_ni, eps_out_ni, intrinsic_fwhm_ev=0.06)[0]
        lno_variants[label] = {
            "U_dd_ev": u_dd,
            "U_dd_origin": origin,
            "slater_multipole_note": "0.75*Cowan_HF fallback (explicit blocker: RESPACK/cRPA unavailable on phy-gpus)",
            "gs_character": mod.ground_state_character(),
            "top_dd_peaks": _top_dd_peaks(el_ni, s_ed),
            "krylov_vs_ed_max_diff": float(np.max(np.abs(s_ed - s_mf))),
        }
    lno_variants["U_9p47_hp_lr"].update(
        source_file=str(hp_source.relative_to(ROOT)),
        source_sha256=AbInitioCacheManifest.hash_file(hp_source),
    )

    p_src = _top_dd_peaks(el_cu, s_src)
    p_slco_diag = _top_dd_peaks(el_cu, s_slco_diag)
    p_slco_full = _top_dd_peaks(el_cu, s_slco_full)

    return {
        "cuprate_srcuo2_vs_slco_x025": {
            "srcuo2_5wf_peaks": p_src,
            "slco_20wf_diag_peaks": p_slco_diag,
            "slco_20wf_full_matrix_peaks": p_slco_full,
            "dominant_peak_shift_slco_minus_srcuo2_mev": float(
                (p_slco_full[0]["energy_ev"] - p_src[0]["energy_ev"]) * 1000.0
            ) if p_src and p_slco_full else None,
            "offdiagonal_cf_max_spectrum_diff": float(np.max(np.abs(s_slco_full - s_slco_diag))),
            "offdiagonal_cf_evals_diff_mev": [
                float(x * 1000.0) for x in (m_slco_full.evals_init_ev - m_slco_diag.evals_init_ev)
            ],
        },
        "nickelate_model_assumptions": {
            "slater_multipole_reduction_vs_cowan_hf": hf_scale,
            "F0_dp_over_U_dd": core_monopole_ratio,
            "delta_ct_ev": delta_ct_ev,
            "v_pd_ev": v_pd_ev,
        },
        "nickelate_la3ni2o7_u_sensitivity": lno_variants,
    }


def build_summary(raw_path: Path, out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    nd_path = DEFAULT_OUT.with_name("abinitio_ndnio2_chpc_summary.json")
    nd_audit = audit_ndnio2_chpc_archive(nd_path)
    nd_audit["source_file"] = str(nd_path.relative_to(ROOT))
    prop = compute_parameter_propagation(raw)

    summary = {
        "data_category": "dft_computed",
        "stage": "Wave 2 S2 (#11) First-Principles Parameter Closure",
        "cluster": raw["cluster"],
        "software": raw["software"],
        "raw_archive_sha256": AbInitioCacheManifest.hash_file(raw_path),
        "pseudopotentials_sha256": raw["pseudopotentials_sha256"],
        "ndnio2_chpc_audit": nd_audit,
        "srcuo2": raw["srcuo2"],
        "slco_x025": raw["slco_x025"],
        "la3ni2o7": raw["la3ni2o7"],
        "parameter_propagation": prop,
        "external_tool_blockers": [
            {
                "tool": "RESPACK / qe-crpa",
                "impact": "Independent screened cRPA Slater multipole integrals (F0, F2, F4, F0_dp, F2_dp, G1_dp, G3_dp) and U(omega) cannot be executed on phy-gpus; Cowan 0.75*HF fallback remains flagged whenever cRPA JSON is absent.",
            },
            {
                "tool": "TB2J / phonopy on phy-gpus",
                "impact": "Not installed in phy-gpus conda environment (available on CUHK CHPC behind interactive Duo 2FA); magnetic exchange in this S2 archive uses direct PBE+U total-energy differences (FM vs AFM) and phonons use QE DFPT ph.x/dynmat.x + finite-displacement pw.x forces.",
            },
            {
                "tool": "CUHK CHPC (NdNiO2 re-runs)",
                "impact": "Interactive Duo 2FA blocks unattended CHPC k-mesh/ecut/U-scan/4f re-runs.",
            },
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = build_summary(args.raw_json, args.out)
    print(f"Wrote {args.out}")
    cu_shift = summary["parameter_propagation"]["cuprate_srcuo2_vs_slco_x025"]["dominant_peak_shift_slco_minus_srcuo2_mev"]
    print(f"  Cuprate peak shift (SLCO x=0.25 vs SrCuO2): {cu_shift:.2f} meV")


if __name__ == "__main__":
    main()
