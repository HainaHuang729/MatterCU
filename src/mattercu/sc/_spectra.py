"""FP1 harmonic spin waves and dipole spectra on a common, declared instrument geometry."""

from __future__ import annotations

import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d

from mattercu.sc._inputs import LA, ND, S2, S4, S8, SR, group, missing, model_key

INS_EI_MEV = 500.0
FWHM_EV = 0.06
LOSS_STEP_EV = 0.005


def spin_spectrum(row, exchange, bilayer_separation):
    from mattercu.hamiltonian.spin import SpinHamiltonian
    from mattercu.spectroscopy.kpath import KPath, square_2d_path
    from mattercu.spectroscopy.lswt import LSWTSolver

    key = model_key(row)
    j1 = exchange["mag_j1_mev"]
    spins = None
    if key == "fe":
        from mattercu.discovery._native import _reference_exchange

        ham = _reference_exchange("corundum", j1.value, 0.0).base_hamiltonian
        spins = np.outer([1, -1, -1, 1], [0, 0, 2.5])
        path = KPath.from_points(
            [("Γ", (0, 0, 0)), ("X", (0.5, 0, 0)), ("Z", (0, 0, 0.5)), ("Γ", (0, 0, 0))],
            n_per_segment=24,
            reciprocal_lattice=ham.material.reciprocal_lattice,
        )
        q = path.q_rlu
        frame = "Γ–X–Z–Γ in R primitive r.l.u., four Fe sublattices (+--+)"
    else:
        if key == "bilayer":
            ham = SpinHamiltonian.bilayer_heisenberg(
                J_parallel=j1.value, J_perp=exchange["mag_j_perp_mev"].value, d_perp=bilayer_separation
            )
        elif "mag_j2_mev" in exchange:
            ham = SpinHamiltonian.heisenberg_square(J1=j1.value, J2=exchange["mag_j2_mev"].value)
        else:
            # Explicit NN-only projection of the archived energy mapping.
            ham = SpinHamiltonian.heisenberg_square(J1=j1.value)
        path = square_2d_path(24, supercell_matrix=ham.material.metadata["supercell_matrix"])
        q = square_2d_path(24).q_rlu
        frame = "Γ–X–M–Γ in structural r.l.u., S=1/2, only specified exchange shells retained"
        if key == "bilayer":
            frame += f", d_perp={bilayer_separation:.8f} Å"
    result = LSWTSolver(ham, ground_state_sublattices=spins).solve(path)
    energies = result.energies_mev
    ix = np.argmin(np.linalg.norm(q - [0.5, 0, 0], axis=1))
    ezb = energies[ix].max()
    weights = np.sum(np.where((energies > 0) & (energies <= 500), result.s_trace, 0), axis=1)
    distance = path.distance
    mean = trapezoid(weights, x=distance) / distance[-1]
    values = dict(mag_zb_magnon_mev=ezb, mag_bandwidth_mev=np.ptp(energies))
    if mean > 0:
        values["mag_lswt_norm_sqw_weight"] = weights[ix] / mean
    if ezb <= INS_EI_MEV:
        values["spec_ins_zb_kinematic_ratio"] = np.sqrt(1 - ezb / INS_EI_MEV)
    readings = group(
        values,
        f"LSWTSolver.solve, {frame}, comparison E_i={INS_EI_MEV:g} meV",
        "LSWT_harmonic_1/S",
        j1.source,
        numerical="24 q samples per segment. Arc-length mean of positive poles up to 500 meV.",
        parameter=" ".join(filter(None, (j1.method, j1.parameter))),
        physical=" ".join(
            filter(
                None,
                ("0 K harmonic expansion without damping or higher-order spin fluctuations.", j1.physical),
            )
        ),
    )
    if ezb > INS_EI_MEV:
        readings["spec_ins_zb_kinematic_ratio"] = missing(
            "zone-boundary loss exceeds the comparison incident neutron energy", "not_applicable", j1.source
        )
    return readings, dict(lswt_q_rlu=q, lswt_energies_mev=energies, lswt_s_trace=result.s_trace)


def cluster_parameters(row, inputs):
    from mattercu.electronic.abinitio_params import get_atomic_edge_reference

    key = model_key(row)
    ref = get_atomic_edge_reference("Cu_L3" if row.material_family == "cuprate" else "Ni_L3")
    assumptions = inputs.report(S2)["parameter_propagation"]["nickelate_model_assumptions"]
    multipole_scale = assumptions["slater_multipole_reduction_vs_cowan_hf"]
    delta = assumptions["delta_ct_ev"]
    vpd = np.asarray(assumptions["v_pd_ev"])
    source = inputs.source(S2)
    if key == "lco":
        from mattercu.rixs.literature_library import DEFAULT_LITERATURE_ENTRIES

        p = DEFAULT_LITERATURE_ENTRIES["braicovich2010_la2cuo4_l3"].parameters
        u = p["U_dd_ev"]["value"]
        cf = p["crystal_field_hole_diag_ev"]["value"]
        delta, vpd = 3.0, 1.55
        source += (
            ", mattercu/rixs/literature_library.py (Braicovich Cu L3 prior), "
            "mattercu/platform/materials_discovery.py (La2CuO4 CT offset and hybridization)"
        )
    elif key == "nd":
        report = inputs.report(ND)
        u = report["qe_afm_vs_fm"]["hubbard_u_ni3d_ev"]
        cf = report["nm_5wf_crystal_field_and_edrixs"]["cf_hole_diag_ev"]
        source += ", " + inputs.source(ND) + ", " + S8 + ". Assumed U=5 eV, d-only CF with assumed ligands."
    elif key == "bilayer":
        report = inputs.report(LA)
        u = report["hp_x"]["u_ev"]
        cf = report["wannier_31wf"]["bare_cf_hole_diag_ev"]
        vpd = report["wannier_31wf"]["t_dL_intra_ev"]
        source += ", " + inputs.source(LA) + ", " + S8 + ". Single-site d8 reduction of 31-WF bilayer."
    elif key in ("sr", "strain", "slco"):
        if key == "slco":
            report = inputs.report(S2)["slco_x025"]
            u = report["hp_x"]["u_cu3d_ev"]
            dp = report["wannier_44wf"]
            vpd = vpd / vpd.max() * dp["max_v_pd_ev"]
            source += ", " + S8
        else:
            report = inputs.report(SR)
            u = report["hp_x"]["u_ev"]
            pd = report["wannier_11wf"]
            vpd = np.abs(
                [
                    pd[k]
                    for k in (
                        "t_dz2_ox_px_ev",
                        "t_dxz_ox_pz_ev",
                        "t_dxz_ox_pz_ev",
                        "t_dx2y2_ox_px_ev",
                        "t_dxy_ox_py_ev",
                    )
                ]
            )
            dp = inputs.report(S2)["srcuo2"]["wannier_11wf"]
            source += ", " + inputs.source(SR) + ", " + S4
        stretch = 1 + row.epitaxial_strain_pct / 100
        cf = (
            np.array(dp["cf_hole_matrix_real_ev"]) + 1j * np.array(dp["cf_hole_matrix_imag_ev"])
        ) / stretch**5
        vpd = vpd / stretch**3.5
        if key == "strain":
            source += ", " + S8 + " (CF r^-5, pd r^-3.5)"
    else:
        raise ValueError("no bundled local Cu/Ni cluster parameterization for this condition")
    params = dict(
        model_type="nio6_3d8_ct" if key == "bilayer" else "nio6_3d9_ct",
        crystal_field_ev=cf,
        v_pd_ev=vpd,
        delta_ct_ev=delta,
        F0_dd_ev=u,
        F0_dp_ev=assumptions["F0_dp_over_U_dd"] * u,
        F2_dd_ev=multipole_scale * ref.F2_dd_hf_ev,
        F4_dd_ev=multipole_scale * ref.F4_dd_hf_ev,
        F2_dp_ev=multipole_scale * ref.F2_dp_hf_ev,
        G1_dp_ev=multipole_scale * ref.G1_dp_hf_ev,
        G3_dp_ev=multipole_scale * ref.G3_dp_hf_ev,
        zeta_3d_ev=ref.zeta_3d_ev,
        zeta_2p_ev=ref.zeta_2p_ev,
        edge_energy_ev=ref.atomic_edge_energy_ev,
        gamma_ev=ref.core_hole_gamma_ev,
        zeeman_splitting_ev=0.0,
        parameter_source="FP1 reference-cell cluster",
        data_category="unverified_prediction",
    )
    return params, source


def cluster_scalars(params, source):
    metadata = dict(
        model=params["model_type"],
        source=source + ", mattercu/electronic/abinitio_params.py (atomic edge reference)",
        parameter="S4 effective monopoles and element-specific 0.75 × Cowan multipoles.",
        physical="Model interactions in the specified active cluster.",
    )
    return group(
        {"corr_u_dd_ev": params["F0_dd_ev"], "corr_delta_ct_ev": params["delta_ct_ev"]},
        "Read the effective cluster monopole and charge-transfer offset",
        origin="reused_archived",
        **metadata,
    ) | group(
        {"corr_jh_ev": (params["F2_dd_ev"] + params["F4_dd_ev"]) / 14},
        "Hund exchange J_H=(F²+F⁴)/14 from reduced Cowan integrals",
        **metadata,
    )


def _pole_weights(cluster, geometry, ground):
    # Equal population within the degenerate ground manifold removes arbitrary ED eigenvector choices.
    energy = cluster.evals_init_ev
    # Combine degenerate final levels before peak picking, to 1e-10 eV.
    poles, indices = np.unique(np.round(energy, 10), return_inverse=True)
    polarizations = []
    for incoming in ("pi", "sigma"):
        weight = np.zeros_like(energy)
        for outgoing in ("pi", "sigma"):
            amp = cluster.kramers_heisenberg_operator(
                cluster.edge_energy_ev,
                geometry.polarization_in(incoming),
                geometry.polarization_out(outgoing),
            )
            # Form |A|² directly. Complex abs followed by squaring can take alignment-dependent
            # hypot paths, changing the final bits of the archived pole weights between processes.
            channels = amp[:, ground]
            weight += np.mean(channels.real**2 + channels.imag**2, axis=1)
        polarizations.append(np.bincount(indices, weights=weight, minlength=len(poles)))
    return poles, *polarizations


def cluster_spectrum(params, source):
    from mattercu.contracts.geometry import RIXSGeometry
    from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel

    cluster = NiOClusterRIXSModel(**params)
    geom = RIXSGeometry(cluster.edge_energy_ev, two_theta_deg=130.0, theta_deg=20.0)
    ground = cluster.evals_init_ev < 1e-8
    poles, pi, sigma = _pole_weights(cluster, geom, ground)
    dd = (poles >= 0.15) & (poles < 3)
    ct = (poles >= 3) & (poles <= 8)
    wdd, wct = pi[dd].sum(), pi[ct].sum()
    total = wdd + wct
    char = cluster.ground_state_character()
    values = {"corr_ligand_hole_nl": char["n_ligand_holes"], "corr_metal_dhole_nd": char["n_d_holes"]}
    if total > 0:
        if wdd <= wct:
            dd_frac = wdd / total
            ct_frac = 1.0 - dd_frac
        else:
            ct_frac = wct / total
            dd_frac = 1.0 - ct_frac
        values.update(rixs_dd_weight_frac=dd_frac, rixs_ct_weight_frac=ct_frac)
    if wdd > 0:
        values.update(
            rixs_dd_peak_ev=poles[dd][np.argmax(pi[dd])], rixs_dd_first_moment_ev=poles[dd] @ pi[dd] / wdd
        )
    if wct > 0:
        values["rixs_ct_onset_ev"] = poles[ct][pi[ct] >= 0.05 * pi[ct].max()][0]
    ws = sigma[dd].sum()
    if wdd + ws > 0:
        values["rixs_pol_dichroism_ratio"] = (wdd - ws) / (wdd + ws)
    # Uniform bin mass is convenient for convolution. All scalar RIXS windows above use the poles.
    omega = np.arange(1601) * LOSS_STEP_EV
    edges = np.append(omega - LOSS_STEP_EV / 2, omega[-1] + LOSS_STEP_EV / 2)
    pi_hist, sigma_hist = (np.histogram(poles, bins=edges, weights=w)[0] for w in (pi, sigma))
    broadened = gaussian_filter1d(pi_hist, FWHM_EV / (np.sqrt(8 * np.log(2)) * LOSS_STEP_EV), mode="constant")
    x = np.linspace(-2, 10, 1201)
    xas = cluster.compute_xas(cluster.edge_energy_ev + x, geom.polarization_in("pi"), temperature_k=0)
    area = trapezoid(xas, x=x)
    if area > 0:
        satellite = x >= 3
        values.update(
            spec_xas_l3_centroid_ev=trapezoid(x * xas, x=x) / area,
            spec_xas_satellite_frac=trapezoid(xas[satellite], x=x[satellite]) / area,
        )
    readings = group(
        values,
        f"Local ED and L3 KH at {cluster.edge_energy_ev:g} eV, 0 K, 20° incidence / 130° scattering, "
        "sum of outgoing pi and sigma, intrinsic pole windows. Pi XAS relative to the model L3 edge.",
        params["model_type"],
        source,
        numerical="Degenerate poles grouped at 1e-10 eV. XAS grid 0.01 eV.",
        parameter="Effective CT offset, symmetry-adapted ligands, 0.75 × Cowan multipoles.",
        physical="Local cluster without an itinerant continuum. Gaussian instrument FWHM 0.06 eV is applied only to the exported binned spectrum.",
    )
    arrays = dict(
        omega_ev=omega,
        rixs_pi_intrinsic=pi_hist,
        rixs_sigma_intrinsic=sigma_hist,
        rixs_pi_broadened=broadened,
        rixs_pole_loss_ev=poles,
        rixs_pi_pole_weight=pi,
        rixs_sigma_pole_weight=sigma,
        instrument_fwhm_ev=FWHM_EV,
        edge_energy_ev=cluster.edge_energy_ev,
        xas_relative_ev=x,
        xas_pi=xas,
    )
    return readings, arrays
