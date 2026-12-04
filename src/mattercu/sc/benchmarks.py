"""FP1 gates with independent references, explicit tolerances and model-discrepancy budgets."""

from __future__ import annotations

from math import comb

import numpy as np

from mattercu.contracts.sc import BenchmarkComparisonRecord
from mattercu.sc._inputs import HR, ND, NI2O11, SR, wannier_diagonal
from mattercu.sc.dataset import pilot_condition_dataset
from mattercu.sc.factory import FingerprintFactory


def _budget(numerical, parameter, model, sample):
    return dict(
        numerical_discretization=numerical,
        parameter=parameter,
        physical_model=model,
        experimental_sample=sample,
    )


def _score(
    uid,
    domain,
    system,
    method,
    reference_method,
    source,
    observed,
    expected,
    metric,
    tolerance,
    budget,
    caveats,
):
    if observed.keys() != expected.keys() or not expected:
        raise ValueError("Benchmark coordinates must match")
    residual = max(abs(observed[k] - expected[k]) for k in expected)
    return BenchmarkComparisonRecord(
        uid,
        domain,
        system,
        method,
        reference_method,
        source,
        {k: float(v) for k, v in observed.items()},
        {k: float(v) for k, v in expected.items()},
        metric,
        float(residual),
        tolerance,
        "passed" if residual <= tolerance else "failed",
        budget,
        tuple(caveats),
    )


def _structure(factory, rows):
    from scipy.spatial.transform import Rotation
    from mattercu.structure.crystal import Material

    rng = np.random.default_rng(19)
    rotation = Rotation.from_rotvec([0.37, -0.81, 1.19]).as_matrix()
    features = [s.feature_id for s in factory.registry.values() if s.category == "crystal_structure"]
    errors = {}
    statuses_match = True
    for row in rows:
        if row.condition_id not in (
            "srcuo2_parent_0gpa",
            "ndnio2_parent_0gpa",
            "la2cuo4_parent_0gpa",
            "la3ni2o7_amam_0gpa",
            "la3ni2o7_fmmm_i4mmm_20gpa",
        ):
            continue
        cell = factory.load_structure(row)
        base = factory.compute_condition(row, features, "L0", material=cell)
        if not any(r.value is not None for r in base):
            raise ValueError(f"Unresolved reference geometry for {row.condition_id}")
        supercell = cell.make_supercell((2, 2, 1))
        for name, m, rot, permute in (
            ("supercell", supercell, False, False),
            ("SO3", cell, True, False),
            ("permutation", cell, False, True),
            ("combined", supercell, True, True),
        ):
            sites = list(m.sites)
            if permute:
                rng.shuffle(sites)
            transformed = Material(m.lattice @ rotation if rot else m.lattice, sites, m.name, m.metadata)
            trial = factory.compute_condition(row, features, "L0", material=transformed)
            diffs = []
            for a, b in zip(base, trial, strict=True):
                statuses_match &= (a.feature_id, a.applicability_status) == (
                    b.feature_id,
                    b.applicability_status,
                )
                if a.value is not None and b.value is not None:
                    diffs.append(abs(a.value - b.value))
            errors[row.condition_id + "/" + name] = max(diffs)
    errors["applicability_mismatches_present"] = float(not statuses_match)
    return _score(
        "structure_invariance_gate",
        "structure",
        "SrCuO2, La2CuO4, NdNiO2, La3Ni2O7 (two settings)",
        "Periodic local-environment factory",
        "Untransformed CIF descriptors",
        "data/structures: SrCuO2, La2CuO4, NdNiO2, La3Ni2O7 and La3Ni2O7_I4mmm_prim",
        errors,
        dict.fromkeys(errors, 0.0),
        "maximum absolute change in native descriptor units",
        1e-10,
        _budget(
            "Double precision, 2×2×1 expansion, SO(3) rotation and shuffled sites.",
            "Fixed CIF fractional coordinates.",
            "Declared basal setting and coordination shells.",
            "Differences between the ideal cell and the specimen are outside this test.",
        ),
        ("The incomplete ambient bilayer ligand inventory retains its missing statuses.",),
    )


def _electronic(factory):
    inputs = factory.inputs
    t1, cf = wannier_diagonal(inputs.wannier)
    chpc = inputs.report(ND)["nm_5wf_crystal_field_and_edrixs"]
    # Align only the energy origin and orbital labels. Preserve signs and full printed precision.
    observed = {"t1_dx2-y2": t1, **cf}
    expected = {
        "t1_dx2-y2": chpc["t1_nn_dx2y2_ev"],
        **dict(zip(chpc["orbital_order"], chpc["cf_hole_diag_ev"], strict=True)),
    }
    return _score(
        "electronic_wannier_ndnio2_gate",
        "electronic",
        "NdNiO2",
        "parse_wannier90_hr, signed axial shell and H_x2-y2 minus each onsite",
        "CHPC nonmagnetic QE/Wannier90 five-WF summary",
        inputs.source(HR, ND),
        observed,
        expected,
        "maximum absolute hopping or crystal-field difference in eV",
        1e-5,
        _budget(
            "Text precision and H(R) Hermiticity.",
            "The compact Botana–Norman benchmark and CHPC Wannier gauge/window have different coefficients.",
            "Nonmagnetic PBE downfolding. The separate magnetic PBE+U run assumes U=5 eV.",
            "Parent structural cell. Film doping and epitaxial relaxation are uncalibrated.",
        ),
        (
            "CHPC uses PBE pseudopotentials. Nd 4f core/valence treatment and PAW/USPP sensitivity remain open.",
            "The checked-in H(R) header identifies an independent tight-binding benchmark.",
        ),
    )


def _electronic_same_input(factory):
    """Localize a cross-archive discrepancy by checking the same input in real and reciprocal space."""
    inputs = factory.inputs
    ham = inputs.wannier
    grid = np.indices((8, 8, 1)).reshape(3, -1).T / [8, 8, 1]
    diagonal = np.diagonal(ham.bloch_hamiltonian(grid), axis1=1, axis2=2).real
    active = ham.orbital_labels.index("dx2-y2")
    onsite = diagonal.mean(axis=0)
    observed = dict(zip(ham.orbital_labels, onsite[active] - onsite))
    observed["t1_dx2-y2"] = np.mean(np.cos(2 * np.pi * grid[:, 0]) * diagonal[:, active])

    # Independently read the diagonal rows of the pinned, unit-degeneracy nine-R fixture.
    rows = np.loadtxt(inputs.path(HR), skiprows=4)
    onsite_rows = rows[(rows[:, :3] == 0).all(axis=1) & (rows[:, 3] == rows[:, 4])]
    levels = onsite_rows[np.argsort(onsite_rows[:, 3]), 5]
    expected = dict(zip(ham.orbital_labels, levels[active] - levels))
    nn = (rows[:, :3] == [1, 0, 0]).all(axis=1) & (rows[:, 3:5] == active + 1).all(axis=1)
    expected["t1_dx2-y2"] = rows[nn, 5].item()
    return _score(
        "electronic_wannier_same_input_control",
        "electronic",
        "NdNiO2 compact five-band benchmark",
        "Inverse Fourier moments of the live Wannier90 Bloch Hamiltonian",
        "Independent tabulated H(R) rows",
        inputs.source(HR),
        observed,
        expected,
        "maximum onsite or hopping difference in eV",
        1e-5,
        _budget(
            "8×8 Fourier grid resolves all nine R translations.",
            "Identical compact-model coefficients.",
            "Truncated five-band model.",
            "No experimental target.",
        ),
        (
            "This control isolates same-input arithmetic from the comparison with the independent CHPC archive.",
        ),
    )


def _magnetic():
    from mattercu.hamiltonian.spin import SpinHamiltonian
    from mattercu.spectroscopy.kpath import square_2d_path
    from mattercu.spectroscopy.lswt import LSWTSolver

    q = square_2d_path(25).q_rlu
    ix = np.argmin(np.linalg.norm(q - [0.5, 0, 0], axis=1))
    gamma = 0.5 * np.cos(2 * np.pi * q[:, :2]).sum(axis=1)
    obs, ref = {}, {}
    for name, j, jp in (("square", 138.0, 0.0), ("bilayer", 4.0, 64.0)):
        s = 0.5
        if jp:
            ham = SpinHamiltonian.bilayer_heisenberg(J_parallel=j, J_perp=jp, d_perp=3.87, spin=s)
        else:
            ham = SpinHamiltonian.heisenberg_square(J1=j, spin=s)
        path = square_2d_path(25, supercell_matrix=ham.material.metadata["supercell_matrix"])
        simulated = LSWTSolver(ham).solve(path).energies_mev
        branches = [
            s * np.sqrt(np.maximum((4 * j + jp) ** 2 - (4 * j * gamma + sign * jp) ** 2, 0))
            for sign in (-1, 1)
        ]
        exact = np.sort(np.column_stack(branches), axis=1)
        if jp:
            exact = np.repeat(exact, 2, axis=1)
        for values, energies in ((obs, simulated), (ref, exact)):
            values[name + "_X_meV"] = energies[ix].max()
            values[name + "_bandwidth_meV"] = np.ptp(energies)
        obs[name + "_dispersion_residual_meV"] = np.max(abs(simulated - exact))
        ref[name + "_dispersion_residual_meV"] = 0.0
    return _score(
        "magnetic_lswt_analytical_gate",
        "magnetic",
        "Square and bilayer Heisenberg AFM, S=1/2",
        "LSWTSolver Colpa modes along Γ–X–M–Γ",
        "Harmonic acoustic/optical closed forms",
        "Square J1=138 meV. Bilayer J=4 meV, J_perp=64 meV, d_perp=3.87 Å (tests/test_lswt.py).",
        obs,
        ref,
        "maximum absolute branch, X or bandwidth error in meV",
        1e-9,
        _budget(
            "Double-precision eigensolver and Goldstone-mode treatment.",
            "Identical exchange and spin length.",
            "Bilinear harmonic 1/S expansion only.",
            "La2CuO4 INS resolution and sample conditions are independent.",
        ),
        (
            "La2CuO4 experimental neutron dispersion has ring/cyclic exchange and quantum Z_c renormalization. "
            "Solver parity at 2J1 does not measure the experimental neutron gap.",
        ),
    )


def _dominant_dd(cluster):
    e = cluster.evals_init_ev
    amp = cluster.kramers_heisenberg_operator(cluster.edge_energy_ev, (1, 0, 0), (0, 1, 0))
    weights = np.mean(abs(amp[:, e < 1e-8]) ** 2, axis=1)
    select = (e >= 0.15) & (e < 3.0)
    levels, indices = np.unique(np.round(e[select], 10), return_inverse=True)
    return float(levels[np.argmax(np.bincount(indices, weights=weights[select]))])


def _many_body(factory, row):
    from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
    from mattercu.sc._spectra import cluster_parameters

    inputs = factory.inputs
    params, source = cluster_parameters(row, inputs)
    archive = inputs.report(SR)
    reference = archive["edrixs_5wf_3d9"]
    # EDRIXS used the five d-only Wanniers. In this matched limit the ligand sector
    # is exactly decoupled. The eleven-WF interacting dp calculation is a second model.
    ionic = NiOClusterRIXSModel(
        **(params | dict(crystal_field_ev=archive["wannier_5wf"]["cf_hole_diag_ev"], v_pd_ev=0.0))
    )
    dp = NiOClusterRIXSModel(**params)
    ionic_peak, dp_peak = _dominant_dd(ionic), _dominant_dd(dp)
    observed = {"dominant_dd_eV": ionic_peak}
    expected = {"dominant_dd_eV": reference["dominant_inelastic_peak_ev"]}
    levels = reference["eigenvalues_initial_ev"]
    manifold = ionic.evals_init_ev[: len(levels)]
    multiplet_error = np.max(abs(manifold - levels))
    observed.update({f"ionic_level_{i}_eV": e for i, e in enumerate(manifold)})
    expected.update({f"ionic_level_{i}_eV": e for i, e in enumerate(levels)})
    return _score(
        "many_body_edrixs_srcuo2_gate",
        "many_body_spectroscopy",
        "SrCuO2 Cu L3",
        "NiOClusterRIXSModel nio6_3d9_ct, matched five-WF ionic projection and live eleven-WF dp sensitivity",
        "EDRIXS five-WF d9 ground multiplet and dominant dd peak",
        source + ", edrixs_5wf_3d9",
        observed,
        expected,
        "maximum absolute loss error in eV, half the 0.02 eV reference peak grid",
        0.01,
        _budget(
            f"Unbinned ionic eigenlevel residual {multiplet_error:.3g} eV. Archived peak sampled at 0.02 eV.",
            "Five-WF ionic field and Cu 3d spin-orbit coupling matched. Eleven-WF uses explicit pd mixing.",
            f"Eleven-WF dd peak {dp_peak:.6f} eV, active-space shift {dp_peak-ionic_peak:+.6f} eV. Local cluster omits continuum.",
            "Beamline resolution, broadening and specimen disorder have no corresponding solver tolerance.",
        ),
        (
            "Intrinsic xy-crossed KH pole versus archived loss-grid maximum. The matched ionic projection has v_pd=0 by construction.",
        ),
    )


def _ni2o11_archive(factory):
    name = NI2O11
    report = factory.inputs.report(name)
    curves = report["xas_curves"]
    axis = np.asarray(curves["om_ev"])
    l3 = (axis >= 850) & (axis <= 856)
    observed, expected = {}, {}
    for level in ("l3", "l4"):
        label = level + "_sigma_peak_ev"
        observed[label] = axis[l3][np.argmax(np.asarray(curves[level + "_sigma_conv"])[l3])]
        expected[label] = report["xas_validation"][label]
    dimension = comb(40, 5)
    archived_dimension = report["convergence_series"]["full"]["dim_init"]
    return _score(
        "many_body_ni2o11_archived_xas_check",
        "many_body_spectroscopy",
        "Ni2O11 bilayer",
        "Peak extraction from the two archived sigma XAS curves",
        "Published full-sector EDRIXS reproduction, L3 and L4 sigma peak table",
        factory.inputs.source(name),
        observed,
        expected,
        "maximum archived L3 peak readback error in eV",
        1e-9,
        _budget(
            "Readback of the stored incident-energy grid.",
            "Table SI and ab-initio parameter sets.",
            f"Five holes in 40 orbitals: {dimension} basis states (archive {archived_dimension}).",
            "Archive includes calibration and sample resolution.",
        ),
        (
            "This is an archive consistency check. Full 32-rank bilayer EDRIXS execution lies outside the subsecond gate.",
        ),
    )


def run_matched_accuracy_benchmarks(
    factory: FingerprintFactory | None = None,
) -> tuple[BenchmarkComparisonRecord, ...]:
    """Evaluate each scored gate from its measured residual, retaining failed and deferred comparisons."""
    factory = FingerprintFactory() if factory is None else factory
    rows = pilot_condition_dataset()
    sr = next(row for row in rows if row.condition_id == "srcuo2_parent_0gpa")
    deferred = BenchmarkComparisonRecord(
        "epc_and_pairing_deferred_gate",
        "epc_pairing",
        "FP1 pilot",
        "Deferred to #18 SC3",
        "External DFPT+EPW and finite-temperature pairing solver",
        "JARVIS-DFT/EPC (10.1038/s41524-022-00933-1), Materials Cloud EPW (2025.39), #18 SC3",
        None,
        None,
        "No matched alpha2F or 300 K pairing calculation",
        None,
        None,
        "not_implemented_deferred",
        _budget(
            "k/q meshes and Matsubara convergence pending.",
            "Electron-phonon matrix elements pending.",
            "Phonon-mediated EPC and electronic pairing require distinct comparisons.",
            "No matched specimen.",
        ),
        ("SC3 must match structure, pressure, frequency mesh and solver conventions.",),
    )
    return (
        _structure(factory, rows),
        _electronic(factory),
        _electronic_same_input(factory),
        _magnetic(),
        _many_body(factory, sr),
        _ni2o11_archive(factory),
        deferred,
    )
