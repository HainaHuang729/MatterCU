"""Example 08: Phase 3 Ab-Initio Coupling Workflow, Phonons & Altermagnetic Magnon Splitting."""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np

import nickelsim as ns
from nickelsim.hamiltonian import ExchangeBond, SpinHamiltonian
from nickelsim.phase import PhaseDiagramEngine
from nickelsim.spectroscopy import LSWTSolver, altermagnetic_magnon_chirality
from nickelsim.structure import Material, Site


def main() -> None:
    print("1. Bundled Section 3 Priority Materials:")
    for fn in (
        ns.structure.la2cuo4,
        ns.structure.ndnio2,
        ns.structure.prnio2,
        ns.structure.smnio2,
        ns.structure.la3ni2o7,
        ns.structure.la4ni3o10,
        ns.structure.alpha_fe2o3,
        ns.structure.eual4,
    ):
        m = fn()
        print(f"   {m.name:<12s} V={m.volume:7.2f} A^3  N_mag={m.n_magnetic}")

    # 2. Ab-initio QE -> Wannier90 -> TB2J -> Phonopy staging demo
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ns.AbInitioWorkflowConfig(
            prefix="la3ni2o7_hp",
            pseudopotentials={"La": "La.upf", "Ni": "Ni.upf", "O": "O.upf"},
            num_wann=4,
            num_bands=24,
            projections=["Ni:dx2-y2;dz2"],
            run_vc_relax=True,
            press_gpa=20.0,
            run_phonopy=True,
            phonopy_supercell=(1, 1, 1),
            slurm=ns.SlurmConfig(job_name="la3ni2o7_20gpa", account="tkcastrosim"),
        )
        files = ns.AbInitioPipeline(ns.structure.la3ni2o7(), cfg).prepare_workdir(tmp)
        print(f"\n2. Staged {len(files)} cluster workflow files (incl. vc-relax, Wannier90, TB2J, Phonopy, Slurm).")

    # 3. Birch-Murnaghan EOS + Harrison superexchange P-T diagram
    sq0 = ns.structure.square_lattice_2d(a=3.90, spin=0.5, magnetic_cell="sqrt2")
    h0 = SpinHamiltonian.heisenberg_square(J1=12.0, spin=0.5, Kz=-1.2, magnetic_cell="sqrt2")
    eos = ns.BirchMurnaghanEOS(v0_ang3=sq0.volume, b0_gpa=140.0, b0_prime=4.2)
    harrison = ns.HarrisonSuperexchangeModel(
        material_ref=sq0, base_hamiltonian=h0, exponent_n=10.0, use_angle_cos2=False
    )
    wf = ns.PressureStrainWorkflow(mode="pressure", eos=eos, harrison_model=harrison)
    pd = PhaseDiagramEngine(
        hamiltonian_builder=wf.hamiltonian_builder(),
        supercell_size=(8, 8, 1),
        spin_type="heisenberg",
        use_parallel_tempering=True,
        seed=42,
    ).scan_2d(
        param_name="Pressure (GPa)",
        param_values=np.array([0.0, 15.0, 30.0]),
        temperatures_K=np.linspace(25.0, 75.0, 8),
        n_therm=300,
        n_measure=600,
    )
    print("\n3. Pressure-Dependent Phase Boundary (EOS + Harrison Model, unverified_prediction):")
    for b in pd.boundaries:
        print(f"   P = {b.param_value:4.1f} GPa -> Tc = {b.tc_K:5.1f} +/- {b.tc_err_K:4.1f} K")

    # 4. d-wave Altermagnet Chiral Magnon Splitting
    lat = np.diag([4.0, 4.0, 12.0])
    sites = [
        Site("M", np.array([0.0, 0.0, 0.0]), spin=1.0, magnetic=True, label="M_A"),
        Site("M", np.array([0.5, 0.5, 0.0]), spin=1.0, magnetic=True, label="M_B"),
    ]
    mat = Material(lattice=lat, sites=sites, name="DWave_Altermagnet", metadata={"data_category": "analytical_benchmark"})
    j_ab = 10.0 * np.eye(3)
    ham_am = SpinHamiltonian(
        mat,
        bonds=[
            ExchangeBond(0, 1, (0, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, 0, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (0, -1, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 1, (-1, -1, 0), j_ab, label="J_AB"),
            ExchangeBond(0, 0, (1, 0, 0), -3.0 * np.eye(3), label="Jx_A"),
            ExchangeBond(0, 0, (0, 1, 0), -0.5 * np.eye(3), label="Jy_A"),
            ExchangeBond(1, 1, (1, 0, 0), -0.5 * np.eye(3), label="Jx_B"),
            ExchangeBond(1, 1, (0, 1, 0), -3.0 * np.eye(3), label="Jy_B"),
        ],
        anisotropy=np.diag([0.0, 0.0, -0.2]),
        data_category="analytical_benchmark",
    )
    gs = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    q_path = np.column_stack([np.linspace(0.0, 0.5, 41), np.zeros((41, 2))])
    ch = altermagnetic_magnon_chirality(LSWTSolver(ham_am, ground_state_sublattices=gs).solve(q_path))
    print(f"\n4. Max d-wave altermagnetic magnon splitting along [H, 0, 0]: {ch['max_abs_splitting_mev']:.2f} meV")

    out_png = Path(__file__).resolve().parent / "output" / "pressure_phase_diagram.png"
    ns.visualization.plot_phase_diagram(pd, title="EOS + Harrison Pressure Phase Diagram", save_path=out_png)
    print(f"Saved plot to {out_png}")


if __name__ == "__main__":
    main()
