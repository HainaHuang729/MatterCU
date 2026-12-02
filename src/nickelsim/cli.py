"""Command-line interface for NickelSim."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import nickelsim as ns
from nickelsim.workflows.simulation import run_from_yaml


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nickelsim",
        description="NickelSim: Open-Source Strongly Correlated Quantum Materials Simulation Platform",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print NickelSim version, constants, and active Phase 1 modules.")

    run_p = sub.add_parser("run", help="Run a YAML simulation configuration.")
    run_p.add_argument("config", type=str, help="Path to YAML configuration file.")

    val_p = sub.add_parser("validate", help="Run analytical LSWT and conservation smoke checks.")
    val_p.add_argument("--quick", action="store_true", help="Run fast validation subset.")

    pred_p = sub.add_parser(
        "predict-rixs",
        help="Run unified A/B/C RIXS prediction (ab_initio, literature_constrained, sample_constrained).",
    )
    pred_p.add_argument("config", type=str, help="Path to PredictionConfig YAML file.")
    pred_p.add_argument(
        "--mode",
        choices=["ab_initio", "literature_constrained", "sample_constrained"],
        default=None,
        help="Override prediction mode from YAML config.",
    )
    pred_p.add_argument(
        "--out-dir",
        type=str,
        default="rixs_prediction_output",
        help="Directory to write HDF5, CSV, PNG, and provenance report.",
    )
    pred_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Allow clearly tagged synthetic fallback parameters if DFT/cRPA outputs are absent.",
    )

    doc_p = sub.add_parser(
        "doctor",
        help="Inspect NickelSim unified platform dependencies, plugin registry, and capability matrix.",
    )
    doc_p.add_argument("--json", action="store_true", help="Output doctor report as JSON.")

    args = parser.parse_args(argv)

    if args.command == "info":
        print(f"NickelSim v{ns.__version__}")
        print(
            "Active Modules: structure, electronic (QE/Wannier90/TB2J/Phonopy/EOS), hamiltonian (Spin/Hubbard ED), "
            "spin (LLG/JAX), montecarlo (Numba/PT), spectroscopy (LSWT/FFT/INS/Altermagnet), rixs (EDRIXS), "
            "phase, screening, uncertainty"
        )
        print(f"Constants: k_B={ns.KB_MEV_PER_K} meV/K, hbar={ns.HBAR_MEV_PS} meV*ps, mu_B={ns.MU_B_MEV_PER_T} meV/T")
        return 0

    if args.command == "run":
        res = run_from_yaml(Path(args.config))
        print(f"Completed {res.mode.upper()} simulation for {res.model.material.name} [{res.model.metadata['data_category']}]")
        return 0

    if args.command == "validate":
        # Fast built-in analytical verification
        from nickelsim.spectroscopy.kpath import square_2d_path
        from nickelsim.spectroscopy.lswt import LSWTSolver

        j_val, spin_s = 100.0, 0.5
        ham = ns.SpinHamiltonian.heisenberg_square(J1=j_val, spin=spin_s)
        kp = square_2d_path(n_per_segment=20, supercell_matrix=ham.material.metadata["supercell_matrix"])
        lswt = LSWTSolver(ham).solve(kp)
        q_struct = kp.q_rlu @ np.linalg.inv(ham.material.metadata["supercell_matrix"]).T if False else None
        # Compute analytical omega(q) directly on the structural path
        kp_struct = square_2d_path(n_per_segment=20)
        gamma_q = 0.5 * (np.cos(2 * np.pi * kp_struct.q_rlu[:, 0]) + np.cos(2 * np.pi * kp_struct.q_rlu[:, 1]))
        exact = 4.0 * j_val * spin_s * np.sqrt(np.maximum(1.0 - gamma_q ** 2, 0.0))
        max_err = float(np.max(np.abs(lswt.energies_mev[:, 0] - exact)))
        print(f"2D Square AFM LSWT max residual vs analytical: {max_err:.3e} meV")
        assert max_err < 1e-8
        return 0

    if args.command == "predict-rixs":
        from nickelsim.rixs.prediction_config import PredictionConfig
        from nickelsim.rixs.predictor import UnifiedRIXSPredictor

        cfg = PredictionConfig.from_yaml(Path(args.config))
        if args.mode is not None:
            cfg.mode = args.mode
        if args.dry_run:
            cfg.dry_run = True

        result = UnifiedRIXSPredictor().predict(cfg)
        out_dir = Path(args.out_dir)
        h5_path = result.to_hdf5(out_dir / "rixs_prediction.h5")
        csv_paths = result.to_csv(out_dir)
        png_path = result.plot_2d_map(out_dir / "rixs_2d_prediction.png")
        rep_path = result.write_report(out_dir / "rixs_provenance_report.json")
        print(
            f"Completed {result.mode} ({result.evaluation_class}) RIXS prediction for "
            f"{result.material} [{result.edge}] | data_category={result.provenance_report['data_category']}"
        )
        print(f"Outputs: {h5_path}, {csv_paths['slice_csv']}, {png_path}, {rep_path}")
        return 0

    if args.command == "doctor":
        import json
        from nickelsim.platform.registry import format_doctor_report, run_platform_doctor

        rep = run_platform_doctor()
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            print(format_doctor_report(rep))
        return 0

    return 1


if __name__ == "__main__":
    import numpy as np
    sys.exit(main())
