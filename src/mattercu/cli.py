"""Command-line interface for MatterCU (formerly NickelSim)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

import mattercu as mc
from mattercu.workflows.simulation import run_from_yaml


def main(argv: list[str] | None = None, prog: str = "mattercu") -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="MatterCU (formerly NickelSim): Unified high-performance computational platform for quantum materials.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Print MatterCU version, constants, and active modules.")

    run_p = sub.add_parser("run", help="Run a YAML simulation configuration.")
    run_p.add_argument("config", type=str, help="Path to YAML configuration file.")

    val_p = sub.add_parser("validate", help="Run analytical LSWT and conservation smoke checks.")
    val_p.add_argument("--quick", action="store_true", help="Run fast validation subset.")

    pred_p = sub.add_parser(
        "predict-rixs",
        help="Run unified A/B/C RIXS prediction (ab_initio, literature_constrained, sample_constrained).",
    )
    pred_p.add_argument("config", type=str, help="Path to PredictionConfig YAML file.")
    pred_p.add_argument("--format", choices=("hdf5", "npz"), default="hdf5", help="Prediction array format.")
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
    strict_grp = pred_p.add_mutually_exclusive_group()
    strict_grp.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict_physics=True (default for scientific CLI runs unless --allow-approximate/--dry-run is passed).",
    )
    strict_grp.add_argument(
        "--allow-approximate",
        action="store_true",
        help="Explicitly opt out of strict_physics=True to run physics-informed approximate paths.",
    )

    doc_p = sub.add_parser(
        "doctor",
        help="Inspect MatterCU unified platform dependencies, plugin registry, and capability matrix.",
    )
    doc_p.add_argument("--json", action="store_true", help="Output doctor report as JSON.")

    args = parser.parse_args(argv)

    if args.command == "info":
        print(f"MatterCU v{mc.__version__} (formerly NickelSim)")
        print(
            "Active Modules: structure, electronic (QE/Wannier90/TB2J/Phonopy/EOS), hamiltonian (Spin/Hubbard ED), "
            "spin (LLG/JAX), montecarlo (Numba/PT), spectroscopy (LSWT/FFT/INS/Altermagnet), rixs (EDRIXS/Schur/AD/Emulator), "
            "platform (Contracts/Observables/Discovery), phase, screening, uncertainty"
        )
        print(f"Constants: k_B={mc.KB_MEV_PER_K} meV/K, hbar={mc.HBAR_MEV_PS} meV*ps, mu_B={mc.MU_B_MEV_PER_T} meV/T")
        return 0

    if args.command == "run":
        res = run_from_yaml(Path(args.config))
        print(f"Completed {res.mode.upper()} simulation for {res.model.material.name} [{res.model.metadata['data_category']}]")
        return 0

    if args.command == "validate":
        # Fast built-in analytical verification
        from mattercu.spectroscopy.kpath import square_2d_path
        from mattercu.spectroscopy.lswt import LSWTSolver

        j_val, spin_s = 100.0, 0.5
        ham = mc.SpinHamiltonian.heisenberg_square(J1=j_val, spin=spin_s)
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
        import yaml
        from mattercu.contracts.prediction_config import PredictionConfig
        from mattercu.workflows import build_predictor

        cfg_path = Path(args.config)
        raw_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        cfg = PredictionConfig.from_yaml(cfg_path)
        if args.mode is not None:
            cfg.mode = args.mode
        if args.dry_run:
            cfg.dry_run = True
        if args.strict:
            cfg.strict_physics = True
        elif args.allow_approximate:
            cfg.strict_physics = False
        elif cfg.dry_run:
            cfg.strict_physics = False
        elif not isinstance(raw_yaml, dict) or "strict_physics" not in raw_yaml:
            cfg.strict_physics = True

        result = build_predictor().predict(cfg)
        out_dir = Path(args.out_dir)
        if args.format == "npz":
            array_path = result.to_npz(out_dir / "rixs_prediction.npz")
        else:
            array_path = result.to_hdf5(out_dir / "rixs_prediction.h5")
        csv_paths = result.to_csv(out_dir)
        png_path = result.plot_2d_map(out_dir / "rixs_2d_prediction.png")
        rep_path = result.write_report(out_dir / "rixs_provenance_report.json")
        print(
            f"Completed {result.mode} ({result.evaluation_class}) RIXS prediction for "
            f"{result.material} [{result.edge}] | data_category={result.provenance_report['data_category']}"
        )
        print(f"Outputs: {array_path}, {csv_paths['slice_csv']}, {png_path}, {rep_path}")
        return 0

    if args.command == "doctor":
        import json
        from mattercu.platform.registry import format_doctor_report, run_platform_doctor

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
