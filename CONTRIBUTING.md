# Contributing to MatterCU (formerly NickelSim)

MatterCU prioritizes **physical correctness > numerical reliability > reproducibility > scientific utility > performance > feature count**.

## Standards for Contributions

1. **Exact Units**: All energies in `meV` (or `eV` for atomic/core spectroscopies where explicitly noted), lengths in `Å`, time in `ps`, temperature in `K`, and magnetic fields in `T`.
2. **Provenance Tagging**: Every dataset, preset, and example must declare its `data_category` (`analytical_benchmark`, `synthetic`, `published_experiment`, `dft_computed`, or `unverified_prediction`) and cite literature when applicable.
3. **No Silent Approximations**: New solvers must document validity regimes and raise `NotImplementedError` rather than returning placeholder data for unimplemented physics.
4. **Tests Required**: Run `pytest -v`, `python benchmarks/validate_phase1.py --quick`, and `mattercu doctor --json` before opening a pull request.
