# MatterCU

**Matter Computing Unified (formerly NickelSim)** — *From microscopic quantum interactions to macroscopic material observables.*

> A unified high-performance computational platform for quantum materials, many-body physics, virtual spectroscopy, Bayesian inference, and materials discovery.

MatterCU (evolved from NickelSim, continuing the `CosmoCU` / `gravityCU` / `21cmCU` / `ObsCU` CU scientific computing family) unifies crystal structures, first-principles downfolding, many-body quantum solvers, spin dynamics, virtual spectroscopy (RIXS, XAS, XPS, Raman, INS), multi-source Bayesian inference, and materials discovery—supporting layered nickelates ($\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $R\text{NiO}_2$), cuprates ($\text{La}_2\text{CuO}_4$), and altermagnets ($\alpha\text{-Fe}_2\text{O}_3$).

> **Scientific Scope, Provenance & Rename Notice**
> Every preset, simulation result, and benchmark in MatterCU is explicitly labeled with one of five provenance categories:
> `analytical_benchmark` · `synthetic` · `published_experiment` · `dft_computed` · `unverified_prediction`.
> Classical and semiclassical models do **not** predict superconducting transition temperatures $T_c$ or capture electronic pairing mechanisms.
> Rebranding from `NickelSim` to `MatterCU` preserves all BSD-3-Clause licensing, history, Issues (#2/#3/#4/#5), and exact numerical outputs; the deprecated `nickelsim` package shim and CLI have been retired in favor of canonical `mattercu` (see [Migration Guide](docs/migration_nickelsim_to_mattercu.md)).

## Installation

```bash
git clone https://github.com/HainaHuang729/MatterCU.git && cd MatterCU
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Optional integrations (`ase`, `pymatgen`, `spglib`, `numba`, `jax`, `phonopy`, `edrixs`):
```bash
pip install -e ".[structure,hpc,gpu,abinitio]"
```

## Quick Start

```python
import mattercu as mc

material = mc.Material.from_cif("data/structures/La3Ni2O7.cif")
model = mc.SpinHamiltonian.from_parameters(
    material,
    exchange_parameters={
        "J_parallel": 3.5,   # meV (in-plane Ni-Ni)
        "J_perp": 64.0,      # meV (interlayer apical-O Ni-Ni)
    },
    data_category="published_experiment",
    reference="Chen et al., Nat. Commun. 15, 9597 (2024)",
)

sim = mc.Simulation(model, mode="lswt", backend="auto", temperature=100.0)
result = sim.run()
sqw = result.structure_factor()
result.plot(save_path="la3ni2o7_lswt.png")
```

## CLI Usage

```bash
mattercu info
mattercu doctor --json
mattercu run examples/configs/la3ni2o7_lswt.yaml
mattercu validate
mattercu predict-rixs examples/configs/la3ni2o7_abinitio.yaml --mode ab_initio --dry-run
mattercu spectral --model bethe --u-ev 2.0 --temperature-k 290.0
mattercu discovery --fixture compact_oxide_s8
mattercu sc audit --json
mattercu sc catalog --json
mattercu sc run-pilot --max-cost L1
mattercu sc explore --dry-run --json
mattercu sc explore --budget 8 --out-json cu_transfer_out.json
mattercu sc research --dry-run --json
mattercu sc research --out-json cycle1.json --out-note cycle1_note.md
mattercu mpf audit --json
mattercu mpf identifiability --level H2 --json
mattercu mpf evaluate --json
mattercu epi audit --json
mattercu epi compare --json
mattercu epi diagnose --dry-run
```

## Powder diffraction ([#34](https://github.com/HainaHuang729/MatterCU/issues/34))

Install the diffraction extra to simulate powder XRD, detect and index peaks, compare structures or quantify supplied phases.

```bash
python -m pip install -e ".[diffraction]"
mattercu xrd simulate data/structures/NdNiO2.cif --zero 0.11 --out-dir nd-sim
mattercu xrd fit data/structures/NdNiO2.cif nd-sim/pattern.xy --out-dir nd-fit
```

The [diffraction guide](docs/diffraction.md) covers indexing, [laboratory profiles and independent standards](docs/diffraction_calibration.md), an optional GSAS-II adapter and [Mode C uncertainty propagation](docs/diffraction_uncertainty.md). The [measured powder tests](benchmarks/diffraction/calibration.md) include weighed mixtures and leave-one-bottle-out LaB₆ calibration. The [paired nickelate tests](benchmarks/diffraction/paired_films.md) compare predictions with and without XRD on ten film labels. The change in RIXS error depends on the material and the prediction model. [Replay locally](benchmarks/diffraction/README.md#replay-the-calibration-and-film-tests).

## Implemented Capabilities (`v0.6.0`) vs Remaining Work

- **Module A (`mattercu.structure`)**: General 3D crystal & lattice engine, CIF/POSCAR/XYZ I/O, supercell transformation matrices (e.g. $\sqrt{2}\times\sqrt{2}$ Néel cells), strain/doping/vacancy tools, periodic neighbor search, optional ASE/pymatgen/spglib adapters, and curated presets for all 8 Section 3 target materials ($\text{La}_2\text{CuO}_4$, $\text{NdNiO}_2$, $\text{PrNiO}_2$, $\text{SmNiO}_2$, $\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $\alpha\text{-Fe}_2\text{O}_3$, $\text{EuAl}_4$).
- **Module B (`mattercu.electronic`)**: Wannier90 `.win`/`*_hr.dat` I/O, Bloch bands & DOS/PDOS; TB2J `exchange.out`/JSON parser with exact spin-convention conversion; Quantum ESPRESSO `pw.x` (`vc-relax`, `scf`, `nscf`, `pw2wannier90`) I/O; Phonopy finite-displacement supercells, harmonic dynamical matrix & stability checks; end-to-end cluster orchestrator (`AbInitioPipeline`, `SlurmConfig`); `ModelDownfolding` & `HamiltonianBuilder`; and EOS/epitaxial pressure-strain exchange coupling (`BirchMurnaghanEOS`, `AbInitioCouplingTable`, `HarrisonSuperexchangeModel`, `PressureStrainWorkflow`).
- **Module C (`mattercu.hamiltonian`)**: Vectorized spin Hamiltonian engine (isotropic, XXZ, anisotropic exchange tensors, DM, anisotropy, Zeeman), Barzilai–Borwein ground-state relaxation, and small-cluster fermionic Exact Diagonalization (`HubbardModel` with exact singlet/$d_{x^2-y^2}$/interlayer pair correlations & pair binding, plus `MultiOrbitalHubbardModel` Kanamori ED with strict thermodynamic-limit warnings).
- **Module D (`mattercu.spin`, `mattercu.backends`)**: Spin-length-preserving Implicit Midpoint LLG ($\alpha = 0$ energy conservation $<10^{-12}$), Stratonovich–Heun stochastic LLG, Strang-split coupled spin–lattice dynamics (`SpinLatticeSimulator`), HDF5 checkpoint/restart, and verified NVIDIA CUDA JAX XLA/GPU LLG (`JAXLLGSimulator`, `2.19e-14` CPU–GPU trajectory agreement and up to `278.3×` speedup on NVIDIA L40S at `131,072` spins).
- **Module E (`mattercu.montecarlo`)**: Graph-colored vectorized Metropolis Monte Carlo + microcanonical over-relaxation (`NumPy` and `Numba JIT` `nogil` kernels), **Parallel Tempering** (`ParallelTemperingSimulator`), Madras–Sokal $\tau_{\text{int}}$, jackknife errors, and Binder cumulant crossings.
- **Module F (`mattercu.spectroscopy`, `mattercu.rixs`)**: General $N$-sublattice Colpa Bogoliubov LSWT, altermagnetic chiral magnon splitting (`altermagnetic_magnon_chirality`), Parseval-normalized FFT $S(\mathbf{q}, \omega)$, magnetic form factors, INS polarization factors, instrumental resolution convolution, a forward quantum **RIXS** pipeline (`AtomicRIXSModel`, `NiOClusterRIXSModel` Slater–Condon + ligand-hole CT & bilayer double clusters, `ScatteringOperator`, `CollectiveResponse`, `VirtualSpectrometer`, `quantify_rixs_sensitivity`), full external **EDRIXS** interface (`EDRIXSConfig`, `export_edrixs_inputs`, `parse_edrixs_output`, `run_edrixs_spectrum`), and **Unified A/B/C RIXS Prediction** (`UnifiedRIXSPredictor`, `PredictionConfig`, `LiteratureLibrary`, `constrain_parameters_from_sample`, `evaluate_prediction_blind`, `compare_abc_modes`, CLI `mattercu predict-rixs`).
- **Module G (`mattercu.phase`)**: Automated 2D parameter–temperature `PhaseDiagramEngine` with thread/MPI parallelism, bootstrap phase-boundary uncertainties, HDF5 export, and `plot_phase_diagram`.
- **Module H (`mattercu.screening`)**: High-throughput structure candidate generators (`CandidateGenerator`), multi-stage physical/stability filtering, Goldberg Pareto non-dominated ranking, propagated uncertainties, explicit model limitations, and experimental guidance (`MaterialsScreener`).
- **Module I (`mattercu.uncertainty`)**: Pure NumPy/SciPy `GaussianProcessSurrogate` (ARD Matérn-5/2 & RBF), `BayesianOptimizer`, `AffineInvariantMCMC` (Goodman–Weare stretch moves + split-$\hat{R}$), `SimulationBasedInference` (ABC + local-linear adjustment), global `sobol_sensitivity_analysis`, and `propagate_parameter_uncertainty`.

## End-to-End Cluster Ab-Initio Validation (`NdNiO2`, CUHK CHPC)

Verified end-to-end execution of Quantum ESPRESSO `7.6` $\rightarrow$ Wannier90 `3.1.0` $\rightarrow$ `TB2J 0.9.22` / `EDRIXS 0.3.0` / `Phonopy 4.13.0` $\rightarrow$ `NickelSim` is archived in [benchmarks/results/abinitio_ndnio2_chpc_summary.json](benchmarks/results/abinitio_ndnio2_chpc_summary.json) and plotted in [benchmarks/results/fig11_abinitio_ndnio2_e2e.png](benchmarks/results/fig11_abinitio_ndnio2_e2e.png) (full report in [docs/validation_report.md](docs/validation_report.md)):

- **AFM PBE+$U$ $\rightarrow$ TB2J $\rightarrow$ LSWT/RIXS**: Matched 8-atom G-type AFM (`U=5.0 eV`, 32-WF Wannier90) yields $J_1^{\mathrm{NS}} = +44.67\text{ meV}$ (40 undirected bonds) and zone-boundary magnon $\omega(0.5, 0, 0) = 87.80\text{ meV}$.
- **NM PBE $\rightarrow$ 5-WF Wannier90 $\rightarrow$ Live EDRIXS `0.3.0`**: Bare hole crystal field (`dz2=1.80 eV`, `dxz/dyz=1.54 eV`, `dxy=1.47 eV` above `dx2-y2`) matches `AtomicRIXSModel` initial $3d^9$ multiplet levels to $\Delta E_{\max} = 9.97 \times 10^{-7}\text{ eV}$.
- **QE Forces $\rightarrow$ Live Phonopy `4.13.0`**: $2 \times 2 \times 1$ supercell (`Ni` USPP + `Nd/O` PAW, `75/600 Ry`) gives $\le 0.017\text{ meV}$ harmonic force-energy consistency, dynamically stable modes (`max = 16.35 THz`), and $C_V(300\text{ K}) = 87.51\text{ J/K/mol}$ (`20/20` live CHPC `pytest` pass).

## Unified A/B/C RIXS Prediction Platform ([Issue #2](https://github.com/HainaHuang729/NickelSim/issues/2))

A shared Kramers–Heisenberg + collective response + UQ prediction engine supports three provenance-enforced modes via `mattercu predict-rixs <config.yaml> --mode ab_initio|literature_constrained|sample_constrained` ([audit](docs/rixs_prediction_audit.md), [La3Ni2O7 config](examples/configs/la3ni2o7_abinitio.yaml), [NdNiO2 config](examples/configs/ndnio2_abinitio.yaml)):

- **Slater–Condon & Charge-Transfer Clusters (`NiOClusterRIXSModel`)**: Exact Racah/Gaunt multiplets (`atomic_3d9`, `atomic_3d8`, `nio6_3d9_ct`, `nio6_3d8_ct`, bilayer `bilayer_ni2o_ct`) verified on CUHK CHPC against live external `EDRIXS 0.3.0` $3d^8$ (`noccu=8`) to $\Delta E_{\max} = 1.63 \times 10^{-13}\text{ eV}$ across all 45 states (`25/25` CHPC `pytest` pass).
- **Mode A / B / C Controls & Anti-Leakage**: Strict separation of blind ab-initio prediction (`ab_initio`), DOI-backed literature priors / reference calibration (`literature_constrained`), and Bayesian MCMC sample constraints from XRD/XAS/XPS/EXAFS/composition with missing-probe identifiability (`sample_constrained`), plus `evaluate_prediction_blind` & `compare_abc_modes`.

## Issue #3 M0–M2 · Schur embedding and bilayer RIXS

`FeshbachSchurSolver` downfolds the intermediate Hamiltonian while retaining both dipole vertices and the direct transition through the eliminated states. `DirectLanczosRIXSSolver` evaluates an incident-energy grid using sparse Hamiltonian actions. Both have FP64 dense-ED benchmarks for atomic Ni, a NiO₆ charge-transfer cluster, and a bilayer. [Source audit and frozen reference](docs/cu_suite_transfer_audit.md) · [Validation and benchmark conditions](docs/validation_report.md#issue3-m0-m2)

In the frozen La₃Ni₂O₇ sensitivity study, the resonant π peak nearest 1.60 eV moved from **1.76 eV** in the minimal bilayer to **1.67 eV** with a spin-degenerate planar O bath. Increasing the Hund integrals moved it to **1.85 eV**. These finite-cluster calculations use illustrative bath parameters and the published excitation energy as an evaluation reference. [Benchmark figure](benchmarks/results/fig12_issue3_schur_embedding.png) · [Numerical results and spectra](benchmarks/results/issue3_m0_m2_schur_benchmark.json)

## Issue #3 M3 · Differentiable RIXS and batched spectra

`DifferentiableRIXSModel` returns thermal XAS and RIXS Jacobians for 23 physical and geometric parameters. These support Fisher identifiability, bounded MAP fitting, preconditioned HMC and selection of independent characterization probes. `BatchRIXSExecutor` offers strict, balanced, fast and checkpointed ensemble execution across prediction Modes A/B/C. Blind Mode A rejects target-RIXS fitting.

On the local arm64 CPU run (`strict` FP64 vs dense ED = `1.11e-16`), mixed precision passed with `1.97e-07` max normalized error. On **CUHK CHPC live NVIDIA L40S** (`chpc-gpu038`, `jax 0.10.2`, Slurm job `2423902`), all **`25/25`** M3 tests passed (`0 skipped`, including `jax.jacfwd` and CUDA `vmap`), strict GPU FP64 matched dense ED to **`2.22e-16`**, mixed precision passed with **`1.74e-07`** normalized max error (`0 meV` peak MAE), and steady-state batched GPU kernel execution stayed at **`5.22 ms`** (`41.74 MiB` GPU HWM, `29.83 maps/s` end-to-end) for `B = 32` Hamiltonians. Reproduce locally (`--device cpu`) or on GPU (`--device gpu`). [Validation and hardware](docs/validation_report.md#issue3-m3) · [Figure 13](benchmarks/results/fig13_issue3_m3_ad_gpu.png) · [CHPC GPU job](benchmarks/slurm_issue3_m3_gpu.sbatch)

## Issue #3 M4 · Multi-fidelity RIXS emulator

`MultiFidelityRIXSEmulator` learns the correction from a minimal Ni–O–Ni bilayer to an embedded bilayer with one allowed planar bath hole. Pass paired native spectra to `fit`, supply disjoint simulations for interval calibration, and pass the medium spectrum to `predict`. Supplying the high solver as `native_solver` routes out-of-distribution queries to an exact calculation. High-only training, active acquisition and NPZ/JSON model persistence are also available with NumPy and SciPy.

Across six isolated native holdouts, the final emulator had **6.67 meV peak MAE**, compared with **58.33 meV** for the medium solver. The native high peaks averaged **98.33 meV** from the 1.60 eV evaluation landmark. Run `python benchmarks/run_issue3_m4_emulator_benchmark.py` to reproduce the training, independent verification and figure. [Validation and learning curves](docs/validation_report.md#issue3-m4) · [Figure 14](benchmarks/results/fig14_issue3_m4_emulator.png)

## Issue #3 M5 · Multi-source joint inversion, virtual CCD & transferability

`nickelsim.rixs.joint_inversion` adds low-rank GP covariances via the Woodbury identity (`2.34e-13` parity vs dense Cholesky and `99.3×` speedup at $n=512, r=8$), area-conserving `VirtualDetectorModel` + exact Poisson CCD log-likelihoods with double-convolution guards, unified Importance Sampling / HMC / MCMC / SBI with Simulation-Based Calibration (`KS p >= 0.15`, passed) and Posterior Predictive Checks (`p = 0.70`), 6-probe auxiliary data ablation (`5.91 nats` gain contracting the blind RIXS 95% band to `0.256×`), explicit 6-component error budgeting (`FreeGPMasqueradeError`), and second-nickelate `NdNiO2` CHPC-parametrized blind transferability (`dd` RMSE `1.096 -> 0.197`, peak error `100 -> 0 meV`). [Validation §17](docs/validation_report.md#issue3-m5) · [Figure 15](benchmarks/results/fig15_issue3_m5_joint_inversion.png) · [Benchmark script](benchmarks/run_issue3_m5_joint_inversion_benchmark.py)

## Issue #4 M0 & M2 · Unified platform contracts, `doctor` & multi-observable spectroscopy

`mattercu.platform` introduces CU-Suite-style unified data contracts (`MaterialState`, `HamiltonianSpec`, `ExperimentSpec`, `ObservableResult`, anti-leakage `ProvenanceRecord`), `PluginRegistry`, `mattercu doctor [--json]` ([architecture audit & capability matrix](docs/platform_architecture_audit.md)), and distinct physics-grounded observable solvers: sudden-approximation $2p$ `XPSSpectrumModel` (exact sum rule `6.000000000000`, `17.40 eV` $2p_{3/2}/2p_{1/2}$ SOC, CT satellite), Fleury–Loudon `RamanSpectrumModel` ($B_{1g}$ bare `230 -> 156 meV` interacting redshift, $A_{1g}$ suppression `2.72e-5×`, exact Stokes/anti-Stokes detailed balance), and transverse `INSSpectrumModel`. Shared-Hamiltonian cross-observable blind prediction (anti-leakage verified, `seed=42`) cuts INS peak error `22.5 -> 0.0 meV` (`RMSE 0.0152 -> 0.00049`) & RIXS $dd$ RMSE `1.512 -> 0.779` (RIXS $dd$ peak error remains `60 meV` on the coarse grid) from XPS+Raman+XAS alone, and cuts Raman peak error `32.7 -> 2.0 meV` & XPS RMSE `0.0167 -> 0.0039` from INS+XAS+XRD alone. [Validation §18](docs/validation_report.md#issue4-m0-m2) · [Figure 16](benchmarks/results/fig16_issue4_multi_observable_platform.png)

## Issue #4 M4 & M5 · Cross-material extrapolation, inverse design & beamtime optimization

`mattercu.platform.materials_discovery` validates shared spin/Raman/INS/RIXS physics across four families (`La3Ni2O7`, `NdNiO2`, `La2CuO4`, and $d$-wave altermagnets with `3.55e-14 meV` nodal-line and `4.26e-14 meV` $C_4 T$ sign-reversal residuals), tracks out-of-domain high-pressure structural breakdown (`P = 20 GPa`: `52.81 meV` error outside 95% CI), performs Pareto multi-objective inverse design over $R\mathrm{NiO}_2$ pressure/strain space (`7` rank-0 candidates across `6` degenerate mechanism clusters, strictly without empirical $T_c$ scores), and optimizes 6-channel experimental acquisition (`8.75 h` vs `17.75 h`, saving `9.00 h` / `50.7%`) with OOD anomaly triggers ($\chi^2/\text{dof}=24.12$ vs nominal `0.05`). [Validation §19](docs/validation_report.md#issue4-m4-m5) · [Figure 17](benchmarks/results/fig17_issue4_m4_m5_discovery.png) · [Migration guide](docs/migration_nickelsim_to_mattercu.md)

## Issue #6 P0 & Issue #8 · Physics-first RIXS hardening & Cu $L_3$-edge SCO/SLCO $q$-scan benchmark

- **Issue #6 P0**: Corrected Chen et al. (2024) DOI (`10.1038/s41467-024-53863-5`), relabeled `NdNiO2` `U_dd_ev=5.0 eV` honestly as `explicit_assumption`, added `strict_physics=True` guards (forbidding `dry_run`, silent `0.75*HF` Slater/pressure proxies, and `0.35`/`0.15` peak rescaling), removed the `24`-sample UQ ceiling (`max_mc_samples=256`, MCSE early-stop), and upgraded full-spectrum missing/extra peak & $\chi^2$ evaluation.
- **Issue #8**: Added `srcuo2()`/`slco()` presets, zero-dependency `.xlsx`/JSON adapter (`rxis` schema + anti-leakage Mode A block, zero private raw files stored in repo), sub-second CPU `CuL3QScanModel`, and `CuL3VirtualSpectrometerInverter` separating single-magnon DHO/LSWT dispersion from explicitly tagged phenomenological high-energy continuum residuals (`0.211 -> 0.005` window RMSE). [Validation §20](docs/validation_report.md#issue6-issue8) · [Figure 18](benchmarks/results/fig18_issue8_cu_l3_qscan.png)

## Issue #7 · In-repo modular domain layering & PEP 562 lazy facades

- **Acyclic 8-layer package layout** ([architecture audit](docs/platform_architecture_audit.md)): canonical packages `mattercu.contracts`, `mattercu.structure`, `mattercu.electronic`, `mattercu.quantum`, `mattercu.inference`, `mattercu.emulator`, `mattercu.backends`, `mattercu.rixs`, `mattercu.discovery`, plus PEP 562 lazy root/submodule facades (zero eager loading of heavy solvers/plotting on `import mattercu`, zero `electronic <-> rixs` cycle) and CI AST boundary checks ([`tests/test_issue7_architecture_boundaries.py`](tests/test_issue7_architecture_boundaries.py)). Legacy `mattercu.rixs.<moved>` and `nickelsim.*` paths remain identical via thin re-export shims.

## Issue #2 Mode A & Issue #6 M1 · Live DFT+DFPT+Wannier90 (`SrCuO2`, `La3Ni2O7`) & Full-Orbital 40-Valence `Ni2O11` EDRIXS Reproduction

- **Issue #2 Mode A (`SrCuO2` & `La3Ni2O7`, `phy-gpus` QE `7.6` + `hp.x` + Wannier90 `3.1.0`)**:
  - `SrCuO2` ($P4/mmm$): DFPT `hp.x` $U(\mathrm{Cu\text{-}3d}) = 10.2581\text{ eV}$, 11-WF $t(d_{x^2-y^2}, O_{p_x}) = 1.1950\text{ eV}$, `strict_physics=True` Mode A blind Cu $L_3$ peaks at `[1.44, 1.96, 2.36] eV` ([summary](benchmarks/results/abinitio_srcuo2_phy_summary.json)).
  - `La3Ni2O7` ($I4/mmm$ symmetric $Z=1$ bct primitive): DFPT `hp.x` $U(\mathrm{Ni\text{-}3d}) = 9.4721\text{ eV}$ (`2x2x2` $q$-mesh), 10-WF $t_\perp(d_{z^2}) = -0.5872\text{ eV}$ / $t_\parallel(d_{x^2-y^2}) = -0.4432\text{ eV}$, and 31-WF Löwdin-orthogonalized $D_{4h}$ ligand hoppings $t_{dL}^{tt} = [-2.364, -1.475, -1.475, -2.928, -1.660]\text{ eV}$ ($\Omega_{\mathrm{tot}} = 33.51\text{ \AA}^2$); double-counting-free `strict_physics=True` Mode A predicts the $1.01\text{ eV}$ peak to `46.2 meV` ($\pi$, `cos = 0.648`) and `48.9 meV` ($\sigma$) ([summary](benchmarks/results/abinitio_la3ni2o7_phy_summary.json) · [script](benchmarks/benchmark_issue2_mode_a_abinitio.py) · [Figure 19](benchmarks/results/fig19_issue2_mode_a_abinitio.png)).
- **Issue #6 M1 · Full 40-Valence + 6-Core `Ni2O11ClusterModel` (`edrixs 0.3.0` 32-rank MPI Fortran, Chen et al. *Nat. Commun.* 2024)**:
  - Unrestricted `658,008`-dim initial / `548,340`-dim intermediate Hilbert space yields `n_d = 7.9818` (`d8=0.4031, d8L=0.2717, d7=0.1659`), reproduces the published Quanty $L_3$ XAS +1.35 eV ligand-hole satellite to `cos = 0.9996`, reproduces the Eq. (S2) / Fig. S2(b) $d^8 d^8 \underline{L} \leftrightarrow d^7 d^8$ crossover across $\Delta \in [0.5, 5.0]\text{ eV}$, and improves `Fig. 1h` ($\pi / \sigma$) RIXS cosine similarity across 4 active-space levels (`0.345/0.300 -> 0.649/0.709 -> 0.827/0.766`, plus `0.761/0.793` and `[28, 34, 44] meV` peak error in **blind** zero-fit Mode A Level 4), while honestly documenting the missing `~1.5–1.6 eV` itinerant continuum/fluorescence intensity beyond finite 2-Ni clusters ([summary](benchmarks/results/issue6_m1_ni2o11_edrixs_reproduction.json) · [script](benchmarks/run_issue6_ni2o11_edrixs_reproduction.py) · [Figure 20](benchmarks/results/fig20_issue6_ni2o11_edrixs_ablation.png)).

## S0–S3 & S5 · P0 Scientific Baseline, Unified Matrix-Free Krylov Solvers, & Full-Channel UQ (`Issues #9–#12, #14`)

- **Strict P0 provenance, Zenodo manifest & $\le 1\text{ meV}$ convergence (`#9`, `#11`)**: `mattercu predict-rixs` defaults to `strict_physics=True` (blocking `hp.x`-only `0.75*HF`, partial cRPA, empirical `4*t^2/U` / `0.08*J_perp` fallbacks, and unhashed claims), archives all `26` Chen et al. (2024) Zenodo SHA-256 checksums without committing third-party spectra ([manifest](data/benchmarks/chen2024_la3ni2o7_zenodo_manifest.json)), enforces condition/hash checks and GLS reduced-$\chi^2$ in [`evaluation.py`](src/mattercu/rixs/evaluation.py), and verifies **`0.0042 meV`** (`2 -> 1 meV`) numerical grid convergence ([S0 audit](benchmarks/results/s0_scientific_baseline_audit.json)).
- **Unified quantum solver protocol & $10^5$-dim matrix-free Fock Krylov (`#10`, `#12`, `#14`)**: `QuantumSolverProtocol` ([contracts](src/mattercu/contracts/quantum_solver.py)) and `MatrixFreeKrylovRIXSSolver` ([solver](src/mattercu/quantum/matrix_free_fock.py)) switch cleanly across `dense`, `schur` (`5.77e-14`), `lanczos` (`5.47e-14`), `matrix_free_fock` (`1.13e-12`; `5.05e-14` bitstring `atomic_3d9` parity; `N = 134,596` solved in **`97.59 MB`** peak vs `270.0 GB` dense, `eigsh` residual `8.79e-7`), and `edrixs_ni2o11`, backed by a single unified ForwardModel recomputing local, magnon, phonon, and self-absorption channels for correlated vector UQ (`0.0` zero-variance parity, [Validation §21–§22](docs/validation_report.md), [S1/S3/S5 benchmark](benchmarks/results/s1_s3_s5_solver_uq_benchmark.json)).

## Wave 2 (`S2`, `S4`, `S6`, `S7`, `S8` · Issues `#11, #13, #15–#17`)

- **S2 (`#11` · first-principles parameter closure)**: Live `phy-gpus` QE `7.6` + `hp.x` + Wannier90 + $\Gamma$-point phonons for $\mathrm{SrCuO_2}$, ordered SLCO ($\mathrm{Sr_3LaCu_4O_8}$, $x_{\mathrm{La}}=0.25$), $\mathrm{La_3Ni_2O_7}$, and audited CHPC $\mathrm{NdNiO_2}$ parameter propagation ([Validation §23](docs/validation_report.md#s2-first-principles-closure) · [S2 archive](benchmarks/results/abinitio_s2_closure_summary.json)).
- **S4 (`#13` · microscopic RIXS channels)**: Matrix-free multi-magnon continua, explicit vibronic $e$-ph satellites, sum-rule conservation, and frozen blind evaluation ([Validation §24](docs/validation_report.md#s4-microscopic-rixs) · [S4 archive](benchmarks/results/s4_microscopic_rixs_benchmark.json)).
- **S6 (`#15` · HPC scaling & surrogate release)**: Resident GPU Krylov kernels, distributed multi-GPU/MPI scaling, calibrated surrogate benchmarks, and live NVIDIA A800 validation ([Validation §25](docs/validation_report.md#s6-hpc-scaling) · [S6 archive](benchmarks/results/s6_hpc_scaling_summary.json)).
- **S7 (`#16` · correlated electrons & ARPES)**: Native `mattercu.correlated` ED/IPT DMFT, single-particle spectral functions, Padé & Tikhonov-MEM analytic continuation (explicitly marked `ill_posed_inference`), dipole-gated ARPES, causal dynamical-screening checks, and offline TRIQS/GW-BSE bundle interfaces ([Validation §26](docs/validation_report.md#s7-correlated-dmft-arpes) · [S7 archive](benchmarks/results/s7_correlated_dmft_arpes_summary.json)).
- **S8 (`#17` · computational materials discovery)**: `mattercu.discovery` supercell/defect/pressure ensembles, live `phy-gpus` QE `7.6` $\mathrm{SrCuO_2}$ pressure (`0/10/20 GPa`) & neutral $V_{\mathrm{O}}^0$ (`2×1×1` vs `2×2×1`, `+0.149246 eV` finite-size shift & magnetic-quench control; `20 GPa` BFGS step-cap & FM SCF non-convergence preserved), grouped cross-material OOD native fallback (`30/30` routed), constrained Pareto inverse design (`3` rank-0 `theoretical_candidate` designs), and Slurm array replay ([Validation §27](docs/validation_report.md#s8-materials-discovery) · [S8 archive](benchmarks/results/s8_materials_discovery_summary.json)).

## MatterCU-SC (`SC0` & `SC1 FP0/FP1` · Issues `#18, #19`)

- **Dataset, split protocol & fingerprint factory (`mattercu.contracts.sc`, `mattercu.sc`)**:
  - **`SC0`**: `30` source manifests (`18` bundled SHA-256 verified + `12` public metadata-only), `16` curated conditions across `9` independent parent compounds (`8` discovery + `7` holdout + `1` excluded virtual scan control; frozen split SHA-256 `017d5dd9...`), enforcing strict censored/unknown/$T_c$-leakage guards (`T/Tc` & virtual-$T_c$ rejected).
  - **`FP0` & `FP1`**: `8`-database audit matrix + `3` non-original literature comparators (Pavarini PRL 2001, Kowalski PNAS 2021, Imada PRX 2023), `54` versioned descriptors (`439/864` applicable across the 16-condition pilot, `277 missing_upstream`, `84 not_applicable`, `64 planned` L3), `10` checksummed raw NPZ spectra, Slurm worker replay, and 5-domain matched-accuracy gates (explicitly preserving the `0.659167 eV` $\mathrm{NdNiO_2}$ cross-archive Wannier mismatch failure and `not_implemented_deferred` EPC/pairing gate) ([Validation §28](docs/validation_report.md#sc0-sc1-fingerprint-atlas) · [SC0/SC1 archive](benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)).

**Explicitly Remaining / Unverified**: Independent cRPA (`#11`); full 3D vacancy supercells (`2×2×2`/`3×3×2`), full convex-hull stability & multi-material phonon/phase-diagram sweeps (`#17`); live TRIQS CT-HYB / GW-BSE / two-particle RIXS vertex (`#16`); and MatterCU-SC `FP2`/`FP3` (wider 20–40 -> 100–300 condition live HPC atlas), `SC2` (grouped statistical correlations/ablations), `SC3` (finite-temperature pairing & EPC/Eliashberg), and `SC4` (independent out-of-sample screening) (`#18`, `#19`). Zero experimental discovery claim, no universal $T_c$ formula, and no macroscopic $T_c$ prediction claim.

## Issues #22 & #24 · SECNO Microscopic Closure & MPF

[Plan and review magnetic RIXS scans](docs/rixs_scan.md) with `mattercu rixs-scan plan` and `mattercu rixs-scan fit`. Register the energy zero against timed standards, correct homogeneous film attenuation and rank spectra for review using independently refined anchors. Budget instrument changes, distinguish different L, flag duplicate spectra, inspect phonon sensitivity and load the output into the [offline viewer](examples/rixs_scan_review.html).

Use [paired counting and adaptive sampling](docs/rixs_adaptive.md) with `mattercu rixs-scan next` for offline recommendations during a calibrated scan. It requires an independent matched background.

See [elastic standards and joint background estimation](docs/rixs_joint.md) for blockwise calibration, uncertainty propagation and two-read exposure allocation.

For unsubtracted positive-loss spectra use [unpaired inversion and zero-drift checks](docs/rixs_unpaired.md). Compare nuisance models with `mattercu rixs-scan invert` and review pre-exposure standards with `mattercu rixs-scan drift`. Both operations are advisory.

Use [signed-energy inversion and adaptive scan decisions](docs/rixs_campaign.md) with `mattercu rixs-scan invert --model balanced` and `mattercu rixs-scan campaign`. The latter replays a calibrated chronological count log to its next pending action.

Replay [sample discovery and rotation-center checks](docs/rixs_positioning.md) with `mattercu rixs-scan locate`. This offline tool uses calibrated markers, independent angular checks and local focus measurements. It never drives motors.

Run [the local RIXS screenshot assistant](docs/rixs_screen.md) with `mattercu rixs-scan screen --serve --open-browser`. The assistant reads screenshots locally and cannot move a beamline.

Use [angle and result feedback, optional stripe tracking](docs/rixs_field.md) with `mattercu rixs-scan guide` or `mattercu rixs-scan stripe`. Only a signed sample angle and a result are required for a first quality check. Optical registration requires separate calibration.

[Joint magnetic RIXS fitting](docs/magnon_fit.md) fits calibrated spectra with a Voigt elastic line, a polynomial background and a resolution-convolved DHO. Choose independent modes, square-lattice exchange or a restricted Hubbard model with self-consistent spin waves.

The zero-target-fit Hubbard + ring model misses the two measured magnetic poles by 184.009 meV MAE. A Ni+O+Sm bath with static ED shifts places the local inelastic peak at 1.414 eV, 0.314 eV above the reference. `mattercu mpf evaluate` scores 52 transfers. All 16 tier/model combinations fall short of the predeclared thresholds, including every blind Tier A model. [Validation §29](docs/validation_report.md#issue22-issue24-secno-mpf) · [benchmark archive](benchmarks/results/issue22_24_secno_mpf_summary.json)

**Explicit remaining bounds.** The public release contains 25 plotting workbooks and omits full detector frames. The full 5×5 Ni–Sm hopping matrix, d⁸R charge sectors and self-consistent cRPA/DMFT screening remain open for #23 AAC. The study establishes no universal minimal model. Predicting transport $T_c$ remains a separate task.

## Issue #23 · Adaptive Ab-initio Convergence (AAC)

- **Provenance-locked L0–L6 convergence orchestrator & multi-sector $d^9 + d^{10}\underline{L} + d^8 R^1$ RIXS (`mattercu.contracts.aac`, `mattercu.aac`, `mattercu.quantum.ni_o_r_multisector`, `mattercu aac`)**:
  - Integrates [secno_wannier_full_shells.json](data/benchmarks/secno_wannier_full_shells.json) (extracted Dec 4 5/11/16-WF shells), `TaskStore` crash-recoverable shards, `SlurmConfig` dry-run plans, `DMFTLatticeProblem.from_wannier` (`Z = 0.2100`, causal, converged), `TRIQSCTHYBAdapter` bundles, Lindhard/RPA continuum $k$-mesh ladders, and `< 5e-12` overlapping-size solver parity across Cluster Schur (`1.69e-14`), Direct Lanczos (`1.31e-14`), and `dim=500/606` Multi-sector `Ni-O-R` Krylov (`4.85e-12`).
  - Replacing the 2-scalar Ni–Sm proxy (`0.58%` $d^8 R^1$) with the full $5\times 5$ Ni–Sm hybridization elevates $d^8 R^1$ ground weight to **`11.31%`** (`Ni+O+R`) strictly from ab-initio Wannier shells; pre-evaluation Mode A snapshot freezes with `numerical_converged=True`, `solver_converged=True`, and honest `exit_status="model_incomplete"`, preserving blind `OP_SECNO` (`138.60 meV` pole MAE) and `OD_SECNO` / `PSNO_OP` (`181.39` / `118.39 meV`) discrepancies alongside `Mode B` (`47.22 / 71.43 / 31.83 meV`) and `Mode C` (`13.47 / 6.94 / 31.57 meV`) ([Validation §30](docs/validation_report.md#issue23-adaptive-abinitio-convergence) · [AAC archive](benchmarks/results/issue23_aac_pilot_summary.json) · [Figure 22](benchmarks/results/fig22_issue23_aac_convergence.png)).

## Issue #25 · Symmetry & Invariant Solver (SIS)

- **Physics-constrained symbolic, symmetry, pairing & phase-coherence framework (`mattercu.contracts.sis`, `mattercu.sis`, `mattercu sis`)**:
  - **P0 Symbolic, Units & Identifiability (`SymbolicInvariantEngine`)**: Evaluates `arXiv:2510.25082` ($N_{\mathrm{CP}} = \gamma \xi_0^D / \Omega_{\mathrm{SC}}$, $\alpha = N_{\mathrm{CP}} k_B T_c^* / U$, conditional orbital-GL identity $8 k_B \Phi_0 T_c^* = U a^2 B_{c2,\perp}$) strictly as an unproven candidate hypothesis; verifies exact length/degeneracy rescaling (`0.0` / `1.20e-16`), rank `1/3` log-space non-identifiability, SymPy `verified=True`, and raises `ProvenanceViolationError` on $T_c$-derived circular inputs in blind mode.
  - **P0 Crystal & Wannier Symmetry (`SymmetryProjector`)**: Detects `D4h`/`D2h`/`C4v`/`C1`/magnetic-SOC subgroups from crystals and archived `5wf` Wannier Hamiltonians (`h_err = 8.88e-16` / `1.87e-6 eV`), verifying projector algebra (`comm = 1.45e-15`, `full_vs_block = 4.00e-15`) and FFT matrix-free Lanczos parity (`5.15e-14`).
  - **P1 Pairing & KT-RG Phase Coherence (`PairingKernelSolver`, `PhaseCoherenceSolver`)**: Matches separable `B1g` BCS to `8.84e-16`, separates microscopic $\xi_{\mathrm{pair}}$ (`11.11–27.65 Å`) from GL curvature $\xi_{\mathrm{GL}}$ (`18.47–38.24 Å`), verifies normal-state Ward identity (`2.78e-17–3.30e-9`) & free-energy twist parity (`5.06e-6–1.62e-4`), and resolves $T_{\mathrm{BKT}}^{\mathrm{RG}} < T_{\mathrm{BKT}}^{\mathrm{bare}} < T_{\mathrm{pair}}$ (`83.71 < 85.08 < 156.51 K` for `NdNiO2`; `90.92 < 94.59 < 122.68 K` for `OP_SECNO+Z`).
  - **P1/P2 Invariant Discovery & Falsification (`InvariantDiscovery`)**: Derives `5` exact Buckingham $\Pi$ invariants (`0.0` residual), compares models across `13` blind points against frozen 3D-crossover (`M4` RMSE `0.5969` vs `M0` `1/(16*pi)` `1.3610`) and BCS falsification controls, while explicitly preserving all non-universal failures and planned-only HPC cRPA/BSE two-particle vertex scope ([Validation §31](docs/validation_report.md#issue25-symmetry-invariant-solver) · [SIS archive](benchmarks/results/issue25_sis_pilot_summary.json) · [Figure 23](benchmarks/results/fig23_issue25_sis_summary.png)).

**Explicitly Remaining / Unverified (`#25`)**: Live HPC cRPA $U(\omega)$, explicit neutral-supercell DFPT, and non-perturbative two-particle BSE/parquet/CT-QMC pairing vertices remain planned (`SlurmConfig` dry-run only); MatterCU claims no universal $1/(16\pi)$ constant and no solved macroscopic $T_c$ formula.

## Issue #26 · CU-Transfer & Autonomous Superconductivity Research (`mattercu.cu_transfer`)

- **Pinned clean-room transfer & bounded autonomous discovery (`M0`–`M5`, `mattercu sc explore`)**:
  - **M0 Audit (`universe_cu_transfer_matrix`)**: Pins all 7 `UniverseCU` commits & SPDX licenses (`freeknot-pk-cu` `SPDX=NONE` isolated strictly to `clean_room_math_idea_only`) plus 3 explicit `FidelityErrorBudget`s.
  - **M1 `PairingAD`**: Forward-mode `DualArray` tangents through implicit fixed-filling $\mu(\theta)$ on $D_{4h}$ bilayer pairing kernels (`7.81e-11` separable BCS AD parity, `1.71e-7`/`2.43e-7` AD-vs-FD parity, `<= 5.65e-14` non-Hermitian L/R parity, FP32 channel ordering preserved) with crossing/flat-slope guards.
  - **M2 `FreeKnotPairing`**: Clean-room 6-knot GP Bayesian vertex inference across 12 RIXS/INS/ARPES/Raman channels (`0.0427` injection RMSE, $\Delta\log Z = 69.90$, look-elsewhere global $p = 0.0164$ vs 60 counter-RNG null mocks; `+1.891` identifiable rank added by spin probes), preserving null (`p = 0.459`) and off-grid ($\log Z = -112.47$) falsification controls.
  - **M3 `QuantumZoom` & M4 `ActiveMatterDiscovery`**: Retarded Feshbach–Schur ($P=336, Q=384$) matches the full resolvent to `1.70e-15` vs `0.3668` error for naive static O $2p$ truncation; CRN LF$\to$HF GP discrepancy lowers held-out RMSE (`0.1415 -> 0.0360` Sobol, `0.1084` active EIG; ESS `0.633`, OOD rejected) under `TaskStore` warm checkpointing (`6.17 s` cold run, [Validation §32](docs/validation_report.md#issue26-cu-transfer-autonomous-sc) · [CU-Transfer archive](benchmarks/results/issue26_cu_transfer_pilot_summary.json) · [Figure 24](benchmarks/results/fig24_issue26_cu_transfer_summary.png)).

**Explicitly Remaining / Unverified (`#26`)**: Pilot B conventional (`MgB2`/hydride) workflows remain strictly `deferred_epc_interface_pending` pending `#18 SC3` full DFPT/EPW/anisotropic Eliashberg integration, and live HPC cRPA/cluster-DMFT `SlurmConfig` executions remain gated dry-runs until explicitly authorized.

## Issue #27 · Epistemic Physics Inference (`mattercu.epi`)

- **Non-ground-truth scientific error attribution, evidence DAG & falsification (`EPI0`–`EPI5`, `mattercu epi audit|compare|diagnose`)**:
  - **EPI0 Contracts & DAG (`contracts.epi`, `EvidenceDependencyDAG`)**: Enforces convention/unit/origin comparability on versioned `EstimandSpec`s, 6+-class `ErrorBudgetRecord`s blocking blind quadrature on correlated or `unknown_unquantified` terms, and an acyclic SECNO provenance DAG quantifying shared-specimen redundancy (`N_raw = 6 -> N_eff = 2.57`).
  - **EPI1 `PhysicsConsistencySuite` & Registry**: Runs `7/7` native checks (Hermiticity `0.0`, 2-site Hubbard exact limit `6.66e-16`, $D_{4h}$ projector `0.0`, retarded Feshbach–Schur causality `6.33e-17`, equilibrium Raman detailed balance `7.38e-6`, Ward/twist stiffness `1.28e-5`, separable BCS AD `7.81e-11`) paired with `7/7` injected-bug/out-of-regime counterexamples (`establishes_physical_truth=False`), plus an 8-method comparison registry.
  - **EPI3/EPI4 Inference, Controls & Discrimination Acquisition**: Verifies single-pair collinear `non_identifiable` rank `1/2`, multi-modality `3/3` recovery (`RMSE=0.382`), shared-source DAG covariance inflation (`61.65x`), Student-$t$ IRLS robustness (`1.843 -> 0.309`), Benjamini–Hochberg null rejection, and a strict conjunctive New-Physics gate (`accepted=False` for uncorroborated residuals).
  - **EPI5 SECNO & Pairing Pilots (`2.63 s` cold run, `TaskStore` deterministic SHA)**: Audits archived SECNO `J1 = [62.7514, 81.455, 47.1+/-4.7, 42.620] meV` (`34.355 meV` raw gap; `-8x` convention & `k`-mesh ruled out; charged `Jc=-80.59 meV` double-exchange proxy flagged; `diag_2_strain_only_p0_supercell` top-ranked at `0.621 bits/cost`) alongside `blind_mode=True` pairing comparability and deferred `MgB2` EPC (`insufficient_data`) ([Validation §33](docs/validation_report.md#issue27-epistemic-physics-inference) · [EPI archive](benchmarks/results/issue27_epi_pilot_summary.json) · [Figure 25](benchmarks/results/fig25_issue27_epi_summary.png)).

**Explicitly Remaining / Unverified (`#27`)**: Executing `diag_2_strain_only_p0_supercell` (strain-only $p=0$ NGO), neutral dopant supercells, live cRPA+DMFT+BSE (`#11/#16`), and `#18 SC3` EPW/Eliashberg on CHPC remains planned future work (`MATTERCU_LIVE_HPC=1` gated); MatterCU-EPI claims zero fitted $T_c$ reconciliation and declares no new physics from unexplained residuals.

## Issue #28 · SC Research Roadmap — Bounded Research Cycle 1 (`mattercu.research`)

- **First Bounded Research Cycle & Persistent Knowledge Records (`contracts.research`, `mattercu sc research`, [Research Journal](docs/sc_research_journal.md))**:
  - **R0 & R1 Tracks/Controls**: Separates blocked Track A (`MgB2`/hydrides pending `#18 SC3` EPW/Eliashberg) from active Track B (`La3Ni2O7` + nickelate/cuprate SC0 controls, preserving `9` censored `no_sc_observed` floors `1.8–4.2 K` separately from `0 K`); discriminates live correlated `La3Ni2O7` `B1g` ($\lambda=1.000, T_{\mathrm{pair}}=65.71\text{ K}$) vs weak control ($\lambda=0.030$, `no_crossing`).
  - **R2–R3 Live Trade-Off Physics (`0.96 s` cold cycle)**: Refutes `H-R2-1` (monotone $t_\perp$ enhancement at fixed filling: 2-site Kanamori spin correlation deepens `-0.501 -> -0.527` while RPA `B1g` peaks at `0.587 eV` (`0.934`) then drops to `0.624` at `0.90 eV`, and `A1g` overtakes at `0.75 eV` (`0.993 -> 0.934`)) and supports `H-R2-2` in domain ($Z = 1.00 \to 0.21$ lifts $\lambda_{B_{1g}}$ `0.310 -> 2.367` while suppressing $5\text{ K}$ $\rho_s$ `0.0844 -> 0.0335 eV`, bounding ideal `Z in [0.35, 0.70]`).
  - **R4–R5 Non-Collapsed Frontier**: Tracks multi-metric baselines/deferrals/exclusions (`0` ambient room-temperature candidates promoted; `experimental_discovery_claimed=False`) and ranks `cycle2_secno_strain_only_p0_vs_crpa_u` (`0.621 bits/cost`) top via `#27 EPI` ([Validation §34](docs/validation_report.md#issue28-sc-research-roadmap-cycle1) · [Cycle 1 archive](benchmarks/results/issue28_sc_research_cycle1_summary.json) · [Figure 26](benchmarks/results/fig26_issue28_sc_research_cycle1.png)).

**Explicitly Remaining / Unverified (`#28`)**: Zero computational candidate is claimed as an experimentally discovered superconductor or promoted at ambient room temperature (`293–300 K, 1 bar`); Track A `#18 SC3` EPW/Eliashberg and live CHPC R4 stability/convex-hull/phonon/cRPA runs remain open Cycle 2+ work.

## Issue #29 · Digital Superconductor Lab (`mattercu.dsl`)

- **Three-tier controllable virtual superconductor lab (`DSL0–DSL5`, `mattercu sc digital-lab`)**:
  - **DSL0 Protocol Audit & BCS (`dsl.audit`, `dsl.bcs`)**: Explicitly distinguishes classical spin Monte Carlo from missing fermionic DQMC (`pending_external_solver`), computes finite-$T$ constant-DOS BCS ($\lambda=0.3, \omega_c=40\text{ meV} \to \Delta(0)=2.8576\text{ meV}, T_c^{\mathrm{MF}}=18.78\text{ K}, 2\Delta(0)/k_B T_c=3.5322$) with independent `scipy.integrate.quad` parity (`2.84e-14 K`), sub-$T_c$ $\Delta F < 0$, and zero/repulsive controls.
  - **DSL1–DSL2 Microscopic Pairing, Stiffness & KT-RG (`dsl.hubbard_lab`, `dsl.coherence`)**: Exact $U(1)$-symmetric 2–8 site Hubbard ED matches independent Jordan–Wigner matrices (`2.66e-15`), exact half-filling Shiba `|P_s - S_CDW(pi,pi)| = 8.10e-15`, Peierls twist-vs-Kubo stiffness parity (`1.75e-7`), strong-coupling $2t^2/|U|$ pair hopping (`0.0098` rel err at $|U|/t=20$), non-monotonic bilayer $t_\perp$ binding (`H-DSL-3` preserved honestly as `ambiguous`), and `#25 SIS` KT-RG vortex ordering bounds.
  - **DSL3–DSL5 EM Lab, Kubo/TDGL & EPI Acquisition (`dsl.electromagnetic`, `dsl.transport`, `dsl.autonomous`)**: Solves 1D London slabs (`3.84e-5`), $h/(2e)$ Little–Parks rings (`0.0`), 2D self-consistent $25\times 25$ Type-II GL vortices (`w=1.0`, radial ODE RMSE `0.0016`), exact Kubo optical f-sum rule across clean/dirty rings (`2.22e-16`), and real-time TDGL quench/depairing dynamics (`14/14` validation checks in `2.77 s` with HDF5 array export and `0` RT-ambient material claims; [Validation §35](docs/validation_report.md#issue29-digital-superconductor-lab) · [DSL archive](benchmarks/results/issue29_dsl_pilot_summary.json) · [Figure 27](benchmarks/results/fig27_issue29_dsl_pilot.png)).

**Explicitly Remaining / Unverified (`#29`)**: Larger-lattice sign-free fermionic DQMC (`pending_external_solver`), Track A `#18 SC3` live DFPT/EPW/anisotropic Eliashberg, real-material CHPC cRPA $U(\omega)$, and non-equilibrium Keldysh transport remain open next-stage work.

## Issue #30 · Gravity-Inspired Quantum Many-Body Solver (`mattercu.gqmc`)

- **Reproducible CPU FP64 BSS-DQMC, HMC & Kernel Audits (`GQ0–GQ6`, `mattercu gqmc audit|run`)**:
  - **GQ0 Exact Benchmarks (`gqmc.stabilization`, `gqmc.dqmc`)**: Two-sided column-pivoted QR UDT stabilization & $2N\times 2N$ block-preconditioned unequal-time Green's matrices (`U=0, beta=20` equal/unequal-time errors `7.77e-16` / `2.22e-16`; `t=0, beta=1` atomic `0.4361 +/- 0.0231` vs `0.4404`; `2x2` `dtau=0.05` 4-chain DQMC agrees with exact grand-canonical ED across all 7 observables plus half-filling Shiba `SC = CDW` control).
  - **GQ1 Fast Incremental Kernels (`validated_optimization`)**: RNG-locked `0.00e+00` parity between full UDT rebuild, Sherman–Morrison rank-1, and Woodbury delayed GEMM (`k=4, 8, 16`) with `<= 3.53e-13` UDT drift, reaching `288.9 sweeps/s` (`95.0 ESS/s`) on `4x4` and `46.7 sweeps/s` (`32.7 ESS/s`, `k=16`) on `8x8` vs `5.1 sweeps/s` full recompute.
  - **GQ2–GQ4 Explorations (`research_hypothesis` / `validated_optimization`)**: Continuous HS HMC analytical force vs FD `1.28e-09` & Leapfrog/Omelyan reversibility `2.71e-16`/`2.64e-16`; 2D periodic screened Yukawa `rfft2` vs $O(N^2)$ direct parity `1.22e-15` (`2.59x` at `32x32`); `8x8` off-diagonal Green SVD honestly confirms metallic `U=0` keeps `16/16` rank at `1e-4`.
  - **GQ6 Sign-Free Pairing vs Repulsive Sign Control**: Balanced attractive `4x4`/`8x8` (`U=-4, mu=-2.5`) maintains exact `<sign>=1.0000` with $P_s$ growing across $\beta t = 2 \to 4$, whereas doped repulsive `4x4` (`U=+8, mu=+2.0`) honestly decays to `<sign> = 0.2714 +/- 0.0821` at $\beta t=4$ (`7/7` checks in `40.29 s`, zero overclaim flags; [Validation §36](docs/validation_report.md#issue30-gqmc-solver) · [GQMC archive](benchmarks/results/issue30_gqmc_pilot_summary.json) · [Figure 28](benchmarks/results/fig28_issue30_gqmc_pilot.png)).

**Explicitly Remaining / Unverified (`#30`)**: External `SmoQyDQMC.jl` runtime, CUDA/JAX GPU tensor-core kernels, and cluster-scale production DQMC production runs remain open/external.

## Issue #31 · Predictive Superconductivity Validation Loop (`mattercu.sc3`)

- **Closed-Loop Validation Across P0-A Conventional EPC, P0-B Many-Body & P1 Promotion Gates (`mattercu sc3 audit|run`)**:
  - **P0-A Real QE 7.6 DFPT Blind Loop (`sc3.eliashberg`, `sc3.conventional`)**: Decouples target-blind DFPT/Eliashberg prediction (`predict_conventional_epc_blind`, fixed $\mu^*=0.10$, `[0.10, 0.13]` band, zero target-$T_c$ fitting) from unblinded scoring (`evaluate_conventional_epc_predictions`) using live `phy-gpus` PseudoDojo NC-SR-04 PBE DFPT: `7/8` materials evaluated (`Al=2.19 K`, `Cu=0.00 K` ctrl, `Pb=4.35 K`, `Nb=15.90 K`, `MgB2` aniso `30.79 K` vs iso `21.79 K`, `H3S=203.73 K` & `D3S=147.26 K` plus `268 GPa` stable check `215.76 / 158.61 K`). Strict stability/projection gating sets `material_blind_validated = 0` (`H3S`/`D3S` gated by harmonic soft modes, `MgB2` by coarse-`q` empirical projection, `LaH10 @ 170 GPa` `pending` on anharmonic SSCHA). Pure holdout coverage is `40.0%` (`2/5` vs `57.14%` all-evaluated; non-hydride holdout MRE `44.26%`, overall holdout MRE `27.49%`), so strict holdout physical adequacy honestly fails (`5/6` checks).
  - **P0-B Fermionic DQMC Stiffness & Causal BSE (`sc3.manybody`)**: Verifies exact Ward identity `<= 5.53e-4` across `4x4..8x8` local + `12x12` `phy-gpus` (`<= 1.06e-4`), `U=0` `8x8` normal-metal control ($D_s/\pi = -0.0037$ vs finite-$\omega$ `Drude = 0.1262`), half-filling Shiba `SC/CDW`, fixed-$t$ $|U|/t=1\to 16$ stiffness drop (`966.7 K` proxy rejected; BKT-unentered / fixed-$\Delta\tau$ disclosed), and particle-number-constrained `NdNiO2` Wannier90 ($d^9$ `n=9.0, 8.8, 8.5`) + causal plasmon-pole reduced-kernel BSE (`lambda_RPA=0.468 -> lambda_BSE=0.536` at $d^9$, scoped `numerical_verified`).
  - **P1 Unified Promotion Gates (`sc3.promotion`)**: Uses reachable `evaluate_promotion_gate`, Goldberg `compute_pareto_ranks`, numeric `pressure_gpa`, and `5/5` synthetic positive/negative discriminators across `24` conditions (`7` `model_validated`, `17` `pending`; `10` `excluded`, `11` `deferred`, `3` `experimental_verification_required`) with **`0` ambient room-temperature computational promotions** (`5/6` checks in `12.50 s`; [Validation §37](docs/validation_report.md#issue31-sc3-predictive-loop) · [SC3 archive](benchmarks/results/issue31_sc3_validation_summary.json) · [Figure 29](benchmarks/results/fig29_issue31_sc3_predictive_loop.png)).

**Explicitly Remaining / Unverified (`#31`)**: Anharmonic SSCHA phonons (`LaH10`, `200 GPa` `H3S`/`D3S`), SOC EPW for `Pb`, spin fluctuations for `Nb`, converged dense Wannier-EPW orbital anisotropy for `MgB2`, and doped multi-orbital fermionic QMC beyond the sign-problem wall remain open.

## License

BSD-3-Clause (see [LICENSE](LICENSE)). External GPL tools (Quantum ESPRESSO, Wannier90, EDRIXS) are interfaced strictly via subprocess and file I/O in Phase 3 without vendoring or linking.
