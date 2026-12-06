# MatterCU Development Roadmap (formerly NickelSim)

Issues #2 (A/B/C RIXS), #3 (CU-Suite RIXS algorithms & GPU/emulator), #4 (Unified Quantum Materials Platform), and #5 (`NickelSim -> MatterCU` rebrand) are unified under the single modular `mattercu` repository architecture (`src/mattercu/`), with a tested deprecated `nickelsim` compatibility shim retained until `v1.0.0`.

- **Phase 1 — Minimal Viable Scientific Kernel (`v0.1.0` — Completed)**
  - General lattice & periodic boundary conditions (CIF/POSCAR/XYZ, supercells, strain, doping).
  - Single-layer, bilayer, and trilayer Heisenberg/XXZ/DM spin Hamiltonians.
  - General Colpa Linear Spin-Wave Theory (LSWT) + INS polarization & form factors.
  - Implicit-Midpoint deterministic LLG and Stratonovich–Heun stochastic LLG with HDF5 checkpoints.
  - Parseval-normalized FFT $S(\mathbf{q})$ and $S(\mathbf{q}, \omega)$.
  - Graph-colored vectorized CPU Monte Carlo (Metropolis + over-relaxation) with Madras–Sokal $\tau_{\text{int}}$, jackknife errors, and Binder cumulant crossings.
  - Analytical and literature validation benchmark suite.

- **Issue #1 / P0 Forward Quantum RIXS & Electronic Downfolding (`v0.2.0` — Completed)**
  - CPU reference $2p \leftrightarrow 3d$ Kramers–Heisenberg engine (`AtomicRIXSModel`, $3d^9$ & $3d^8$) and `ScatteringOperator` rank-(0,1) projection.
  - Sublattice-resolved `CollectiveResponse` (LSWT, LLG FFT, exact dimer ED, Sunny.jl / SpinW export adapters) with coherent contraction.
  - `VirtualSpectrometer` with soft X-ray scattering geometry, $\pi/\sigma/C_L/C_R$ polarizations, resolution convolution, and versioned HDF5 outputs.
  - Independent parameter & downfolding workflow (`nickelsim.electronic`: Wannier90 `*_hr.dat`, TB2J `exchange.out`/JSON, Quantum ESPRESSO `pw.x` I/O, `ModelDownfolding`, `HamiltonianBuilder`) and RIXS sensitivity quantification (`quantify_rixs_sensitivity`, `compare_ab_initio_vs_fitted`).

- **Phase 2 — High-Performance Computing & Phase Diagrams (`v0.3.0` — Completed)**
  - Numba JIT (`@njit(cache=True, nogil=True)`) graph-colored Metropolis & over-relaxation kernels (`~7.7–9.1×` CPU speedup, up to `7.59M` spin updates/s) + optional JAX XLA/GPU LLG backend (`JAXLLGSimulator`).
  - Parallel Tempering (replica exchange) Monte Carlo (`ParallelTemperingSimulator`, `geometric_temperature_ladder`) with round-trip tracking.
  - Automated multi-parameter phase diagram solver (`PhaseDiagramEngine`, `PhaseDiagramResult` HDF5 serialization, `plot_phase_diagram`) with multi-thread (`nogil`) and `mpi4py` task parallelism.
  - Profiling & large-scale ($65{,}536$ spins) throughput benchmarks.

- **Phase 3 — Full Ab-Initio Materials Prediction (`v0.4.0` — Completed)**
  - Complete Section 3 target material CIFs & presets ($\text{La}_2\text{CuO}_4$, $\text{NdNiO}_2$, $\text{PrNiO}_2$, $\text{SmNiO}_2$, $\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $\alpha\text{-Fe}_2\text{O}_3$, $\text{EuAl}_4$).
  - End-to-end automated Quantum ESPRESSO (`vc-relax`, `scf`, `nscf`, `pw2wannier90`) -> Wannier90 (`.win` + total/orbital DOS) -> TB2J -> Phonopy (displaced supercells, harmonic dynamical matrix stability, YAML parsers) -> Slurm pipeline (`AbInitioPipeline`, `SlurmConfig`).
  - External EDRIXS full Kramers–Heisenberg RIXS interface (`EDRIXSConfig`, `build_edrixs_hopping_matrix`, `export_edrixs_inputs`, `parse_edrixs_output`, `run_edrixs_spectrum`).
  - Pressure/strain-coupled structure-to-exchange workflows (`BirchMurnaghanEOS`, `apply_epitaxial_biaxial_strain`, `bond_geometry_with_bridging_oxygen`, `AbInitioCouplingTable`, `HarrisonSuperexchangeModel`, `PressureStrainWorkflow`) and altermagnetic chiral magnon splitting (`altermagnetic_magnon_chirality`).

- **Phase 4 — Materials Discovery, UQ, & Quantum Many-Body ED (`v0.5.0` — Completed)**
  - High-throughput screening workflows (`mattercu.screening`: `CandidateGenerator` for rare-earth substitutions, oxygen vacancies, pressure/strain grids, multilayer presets; `MaterialsScreener` with structural/phonon/LSWT filters, Pareto non-dominated ranking, propagated uncertainties, explicit model limitations, and experimental recommendations).
  - Pure NumPy/SciPy AI & UQ (`mattercu.uncertainty`: ARD Matérn-5/2 & RBF `GaussianProcessSurrogate`, `BayesianOptimizer`, `AffineInvariantMCMC` with split-$\hat{R}$, `SimulationBasedInference` via rejection ABC + local-linear regression, `sobol_sensitivity_analysis`, and `propagate_parameter_uncertainty`).
  - Fermionic small-cluster Exact Diagonalization (`mattercu.hamiltonian.hubbard`: `HubbardModel` single/extended/bilayer ED up to $n_{\text{sites}} \le 8$ with exploratory pair-binding diagnostics + `MultiOrbitalHubbardModel` rotationally invariant Kanamori multiplet and bilayer $e_g$ dimer ED), alongside explicit external solver guards for thermodynamic DMFT/DMRG limits.

- **Unified Platform, Discovery & MatterCU Rebrand (`v0.6.0` — Issues #2, #3, #4, #5)**
  - **Issues #2 & #3**: Unified A/B/C RIXS engine, Feshbach/Schur + Block Lanczos solver, 23-parameter AD/Fisher/HMC/EIG, NVIDIA L40S JAX CUDA backend (`2.22e-16` parity), ResMLP+ARD-GP multi-fidelity emulator, and Woodbury GP + virtual Poisson CCD + SBC joint inversion.
  - **Issue #4 (M0, M2, M4, M5)**: CU-Suite-inspired `mattercu.platform` contracts, plugin registry (`solver=9`, `observable=5`, `instrument=2`, `inference=6`), `mattercu doctor`, distinct $2p$ XPS / Fleury–Loudon Raman / INS models, cross-material M4 extrapolation (`La3Ni2O7`, `NdNiO2`, `La2CuO4`, $d$-wave altermagnet) with explicit negative results, and M5 Pareto inverse design + 6-channel beamtime EIG/OOD optimizer.
  - **Issue #5**: Official rebrand from `NickelSim` to **MatterCU (Matter Computing Unified)** (`mattercu` package & CLI + `nickelsim` deprecated compatibility shim until `v1.0.0`). Remaining planned / unverified work: live CHPC `La3Ni2O7` `hp.x`+Wannier run (#2 Mode A), blind evaluation against raw beamline `La3Ni2O7` counts, native ARPES/DMFT solvers.

- **Wave 2 — Physics-First Hardening, HPC, Correlated Electrons & Discovery (`Issues #9–#17` — Stage Milestones Archived & Verified in CI)**
  - **S0–S5 (`#9–#14`)**: Strict P0 provenance & `<= 1 meV` numerical convergence (`S0`), matrix-free Fock Krylov unified solvers (`S1`/`S3`), live QE/Wannier/phonon closure (`S2`), microscopic two-magnon & vibronic RIXS channels (`S4`), and full-channel UQ (`S5`) ([Validation §§21–24](docs/validation_report.md#s2-first-principles-closure)).
  - **S6 (`#15`)**: Resident GPU Krylov kernels, distributed multi-GPU/MPI scaling, surrogate release, and live NVIDIA A800 validation ([Validation §25](docs/validation_report.md#s6-hpc-scaling)).
  - **S7 (`#16`)**: Native ED/IPT DMFT, Padé/Tikhonov-MEM analytic continuation, dipole-gated ARPES, causal dynamical-screening checks, and offline TRIQS/GW-BSE bundles ([Validation §26](docs/validation_report.md#s7-correlated-dmft-arpes)).
  - **S8 (`#17`)**: Supercell/defect/pressure ensembles, live `phy-gpus` QE `7.6` $\mathrm{SrCuO_2}$ pressure (`0/10/20 GPa`) & neutral $V_{\mathrm{O}}^0$ (`2×1×1` vs `2×2×1`) checks, grouped OOD native fallback, constrained Pareto inverse design (`theoretical_candidate` only), and Slurm array replay ([Validation §27](docs/validation_report.md#s8-materials-discovery)). Open `#17` items: 3D `2×2×2`/`3×3×2` dilute vacancy checks & full convex-hull/phonon sweeps.

- **MatterCU-SC — Superconducting Materials Fingerprint Atlas & Physics-Driven Discovery (`Issues #18–#19` — `SC0` & `SC1 FP0/FP1` Complete; `FP2/FP3/SC2/SC3/SC4` Active)**
  - **`SC0` & `SC1` (`FP0`/`FP1`)**: `mattercu.contracts.sc` & `mattercu.sc` (`16` pilot conditions / `9` independent parents, frozen split protocol `017d5dd9...`, `8`-database audit matrix, `54` core descriptors across 10 categories, `439/864` applicable pilot features, `10` checksummed raw NPZs, Slurm worker replay, and 5-domain matched-accuracy gates preserving negative results honestly) ([Validation §28](docs/validation_report.md#sc0-sc1-fingerprint-atlas)).
  - **Remaining open stages**: `FP2` (live HPC expansion to 20–40 -> 100–300 verified conditions), `FP3` + `SC2` (exploratory grouped statistics & ablation on frozen `SC0` splits), `SC3` (finite-temperature pairing & EPC/Eliashberg solvers), and `SC4` (independent out-of-sample screening).

- **Issues #22 & #24 · SECNO microscopic RIXS closure and MPF**
  - `mattercu mpf audit`, `identifiability` and `evaluate` reproduce the source inventory, probe ranks and 52 grouped-transfer or reconstruction scores. All 16 tier/model combinations miss the predeclared adequacy thresholds. #23 AAC retains the full Ni–Sm hopping, d⁸R sectors and self-consistent screening. [Validation §29](docs/validation_report.md#issue22-issue24-secno-mpf) · [SECNO/MPF archive](benchmarks/results/issue22_24_secno_mpf_summary.json)

- **Issue #23 · Adaptive Ab-initio Convergence (AAC — Pilot & Multi-Sector Framework Complete; Live HPC Supercell/cRPA/BSE Pending)**
  - Implemented `mattercu.contracts.aac`, `mattercu.quantum.ni_o_r_multisector` ($d^9 + d^{10}\underline{L} + d^8 R^1$ Slater/Kanamori + full $5\times 5$ Ni–Sm Wannier shells, `< 5e-12` Krylov parity), `mattercu.aac` (`AdaptivePhysicsConvergence`, `L0 -> L6`, `TaskStore`, Wannier ED-DMFT, Lindhard/RPA, blind `OP` + `OD`/`PSNO` holdouts), and `mattercu aac plan|run|verify-baseline`. Numerical and solver parity ladders converge while the physical completeness gate honestly exits as `model_incomplete` pending live neutral supercell DFT, cRPA $U(\omega)$, and nonlocal BSE two-particle vertices ([Validation §30](docs/validation_report.md#issue23-adaptive-abinitio-convergence) · [AAC archive](benchmarks/results/issue23_aac_pilot_summary.json)).

- **Issue #25 · Symmetry & Invariant Solver (SIS — Symbolic, Symmetry, Pairing, Coherence & Discovery Complete; Live HPC cRPA/BSE Pending)**
  - Implemented `mattercu.contracts.sis`, `mattercu.sis` (`SymbolicInvariantEngine`, `SymmetryProjector`, `PairingKernelSolver`, `PhaseCoherenceSolver`, `InvariantDiscovery`), `mattercu sis plan|check-scaling|run`, separable BCS (`8.84e-16`), Wannier projector (`4.00e-15`), Ward/twist (`<= 1.62e-4`), KT-RG $T_{\mathrm{BKT}}^{\mathrm{RG}} < T_{\mathrm{BKT}}^{\mathrm{bare}} < T_{\mathrm{pair}}$, Buckingham $\Pi$ / target-$T_c$-blind falsification controls refuting universal $1/(16\pi)$, and dry-run HPC Slurm previews ([Validation §31](docs/validation_report.md#issue25-symmetry-invariant-solver) · [SIS archive](benchmarks/results/issue25_sis_pilot_summary.json)).

- **Issue #26 · CU-Transfer & Autonomous Superconductivity Research (`mattercu.cu_transfer` — M0–M5 CPU Framework Complete; Pilot B EPC & Live HPC Pending)**
  - Implemented `mattercu.contracts.cu_transfer`, `mattercu.cu_transfer` (`PairingAD`, clean-room `FreeKnotPairing`, `QuantumZoom`, `ActiveMatterDiscovery`, `La3Ni2O7` Pilot A & deferred `MgB2` Pilot B), and `mattercu sc explore` (`6.17 s` full pilot, `1.71e-7`/`2.43e-7` AD-vs-FD parity, `p=0.0164` vs null mocks, `1.70e-15` Feshbach–Schur vs `0.3668` static O-drop error, CRN LF$\to$HF GP calibration with ESS `0.633` and OOD guards; [Validation §32](docs/validation_report.md#issue26-cu-transfer-autonomous-sc) · [CU-Transfer archive](benchmarks/results/issue26_cu_transfer_pilot_summary.json)).

- **Issue #27 · Epistemic Physics Inference (`mattercu.epi` — EPI0–EPI5 Framework & SECNO/Pairing Pilots Complete; Live Strain-Only/cRPA/EPW Diagnostics Pending)**
  - Implemented `mattercu.contracts.epi`, `mattercu.epi` (`EvidenceDependencyDAG`, `PhysicsConsistencySuite` `7/7` + bug injections, `DiscrepancyInferenceEngine`, `DiagnosticAcquisition`, New-Physics gate, SECNO Pilot A & Pairing Pilot B), and `mattercu epi audit|compare|diagnose` (`2.63 s` full pilot, $N_{\mathrm{raw}}=6 \to N_{\mathrm{eff}}=2.57$, single-pair `non_identifiable` guard, Student-$t$ IRLS control, `diag_2_strain_only_p0_supercell` top ranked; [Validation §33](docs/validation_report.md#issue27-epistemic-physics-inference) · [EPI archive](benchmarks/results/issue27_epi_pilot_summary.json)).

- **Issue #28 · SC Research Roadmap (`mattercu.research` — Bounded Research Cycle 1 Complete; Long-Term North Star Cycles 2+ Active)**
  - Implemented `mattercu.contracts.research` (`ResearchHypothesis`, `EvidenceRecord`, `ConstraintRecord`, `CandidateRecord`, `ResearchDecision`), `mattercu sc research`, persistent [Research Journal](docs/sc_research_journal.md), and live Cycle 1 (`0.96 s`, Track A/B separation, refutes monotone `H-R2-1` $t_\perp$ hypothesis at `0.587/0.75 eV`, demonstrates `H-R2-2` $Z$ pairing-vs-stiffness trade-off across `1.0 -> 0.21`, `0` RT-ambient promotions; [Validation §34](docs/validation_report.md#issue28-sc-research-roadmap-cycle1) · [Cycle 1 archive](benchmarks/results/issue28_sc_research_cycle1_summary.json)).

- **Issue #29 · Digital Superconductor Lab (`mattercu.dsl` — DSL0–DSL5 Virtual Experiments & Bounded Pilot Complete; DQMC & Live SC3/R4 Pending)**
  - Implemented Layer-0 `mattercu.contracts.dsl` (strict Tier A/B/C evidence tags + anti-overclaim guards), `mattercu sc digital-lab`, HDF5 array export, and bounded Pilot 1 (`2.77 s`, `14/14` checks): finite-$T$ BCS (`2.84e-14 K` vs `quad`), 2–8 site attractive Hubbard ED (`2.66e-15` JW parity, `8.10e-15` Shiba `SC=CDW`), twist-vs-Kubo stiffness (`1.75e-7`) + $2t^2/|U|$ pair-hopping trade-off, Tier A London/ring/2D Type-II GL vortex (`w=1.0`, `0.0016` radial ODE RMSE), Kubo optical f-sum (`2.22e-16`), real-time TDGL quench/depairing, and `#27 EPI` experiment queueing (`0` RT-ambient claims; [Validation §35](docs/validation_report.md#issue29-digital-superconductor-lab) · [DSL archive](benchmarks/results/issue29_dsl_pilot_summary.json)).

- **Issue #30 · Gravity-Inspired Quantum Many-Body Solver (`mattercu.gqmc` — GQ0–GQ6 CPU Baseline & Kernels Complete; External Julia/GPU Pending)**
  - Implemented Layer-0 `mattercu.contracts.gqmc` (telemetry-free scientific hashing & anti-overclaim guards), `mattercu gqmc audit|run`, two-sided QR UDT stabilization & $2N\times 2N$ unequal-time Green's matrices (`U=0, beta=20` errors `7.77e-16`/`2.22e-16`, `2x2` `dtau=0.05` DQMC vs exact ED & Shiba `SC=CDW`), Sherman–Morrison rank-1 (`288.9 sweeps/s` on `4x4`) & Woodbury delayed GEMM (`46.7 sweeps/s` at `k=16` on `8x8`) with `0.00e+00` RNG-locked parity, continuous HMC (`1.28e-09` force FD err, `~2.7e-16` Leapfrog/Omelyan reversibility), 2D Yukawa `rfft2` (`1.22e-15` parity, `2.59x` at `32x32`), honest metallic `U=0` SVD rank audit (`16/16` at `1e-4`), and sign-free attractive pairing vs doped repulsive `U=+8` `<sign>` decay (`0.2714 +/- 0.0821` at `beta=4`, `7/7` checks in `40.29 s`; [Validation §36](docs/validation_report.md#issue30-gqmc-solver) · [GQMC archive](benchmarks/results/issue30_gqmc_pilot_summary.json)).
