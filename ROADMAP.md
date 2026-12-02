# NickelSim Development Roadmap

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
  - High-throughput screening workflows (`nickelsim.screening`: `CandidateGenerator` for rare-earth substitutions, oxygen vacancies, pressure/strain grids, multilayer presets; `MaterialsScreener` with structural/phonon/LSWT filters, Pareto non-dominated ranking, propagated uncertainties, explicit model limitations, and experimental recommendations).
  - Pure NumPy/SciPy AI & UQ (`nickelsim.uncertainty`: ARD Matérn-5/2 & RBF `GaussianProcessSurrogate`, `BayesianOptimizer`, `AffineInvariantMCMC` with split-$\hat{R}$, `SimulationBasedInference` via rejection ABC + local-linear regression, `sobol_sensitivity_analysis`, and `propagate_parameter_uncertainty`).
  - Fermionic small-cluster Exact Diagonalization (`nickelsim.hamiltonian.hubbard`: `HubbardModel` single/extended/bilayer ED up to $n_{\text{sites}} \le 8$ with exploratory pair-binding diagnostics + `MultiOrbitalHubbardModel` rotationally invariant Kanamori multiplet and bilayer $e_g$ dimer ED), alongside explicit external solver guards for thermodynamic DMFT/DMRG limits.
