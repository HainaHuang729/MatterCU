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

- **Phase 3 — Full Ab-Initio Materials Prediction (Next)**
  - End-to-end automated Quantum ESPRESSO -> Wannier90 -> TB2J -> Phonopy cluster workflows (`nickelsim.electronic`).
  - Full Kramers–Heisenberg RIXS cross-section interface via external EDRIXS for multi-orbital / itinerant / bimagnon regimes.
  - Pressure/strain-coupled structure-to-exchange workflows for $\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $R\text{NiO}_2$, $\alpha\text{-Fe}_2\text{O}_3$, and $\text{EuAl}_4$.

- **Phase 4 — Materials Discovery & UQ**
  - High-throughput screening workflows (`nickelsim.screening`).
  - Gaussian Process surrogates, Bayesian optimization, MCMC / SBI parameter inference, and sensitivity analysis (`nickelsim.uncertainty`).
  - Optional quantum many-body / Hubbard interfaces.
