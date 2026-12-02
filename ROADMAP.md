# NickelSim Development Roadmap

- **Phase 1 — Minimal Viable Scientific Kernel (Current v0.1.0)**
  - General lattice & periodic boundary conditions (CIF/POSCAR/XYZ, supercells, strain, doping).
  - Single-layer, bilayer, and trilayer Heisenberg/XXZ/DM spin Hamiltonians.
  - General Colpa Linear Spin-Wave Theory (LSWT) + INS polarization & form factors.
  - Implicit-Midpoint deterministic LLG and Stratonovich–Heun stochastic LLG with HDF5 checkpoints.
  - Parseval-normalized FFT $S(\mathbf{q})$ and $S(\mathbf{q}, \omega)$.
  - Graph-colored vectorized CPU Monte Carlo (Metropolis + over-relaxation) with Madras–Sokal $\tau_{\text{int}}$, jackknife errors, and Binder cumulant crossings.
  - Analytical and literature validation benchmark suite.

- **Phase 2 — High-Performance Computing**
  - JAX GPU-accelerated LLG & Monte Carlo backends (`backend="jax"`).
  - Parallel Tempering (replica exchange) for frustrated and quasi-2D magnets.
  - Automated multi-parameter phase diagram engine (`nickelsim.phase`) with MPI task parallelism.
  - Profiling & large-scale ($>10^6$ spin) benchmarks.

- **Phase 3 — Real Materials Prediction**
  - File/subprocess interfaces to Quantum ESPRESSO, Wannier90, TB2J, and Phonopy (`nickelsim.electronic`).
  - Full Kramers–Heisenberg RIXS cross-section interface via EDRIXS.
  - Pressure/strain-coupled structure-to-exchange workflows for $\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$, $R\text{NiO}_2$, $\alpha\text{-Fe}_2\text{O}_3$, and $\text{EuAl}_4$.

- **Phase 4 — Materials Discovery & UQ**
  - High-throughput screening workflows (`nickelsim.screening`).
  - Gaussian Process surrogates, Bayesian optimization, MCMC / SBI parameter inference, and sensitivity analysis (`nickelsim.uncertainty`).
  - Optional quantum many-body / Hubbard interfaces.
