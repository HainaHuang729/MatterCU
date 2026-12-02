# Open-Source Ecosystem Survey & NickelSim Architectural Positioning

Before implementing NickelSim, we evaluated the existing computational magnetism, DFT-to-Hamiltonian, spectroscopy, and materials-workflow ecosystems to avoid reinventing mature solvers and to identify genuine gaps for strongly correlated layered oxides (nickelates, cuprates) and altermagnets.

## 1. Existing Software Landscape

| Package | Language | License | Primary Strengths | Limitations / Gaps Relative to NickelSim Goals |
| :--- | :--- | :--- | :--- | :--- |
| **Sunny.jl** | Julia | MIT | Symmetry-guided spin modeling, $SU(N)$ coherent-state LSWT & dynamics, KPM supercell solver | Julia runtime boundary; less plug-and-play with Python `ase`/`pymatgen`/`TB2J`/ML/UQ pipelines |
| **SpinW** | MATLAB | GPL-3.0 | Mature dipole LSWT, space-group bond generation, INS cross-section fitting | Requires proprietary MATLAB license natively; GPL-3.0 copyleft; no large-scale finite-$T$ LLG or MC |
| **UppASD** | Fortran / C | GPL-3.0 | Large-scale MPI/OpenMP atomistic LLG spin dynamics & MC coupled to DFT | Fortran input/build workflow; no analytical Colpa LSWT solver; GPL-3.0 copyleft |
| **Spirit** | C++ / Python | MIT | Fast LLG, energy minimization, GNEB topological pathfinding, interactive UI | Focused on classical skyrmions/thin films; no built-in Colpa LSWT or INS/RIXS scattering pipeline |
| **Quantum ESPRESSO** | Fortran | GPL-2.0+ | Mature plane-wave DFT / DFPT solver | Electronic structure only; must be driven externally via file I/O (Phase 3) |
| **Wannier90** | Fortran | GPL-2.0 | Maximally localized Wannier functions (`_hr.dat`) | Tight-binding extraction only; external subprocess/file interface |
| **TB2J** | Python | BSD-2-Clause | Automated Green's-function magnetic exchange ($J$, DM, anisotropy) from Wannier90/DFT | Produces exchange tensors; does not perform LSWT, LLG, MC, or RIXS/INS spectroscopy |
| **EDRIXS** | Python / Fortran | GPL-3.0 | Exact diagonalization Kramers–Heisenberg RIXS & XAS multiplet solver | Local impurity/cluster ED; does not simulate extended lattice spin waves, LLG, or MC thermodynamics |
| **Phonopy** | Python / C | BSD-3-Clause | Harmonic/quasi-harmonic phonon dispersion and thermal properties | Lattice dynamics only; external interface in Phase 3 |
| **AiiDA / atomate2** | Python | MIT / BSD-3-Clause-LBNL | Provenance-tracked DFT/HT workflow orchestration | Infrastructure frameworks without specialized spin-dynamics or scattering physics kernels |

## 2. Licensing Strategy

NickelSim is licensed under **BSD-3-Clause**. To preserve permissive compatibility:
- Core dependencies (`numpy`, `scipy`, `matplotlib`, `pyyaml`, `h5py`, and optional `ase`, `pymatgen`, `spglib`, `jax`) are BSD/MIT/Apache-2.0 compatible.
- Copyleft tools (**Quantum ESPRESSO**, **Wannier90**, **EDRIXS**) will be invoked strictly as external executables or via standardized data files (`_hr.dat`, `.cif`, `exchange.out`) in Phase 3, never vendored or statically linked into `nickelsim`.

## 3. NickelSim Core Differentiation

1. **Cosmology-Inspired End-to-End Python Pipeline**: Clean modular separation (`Structure -> Hamiltonian -> Solver [LSWT / LLG / MC] -> Scattering / Statistical UQ`) inspired by `CAMB`/`CLASS`, with strict provenance tagging and conservation diagnostics.
2. **Unified Analytical LSWT + Nonlinear Classical Dynamics + MC**: Direct cross-validation between Colpa Bogoliubov LSWT, Parseval-normalized FFT $S(\mathbf{q}, \omega)$ from Implicit-Midpoint LLG, and graph-colored Metropolis MC in one Python package.
3. **Layered Oxide & Altermagnet First-Class Support**: Native handling of supercell transformation matrices ($\sqrt{2}\times\sqrt{2}$ Néel cells), bilayer/trilayer $q_z$ optical-acoustic modulation (e.g., $\text{La}_3\text{Ni}_2\text{O}_7$, $\text{La}_4\text{Ni}_3\text{O}_{10}$), and full $3\times 3$ sublattice exchange/DM tensors for altermagnets ($\alpha\text{-Fe}_2\text{O}_3$).
4. **Statistical Rigor by Default**: Madras–Sokal integrated autocorrelation time, jackknife error propagation, and Binder cumulant crossing estimates built into every Monte Carlo run.
