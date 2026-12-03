# NickelSim Phase 1 Scientific Validation Report

All numerical metrics reported below were directly measured by running `pytest -v` (25 tests) and `python benchmarks/validate_phase1.py` (`nickelsim v0.1.0`, CPU/NumPy backend, elapsed `148.36 s`).

## 1. Automated Test Suite

- **Command**: `.venv/bin/python -m pytest -v`
- **Result**: **25 passed, 0 failed** (`148.64 s`).

## 2. Analytical Linear Spin-Wave Theory (Colpa BdG Solver)

| Benchmark (`analytical_benchmark`) | Measured Max Absolute Error [meV] | Pass Criterion |
| :--- | :--- | :--- |
| 1D FM Heisenberg chain ($J = -12.5\ \text{meV}, S = 1.5$) | `2.842e-14` | `< 1e-9` |
| 2D Square Néel AFM ($J_1 = 146.3\ \text{meV}, S = 0.5$) | `1.418e-12` | `< 1e-9` |
| 2D Bilayer Heisenberg AFM ($J_\parallel = 3.5\ \text{meV}, J_\perp = 64.0\ \text{meV}, S = 0.5$) | `3.608e-13` | `< 1e-9` |
| 2D Trilayer Heisenberg AFM at $\Gamma$ ($J_\parallel = 5.0\ \text{meV}, J_\perp = 50.0\ \text{meV}, S = 0.5$) | `3.750e-08` | `< 1e-6` |

## 3. Classical LLG Spin Dynamics & Parseval FFT $S(\mathbf{q}, \omega)$

Evaluated on a $12\times 12$ supercell of the $\sqrt{2}\times\sqrt{2}$ 2D square AFM ($J_1 = 10.0\ \text{meV}, S = 1.0$) evolved undamped for $3{,}000$ steps ($\Delta t = 0.004\ \text{ps}$) using the Implicit Midpoint integrator after gentle thermalization at $T = 2.0\ \text{K}$:

- **Max spin-length drift** $\max_i ||\mathbf{S}_i(t)| - S_i|$: **`1.191e-13`**
- **Relative total energy drift** $\max_t |E(t) - E_0| / |E_0|$: **`3.501e-15`**
- **Discrete Parseval sum-rule error** (boxcar window): **`1.137e-13`**
- **FFT $S(\mathbf{q}, \omega)$ peak energy vs Colpa LSWT** (max relative error across non-zero on-grid wavevectors $\Gamma \to X \to M$): **`1.84%`** (`0.01843`)

## 4. Monte Carlo Critical Temperature Benchmarks (Binder Cumulant Crossings)

| Model (`analytical_benchmark`) | System Sizes $L$ | Measured $k_B T_c / (|J| S^2)$ | Reference Value | Relative Error |
| :--- | :--- | :--- | :--- | :--- |
| 2D Square Ising FM | $L \in \{8, 12, 16\}$ | `2.225 ± 0.027` | `2.2692` (Onsager exact) | `1.94%` |
| 3D Simple Cubic Heisenberg FM | $L \in \{6, 8\}$ | `1.421 ± 0.015` | `1.4429` (Chen–Ferrenberg–Landau 1993) | `1.51%` |

## 5. Generated Validation Figures

1. `benchmarks/results/fig1_la2cuo4_lswt.png`: $\text{La}_2\text{CuO}_4$ INS intensity (Coldea et al. 2001 effective $J$) and Colpa LSWT vs analytical 2D AFM dispersion.
2. `benchmarks/results/fig2_la3ni2o7_bilayer_lswt.png`: $\text{La}_3\text{Ni}_2\text{O}_7$ bilayer $q_z d_\perp = 0$ (acoustic) vs $q_z d_\perp = \pi$ (optical) spectral weight modulation.
3. `benchmarks/results/fig3_llg_vs_lswt_sqw.png`: Implicit-Midpoint LLG FFT $S(\mathbf{q}, \omega)$ overlaid with Colpa LSWT and energy-conservation diagnostics.
4. `benchmarks/results/fig4_mc_binder_tc.png`: 2D Ising and 3D Heisenberg Binder cumulant crossings with jackknife error bars.
5. `benchmarks/results/fig5_nickelate_rixs_forward.png`: Forward RIXS pipeline on $\text{NdNiO}_2$ (reproduced $(H,0)\ \pi$-pol + held-out $\sigma$-pol and $(H,H)$ predictions) and bilayer $\text{La}_3\text{Ni}_2\text{O}_7$.

## 6. Forward RIXS Pipeline Validation (Issue #1, Schema `v0.2.0`)

Measured directly by `pytest tests/test_rixs_pipeline.py -v` (6/6 passed) and `.venv/bin/python benchmarks/validate_rixs_pipeline.py`:

- **Direct 2-site $S=1/2$ AFM dimer Kramers–Heisenberg ED vs projected `ScatteringOperator` + `CollectiveResponse` contraction**: max relative discrepancy **`2.18e-16`** across $\mathbf{q}$, local rotations, and linear/circular polarizations.
- **Global $SO(3)$ rotation invariance** (bilayer AFM with hybrid $e_g$ orbital model): degenerate-mode summed intensity invariant to `< 1e-11`.
- **Haverkort/Ament selection rules**: $d_{x^2-y^2}$ $z$-polarization extinction (`< 1e-12`), $d_{3z^2-r^2}$ dipole ratio `2.000`, and $3d^8$ ($S=1$) explicit quadrupole residual reporting.
- **$\text{NdNiO}_2$ Ni $L_3$-edge (`853.0 eV`, $2\theta = 150^\circ$, FWHM `35 meV`, `parameter_source="fitted_model"`)**:
  - Max rank-(0,1) projection residual: **`1.541e-09`** (`dd_weight_outside_manifold = 0.8996` explicitly flagged in `missing_channels`).
  - Held-out $(H,0)$ grazing-incidence $I_\sigma / I_\pi$ ratio: **`1.13` to `19.30`**.
- **$\text{La}_3\text{Ni}_2\text{O}_7$ bilayer hybrid $e_g$ RIXS**: coherent $q_z$ selection peaks at **`4.17 meV`** ($q_z=0$, acoustic) vs **`30.0 meV`** ($q_z d_\perp = \pi$, optical) at $H=0.06$.

## 7. Electronic Downfolding, TB2J, & Ab-Initio RIXS Sensitivity (Issue #1 Completion)

Measured directly by `pytest tests/test_electronic_and_sensitivity.py -v` (5/5 passed) and `.venv/bin/python benchmarks/validate_ab_initio_sensitivity.py`:

- **Wannier90 `*_hr.dat` roundtrip & Bloch bands**: 2D tight-binding dispersion matches exact $2t(\cos k_x + \cos k_y)$ to `1e-7 eV`.
- **TB2J `exchange.out` exact Hamiltonian equivalence**: `SpinHamiltonian.energy(spins)` matches TB2J's $-\sum_{i\neq j}[J_{\mathrm{iso}}\mathbf{e}_i\cdot\mathbf{e}_j + \mathbf{e}_i^T \mathbf{J}_{\mathrm{ani}}\mathbf{e}_j + \mathbf{D}_{ij}\cdot(\mathbf{e}_i\times\mathbf{e}_j)]$ to `< 1e-12` across isotropic, anisotropic, and DM interactions.
- **$\text{NdNiO}_2$ independent ab-initio (`parameter_source="ab_initio"`) vs fitted (`Lu et al. 2021`) comparison** (`fig6_ab_initio_vs_fitted_sensitivity.png`, reported without tuning):
  - RMS peak-energy discrepancy: **`71.97 meV`** (max **`92.0 meV`**, signed shift `-68.36 meV`, reflecting DFT+U/TB2J $J_1 = 30.0\ \text{meV}$ vs fitted $63.6\ \text{meV}$).
  - Mean relative integrated-weight discrepancy: **`4.44%`**.
  - Sensitivity Jacobians: $\max(\partial E_{\mathrm{peak}}/\partial j_{\mathrm{scale}}) = 80.0\ \text{meV}$, $\max|\partial I_{\mathrm{int}}/\partial \zeta_{3d}| = 0.111\ \text{eV}^{-1}$.

## 8. Phase 2 HPC Backends, Parallel Tempering, & Automated Phase Diagrams

Measured directly by `pytest tests/test_phase2_hpc.py -v` (4/4 passed) and `.venv/bin/python benchmarks/benchmark_phase2_hpc.py` (`fig7_phase2_hpc_and_phase_diagram.png`):

- **Numba JIT vs NumPy Heisenberg MC throughput** (measured across $L \in \{16, 32, 64, 128, 256\}$):
  - $L = 16$ ($256$ spins): NumPy `0.562M` vs Numba `5.128M` updates/s (**`9.13×`**)
  - $L = 64$ ($4{,}096$ spins): NumPy `0.695M` vs Numba `6.081M` updates/s (**`8.75×`**)
  - $L = 128$ ($16{,}384$ spins): NumPy `0.985M` vs Numba `7.593M` updates/s (**`7.71×`**)
  - $L = 256$ ($65{,}536$ spins): NumPy `0.840M` vs Numba `6.588M` updates/s (**`7.84×`**)
- **Parallel Tempering 2D Ising Onsager $T_c$**: replica swap acceptance `> 0.15`, round trips $\ge 1$, Binder crossing matches `2.2692` within `< 3%`.
- **2D Easy-Axis Heisenberg AFM Phase Diagram ($12 \times 12$, $J_1 = 10\ \text{meV}$)**: $k_B T_c$ increases monotonically with anisotropy from `7.17 ± 0.27 meV` ($83.3\ \text{K}$) at $|K_z|/J_1 = 0.02$ to `11.18 ± 0.32 meV` ($129.7\ \text{K}$) at $|K_z|/J_1 = 1.50$.

## 9. Phase 3 Ab-Initio Workflows, Phonopy, EDRIXS, Coupling, & Altermagnetism

Measured directly by `pytest tests/test_phase3_abinitio.py -v` (7/7 passed) and `.venv/bin/python benchmarks/benchmark_phase3_abinitio.py` (`fig8_phase3_abinitio_validation.png`):

- **Curated Section 3 Priority Materials**: All 8 CIF presets verified (`la2cuo4`, `ndnio2`, `prnio2`, `smnio2`, `la3ni2o7`, `la4ni3o10`, `alpha_fe2o3`, `eual4`).
- **Harmonic 1D Phonon Dynamical Matrix**: exact analytical monatomic chain dispersion reproduced to max error **`2.66e-15 THz`**, with acoustic sum rule $\omega(0) = 0$ and imaginary-mode instability flagging.
- **Birch–Murnaghan EOS & Harrison Superexchange $P\text{–}T$ Diagram** (2D $10 \times 10$ square AFM, `unverified_prediction` unless calibrated to ab-initio table): $P(V(P))$ inversion residual `< 1e-9 GPa`; $T_c$ increases monotonically with pressure from **`27.51 ± 2.40 K`** ($0\ \text{GPa}$) to **`33.54 ± 1.88 K`** ($10\ \text{GPa}$), **`40.44 ± 1.31 K`** ($20\ \text{GPa}$), **`43.06 ± 1.89 K`** ($30\ \text{GPa}$), and **`50.78 ± 1.38 K`** ($40\ \text{GPa}$).
- **$d$-Wave Altermagnetic Chiral Magnon Splitting**: conventional Néel AFM shows `0.00 meV` splitting (`< 1e-8 meV`), whereas the $d_{x^2-y^2}$ altermagnet exhibits exact opposite-sign chiral splitting (`max |Delta w| = 10.00 meV`, `+5.00 meV` along $X$ vs `-5.00 meV` along $Y$, and `0.00 meV` along nodal diagonal $k_x = k_y$); non-zero sublattice-resolved chiral splitting also verified on the 4-sublattice corundum $\alpha\text{-Fe}_2\text{O}_3$ cell.
- **Wannier90 DOS, QE `vc-relax`/`nscf`/`pw2wannier90`, Phonopy YAML, `AbInitioPipeline`, & EDRIXS**: full round-trip parsing, input/driver generation, and strict microscopic-parameter / provenance checks passing.

## 10. Phase 4 Materials Discovery, Uncertainty Quantification, & Hubbard ED

Measured directly by `pytest tests/test_phase4_discovery_uq.py -v` (5/5 passed) and `.venv/bin/python benchmarks/benchmark_phase4_uq_hubbard.py` (`fig9_phase4_uq_screening_hubbard.png`):

- **Exact 2-Site Hubbard Dimer Benchmark**: numerical ED ground-state energy matches exact $(U - \sqrt{U^2 + 16t^2})/2$ across $U \in [0.5, 10.0]$ ($t = 0.5$) to max error **`2.11e-15 eV`**.
- **Multi-Orbital Kanamori Multiplet & Bilayer Nickelate Dimer ED**: 1-site 2-orbital Kanamori reproduces exact Hund triplet $U - 3J_H$ and singlet levels $U - J_H$, $U + J_H$ to `< 1e-12 eV` ($\langle S_{\mathrm{tot}}^2 \rangle = 2.000$); in the 2-site $e_g$ ($d_{x^2-y^2} + d_{z^2}$) dimer with interlayer $t_\perp = 0.65\ \text{eV}$ on $d_{z^2}$, Hund's coupling $J_H = 1.0\ \text{eV}$ locks an $S_{\mathrm{tot}}=0$ singlet with planar spin correlation **`-0.5385`** (vs degenerate `-0.2500` at $J_H = 0$).
- **Ishigami Global Sobol Sensitivity** ($N_{\text{base}} = 1024$): `S1 = [0.326, 0.443, 0.011]` and `ST = [0.555, 0.440, 0.241]`, matching analytical values (`S1 = [0.314, 0.442, 0.000]`, `ST = [0.558, 0.442, 0.244]`) within `< 0.013`.
- **GP-Surrogate-Accelerated LSWT Bayesian MCMC** (true $J_1 = 100\ \text{meV}$, $J_2 = -15\ \text{meV}$, $\sigma = 0.6\ \text{meV}$): recovers posterior means `99.33 ± 0.56 meV` and `-15.55 ± 0.38 meV` with split-$\hat{R} = [1.047, 1.044] < 1.05$.
- **High-Throughput Pareto Screening**: `CandidateGenerator` + `MaterialsScreener` filter steric clashes and produce Pareto-non-dominated (`rank = 0`) nickelate candidates with uncertainty estimates, explicit model limitations, and experimental recommendations (zero arbitrary $T_c$ pseudo-scoring).
- **Static Singlet / $d_{x^2-y^2}$ Pair Correlations & Dynamic Spin–Lattice Coupling** (`pytest tests/test_item1_physics_gaps.py -v`, 3/3 passed):
  - **2-site dimer NN singlet pair correlation**: matches exact `0.500000000000` at $U=0$ (`< 1e-12`) and `> 0.999` in the Heisenberg singlet limit $U/t = 2000$; $2\times 2$ $U=0$ plaquette gives exact $0$ (`< 1e-12`) $d_{x^2-y^2}$ pair overlap, growing finite at half-filling and in the 8-site `bilayer_2x2` cluster.
  - **`SpinLatticeSimulator`**: analytical `lattice_forces` match central finite differences $-\partial E_{\text{tot}} / \partial \mathbf{u}$ to `< 1e-7`; zero-damping Strang-split dynamics conserves spin norms to `< 1e-12` and total spin + kinetic + potential energy to `< 1e-5` relative drift; damped AFM exchange striction contracts bond length physically.

## 11. Real GPU Verification & Scaling (`JAXLLGSimulator` on NVIDIA L40S)

Measured directly on CUHK CHPC GPU node `chpc-gpu038` (**`NVIDIA L40S, 46068 MiB`**, `jax 0.10.2`, `CudaDevice(id=0)`, `jax_enable_x64=True`) via `pytest tests/test_phase2_hpc.py tests/test_llg.py tests/test_scattering_and_api.py -v` (11/11 passed, 0 skipped) and `python benchmarks/benchmark_gpu_jax_llg.py --plot` (`fig10_gpu_jax_llg_benchmark.png`):

- **CPU vs GPU Exact Implicit-Midpoint LLG Consistency** ($16 \times 16$ $\sqrt{2}\times\sqrt{2}$ Néel AFM = `512` spins, `200` steps, $\alpha = 0$):
  - Max CPU-vs-GPU spin trajectory discrepancy: **`2.19e-14`** (`test_jax_llg_matches_cpu_implicit_midpoint` PASSED).
  - GPU spin-length conservation drift: **`2.11e-15`**.
  - GPU relative total-energy drift ($\alpha = 0$): **`1.82e-16`**.
- **GPU vs CPU Steady-State Throughput** (excluding XLA compile warm-up, measured with `jax.block_until_ready`):
  - $L = 16$ (`512` spins): CPU `0.085M` vs GPU `1.838M` spin-steps/s (**`21.7×`**)
  - $L = 32$ (`2,048` spins): CPU `0.103M` vs GPU `6.156M` spin-steps/s (**`60.0×`**)
  - $L = 64$ (`8,192` spins): CPU `0.109M` vs GPU `16.455M` spin-steps/s (**`150.6×`**)
  - $L = 128$ (`32,768` spins): CPU `0.109M` vs GPU `24.818M` spin-steps/s (**`228.3×`**)
  - $L = 256$ (`131,072` spins): CPU `0.105M` vs GPU `29.170M` spin-steps/s (**`278.3×`**, `50.01 s` CPU vs `0.90 s` GPU).

---

## 12. Real End-to-End Ab-Initio Validation on CUHK CHPC (`NdNiO2`)

All ab-initio interfaces (`nickelsim.electronic` + `nickelsim.rixs.edrixs_interface`) were executed end-to-end on real HPC compute nodes (CUHK CHPC, `chpc` CPU nodes) for infinite-layer $\mathrm{NdNiO_2}$ (`data_category = "dft_computed"`, `parameter_source = "ab_initio"`). Full archived outputs and Figure 11 (`fig11_abinitio_ndnio2_e2e.png`) are stored in [`benchmarks/results/abinitio_ndnio2_chpc_summary.json`](../benchmarks/results/abinitio_ndnio2_chpc_summary.json) via [`benchmarks/benchmark_abinitio_cluster_e2e.py`](../benchmarks/benchmark_abinitio_cluster_e2e.py).

### 12.1 Software Stack & Pseudopotentials (SHA-256)
- **Toolchain**: Python `3.11.18`, Quantum ESPRESSO `7.6`, Wannier90 `3.1.0`, TB2J `0.9.22`, EDRIXS `0.3.0`, Phonopy `4.13.0`.
- **Pseudopotentials (`pslibrary 1.0.0`)**:
  - `Nd.pbe-spdn-kjpaw_psl.1.0.0.UPF`: `18a3835e6437aa953c8a5b783aae1f5b8c83e48f0fa699f8992f6754bdc35101` ($4f$ frozen in core)
  - `Ni.pbe-spn-kjpaw_psl.1.0.0.UPF`: `f06a3d4b3c29540dd0455c0e4dc99a7021cd5ba36458bc0e13ab9cd3a27efc5a`
  - `Ni.pbe-spn-rrkjus_psl.1.0.0.UPF`: `2209fbc6829eef5a289ec6a3d248825e1f3deb1cf1332bf2081d01ee3225ed0c`
  - `O.pbe-n-kjpaw_psl.1.0.0.UPF`: `6d4f573d1f5d8fab1d334ed76fefbac21fdbb2c406af7f85ab8c6aab0e84ccc0`

### 12.2 Verified Quantitative Results
- **Magnetic PBE+$U$ $\rightarrow$ Wannier90 (32 WF) $\rightarrow$ TB2J $\rightarrow$ LSWT + RIXS**:
  - Matched 8-atom $\sqrt{2}\times\sqrt{2}\times 1$ supercell (`U(Ni-3d) = 5.0 eV`, `ecutwfc = 60.0 Ry`, `6x6x6` SCF, `4x4x4` NSCF): G-type AFM converged to `-2024.01668375 Ry` (`E_F = 13.7195 eV`, `total mag = 0.00 uB`, `abs mag = 2.22 uB`, QE site moments `Ni1 = +0.9241 uB`, `Ni2 = -0.9232 uB`); FM-8 converged to `-2024.02053695 Ry` (`E_FM - E_AFM = -52.43 meV`).
  - Projected `num_iter = 0` Wannier90 (`Ni:d; Nd:d; O:p`, `Omega Total = 38.558298 A^2`) fed directly into `TB2J 0.9.22` gave `Ni1 = +0.8945 uB`, `Ni2 = -0.8942 uB`, 40 undirected bonds across 8 shells, dominant in-plane antiferromagnetic nearest-neighbor exchange **`J1^NS = +44.6656 meV`** (`J^TB2J = -5.5832 meV` at `3.920 A`), next-NN `J2^NS = +0.7780 meV` (`5.544 A`), and out-of-plane `Jz1^NS = +0.2360 meV` (`3.281 A`).
  - `LSWTSolver` on all 40 TB2J bonds gives zone-boundary magnon energy **`omega(0.5, 0, 0) = 87.80 meV`** (`max = 88.18 meV`) and continuous magnon dispersion overlaid with `VirtualSpectrometer` Ni $L_3$ RIXS (`omega_in = 853.0 eV`, `2theta = 150 deg`).
- **Non-Magnetic PBE $\rightarrow$ Wannier90 (5 WF) $\rightarrow$ Live External EDRIXS 0.3.0**:
  - Non-magnetic primitive `NdNiO2` (`E_F = 14.5935 eV`, `Ni:d`, `num_iter = 0`, `Omega Total = 6.076823 A^2`) yields bare hole crystal-field splittings `[1.8024, 1.5408, 1.5408, 0.0000, 1.4654] eV` (`dz2, dxz, dyz, dx2-y2, dxy`) and NN hopping `t1(dx2-y2) = -0.3700 eV` (giving strong-coupling `4 t1^2 / U_eff = 109.54 meV` at `U_eff = 5.0 eV`, demonstrating why linear-response `TB2J` gives more realistic `44.67 meV` screening).
  - Running external `edrixs 0.3.0` (`ed_1v1c_py`, `rixs_1v1c_py`, `zeta_3d = 0.08 eV`, `zeta_2p = 11.5 eV`, `gamma = 0.30 eV`, `40 meV` FWHM) against `AtomicRIXSModel` yields **maximum initial-state eigenvalue difference `9.97e-7 eV`** and identical Ni $L_3$ $dd$ RIXS spectral weights.
- **QE Forces $\rightarrow$ Live Phonopy `4.13.0` (`2x2x1` supercell)**:
  - Using mixed `Ni.pbe-spn-rrkjus` USPP + `Nd/O PAW` (`75/600 Ry`, `3x3x4` k-grid, 3 displacements of `0.015 A`), all SCFs converged with zero `negative rho` and harmonic force-energy consistency `|dE - (-0.5 F·dr)|`: `0.017 meV` (`disp-001`), `0.00035 meV` (`disp-002`), `0.002 meV` (`disp-003`).
  - Phonon dispersion is dynamically stable across $\Gamma$–$X$–$M$–$\Gamma$–$Z$ (`is_stable = True`, `min_freq = 4.24e-8 THz`, `max_freq = 16.35 THz`, **`Cv(300 K) = 87.51 J/K/mol`**).
- **CHPC Live Verification Suite**: `pytest tests/test_phase3_abinitio.py tests/test_electronic_and_sensitivity.py tests/test_rixs_pipeline.py -v` passed **`20/20`** in `6.66 s` (`HAS_PHONOPY=True`, `HAS_EDRIXS=True`).

### 12.3 Real-World Bugs Exposed & Fixed + Physical Caveats
- **Interface & parser bugs caught on live CHPC outputs**: per-site AFM species/Hubbard expansion and `forces_ry_bohr` parsing in [`qe.py`](../src/nickelsim/electronic/qe.py); `exclude_bands`/`num_iter`/`dis_num_iter` in [`wannier90.py`](../src/nickelsim/electronic/wannier90.py); `POSCAR` alignment + dual-spin Wannier90/TB2J staging in [`workflow.py`](../src/nickelsim/electronic/workflow.py); `TB2J 0.9.22` vector-column parser in [`tb2j.py`](../src/nickelsim/electronic/tb2j.py); and `edrixs 0.3.0` driver API + core-hole resonance alignment + polarization averaging in [`edrixs_interface.py`](../src/nickelsim/rixs/edrixs_interface.py).
- **Numerical diagnostic**: `Ni.pbe-spn-kjpaw` exhibited a PAW one-center charge-ringing artifact (`negative rho` up to `0.22` at `60/480 Ry` and `0.099` at `80/800 Ry`) upon inversion-symmetry breaking in the `2x2x1` supercell; switching `Ni` to `Ni.pbe-spn-rrkjus` removed the artifact cleanly.
- **Physical caveats**: $4f$ electrons are treated in the Nd pseudopotential core; `E_FM < E_AFM` by `-52.43 meV` at `U = 5.0 eV` due to metallic Nd-$5d$ hybridization (and TB2J Green's function linear response gives antiferromagnetic `J1 = +44.67 meV` around the self-consistent AFM state); Phonopy displacements used the unrelaxed experimental $P4/mmm$ lattice; and as throughout NickelSim, no $T_c$ prediction is claimed from spin-wave or cluster models.

---

## 13. Unified A/B/C RIXS Prediction Platform & Live EDRIXS `3d^8` Parity (Issue #2)

The unified A/B/C RIXS prediction platform (`ab_initio`, `literature_constrained`, and `sample_constrained`) was implemented on top of NickelSim's existing Kramers–Heisenberg, LSWT, Phonopy, Electronic, and Uncertainty modules (audited in [`docs/rixs_prediction_audit.md`](rixs_prediction_audit.md)):

- **Mode & Provenance Enforcement ([`prediction_config.py`](../src/nickelsim/rixs/prediction_config.py))**: Enforces mode-specific origins (`ab_initio_dft`, `ab_initio_crpa`, `ab_initio_lr`, `atomic_hartree_fock`, `literature_*`, `sample_*`, `target_spectrum_fit`), forbids target XAS edge alignment or empirical spectrum fitting in Mode A (`blind_prediction`), enforces DOI provenance in Mode B, and automatically marks target-fitted runs as `reproduction_or_calibration`.
- **Ab-Initio Parameter Assembly ([`abinitio_params.py`](../src/nickelsim/electronic/abinitio_params.py))**: Adds theoretical Cowan/HF core-level reference tables (`Ni_L3`, `Ni_L2`, `Cu_L3`), QE `hp.x` DFPT $U/J$ I/O, `cRPA` parser with explicit double-counting (`FLL`/`AMF`), `Ni:d + O:p` Wannier downfolding, SHA-256 `AbInitioCacheManifest`, and strict `MissingMicroscopicParameterError` refusal unless `dry_run=True` (tagged `synthetic`).
- **Slater–Condon & Ligand-Hole Cluster Multiplet Solver ([`cluster_multiplet.py`](../src/nickelsim/rixs/cluster_multiplet.py))**:
  - Spherical $3d^8$ benchmark matches exact Racah degeneracies `[(0, 21), (1.326531, 5), (1.598639, 9), (2.072562, 9), (5.122449, 1)]` eV and $2p^5 3d^9$ degeneracies `[(0, 5), (0.338367, 21), (1.057143, 15), (1.700952, 9), (3.187347, 7), (3.196190, 3)]` eV.
  - **Live CUHK CHPC `EDRIXS 0.3.0` `3d^8` Slater–Condon Cross-Check**: `NiOClusterRIXSModel("atomic_3d8")` with full $(F^0_{dd}=6.0, F^2_{dd}=9.0, F^4_{dd}=5.6, F^0_{dp}=6.8, F^2_{dp}=5.6, G^1_{dp}=4.2, G^3_{dp}=2.4)$ eV and `C4v` crystal field matches live `edrixs.ed_1v1c_py(noccu=8)` across all 45 initial states to **`1.63e-13 eV`** (`25/25` CHPC pytest pass in `8.51 s`, `HAS_EDRIXS=True`, `HAS_PHONOPY=True`).
  - `nio6_3d8_ct` ($3d^8 + 3d^9\underline{L} + 3d^{10}\underline{L}^2$) produces $S=1$ triplet ground state with ligand-hole mixing (`w_d8 = 0.883`, `w_d9L = 0.115`) and preserves integrated area across `apply_instrument_response_2d`; `bilayer_ni2o_ct` reproduces the emergent interlayer $S=0 \to S=1 \to S=2$ Landé spin ladder (`3:1` interval ratio).
- **Modes B/C, Blind Evaluation & CLI**: `LiteratureLibrary`, MCMC `constrain_parameters_from_sample` (supporting missing probes + posterior identifiability contraction), `FrozenExperimentalBenchmark` + anti-leakage `evaluate_prediction_blind` + `compare_abc_modes`, `UnifiedRIXSPredictor` (preventing local/collective magnon double counting), and `nickelsim predict-rixs` CLI verified on [`la3ni2o7_abinitio.yaml`](../examples/configs/la3ni2o7_abinitio.yaml) and CHPC-parametrized [`ndnio2_abinitio.yaml`](../examples/configs/ndnio2_abinitio.yaml).

<a id="issue3-m0-m2"></a>

## 14. CU-Suite transfer, Schur parity and the La₃Ni₂O₇ 1.6 eV feature

The pinned audit covers the eight Issue #3 repositories and the redirected successor to the archived emulator. The numerical reference at revision `4e67476` is the reduced Ni–apical-O–Ni dimer. Its first two fingerprints are a 0.005442597685 eV ground-to-first-excited gap and a mean ground-state apical-hole count of 0.071643579090. The published Quanty calculation includes a larger Ni₂O₁₁ orbital space. Independent reproduction of that full calculation remains open. [Frozen parameters, source pins and licenses](cu_suite_transfer_audit.md) · [Chen et al., *Nature Communications* (2024)](https://www.nature.com/articles/s41467-024-53863-5)

### 14.1 Retarded resolvents and dense-ED parity

With the lowest intermediate energy aligned to 853 eV, the retarded bath resolvent is $R_Q=(z-H_{QQ})^{-1}$ at $z=\omega+i\Gamma$, and the self-energy is $\Sigma_P=H_{PQ}R_QH_{QP}$. The incoming vertex $V_{iP}+H_{PQ}R_QV_{iQ}$ and outgoing row $V_{oP}^\dagger+V_{oQ}^\dagger R_QH_{QP}$ use that same retarded shift. The full amplitude also includes $V_{oQ}^\dagger R_QV_{iQ}$. The block solver includes the coupling and both dipole sources when constructing its amplitude basis. The direct solver applies the full intermediate Hamiltonian to Krylov vectors and reuses each channel batch over the incident-energy grid.

The table gives the largest absolute complex amplitude error across all initial/final pairs and three incident energies. XAS and RIXS columns give the maximum absolute intensity difference between exact Schur and dense ED. The RIXS map used 157 loss samples, a 30 meV intrinsic FWHM and 10 K thermal weights. All three solvers located the same global RIXS maximum as ED at every incident energy, giving a sampled peak MAE of **0 meV**. The maximum relative area difference across solvers and clusters was **2.876 × 10⁻¹⁴**. The archive includes the grids and polarization vectors. [Numerical archive](../benchmarks/results/issue3_m0_m2_schur_benchmark.json)

| Cluster | Initial / intermediate states | Exact Schur | Block Lanczos | Direct Lanczos | XAS | RIXS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ni $3d^8$ | 45 / 60 | 7.575e−14 | 7.576e−14 | 7.557e−14 | 6.023e−15 | 3.619e−14 |
| NiO₆ CT | 190 / 120 | 5.206e−14 | 5.206e−14 | 5.176e−14 | 8.014e−15 | 5.407e−14 |
| Minimal bilayer | 210 / 720 | 2.760e−14 | 2.770e−14 | 2.464e−14 | 6.023e−15 | 2.873e−15 |

For the bilayer self-energy at (853.25+0.30i) eV, the successive block widths were **216, 141 and 27**. The Frobenius residual of the coupling solve dropped from **4.36918** to **0.541894** to **9.42510e−14**. At the third block, the orthogonality error was 8.81426e−15 and the largest entrywise self-energy error was 3.90212e−15 eV. Every archived block depth satisfied the retarded causality check.

The following measurements cover a complete three-energy amplitude query on arm64 macOS with one BLAS thread. Each cell gives **wall time in ms / peak traced allocation in KiB**. The Hamiltonians, eigenbases and dense-reference eigenbasis dipoles were already available. The queries include polarization contractions and Krylov basis construction. Dense ED had the shortest query time in all three cases. Native LAPACK workspace and total process memory may exceed the traced allocations.

| Cluster | Dense ED | Exact Schur | Block Lanczos | Direct Lanczos |
| --- | ---: | ---: | ---: | ---: |
| Atomic | 0.352 / 277 | 1.264 / 422 | 1.616 / 455 | 22.640 / 705 |
| NiO₆ CT | 3.272 / 4,099 | 8.669 / 4,926 | 10.223 / 4,983 | 183.674 / 4,474 |
| Minimal bilayer | 22.205 / 9,157 | 194.324 / 25,655 | 395.744 / 29,290 | 960.988 / 65,335 |

### 14.2 Frozen bilayer embedding ablation

The embedded dimer adds a single spin-degenerate, layer-even planar $b_{1g}$ ligand orbital. The bath cap counts planar holes. Cap 1 retains 450 initial and 1,260 intermediate states. Cap 2 retains 495 and 1,320. Its Hamiltonians and dipoles took 0.0230053 s to build, before diagonalization. Eliminating all configurations with planar holes leaves a 720-dimensional intermediate $P$ space. The self-energy, dressed vertices and direct $Q$ term recover the full response in this representation.

Each row uses a simulated π-XAS resonance of **853.0 eV** on the 852.5–859.0 eV scan. Both incident polarizations use that common energy and an equal average over outgoing polarizations. Loss runs from 0 to 3 eV in 10 meV steps, with 80 meV intrinsic FWHM and 20 K thermal weights. The reported π peak is the local maximum nearest 1.60 eV in the 1.0–2.5 eV window with at least 1% window-relative prominence. The area column is the 1.2–2.0 eV fraction of total π intensity. The low-energy fraction includes the elastic line. The archive also contains both polarization maps and each polarization’s own XAS-resonant cut.

| Model or perturbation | π peak (eV) | Shift from minimal (meV) | Distance to 1.60 (eV) | Window area (%) | Window π/σ | Below 0.5 eV (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimal bilayer | 1.76 | 0 | 0.16 | 6.236 | 1.242 | 90.150 |
| Planar bath, cap 1 | 1.68 | −80 | 0.08 | 6.417 | 1.487 | 89.963 |
| Planar bath, cap 2 | 1.67 | −90 | 0.07 | 6.389 | 1.520 | 89.993 |
| Enhanced tetragonal field | 1.59 | −170 | 0.01 | 6.268 | 1.707 | 90.154 |
| Hund integrals +10% | 1.85 | +90 | 0.25 | 6.140 | 1.527 | 90.130 |
| Apical hopping and CT shift | 1.65 | −110 | 0.05 | 6.045 | 1.202 | 89.600 |
| Core-hole screening | 1.67 | −90 | 0.07 | 6.542 | 1.627 | 89.776 |
| Single-site NiO₆ CT | 1.35 | −410 | 0.25 | 56.621 | 2.730 | 23.303 |

The four Hamiltonian perturbations are independent changes to the cap-2 control. Admitting a second planar hole shifts the simulated peak by **10 meV**, one loss bin. Increasing the Hund integrals moves it **180 meV higher** than the cap-2 control while changing the window π/σ ratio by less than 1%. Intermediate-state screening leaves the peak in the same bin and changes the ratio from 1.520 to 1.627. Moving to the single-site model changes the active orbital set as well as the number of Ni sites.

For the cap-2 control, exact Schur agrees with the dense resonant cut to **1.31006e−14** in absolute intensity. Bare $P$-sector dipoles reproduce the 1.67 eV peak bin yet give a **17.9561%** integrated-area error. They also give a maximum active-channel amplitude error of **0.0847424**. Across all variants the full Schur peak difference is zero on this grid.

The experimental 1.6 eV feature serves as a reference for a frozen sensitivity study. The observed distances depend on which resolved peak is selected. They do not establish a common orbital assignment across variants. The bath couplings are illustrative, and the 0.1–0.3 eV discrepancy scale in Issue #3 is a research target. The 1.59 eV field variant alone cannot establish predictive accuracy. [Figure 12](../benchmarks/results/fig12_issue3_schur_embedding.png) · [Benchmark script](../benchmarks/run_issue3_schur_embedding_benchmark.py)

To regenerate the JSON and figure, run `python benchmarks/run_issue3_schur_embedding_benchmark.py` from an editable installation. The script records source hashes, package versions, thread settings, raw spectra and convergence diagnostics. The 29 Issue #3 tests also check deflation, complex polarizations, the pure-$Q$ transition, thermal weights and Fock-space restriction.

<a id="issue3-m3"></a>

## 15. Differentiable RIXS and batched execution (Issue #3 M3)

### 15.1 Derivatives and energy conventions

The forward model differentiates 23 energy and angular parameters. It obtains Hamiltonian coefficients from the fixed atomic basis and differentiates the complex intermediate resolvent implicitly. The initial and final spectral projectors enter through divided differences with analytic coincident-energy limits at $10^{-11}$ eV. Thermal normalization and both polarization vectors contribute to the Jacobian. The differentiable trace retains every representable Boltzmann weight.

With the edge anchor enabled, the code subtracts the lowest intermediate energy and adds the configured edge energy. Disabling the anchor uses the raw intermediate Hamiltonian plus the configured edge. At an exactly degenerate edge, the normalized trace over the lowest manifold defines the reported edge derivative. A perturbation that splits that manifold can have distinct one-sided derivatives of the physical minimum. The diagnostics give the manifold dimension and flag an excitation gap below $10^{-6}$ eV.

The archived central differences use 20 K, zero Zeeman splitting, 853.05 eV incident energy, three loss points, π incidence and an average over the two emitted polarizations. The table gives the largest absolute Jacobian error across all tested parameters and spectral bins. The displacement is in eV for energies and degrees for angles. The embedded calculation uses a cap of one planar hole. Independent tests compare both observables against dense ED across both edge conventions and check an exactly degenerate spherical multiplet, including full-manifold exclusion. [Benchmark inputs and per-parameter errors](../benchmarks/results/issue3_m3_ad_gpu_benchmark.json)

| Model | RIXS, $h=10^{-4}$ | RIXS, $h=10^{-5}$ | RIXS, $h=10^{-6}$ | XAS, $h=10^{-5}$ |
| --- | ---: | ---: | ---: | ---: |
| Atomic Ni, 17 parameters | 0.000301 | 3.01e-06 | 3.33e-08 | 1.48e-09 |
| Embedded bilayer, 6 parameters | 2.81e-05 | 2.81e-07 | 1.58e-08 | 1.39e-10 |

Absolute errors decrease quadratically across the first two RIXS steps. At the smallest step, diagonalization roundoff contributes to the error. In the anchored atomic problem, monopole shifts can cancel from an observable. The archive includes the analytical and numerical derivative magnitudes so near-zero columns can be interpreted in absolute units.

### 15.2 Identifiability, calibration and probe selection

For the atomic model the whitened RIXS Jacobian over $10Dq$, $\zeta_{3d}$, $\Gamma$ and the edge energy has singular values **5,361.7, 2,840.6, 1,801.8, 929.3**. The likelihood Fisher condition number is **33.29**, with all four parameter coordinates expressed in eV. A bounded synthetic linewidth fit in literature-constrained mode recovers **0.260000 eV** from 0.35 eV. Mode A rejects that fit before evaluating the forward model. For the correlated two-dimensional Gaussian HMC check, Philox seed 79 gives 99.09% acceptance, maximum split R-hat **1.004** and minimum autocorrelation ESS **577.5** across three chains of 220 retained draws. The inverse mass is the known covariance in this reference problem. [Test fixtures](../tests/test_issue3_m3_ad_gpu.py)

The design example starts with Gaussian parameter priors and one independent XAS point at 852.85 eV. Candidate measurement uncertainties and the Raman and XPS sensitivities are illustrative. Expected information gains are **2.547 nats** for the two-point XAS scan, **1.415** for the Raman crystal-field proxy and **0.027** for the XPS edge proxy. The Raman proxy gives the largest reduction in summed RIXS predictive variance (9.49 squared intensity units). Target RIXS enters this calculation only through its prediction Jacobian. [Figure 13](../benchmarks/results/fig13_issue3_m3_ad_gpu.png)

### 15.3 CPU parity, throughput and restart

Strict and balanced modes use dense FP64 operators. Fast uses complex64 for the intermediate contraction and float64 for thermal and loss accumulation. The fast gate checks deterministic batch members against strict spectra and falls back to strict for the batch when a tolerance is exceeded. Ensemble checkpoints save each completed spectrum, XAS, model parameters and post-draw Philox state in HDF5. An interrupted four-point sweep reproduced the uninterrupted CPU result bit for bit.

On arm64 macOS with NumPy and one BLAS thread, strict agreed with the independent dense model to **1.11e-16** in RIXS and **8.33e-17** in XAS. The fast gate passed with **0 meV** peak MAE on the 25 meV loss grid, **1.07e-07** worst relative integrated-area error and **1.97e-07** worst normalized maximum error. A zero-error-tolerance regression exercises the FP64 fallback.

| Distinct Hamiltonians | Wall time (s) | Complete maps/s | Traced host peak (MiB) | Analytical plan (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.0200 | 50.1 | 0.89 | 2.23 |
| 2 | 0.0403 | 49.7 | 1.18 | 4.46 |
| 4 | 0.0787 | 50.9 | 1.36 | 8.92 |
| 8 | 0.1521 | 52.6 | 1.71 | 17.84 |
| 16 | 0.2972 | 53.8 | 2.42 | 35.67 |
| 32 | 0.6038 | 53.0 | 3.83 | 71.35 |

Each map contains three incident energies and 101 loss bins. The timed calls include Hamiltonian assembly, host diagonalization, polarization contraction, spectra and allocation tracing. The analytical plan reserves space for fully populated initial states. The measured host peak uses Python allocation tracing and excludes untracked native workspace. The NumPy run has zero JIT compile time. JAX execution retains FP64 host diagonalization, transfers polarized eigenbasis operators to the selected device, and compiles the batched spectral kernel. GPU allocation metrics, when available, use the JAX allocator's device-wide high-water mark.

The local suite passed 112 tests with single-threaded BLAS (`3` JAX checks and `2` external EDRIXS checks skipped because those dependencies were absent locally). Subsequently, **live GPU verification** on CUHK CHPC node `chpc-gpu038` (**`NVIDIA L40S, 46068 MiB`**, driver `580.178.04`, `jax 0.10.2`, `CudaDevice(id=0)`, `jax_enable_x64=True`, Slurm job `2423902`) passed all **`25/25`** tests in [`tests/test_issue3_m3_ad_gpu.py`](../tests/test_issue3_m3_ad_gpu.py) with **`0 skipped`** (including live batched CUDA FP64 parity, `dlpack`, mixed-precision gate, and independent `jax.jacfwd` verification) and produced the archived [Figure 13](../benchmarks/results/fig13_issue3_m3_ad_gpu.png) & [JSON benchmark](../benchmarks/results/issue3_m3_ad_gpu_benchmark.json):

- **Live NVIDIA L40S Parity & Mixed-Precision Gate**: Strict CUDA FP64 matches the dense ED reference to **`2.22e-16`** in RIXS and **`2.78e-17`** in XAS; mixed precision (`fast`, `complex64` intermediate contraction + `float64` accumulation) passed with **`0 meV`** peak MAE, **`1.26e-07`** relative area error, and **`1.74e-07`** normalized maximum spectral error (`fallback_triggered=False`).
- **Live NVIDIA L40S Strict Batch Scaling (`jax.vmap`)**:

| Distinct Hamiltonians | End-to-end wall (s) | End-to-end maps/s | XLA compile (s) | Steady kernel (ms) | Traced host peak (MiB) | GPU high-water mark (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.2946 | 3.39 | 0.2377 | 5.36 | 0.86 | 36.18 |
| 2 | 0.4076 | 4.91 | 0.3159 | 5.43 | 1.18 | 36.36 |
| 4 | 0.5198 | 7.70 | 0.3861 | 5.29 | 1.46 | 36.72 |
| 8 | 0.5026 | 15.92 | 0.2808 | 5.45 | 2.16 | 37.44 |
| 16 | 0.7820 | 20.46 | 0.3899 | 7.86 | 3.55 | 38.87 |
| 32 | 1.0728 | 29.83 | 0.2993 | 5.22 | 6.36 | 41.74 |

Note that on this 60-state intermediate cluster, end-to-end wall time is dominated by host FP64 diagonalization and first-call XLA compilation (`~0.24–0.39 s`), whereas steady-state GPU kernel execution stays near **`5.22–7.86 ms`** across `B = 1..32`; hence CPU NumPy (`50–54 maps/s`) remains faster end-to-end at small matrix sizes while the GPU backend amortizes dispatch and compilation overhead as batch size or cluster size grows.

Regenerate locally with `python benchmarks/run_issue3_m3_ad_gpu_benchmark.py --device cpu` or on GPU with `--device gpu`. The CHPC template requests one L40S on `chpc-gpu038`, runs the M3 tests and writes job-specific results. Its `--cpu-fallback` option permits execution on the CPU if JAX cannot see a GPU. [Benchmark script](../benchmarks/run_issue3_m3_ad_gpu_benchmark.py) · [CHPC Slurm template](../benchmarks/slurm_issue3_m3_gpu.sbatch)

<a id="issue3-m4"></a>

## 16. Multi-fidelity RIXS emulator (Issue #3 M4)

### 16.1 Native solvers and holdout isolation

Both solvers compute the bilayer d–d/charge-transfer channel. The medium tier uses dense ED of the minimal Ni–O–Ni cluster. The high tier adds the planar ligand with at most one planar bath hole and evaluates the full intermediate resolvent through the exact sparse Schur solver. The lowest intermediate energy is computed block by block to anchor the incident-energy scale. The calculation retains all final states. An independent dense diagonalization of the first embedded holdout agrees within **2.3 × 10⁻¹⁵** in absolute intensity. Each spectrum is a π-incident cut at **854.5 eV**, averaged over outgoing polarizations at 20 K, with 120 meV intrinsic FWHM. The 151 loss bins span 1.00–2.50 eV at 10 meV spacing.

The design varies `ten_dq_ev` (1.10–1.50), `t_perp_ev` (0.48–0.82), `v_planar_bath_ev` (0.88–1.12) and `delta_planar_ev` (2.70–3.30), all in eV. In these projected $e_g$ Hamiltonians, varying $10Dq$ at fixed $D_s,D_t$ changes only omitted orbitals. The minimal cluster also omits the two planar bath parameters. The acquisition distance therefore gives $10Dq$ zero weight.

Eight scrambled Sobol points initialize training. Two acquisition rounds each select two points from a 12-point Latin hypercube using spectral uncertainty and distance to previously selected points. Six separate Latin hypercube points calibrate intervals and the OOD gate. Holdout selection uses only coordinates and reserves six Sobol points at least 0.10 from the **entire** training and candidate pool and calibration split, after dropping the inactive coordinate and scaling the remaining parameters by their ranges. The closest holdout lies **0.1849** from the training, calibration or candidate pool in the active coordinates, and **0.2461** away in all four coordinates. All acquisition and random choices precede the first high-fidelity holdout spectrum. The split contract also supports reserved parameter boxes and material labels. Training and calibration reject target experimental RIXS provenance.

### 16.2 Accuracy on independent high-fidelity spectra

The emulator fits log-intensity PCA on high-fidelity training spectra, projects paired medium spectra into the same basis, and learns a scale and residual for each mode. A residual tanh network supplies the mean correction. An ARD Matérn-5/2 Gaussian process models its remaining error. Above the configured neighborhood size it conditions predictions on the nearest training points. Independent tests on a hopping sweep use two PCA components to reconstruct previously unseen native cuts and incident-energy maps with at most **5 meV** peak error on a 5 meV grid.

The table reports unassisted predictions for all six holdouts, including the point flagged by the gate. RMSE uses absolute intensity in arbitrary units. Peak MAE uses the strongest loss bin of each cut in the fixed 1.00–2.50 eV window. The high-only baseline receives exactly the same high-fidelity training points as the active multi-fidelity model. The random baseline uses the same initial design, pool and acquisition budget.

| High training points | Active multi-fidelity RMSE | High-only RMSE | Random multi-fidelity RMSE | Peak MAE, active / high-only / random (meV) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.001019 | 0.000957 | 0.001019 | 8.33 / 8.33 / 8.33 |
| 10 | 0.000747 | 0.001130 | 0.000571 | 8.33 / 5.00 / 5.00 |
| 12 | 0.000754 | 0.000795 | 0.000651 | 6.67 / 6.67 / 5.00 |

Active acquisition lowered final RMSE by 26% from the initial design. The prespecified random acquisitions had the lowest final RMSE on this holdout. A separate test on a one-dimensional hopping sweep with densely clustered candidates checks that acquisition can improve on both random selection and the initial fit.

| Error source | RMSE (intensity units) | Peak MAE (meV) | Maximum peak error (meV) |
| --- | ---: | ---: | ---: |
| Multi-fidelity emulator vs native high | 0.000754 | 6.67 | 10 |
| Native medium vs native high | 0.006584 | 58.33 | 70 |
| Native high vs frozen 1.60 eV landmark | — | 98.33 | 120 |

The final mean relative integrated-area error was **1.66%**. Its largest absolute bin error divided by the largest native high intensity was **13.66%**. The native high peaks ranged from 1.67 to 1.72 eV. The last row measures their distance to a single evaluation landmark. An intensity RMSE against experiment would require a measured spectrum on a comparable scale.

### 16.3 Calibrated intervals, native fallback and reproduction

The decoder propagates the per-mode GP variances to spectral bins and includes a training reconstruction-error floor. Two multipliers, **56.24** and **97.29**, are the empirical 68th and 95th percentiles of absolute standardized calibration residuals. The raw propagated uncertainties substantially underestimated the observed calibration residuals. Holdout coverage was **90.9%** and **97.4%**, respectively, across 906 bins from six spectra. Bins in a spectrum are correlated. These are marginal intensity intervals, and the 68% interval overcovered on this small holdout.

The OOD gate checks physical bounds, nearest-neighbor and Mahalanobis distances, and latent GP uncertainty. Five of six in-box holdouts passed. The sixth exceeded the nearest-neighbor distance threshold. Native fallback on the flagged holdout and both outside-box probes reproduced separate high solves with **0.0** maximum absolute error and zero emulator interval width. The native batch used three workers with one BLAS thread per solve. For the six-point batch, inference with medium spectra already available took **0.80 ms**. Computing the medium spectra brought end-to-end time to **2.14 s**, compared with **2.70 s** for fresh high solves. The full benchmark, including the figure, took **32.03 s** on the recorded machine.

Run `python benchmarks/run_issue3_m4_emulator_benchmark.py` from an editable installation. The archive records designs, seeds, selection order, calibration settings, both native holdout spectra, uncertainty bands, solver parity, timings and source hashes. [Benchmark script](../benchmarks/run_issue3_m4_emulator_benchmark.py) · [JSON results](../benchmarks/results/issue3_m4_emulator_benchmark.json) · [Figure 14](../benchmarks/results/fig14_issue3_m4_emulator.png) · [Tests](../tests/test_issue3_m4_emulator.py)

---

<a id="issue3-m5"></a>

## 17. Multi-source joint inversion, virtual CCD observation, error budget & transferability (Issue #3 M5)

Implemented in [`joint_inversion.py`](../src/nickelsim/rixs/joint_inversion.py), tested in [`tests/test_issue3_m5_joint_inversion.py`](../tests/test_issue3_m5_joint_inversion.py), and archived via [`benchmarks/run_issue3_m5_joint_inversion_benchmark.py`](../benchmarks/run_issue3_m5_joint_inversion_benchmark.py) ([JSON archive](../benchmarks/results/issue3_m5_joint_inversion_benchmark.json) · [Figure 15](../benchmarks/results/fig15_issue3_m5_joint_inversion.png)):

### 17.1 Low-rank GP covariance & Woodbury identity
- `WoodburyCovariance` represents correlated systematic uncertainties $K = D + U W U^T$ with positive-definiteness checks, Matrix Determinant Lemma $\log\det K$, and analytic Gaussian nuisance marginalization (`marginalize_linear_nuisance`).
- Measured parity against explicit dense Cholesky across rank $r=8$ Matérn-5/2 low-rank GP covariances:
  - $n = 64$: max solve error `2.22e-14`, `logdet` diff `0.0` (`0.75×` speedup)
  - $n = 256$: max solve error `9.95e-14`, `logdet` diff `1.14e-13` (`9.91×` speedup)
  - $n = 512$: max solve error `2.34e-13`, `logdet` diff `2.27e-13` (`99.27×` speedup, min eigenvalue `+0.01005 > 0`).
- Anti-masquerade guard (`FreeGPMasqueradeError`) rejects attaching unconstrained target-RIXS GP residuals under `blind_prediction` or claims of physical improvement.

### 17.2 Multi-source auxiliary joint inversion, SBC, PPC & 6-probe data ablation (`La3Ni2O7`)
- Joint inversion uses strictly non-RIXS auxiliary probes (`xrd`, `xas`, `xps`, `exafs`, `raman`, `oxygen_stoichiometry`; target `probe="rixs"` raises `ProvenanceViolationError`):
  - **Importance Sampling** ($N=400$, Laplace proposal + Philox): ESS **`334.0`**, $\log \hat{Z} = \mathbf{7.644}$, posterior predictive $p$-value **`0.70`**, 95% PPC coverage **`100%`** (`max_split_rhat = 1.23` on the shorter 500-step ensemble MCMC comparison with `min_ess = 63.5`).
  - **Simulation-Based Calibration (SBC, 32 prior trials × 100 posterior draws)**: all 4 coordinates passed rank uniformity (`uniformity_passed = True`, KS $p \in [0.152, 0.725]$, mean normalized ranks `[0.512, 0.442, 0.506, 0.555]`).
  - **6-Probe Data Ablation**: joint conditioning yields **`5.91 nats`** total entropy gain and contracts the blind predicted RIXS 95% uncertainty band to **`0.256×`** of prior width (`peak std = 9.74 meV`), with single-probe entropy gains ordered EXAFS (`1.64 nats`) > Raman (`1.56`) > XRD (`1.52`) > XAS (`1.19`) > XPS (`0.81`) > oxygen stoichiometry (`0.12`).

### 17.3 Virtual CCD Poisson detector & separated error budget
- `VirtualDetectorModel` enforces strict separation between intrinsic spectrum, thick-sample self-absorption, area-conserving LSF (`45 meV` FWHM), efficiency, background, and Philox Poisson CCD counts, blocking double convolution if `already_instrument_broadened=True`.
- Against held-out virtual CCD `La3Ni2O7` counts (`1500` peak-scale exposure), blind Mode C auxiliary inversion improves exact Poisson log-likelihood from **`-184.77` (Mode A)** to **`-181.20` (Mode C)**, cuts $dd$-window RMSE from `8.56e-4` to **`8.02e-5`**, and drops peak error from `20.0 meV` to **`0.0 meV`**.
- **Separated Issue #3 Error Budget** (`free_gp_applied_to_target = False`): physical model discrepancy vs frozen `1.60 eV` landmark **`98.33 meV`**, finite-bath truncation (`cap 1` vs `cap 2`) **`10.00 meV`**, Mode C parameter UQ **`9.74 meV`**, M4 emulator approximation **`6.67 meV`**, instrument/CCD **`4.50 meV`**, and CHPC L40S FP64 numerical solver error **`2.22e-16`**.

### 17.4 Second-nickelate transferability (`NdNiO2`)
- Verified via `run_ndnio2_transferability_blind_check` (`nio6_3d9_ct` parameterized with CUHK CHPC QE + Wannier90 crystal field `[1.8024, 1.5408, 1.5408, 0.0, 1.4654]` eV, `37 meV` FWHM virtual CCD, $\sigma$ polarization): Mode C auxiliary constraints reduced $dd$-window RMSE from **`1.0958` to `0.1966`**, reduced peak error from **`100.0 meV` to `0.0 meV`**, achieved **`100%`** 95%-interval coverage, and improved Poisson log-likelihood from **`-55,610.2` to `-8,776.4`**, while explicitly flagging unsupported channels (`nd_5d_itinerant_hybridization_continuum`, `collective_magnon_channel_not_in_single_site`).

---

<a id="issue4-m0-m2"></a>

## 18. Unified platform contracts, plugin registry & multi-observable cross-prediction (Issue #4 M0 & M2)

Audited in [`platform_architecture_audit.md`](platform_architecture_audit.md), implemented in [`src/mattercu/platform/`](../src/mattercu/platform/__init__.py), tested in [`tests/test_issue4_platform_observables.py`](../tests/test_issue4_platform_observables.py), and archived via [`benchmarks/run_issue4_m0_m2_platform_benchmark.py`](../benchmarks/run_issue4_m0_m2_platform_benchmark.py) ([JSON archive](../benchmarks/results/issue4_m0_m2_platform_benchmark.json) · [Figure 16](../benchmarks/results/fig16_issue4_multi_observable_platform.png)):

### 18.1 M0 unified contracts, registry & `mattercu doctor` (`nickelsim doctor` shim)
- Implemented `MaterialState`, `HamiltonianSpec`, `ExperimentSpec`, `ObservableResult`, and `ProvenanceRecord` (with `assert_blind_for(target_technique)` anti-leakage guard), plus `PluginRegistry` (`solver=9`, `observable=5`, `instrument=2`, `inference=6`) and `mattercu doctor [--json]` reporting explicit **Implemented / Planned / Unverified** capability boundaries.

### 18.2 M2 distinct physics-grounded observable models
- **Core-Level $2p$ XPS (`XPSSpectrumModel`, sudden approximation into $2p^5 3d^n$)**: distinct final-state Fock space (`2p^5 3d^9` / `2p^5 3d^{10}\underline{L}` for $d^9$, dim `120`; dim `1140` for $d^8$) satisfying the exact photoemission sum rule **`sum_f |<f|c_{2p}|i>|^2 = 6.000000000000`**, $2p_{3/2}$–$2p_{1/2}$ SOC splitting **`17.40 eV`** ($\approx \frac{3}{2}\zeta_{2p}$), and Zaanen–Sawatzky–Allen main-line vs CT-satellite sensitivity (`3.60 eV` at $\Delta_{\text{CT}}=2.5$ eV $\to$ `2.80 eV` at $\Delta_{\text{CT}}=4.5$ eV for $F^0_{dp}=6.8$ eV).
- **Two-Magnon & Phonon Raman (`RamanSpectrumModel`)**: Fleury–Loudon $B_{1g}$ vs $A_{1g}$ BZ vertices on `LSWTSolver` magnon dispersion ($J_1 = 58$ meV) show bare pair peak at `230.0 meV` ($\approx 4 J_1$) redshifting via Elliott–Thorpe magnon–magnon ladder vertex to **`156.0 meV`** ($\approx 2.69 J_1$), `A1g` selection-rule suppression (`ratio = 2.72e-5` vs `B1g`), and exact harmonic phonon Stokes/anti-Stokes detailed balance ratio (`0.2582414`, diff `0.0` at `300 K`, `35 meV`).
- **Inelastic Neutron Scattering (`INSSpectrumModel`)**: LSWT transverse magnetic projector $(\delta_{\alpha\beta} - \hat{q}_\alpha\hat{q}_\beta)$ + Ni²⁺ magnetic form factor + Bose detailed balance matches zone-boundary magnon energy (`116.0 meV` at $J_1=58$ meV).

### 18.3 Cross-observable blind prediction (anti-leakage enforced)
- **Transfer A (XPS + Raman $B_{1g}$ + XAS $\to$ Blind INS & Blind RIXS)**: without touching target INS or RIXS, blind INS $Q=(0.5,0,0)$ peak error dropped from `22.46 meV` to **`2.04 meV`** (`RMSE 0.01525 -> 0.00352`) and blind RIXS $dd$ peak error dropped from `60.0 meV` to **`0.0 meV`** (`RMSE 1.5119 -> 0.0968`).
- **Transfer B (INS + XAS + XRD $\to$ Blind Raman $B_{1g}$ & Blind XPS)**: blind Raman $B_{1g}$ peak error dropped from `32.67 meV` to **`2.04 meV`** (`RMSE 0.00844 -> 0.00068`) and blind XPS $2p$ RMSE dropped from `0.0167` to **`0.0061`**.

---

<a id="issue4-m4-m5"></a>

## 19. Cross-material generalization, inverse design & beamtime optimization (Issue #4 M4 & M5)

Implemented in [`src/mattercu/platform/materials_discovery.py`](../src/mattercu/platform/materials_discovery.py), verified in [`tests/test_issue4_m4_m5_discovery.py`](../tests/test_issue4_m4_m5_discovery.py), and archived via [`benchmarks/run_issue4_m4_m5_discovery_benchmark.py`](../benchmarks/run_issue4_m4_m5_discovery_benchmark.py) ([JSON archive](../benchmarks/results/issue4_m4_m5_discovery_benchmark.json) · [Figure 17](../benchmarks/results/fig17_issue4_m4_m5_discovery.png), wall time `40.07 s`):

### 19.1 M4 cross-material benchmark & out-of-condition extrapolation
- Evaluated unified LSWT, INS, Fleury–Loudon Raman, and charge-transfer RIXS physics across four distinct material families:
  1. **Bilayer nickelate (`La3Ni2O7`)**: acoustic mode `3.65 meV` / optical mode `29.79 meV` at `Q=[0.05,0,0]` (`bilayer_splitting = 26.14 meV` in classical LSWT; `J_perp = 64.0 meV` rung dimer scale), Raman $B_{1g}$ `32.0 meV`, $d^8$ CT $dd$ peak `1.06 eV` (`Chen et al., Nat. Commun. 2024` landmark ~`70 meV` spin scale; explicitly noting classical LSWT underestimates strong-dimer optical gap).
  2. **Infinite-layer nickelate (`NdNiO2`)**: INS zone-boundary `168.0 meV`, Raman $B_{1g}$ `200.73 meV`, $d^9$ CT $dd$ peak `1.66 eV` (`Lu et al., Science 2021`).
  3. **Parent cuprate (`La2CuO4`)**: INS zone-boundary `286.0 meV`, Raman $B_{1g}$ `374.17 meV`, $d^9$ CT $dd$ peak `1.58 eV` (`Coldea et al. 2001`; `Braicovich et al. 2010`).
  4. **$d$-Wave Altermagnet (`DWave_Altermagnet`)**: `[H,0,0]` max chiral splitting **`9.755 meV`**, `[H,H,0]` nodal-line residual **`3.55e-14 meV`**, and `[0,K,0]` exact $C_4 T$ sign-reversal residual **`4.26e-14 meV`**.
- **Out-of-condition extrapolation & negative results**: `BirchMurnaghanEOS` + `HarrisonSuperexchangeModel` covers ambient, `P = 5 GPa`, and $\pm 2\%$ biaxial strain within **`1.71 meV`** max error (`100%` 95% CI coverage), while **explicitly failing** (`52.81 meV` error, outside 95% CI) at `P = 20 GPa` when unmodeled octahedral apical-O straightening ($164^\circ \to 180^\circ$) occurs, and failing when transferring single-layer cuprate `J_perp = 0` blindly to bilayer `La3Ni2O7` (`0.0 meV` vs `26.14 meV` bilayer splitting).

### 19.2 M5 inverse materials design & beamtime EIG optimizer
- **Target-observable Pareto inverse design** over `NdNiO2` / `PrNiO2` / `SmNiO2` under hydrostatic pressure (`0–18 GPa`) and biaxial strain (`-2.5%` to `+1.5%`): `39` evaluated structures (`30` passing stability + `P <= 15 GPa` constraints), **`7`** Pareto-optimal rank-0 candidates, and **`6`** distinct degenerate tuning clusters achieving near-optimal mismatch without any empirical $T_c$ heuristic.
- **Cost-aware beamtime optimization (`optimize_experimental_beamtime`)**: real finite-difference Jacobians across 6 channels (`xrd`, `raman`, `xas`, `xps`, `rixs`, `ins`) reach $\le 12\text{ meV}$ blind RIXS/INS uncertainty in **`8.75 h`** (`XRD -> Raman -> XPS -> RIXS`) vs **`17.75 h`** for the `INS+RIXS`-first baseline (**`9.00 h`** / **`50.7%`** beamtime saved).
- **OOD anomaly gating**: nominal auxiliary probes yield $\chi^2/\text{dof} = \mathbf{0.05}$ (`recommend_real_experiment = False`), whereas unmodeled charge-order/hybridization anomalies trigger $\chi^2/\text{dof} = \mathbf{24.12}$ (`ood_detected = True`, `recommend_real_experiment = True`, recommending `rixs`).

---

<a id="issue6-issue8"></a>

## 20. Physics-first RIXS hardening & Cu $L_3$-edge RIXS $q$-scan benchmark (Issue #6 P0 & Issue #8)

### 20.1 Issue #6 P0 provenance, `strict_physics`, UQ & full-spectrum evaluation
- Fixed `chen2024_la3ni2o7_l3` DOI to `10.1038/s41467-024-53863-5` (recording erratum `10.1038/s41467-024-54993-6` & Zenodo `10.5281/zenodo.13955595` in [`literature_library.py`](../src/mattercu/rixs/literature_library.py)) and corrected [`examples/configs/ndnio2_abinitio.yaml`](../examples/configs/ndnio2_abinitio.yaml) (`U_dd_ev: 5.0` -> `explicit_assumption`, not `ab_initio_crpa`).
- Hardened [`prediction_config.py`](../src/mattercu/rixs/prediction_config.py) and [`predictor.py`](../src/mattercu/rixs/predictor.py) with `strict_physics=True` (rejecting `dry_run`, unsubstantiated `ab_initio_crpa`, silent `160 GPa` pressure proxies, `0.75*HF` Slater auto-fills, and `0.35`/`0.15` peak-height rescaling) and replaced the `24`-sample UQ ceiling with adaptive MCSE stopping (`max_mc_samples=256`).
- Upgraded [`evaluation.py`](../src/mattercu/rixs/evaluation.py) with 1-to-1 peak assignment (`peak_error_mev_rms`, `missing_peaks_ev`, `extra_peaks_ev`), `full_spectrum_residual_max`, and inverse-variance `weighted_chi2_red`. Verified in [`tests/test_issue6_strict_physics_and_eval.py`](../tests/test_issue6_strict_physics_and_eval.py).

### 20.2 Issue #8 Cu $L_3$-edge SCO / SLCO $q$-scan benchmark & virtual-spectrometer inversion
- Added infinite-layer cuprate CIFs/presets (`srcuo2()`, `slco()`), zero-dependency `rxis` `.xlsx`/JSON adapter (pure-stdlib OOXML + `openpyxl`), `CuL3QScanModel` (`nio6_3d9_ct` + `LSWTSolver` + `VirtualSpectrometer`), and `CuL3VirtualSpectrometerInverter` in [`src/mattercu/rixs/rxis_benchmark.py`](../src/mattercu/rixs/rxis_benchmark.py), tested with synthetic fixtures in [`tests/test_issue8_cu_l3_rxis_benchmark.py`](../tests/test_issue8_cu_l3_rxis_benchmark.py) and [`benchmarks/run_issue8_cu_l3_qscan_benchmark.py`](../benchmarks/run_issue8_cu_l3_qscan_benchmark.py) ([Figure 18](../benchmarks/results/fig18_issue8_cu_l3_qscan.png)).
- **Public synthetic benchmark** (`1.18 s` total): 9-point Mode A forward runs in **`0.012–0.052 s`** on CPU; M5 virtual-spectrometer inversion gives full-model RMSE **`0.0053–0.0055`**, SCO fitted $J_1 = \mathbf{153.99\text{ meV}}$, SLCO fitted $J_1 = \mathbf{136.12\text{ meV}}$, cross-dataset transfer MAE **`29.19 meV`**, and explicitly isolates the high-energy (`0.35–0.75 eV`) negative result where single-magnon-only RMSE jumps from **`0.0050`** to **`0.211`** without the explicitly tagged `phenomenological_continuum_approximation` term.
- **Out-of-repo TPS 202606 `.xlsx` parity check (raw private spectra excluded from git)**: verified locally against private `SCO_LV_HH_qscan.xlsx` & `SLCO_LH_HH_qscan.xlsx` (`3.06 s` wall time; `v5` CSV magnon $\omega_0$ comparison across `8` $q$-points gives `MAE = 16.99 meV`, `max = 33.19 meV`; SLCO hardening yields cross-material transfer `MAE = 86.71 meV`).

---

<a id="issue2-modea-issue6-m1-s0-s2"></a>

## 21. Live First-Principles Mode A, Full-Orbital $\mathrm{Ni_2O_{11}}$ EDRIXS, and S0/S2 P0 Gates (Issue #2 Mode A, Issue #6 M1, Issue #9 & #11)

### 21.1 Live QE `7.6` + DFPT `hp.x` + Wannier90 Mode A ($\mathrm{SrCuO_2}$ & $\mathrm{La_3Ni_2O_7}$)
- **`SrCuO2` ($P4/mmm$, `phy-gpus` Slurm)**: PBE SCF (`-556.89057732 Ry`), DFPT `hp.x` $U(\mathrm{Cu\text{-}3d}) = \mathbf{10.2581\text{ eV}}$, 5-WF hole crystal field `[2.3102, 1.9805, 1.9805, 0.0, 1.4319] eV`, and 11-WF $p\text{-}d$ hopping $t(d_{x^2-y^2}, \mathrm{O}_{p_x}) = \mathbf{1.1950\text{ eV}}$ yield blind `strict_physics=True` Mode A Cu $L_3$ peaks at **`[1.44, 1.96, 2.36] eV`** ([summary](../benchmarks/results/abinitio_srcuo2_phy_summary.json)).
- **`La3Ni2O7` ($I4/mmm$ symmetric $Z=1$ bct primitive, `phy-gpus` Slurm)**: PBE+$U$ & pure-PBE SCF (`-2525.7643 Ry`), `2×2×2` DFPT `hp.x` $U(\mathrm{Ni\text{-}3d}) = \mathbf{9.4721\text{ eV}}$, 10-WF $t_\perp(d_{z^2}) = \mathbf{-0.5872\text{ eV}}$ / $t_\parallel(d_{x^2-y^2}) = \mathbf{-0.4432\text{ eV}}$, and 31-WF Löwdin-orthonormalized $D_{4h}$ hoppings $t_{dL}^{\mathrm{intra}} = \mathbf{[-2.3640, -1.4748, -1.4748, -2.9278, -1.6603]\text{ eV}}$ (`raw_ed_minus_el = 1.6890 eV`, $\Omega_{\mathrm{tot}} = 33.51\text{ \AA}^2$). Double-counting-free `strict_physics=True` Mode A predicts the experimental $\sim 1.01\text{ eV}$ excitation blindly to **`46.2 meV`** ($\pi$, `cos = 0.648`, missing $0.348\text{ eV}$ and high-energy $\sim 1.55\text{ eV}$ intensity `166.3 meV` off at `1.72 eV`) and **`48.9 meV`** ($\sigma$, `cos = 0.571`) ([summary](../benchmarks/results/abinitio_la3ni2o7_phy_summary.json), [script](../benchmarks/benchmark_issue2_mode_a_abinitio.py), [Figure 19](../benchmarks/results/fig19_issue2_mode_a_abinitio.png)).

### 21.2 Full-Orbital 40-Valence + 6-Core $\mathrm{Ni_2O_{11}}$ EDRIXS Reproduction (`Issue #6 M1`)
- **Unrestricted `edrixs 0.3.0` 32-rank MPI Fortran cluster** ([`ni2o11_cluster.py`](../src/mattercu/quantum/ni2o11_cluster.py), [`issue6_m1_ni2o11_edrixs_reproduction.json`](../benchmarks/results/issue6_m1_ni2o11_edrixs_reproduction.json), [Figure 20](../benchmarks/results/fig20_issue6_ni2o11_edrixs_ablation.png)):
  - Full `658,008`-dim initial / `548,340`-dim intermediate Hilbert space matches published Table SI ground state (`n_d = 7.9818`, `d8 = 0.4031`, `d8L = 0.2717`, `d7 = 0.1659`) and reproduces the Quanty Ni $L_3$ XAS with $+1.35\text{ eV}$ ligand-hole satellite to **`cos = 0.9996`**.
  - Reproduces Eq. (S2) / Fig. S2(b) $\Delta$-crossover ($d^8 d^8\underline{L}: 0.426 \to 0.211$ vs $d^7 d^8: 0.399 \to 0.706$ for $\Delta \in [0.5, 5.0]\text{ eV}$), full `16`-state $D_{4h}$ real-harmonic occupations (`dxz == dyz = 1.9741`), and `9`-point `cap=3` $\omega_{\mathrm{in}}$ RIXS map.
  - Progressive 4-level ablation on `Fig. 1h` ($\pi / \sigma$ `cos`): Level 1 (`eg_only_bilayer`: `0.345 / 0.300`) $\rightarrow$ Level 2 (`single_site_full_3d_nio6`: `0.649 / 0.709`) $\rightarrow$ Level 3 (`full_ni2o11_table_si`: `0.720 / 0.766` at peak, **`0.827 / 0.752`** detuned) $\rightarrow$ Level 4 **blind** Mode A (`0.703 / 0.793` at peak, **`0.761 / 0.774`** detuned with `[27.6, 33.8, 43.7] meV` $\pi$ and `11.2 meV` $\sigma$ peak errors). Honest discrepancy documented: finite 2-Ni clusters capture discrete $dd$/CT peaks cleanly while missing broad $\sim 1.5\text{–}1.6\text{ eV}$ itinerant continuum/fluorescence spectral weight.

### 21.3 `S0 (#9)` & `S2 (#11)` P0 Gate Hardening, Public Manifest, and $\le 1\text{ meV}$ Numerical Convergence
- **Strict-physics & assembler closures** ([`prediction_config.py`](../src/mattercu/contracts/prediction_config.py), [`abinitio_params.py`](../src/mattercu/electronic/abinitio_params.py), [`predictor.py`](../src/mattercu/rixs/predictor.py), [`cli.py`](../src/mattercu/cli.py)): rejected `hp.x`-only `0.75*HF`/`1.15*U_dd` and partial-cRPA fallbacks under `strict_physics=True`, forbade `explicit_assumption` and empirical `4*t^2/U` / `0.08*J_perp` bilayer fallbacks in strict Mode A (without swallowing exceptions), attached per-artifact `output_sha256` & `derivation`, separated orthogonal `first_principles_grade` vs `evaluation_class`, and switched `mattercu predict-rixs` CLI default to `strict_physics=True` (explicit `--allow-approximate` or `--dry-run` opt-out).
- **Hardened blind evaluator & public Zenodo manifest** ([`evaluation.py`](../src/mattercu/rixs/evaluation.py), [`chen2024_la3ni2o7_zenodo_manifest.json`](../data/benchmarks/chen2024_la3ni2o7_zenodo_manifest.json)): enforced condition matching (`material`, `edge`, `temperature_k`, `pol_in`, `q_rlu`) and SHA-256 verification (`is_strict_verified_blind`), fixed 1-to-1 unique peak area matching and `unmatched_peak_penalty`, prevented out-of-domain interpolation, validated `intensity_err` units/positivity with GLS profile-amplitude reduced $\chi^2$ (`chi2_dof = N - 1`), and archived SHA-256 checksums for all `26` Chen et al. (2024) Zenodo files (`10.5281/zenodo.13955595`, metadata only—zero third-party data committed).
- **$\le 1\text{ meV}$ numerical discretization audit** ([`run_s0_scientific_baseline.py`](../benchmarks/run_s0_scientific_baseline.py), [`s0_scientific_baseline_audit.json`](../benchmarks/results/s0_scientific_baseline_audit.json), [`tests/test_s0_s2_p0_gates.py`](../tests/test_s0_s2_p0_gates.py)): parabolic sub-grid peak drift from `2 meV -> 1 meV` on `NiOClusterRIXSModel("nio6_3d8_ct")` is **`0.0042 meV`** ($\le 1.0\text{ meV}$ numerical budget; relative trapezoidal integral error `7.10e-7`, `190`-state boundary Boltzmann weight `0.0` at `20 K`; `error_class = "numerical_discretization_only"`, distinct from physical/experimental accuracy).

---

<a id="s1-s3-s5-solvers-uq"></a>

## 22. Unified Matrix-Free Krylov Quantum Solvers, $\mathrm{Ni_2O_{11}}$ Predictor Integration, & Single-ForwardModel Full-Channel UQ (`S1 #10`, `S3 #12`, `S5 #14`)

### 22.1 `S1 (#10)` Layer-0 Contracts & Native Matrix-Free Fock Krylov Solver
- **Layer-0 contracts** ([`quantum_solver.py`](../src/mattercu/contracts/quantum_solver.py), [`prediction_config.py`](../src/mattercu/contracts/prediction_config.py)): added `QuantumSolverProtocol`, `SolverMemoryBudget`, `SolverDiagnostics`, and `MemoryBudgetExceededError`, with `ChannelConfig.quantum_backend` switching uniformly across `dense`, `schur`, `lanczos`, `matrix_free_fock`, and `edrixs_ni2o11`.
- **Native matrix-free bitstring solver** ([`matrix_free_fock.py`](../src/mattercu/quantum/matrix_free_fock.py)): `FockSectorBasis` (enforcing $S_z$-blocking refusal when SOC spin-flip terms exist via `validate_conserved_symmetries`), `MatrixFreeFockHamiltonian`, `MatrixFreeDipoleAction`, and 2-step `MatrixFreeKrylovRIXSSolver` (evaluating Kramers–Heisenberg RIXS without dense Hamiltonians or $O(N^2)$ transition matrices).
- **Verified cross-backend FP64 parity & $10^5$-dim scaling** ([`run_s1_s3_s5_benchmark.py`](../benchmarks/run_s1_s3_s5_benchmark.py), [`s1_s3_s5_solver_uq_benchmark.json`](../benchmarks/results/s1_s3_s5_solver_uq_benchmark.json)):
  - Pure bitstring `from_fock_tensors` matches dense `NiOClusterRIXSModel("atomic_3d9")` to **`5.05e-14`** (`materialized_dense_hamiltonian=False`, Hermiticity residual `< 1e-14`).
  - Inside `UnifiedRIXSPredictor` (`strict_physics=True`, `nio6_3d8_ct`), `schur` (**`5.77e-14`**), `lanczos` (**`5.47e-14`**), and `matrix_free_fock` (**`1.13e-12`**, `max_eigen_residual = 4.17e-14`, `max_resolvent_residual = 1.22e-14`) all agree with dense ED while small-cluster dense remains fastest (`0.26 s` vs `0.71–1.00 s`).
  - **24-orbital, 6-particle Fock space (`N = 134,596`)**: Hermiticity residual **`2.08e-16`**, single `matvec` `259.0 ms`, `eigsh` ground energy `-2.6476 eV` (`residual = 8.79e-7`), traced peak memory **`97.59 MB`** vs **`269.95 GB`** dense complex128 equivalent (`materialized_dense_hamiltonian = False`).

### 22.2 `S3 (#12)` & `S5 (#14)` $\mathrm{Ni_2O_{11}}$ Integration & Single-ForwardModel Full-Channel UQ
- **`Ni2O11` integration** ([`ni2o11_cluster.py`](../src/mattercu/quantum/ni2o11_cluster.py), [`predictor.py`](../src/mattercu/rixs/predictor.py)): `build_ni2o11_config_from_parameters` forwards 40-orbital parameters and rejects fabricated hoppings under `strict_physics=True` Mode A; `edrixs_ni2o11` enforces pre-flight memory budgets (`estimate_memory_budget`) and refuses silent single-site `NiO6` downgrades when `edrixs` is absent.
- **Single-ForwardModel UQ** ([`predictor.py`](../src/mattercu/rixs/predictor.py), [`tests/test_s1_s3_s5_solver_and_uq.py`](../tests/test_s1_s3_s5_solver_and_uq.py)): both nominal and MC UQ runs share `_evaluate_forward_state(...)` (recomputing local multiplet, LSWT/collective magnon, phonon, self-absorption, detector efficiency, and normalization on every draw). Zero-variance nominal-vs-UQ residual is **`0.0`** (`< 1e-13`), supporting vector (`crystal_field_hole_diag_ev`), correlated `parameter_covariance`, joint peak+quantile MCSE stopping, `propagate_full_2d_uq`, and separated `low_68/high_95` (parameter-only) vs `total_low_68/total_high_95` (combined with `model_discrepancy_rel_intensity`).

---

<a id="s2-first-principles-closure"></a>

## 23. Wave 2 S2 first-principles parameter closure and RIXS propagation (Issue #11)

The S2 archive records QE `7.6` and Wannier90 `3.1.0` calculations on `phy-gpus`, the SHA-256 digests of five UPFs (Cu, La, Ni, O, Sr), and the source paths and digests of the archived outputs. The NdNiO2 audit uses the earlier CUHK CHPC archive. [S2 summary](../benchmarks/results/abinitio_s2_closure_summary.json) · [summary generator](../benchmarks/run_s2_closure_analysis.py)

### 23.1 Wannier gauge, local frames, and complex matrix propagation

- **Wannier Hermiticity and orbital gauge.** `Wannier90Hamiltonian` checks $H(\mathbf R)/g(\mathbf R)=H(-\mathbf R)^\dagger/g(-\mathbf R)$ before Bloch symmetrization. A complex $U(5)$ change of the five $d$ orbitals within a ten-orbital fixture gives $H'=U^\dagger H U$ and preserves the bands at 12 sampled momenta to $<10^{-12}$ eV. [Wannier Hamiltonian](../src/mattercu/electronic/wannier90.py) · [S2 tests](../tests/test_s2_complex_hr_and_closure.py)
- **Rotation of orbitals and light polarization.** For the atomic $3d^9$, atomic $3d^8$, and corresponding single-site charge-transfer models at zero Zeeman field, the tests rotate the complex $d$ basis, the ligand basis, or the local frame. Co-rotating the orbitals and polarizations with the real $p$- and $d$-orbital representations of $SO(3)$ preserves initial energies and XAS to $<10^{-12}$ and RIXS to $<10^{-11}$ in the tested arrays. [`wigner_d_real_p_orbitals` and `wigner_d_real_d_orbitals`](../src/mattercu/quantum/atomic.py) · [cluster model](../src/mattercu/quantum/cluster_multiplet.py)
- **Forward propagation.** The full complex $5\times5$ hole crystal field, $V_{pd}$, and ligand onsite block pass from an `hr.dat` fixture through `UnifiedRIXSPredictor` into `NiOClusterRIXSModel`. The intrinsic RIXS map agrees with dense ED assembled directly from those blocks to $<10^{-11}$. For the bilayer, `Ni2O11ClusterConfig` carries both onsite and all three hopping blocks into a Hermitian $40\times40$ electron Hamiltonian. A ligand $U(5)$ rotation preserves its one-body eigenvalues to $<10^{-12}$ eV. [Parameter assembly](../src/mattercu/electronic/abinitio_params.py) · [predictor](../src/mattercu/rixs/predictor.py) · [bilayer model](../src/mattercu/quantum/ni2o11_cluster.py)
- **QE, Slurm, and cRPA interfaces.** The `ph.x` and `dynmat.x` parsers retain THz, cm$^{-1}$, and meV units and detect an imaginary mode sorted below the acoustic translations. A local execution of a rendered `SlurmConfig` array verifies task selection, two bounded retries, and skipping a completed task. A synthetic cRPA JSON exercises the common $\omega$ grid for $U(\omega)$ and $J(\omega)$, the static Slater integrals, screening channels, and double-counting convention. The ED calculation uses the static integrals. [QE parsers](../src/mattercu/electronic/qe.py) · [Slurm scripts](../src/mattercu/electronic/workflow.py) · [interface tests](../tests/test_s2_complex_hr_and_closure.py)

### 23.2 Magnetic energies, phonons, and Wannier parameters

- **NdNiO2 on CUHK CHPC.** `audit_ndnio2_chpc_archive` identifies the input $U(\mathrm{Ni}\text{-}3d)=5.0$ eV as `explicit_assumption`. The archived energies give $E_\mathrm{FM}-E_\mathrm{C\text{-}AFM}=$ **`-52.425456739707855 meV`** per magnetic supercell. The TB2J $J_1=$ `44.6656 meV` therefore describes exchange around the higher-energy C-AFM reference. The $k$-mesh, cutoff, Nd $4f$ treatment, and $U$ sensitivity remain open. [CHPC source](../benchmarks/results/abinitio_ndnio2_chpc_summary.json) · [S2 audit](../benchmarks/results/abinitio_s2_closure_summary.json)
- **SrCuO2.** At $\Gamma$, DFPT gives 12 modes, three acoustic translations at zero, and **0 imaginary optical modes**. The nine optical frequencies span `145.50–506.42 cm⁻¹`. With the two-Cu nearest-neighbor mapping $J_1=(E_\mathrm{FM}-E_\mathrm{AFM})/2$, $J_1=$ **`196.5882517632032 meV`** at $U=8.0$ eV and **`174.2720578458688 meV`** at the `hp.x` value $U=10.2581$ eV. The first value uses the converged FM calculation constrained to $2.0\,\mu_\mathrm B$ after the unconstrained run failed to converge. The second uses the converged FM solution at $1.97\,\mu_\mathrm B$. [DFPT and magnetic runs](../benchmarks/results/abinitio_s2_closure_summary.json) · [parent `hp.x` result](../benchmarks/results/abinitio_srcuo2_phy_summary.json)
- **Frozen ordered SLCO.** The $2\times2\times1$ $\mathrm{Sr_3LaCu_4O_8}$ supercell represents $x_\mathrm{La}=0.25$. Its 20-Wannier $d$ model has $\max|\mathrm{CF}_{i\ne j}|=$ `0.033464 eV` and $\max|\mathrm{Im}\,H(\mathbf R)|=$ `0.0 eV`. The 44-Wannier $p$–$d$ model has corresponding maxima of `0.012551 eV` and **`0.000286 eV`**. Both real-space Hermiticity residuals are `0.0 eV`. The $1\times1\times1$ supercell `hp.x` calculation gives **`9.785634 eV`** for Cu $3d$ (`9.7856 eV` in the Hubbard table), a shift of **`-0.472466 eV`** (`-0.4725 eV` at table precision) from SrCuO2. At $U=8.0$ eV the FM seed converged to a nonmagnetic state with zero absolute magnetization. $E_\mathrm{NM}-E_\mathrm{AFM}=$ **`67.54491927978448 meV`** per supercell (`67.54 meV`). [SLCO crystal fields, Hubbard table, and magnetic energies](../benchmarks/results/abinitio_s2_closure_summary.json)
- **La3Ni2O7 phonons.** Six symmetry-inequivalent $c$-axis displacements ($\delta z=0.015$ Å, $4\times4\times4$ $k$-mesh, `60 Ry`) give 12 projected $\Gamma$ modes after symmetrization and a diagonal acoustic sum rule. The 11 optical energies span **`11.877213564867958–59.4574618604686 meV`**, with **0 imaginary optical modes** in this subspace. The experimental $I4/mmm$ geometry was unrelaxed, with a total equilibrium residual force of **`0.070512 Ry/au`** and a maximum raw force-constant asymmetry of `3.8867726661248545 eV/Å²`. The conversion from the square root of the mass-weighted force-constant eigenvalue to THz uses the archive factor `15.633302` for eigenvalues in eV/(Å²·amu). Using the local SciPy SI constants shifts the energies by at most `8.518748260519858e-6 meV`. The Ni displacement `task_1` converged in 47 iterations on continuation from its `degauss=0.02` Ry SCF state. The projected acoustic mode is `6.090610566538622e-7 meV` with the diagonal sum rule and `-0.3067412935451783 meV` with the archived projector sum rule. [Reference SCF, displacements, and modes](../benchmarks/results/abinitio_s2_closure_summary.json) · [unit conversion](../src/mattercu/electronic/phonopy_io.py)
- **La3Ni2O7 magnetism.** At $U=4.0$ eV both SCFs converged (FM in 135 iterations and bilayer AFM in 62), giving $E_\mathrm{FM}-E_\mathrm{AFM}=$ **`-241.57806115823402 meV`** per cell (`-241.58 meV`). At $U=9.4721$ eV the unconstrained Dudarev run exhibited charge and spin sloshing. Its estimated SCF accuracy was about `0.05–0.38 Ry` at steps `64–94`, leaving the magnetic energy difference at this $U$ unresolved. The archive retains this run as a convergence note. [Magnetic runs and convergence note](../benchmarks/results/abinitio_s2_closure_summary.json)

### 23.3 Propagation into $L_3$-edge RIXS

**Cu $L_3$.** Changing the 5-Wannier SrCuO2 crystal field to the full 20-Wannier SLCO crystal field in the atomic $3d^9$ model moves the dominant inelastic peak from **`1.435` to `1.265` eV** on the 5 meV loss grid. The shift is **`-170 meV`** (stored as `-169.99999999999994 meV`). Including the SLCO off-diagonal terms moves a weaker peak from `1.68` to `1.695 eV` and changes the spectrum by $\max|\Delta I|=$ `0.1116259794237068` in model intensity units. This comparison varies the Wannier crystal field at fixed atomic parameters. [Cu propagation](../benchmarks/results/abinitio_s2_closure_summary.json)

**Ni $L_3$.** With the La3Ni2O7 10-Wannier crystal field fixed, the table gives the dominant inelastic peak on the 10 meV loss grid and the maximum absolute intensity difference between `MatrixFreeKrylovRIXSSolver.from_cluster_model` (192-step cap) and dense ED over the entire loss scan. Both solvers use the same cluster Hamiltonian and initial eigensystem. [Propagation calculation](../benchmarks/run_s2_closure_analysis.py) · [numerical results](../benchmarks/results/abinitio_s2_closure_summary.json)

| $U_{dd}$ (eV) | Source of $U_{dd}$ | Peak (eV) | $\max\lvert I_\mathrm{Krylov}-I_\mathrm{ED}\rvert$ |
| ---: | --- | ---: | ---: |
| 4.0 | Magnetic-run input | 1.60 | `1.9761969838327786e-13` |
| 6.0 | Sensitivity reference | 1.60 | `2.681188604469753e-13` |
| 9.4721 | `hp.x` linear response | 1.59 | `4.75175454539567e-13` |

**Screening and external tools.** The Ni scan uses an explicit **`0.75*HF`** reduction of the Cowan multipoles, $F^0_{dp}=1.15\,U_{dd}$, $\Delta_\mathrm{CT}=2.5$ eV, and fixed $V_{pd}=$ `[1.2, 0.7, 0.7, 1.5, 0.7] eV`. RESPACK / `qe-crpa` is absent on `phy-gpus`, leaving independent screened multipoles and $U(\omega)$ unavailable there. TB2J and phonopy are also absent on that host. The `phy-gpus` exchange estimates use QE total energies, and the phonons use QE DFPT or finite-displacement forces. Interactive Duo 2FA prevents unattended CUHK CHPC reruns. [Model assumptions and external blockers](../benchmarks/results/abinitio_s2_closure_summary.json)

**Test verification.** All 13 S2 and architecture checks passed. The full single-threaded suite finished with **181 passed, 5 skipped, 0 failed** and four compatibility deprecation warnings. Three skipped tests require JAX and two require external `edrixs`. [S2 tests](../tests/test_s2_complex_hr_and_closure.py) · [architecture tests](../tests/test_issue7_architecture_boundaries.py)

---

<a id="s4-microscopic-rixs"></a>

## 24. Wave 2 S4 microscopic RIXS channels, sum rules, and frozen evaluation (Issue #13)

Across six unshifted rows of the public Issue #8 SCO fixture, adding microscopic exchange increased the continuum RMSE from **0.466837 to 0.472840**. Against eight-site spin ED, it reduced the continuum RMSE from **0.105096 to 0.102916**. Within each fixture the arms share the loss bins, and one frozen relative intensity scale applies across momentum and polarization. The ED and workbook targets are synthetic. [S4 benchmark archive](../benchmarks/results/s4_microscopic_rixs_benchmark.json) · [benchmark runner](../benchmarks/run_s4_microscopic_benchmark.py)

### 24.1 Common KH, intensity and detector conventions

- **Thermal KH denominator.** Each initial eigenstate contributes with its Boltzmann weight, loss $E_f-E_i$, and intermediate resolvent $(E_{\rm in}+E_i-H_{\rm int}+i\Gamma_c)^{-1}$. The $+E_i$ shift applies to dense ED, Schur, direct and matrix-free Krylov, differentiable and batch calculations. An independently assembled hot-cluster resolvent checks the shift and the two analysed outgoing intensities separately. [ED and Schur tests](../tests/test_s4_vertices_and_continuum.py) · [differentiable kernel](../src/mattercu/inference/differentiable.py) · [batch kernel](../src/mattercu/backends/batch_rixs.py)
- **Intensity and resolution.** The condition-resolved path uses `outgoing_aggregation="sum"` for unanalysed detection and $I_{\rm eV}=1000\,I_{\rm meV}$ for the LSWT density. Integrating over the same physical bins preserves the magnetic weight. The core HWHM $\Gamma_c$ enters the resolvent, the intrinsic final-state width enters the loss profile, and a single Gaussian detector response acts on the assembled intrinsic spectrum. The `_Ni2O11SolverAdapter` passes through the intrinsic width and ground-manifold projector. Its single-pass detector test uses a synthetic Hamiltonian with the production projector and Krylov path. [Scan and detector assembly](../src/mattercu/rixs/forward.py) · [adapter and resolver](../src/mattercu/rixs/predictor.py) · [instrument tests](../tests/test_s4_predictor_and_instrument.py)
- **Structure and provenance.** The resolver registers `srcuo2` and `slco`. The square-plane Hamiltonian uses the structural lattice, explicit in-plane bonds and one structural-to-magnetic RLU transformation. Strict microscopic evaluation raises `ProvenanceViolationError` for target-derived energy or exchange, empirical channel scaling, or a DHO presented as microscopic. An unavailable required channel raises `MissingMicroscopicParameterError`. An optional channel retains a missing status and an unavailable weight. [Presets](../src/mattercu/structure/presets.py) · [spin Hamiltonian](../src/mattercu/hamiltonian/spin.py) · [provenance gates](../src/mattercu/contracts/prediction_config.py)

### 24.2 Magnetic and vibronic oracles

- **Magnetic vertices.** The projected Cu $L_3$ local KH matrix supplies the spin dipole. The first exchange insertion attaches a scalar numerator and the core-induced change $\Delta J$ to each endpoint of an undirected bond, with its own $e^{i\mathbf q\cdot\mathbf r}$ phase. The benchmark assumes a localized $d^{10}$ quench, $\Delta J=-J$. The connected two-site KH projection is tested separately against an explicit core-excited dimer. Operators reaching the same final state share a Gram matrix, including signed interference. With $P$ projecting onto the dressed spin doublet, the spin solver owns inelastic $P\to P$ transitions and local KH supplies the complementary $dd$/CT transitions. [KH projection](../src/mattercu/quantum/magnetic_rixs.py) · [vertex and continuum tests](../tests/test_s4_vertices_and_continuum.py)
- **Exact spin ED.** For the periodic six-site $S=\tfrac12$ ring, $J=1$, unit endpoint coefficients and $1/\sqrt{6}$ normalization, $h=1/3$ gives **$\omega=2.30277564$, $M_0=0.2198895874$, $M_1=0.5063563849$**. The inelastic endpoint-exchange weight vanishes at $h=0,1/2$ to numerical precision. Independent Pauli-matrix tests evaluate $M_0=\langle O^\dagger O\rangle$ and $M_1=\langle O^\dagger[H,O]\rangle$ after removing the full degenerate zero-loss block. On the four-edge square, with $B_{ij}=\mathbf S_i\cdot\mathbf S_j$, $O_{B_{1g}}=(B_{12}-B_{23}+B_{34}-B_{41})/2$ has weight **0.75 at $2J$**. That alternating bond combination is the optical $q=0$ Fleury–Loudon Raman vertex. Uniform nearest-neighbour resonant endpoint exchange at $q=0$ is proportional to $H$ and is inelastically dark. [Spin ED](../src/mattercu/quantum/spin_response.py) · [independent oracles](../tests/test_s4_magnetic_ed.py)
- **Interacting pairs.** For the same square-lattice $B_{1g}$ operator and $J=1$ eV, the $32\times32$ $1/S$ Bethe–Salpeter ladder gives weight **0.5464812381** over $[0,8]$ eV. Eight-site periodic ED gives **0.8333333333**. The signed difference is **−0.2868520953**, and the binned $L^1$ difference is **1.3789480948**. The ladder uses the quartic interaction of the same Hamiltonian with harmonic single-particle lines. This comparison includes both the spin-wave approximation and the finite ED cluster size. [Pair response](../src/mattercu/spectroscopy/two_magnon.py) · [benchmark diagnostics](../benchmarks/results/s4_microscopic_rixs_benchmark.json)
- **Ament multi-phonon response.** The displaced-oscillator KH sum enforces $\sum_s(n_{f,s}-n_{i,s})\mathbf k_s=\mathbf q\bmod\mathbf G$ before summing absorber amplitudes. Independent number-basis resolvents check one-mode and mixed-mode transitions. For one zero-temperature mode the weak-coupling limit is $I_2/I_1\to2|g/z|^2$, with $z=E_{\rm in}-E_{L_3}+i\Gamma_c$. At finite temperature the reciprocal process swaps the photon polarizations and uses $E_{\rm in}-\omega$ and $-\mathbf q$ for the reverse gain event. Its gain/loss stick ratio obeys $e^{-\beta\omega}$, while the fixed-$E_{\rm in}$ KH ratio differs. Material intensity requires explicit mode-resolved $g_{q\nu}$ from core-excited minus ground-state forces, or an equivalent projected coupling. The #11 frequency archives alone leave that intensity missing. [Vibronic KH](../src/mattercu/quantum/vibronic.py) · [force projection](../src/mattercu/electronic/phonon_coupling.py) · [oscillator and detailed-balance tests](../tests/test_s4_vibronic.py)

### 24.3 Frozen three-arm benchmark

`conditions` exports each public acquisition template. With seed 13, `predict` hashes the Git revision and working source tree, input artifacts, composition and sample ID, both cells, spin domain, $(H,K,L)$, $E_{\rm in}$, polarization and orientation, geometry angles, temperature, resolution, loss bins, masks, normalization, model and calibration parameters, and the detector predictions. The centroid of an independent synthetic elastic reference fixes detector zero at **+0.002 eV** on the raw axis. Only `score` opens or generates target spectra. It verifies the frozen hashes and exact acquisition settings. The archive contains window statistics and provenance. An external acquisition supplies its own independent elastic reference and an authorized manifest binding the exact conditions and observation-file hashes to the frozen run. [Reproducible CLI](../benchmarks/run_s4_microscopic_benchmark.py) · [frozen scoring tests](../tests/test_s4_frozen_benchmark.py)

All arms share the projected local Cu $dd$/CT spectrum, LSWT dipole, elastic area, background, detector and unit relative scale. Arm A retains LSWT magnetism alone. Arm B adds the $1/S$ exchange ladder and any explicitly supplied vibronic response. Its exchange-only and phonon-only ablations each retain the shared baseline. Arm C adds `phenomenological_continuum_approximation` to A. A separate synthetic continuum standard at 40 K and 80 meV FWHM gives $A=0.02103109$, $\omega_0=0.50036596$ eV and $\gamma=0.24000557$ eV. C freezes those values before seeing either target. Its evaluation class is `reproduction_or_calibration` and its split here is `held_out`. [Calibration, shared channels and ablations](../benchmarks/run_s4_microscopic_benchmark.py)

The ED fixture has three rows at 0 K, including a matched $\sigma,\pi$ pair and an off-resonance row. Its target uses one eight-site ED magnetic block, the shared local and nuisance terms, and synthetic detector noise with known covariance. The Issue #8 fixture uses six unshifted SCO $\sigma$ rows at 32 K and 104 meV FWHM. Its geometry assumes $2\theta=150^\circ$, azimuth $45^\circ$ and unanalysed detection. The continuum window is **0.35–0.75 eV** and the $dd$/CT window is **0.80–3.10 eV**. Each $\Delta A$ is the mean signed area residual, prediction minus target, integrated only over measured coverage. RMSE pools measured points. The full signed intervals are **[−0.20, 3.20] eV** for ED and **[−0.202, 2.198] eV** for Issue #8. [Window scorer](../src/mattercu/rixs/evaluation.py) · [archived per-scan scores](../benchmarks/results/s4_microscopic_rixs_benchmark.json)

| Fixture | Arm | Continuum ΔA | Continuum RMSE | dd/CT ΔA | Full RMSE |
| --- | --- | ---: | ---: | ---: | ---: |
| ED | A | -0.023032465616285275 | 0.10509605733058316 | -0.0014234393618797584 | 0.03683421420481113 |
| ED | B | -0.01944072993160993 | 0.10288166482669449 | -0.001326817155890873 | 0.03634393833816863 |
| ED | B exchange only | -0.019472777937245167 | 0.10291606135344802 | -0.0013426242262257633 | 0.036094480746418335 |
| ED | B phonon only | -0.02300041761065003 | 0.10505882187995313 | -0.001407632291544873 | 0.03706239455454442 |
| ED | C | -0.009709604447426709 | 0.09599172915425408 | 0.0003784745125741303 | 0.03370828154064019 |
| Issue #8 | A | 0.15774894896934608 | 0.4668374752295407 | 0.02474397764112479 | 0.22314585873997422 |
| Issue #8 | B | 0.16111004605213464 | 0.4728403821202635 | 0.02481490478082284 | 0.22516068384616397 |
| Issue #8 | B exchange only | 0.16111004605213464 | 0.4728403821202635 | 0.02481490478082284 | 0.22516068384616397 |
| Issue #8 | B phonon only | 0.15774894896934608 | 0.4668374752295407 | 0.02474397764112479 | 0.22314585873997422 |
| Issue #8 | C | 0.17089333599326925 | 0.49590498113983605 | 0.026481569650089253 | 0.23403328974179582 |

**Peak resolution and coverage.** The **0.05–0.35 eV** magnon window has no resolved reference peak in the ED detector spectra. On Issue #8, all arms leave seven reference peaks unmatched across six scans within the frozen 50 meV tolerance. The detector-peak MAE is therefore unavailable in both fixtures. The synthetic generator also exposes the injected magnon frequency at each $q$. Against its six calibrated Issue #8 frequencies the shared LSWT dispersion gives **33.48049487368886 meV** MAE. The dominant exact ED dipole lines at **0.415588** and **0.626144 eV** lie above the magnon window. In the $dd$/CT window each arm matches three ED peaks, with **3.333333333333336 meV** MAE and full coverage. On Issue #8 six $dd$ peaks remain unmatched and coverage is **60.7826%**. The per-scan archive records unresolved peaks separately from matched errors. [Peak and coverage scores](../benchmarks/results/s4_microscopic_rixs_benchmark.json)

**Covariance and polarization.** For $r=I_{\rm pred}-I_{\rm obs}$ the scorer uses $\chi^2=r^\mathsf{T}C^+r$. In each ED row the first two bins share a noise draw, giving rank 340 for 341 bins. The joint rank and held-out degrees of freedom are both **1020**. Full $\chi^2$ is **346990.2241702279** for A, **337814.3586198114** for B and **290594.5124774552** for C. The ED full-area $\pi/\sigma$ ratio is **0.379910** in the matched reference pair and **0.381523**, **0.378458**, **0.409572** for A, B, C. The Issue #8 workbook supplies no per-bin errors and no matched same-sample $\pi$ row. Its $\chi^2$, rank, degrees of freedom and polarization comparison are unavailable. Historical SCO $\sigma$ and SLCO $\pi$ refer to different samples. [Covariance and polarization tests](../tests/test_s4_frozen_benchmark.py) · [per-arm results](../benchmarks/results/s4_microscopic_rixs_benchmark.json)

### 24.4 Material inputs, negative results and evidence status

- **SrCuO2.** The calculation uses the #11 11-Wannier $p$–$d$ crystal field, Cu–O hopping magnitudes mapped to diagonal ligand symmetries, and **$J_1=174.2720578458688$ meV** at $U=10.2581$ eV. All scores use relative intensities. The model assumes $\Delta_{\rm CT}=2.5$ eV and $0.75$ times the Cowan multipoles. Only the ED fixture supplies toy modes, with $g=0.018$ eV at $\pm(1/8,1/8,0)$. Adding them to exchange increases the ED full RMSE from **0.03609448 to 0.03634394**. The material Cu $q$ scan lacks core-force differences, so its vibronic weight is null. Full B equals exchange-only B, and phonon-only B equals A. On that fixture both B and the independently calibrated C increase the positive continuum area residual. [SCO inputs](../benchmarks/results/abinitio_srcuo2_phy_summary.json) · [S4 ablations](../benchmarks/results/s4_microscopic_rixs_benchmark.json)
- **Ordered SLCO and La3Ni2O7.** Local CT calculations use the 44-Wannier SLCO field at $x_{\rm La}=0.25$, $U=9.785634$ eV, and the 10-Wannier La3Ni2O7 field at $U=9.4721$ eV. On the 10 meV grid the maxima in the $dd$/CT window are **0.82 eV** and **1.63 eV**, respectively. SLCO's FM seed converged to a nonmagnetic state. The nominal $x=0.10$ average structural preset describes a different composition. La3Ni2O7 has an FM–bilayer-AFM energy difference of **−241.5781 meV** at $U=4$ eV and unresolved magnetic energies at high $U$. Both spin comparisons are `not_evaluated`. RESPACK / `qe-crpa`, TB2J and phonopy were unavailable on the #11 `phy-gpus` host. The archived QE inputs supply total-energy exchange and vibrational frequencies, with no independently screened multipoles or Cu $q$-resolved core-excitation couplings. [#11 archive and tool status](../benchmarks/results/abinitio_s2_closure_summary.json) · [local controls](../benchmarks/results/s4_microscopic_rixs_benchmark.json)
- **Electronic and magnetic coverage.** Finite clusters cover the local hybridized $dd$/CT sector. `extended_nonlocal_ct`, `interacting_electron_hole` and `retarded_screening` remain missing. Explicit intersite ligand configurations and finite Schur baths have partial coverage only when present in the configured solver. The ladder truncates longitudinal dipole pairs, rank-one three-magnon weight and mixed spin–phonon final states. [Channel coverage](../src/mattercu/rixs/forward.py) · [channel and instrument tests](../tests/test_s4_predictor_and_instrument.py)
- **Historical evidence.** The Issue #8 SCO **`0.211057 -> 0.005039`** metric is recovery of an injected synthetic DHO by a target-fitted DHO. That comparison is **in-sample**. The historical **86.71 meV** private cross-material transfer MAE remains independently unverified in the public repo. No authorized external manifest was available for S4, so its private evaluation is `not_evaluated`. [Issue #8 synthetic archive](../benchmarks/results/issue8_cu_l3_qscan_benchmark.json) · [historical report](#issue6-issue8) · [S4 evidence status](../benchmarks/results/s4_microscopic_rixs_benchmark.json)

**Test verification.** The full single-threaded suite finished with **250 passed, 5 skipped, 0 failed** in 148.88 s. Three skips require JAX and two require external `edrixs`. The four warnings concern the deprecated `nickelsim` compatibility API. Regenerating the S4 archive produced a byte-identical JSON file. [Frozen CLI and archive tests](../tests/test_s4_frozen_benchmark.py) · [S4 results](../benchmarks/results/s4_microscopic_rixs_benchmark.json)

---

<a id="s6-hpc-scaling"></a>

## 25. Wave 2 S6 HPC scaling, resident GPU Krylov, distributed strong/weak scaling & surrogate release (Issue #15)

On `phy-gpus` node `c1`, one-thread NumPy finished both small-cluster predictions faster than any tested A800 configuration. On the larger fixed-size `v28h7` problem, two A800s reduced the warm CuPy FP64 spectrum time from **26.13019 to 5.94777 s**. Both spectra were `unconverged` at the frozen Krylov cap. The archive records source-file SHA-256 digests, the code and harness fingerprints, seed **1506**, and the median and interquartile range of five warm repetitions. [S6 benchmark archive](../benchmarks/results/s6_hpc_scaling_summary.json) · [benchmark harness](../benchmarks/run_s6_hpc_scaling.py)

### 25.1 Hardware and small-cluster crossover

The dual-socket `c1` host had 256 logical CPUs, 512000 MiB RAM and four NVIDIA A800-SXM4-80GB GPUs with 81920 MiB HBM2e each (CC 8.0). GPU0–GPU1 reported NV4 and the other pairs NV2. The two-device probe measured **46.936 GB/s** from GPU0 to GPU1. The separate `a6` probe used two NVIDIA RTX A6000s with 49140 MiB GDDR6 each (CC 8.6, NV4). Both hosts used driver 565.57.01. The FP64:FP32 throughput ratios within the two hosts were approximately **1:1.02** and **1:47**, respectively. [Hardware inventories and GEMM probes](../benchmarks/results/s6_hpc_scaling_summary.json)

| Host | 4096 × 4096 FP64 GEMM (ms) | FP64 (TFLOPS) | FP32 GEMM (ms) | FP32 (TFLOPS) |
| --- | ---: | ---: | ---: | ---: |
| c1, A800 | 8.26 | 16.640 | 8.12 | 16.928 |
| a6, RTX A6000 | 251.18 | 0.547 | 5.35 | 25.697 |

The crossover measures the complete predictor at 20 K. The headings give the initial and intermediate sector dimensions. All reported speedups use measurements from the same host. The eight-core arm64 macOS baseline has its own code fingerprint and supplies an independent timing reference. [Crossover records](../benchmarks/results/s6_hpc_scaling_summary.json) · [resident predictor tests](../tests/test_s6_resident_fock.py)

| Host | Requested execution | Atomic 3d8, 45 × 60 (s) | NiO6 3d8 CT, 190 × 120 (s) |
| --- | --- | ---: | ---: |
| c1 | NumPy, one thread | **0.233898** | **0.903255** |
| c1 | Numba, one thread | 0.360410 | 1.505947 |
| c1 | Numba, 16 threads | 0.636934 | 3.058307 |
| c1 | One A800, CuPy FP64 | 2.383144 | 7.975439 |
| c1 | One A800, CuPy mixed, NumPy FP64 fallback | 0.975187 | 3.387721 |
| c1 | One A800, Torch FP64 | 2.757427 | 7.740323 |
| local macOS | NumPy, one thread | 0.108976 | 0.649289 |

The two strict CuPy predictor times give CPU-to-GPU speedups of **0.09815×** and **0.11325×**. Both mixed predictors exceeded the `1e-8` shifted-residual gate and returned strict CPU results. The archive distinguishes the predictor's parity and fallback times from those of the standalone cluster scan. [Crossover precision profiles](../benchmarks/results/s6_hpc_scaling_summary.json)

### 25.2 Resident Krylov and strong scaling

The resident solver retains the Lanczos vectors on the execution device. Its tests exercise the inner recurrence with host transfers disabled and check XAS and analyser-resolved RIXS against dense ED. The scaling harness times one initial-sector matvec, an eight-step Lanczos block, and the ground-state solve plus spectrum separately. It measures the change from 32 to 64 spectrum steps against a `1e-6` tolerance. The two-GPU runs partition rows across one `c1` node and use NCCL over NVLink. [Resident Krylov](../src/mattercu/backends/fock/krylov.py) · [distributed operator](../src/mattercu/backends/fock/distributed.py) · [distributed tests](../tests/test_s6_distributed_and_precision.py)

| Strong case (initial × intermediate) | One A800 CuPy FP64 (s) | Two, halo (s) | Two, allgather (s) | Halo time ratio | Two-GPU halo spectrum change |
| --- | ---: | ---: | ---: | ---: | ---: |
| v24h6 (134,596 × 255,024) | 6.91967 | 2.36634 | 2.36245 | 2.92× | 1.10836 |
| v28h7 (1,184,040 × 2,260,440) | 26.13019 | 5.94777 | 6.04176 | 4.39× | 0.87537 |
| v32h8 (10,518,300 × 20,195,136) | preflight only | 46.11428 | unmeasured | — | 1.28266 |

All three strong spectra have **`status="unconverged"`**. Their two-GPU halo ground-state residuals were `8.983632538299405e-12`, `4.892140993385166e-12` and `2.280793191889749e-7`, respectively. The shifted residuals also exceeded `1e-8` in all three cases. The one-A800 `v32h8` preflight admitted an estimated 58,223,590,674 device bytes under a 63,917,441,024-byte budget. Its largest individual allocation was host CSR construction at 46,144,867,584 bytes. Only the two-GPU run measured a spectrum time. [Strong spectra, residuals and preflight](../benchmarks/results/s6_hpc_scaling_summary.json)

- **CPU anchors.** On `c1`, the 134,596-state S1 Hubbard ring took **17.36652 s** for a NumPy matvec plus `eigsh(k=1, tol=1e-6)`, with eigen-residual `8.821010218795664e-7`. The 16-thread Numba `v24h6` scan took **126.40343 s**. The one-thread NumPy `v24h6` run was cancelled after more than eight minutes without a completed baseline. The `v28h7` CPU Numba baseline was also cancelled to avoid occupying the GPU allocation for a projected CPU loop of over an hour. [CPU records and cancellations](../benchmarks/results/s6_hpc_scaling_summary.json)
- **Torch and mixed precision.** Torch FP64 took **6.65739 s** on one A800 for `v24h6` and **12.89039 / 3.84476 s** on one / two A800s for `v28h7`. CuPy mixed failed the `1e-10` eigen-residual gate at `1.47812e-9` for one-GPU `v24h6` and at `2.97151e-10 / 2.94769e-10` for one / two GPUs on `v28h7`. All three returned `effective_precision="fp64"`. For `v28h7` the cumulative parity times were **163.52 / 41.90 s**, including **156.28 / 35.66 s** spent on replays that supplied fallback results. The warm mixed-request medians including verification were **45.60215 / 10.96255 s**. [Precision checks and timings](../benchmarks/results/s6_hpc_scaling_summary.json) · [parity gates](../src/mattercu/backends/fock/precision.py)
- **Timing interpretation.** The table divides one-GPU time by two-GPU time for the fixed-cap spectrum. The harness leaves the convergence-qualified `strong_speedup` null. For `v28h7`, the isolated matvec improved **1.035×**, the fixed Krylov block **2.808×**, and cumulative reorthogonalization time fell from **73.44 to 21.84 s**. Row partitioning halves each GPU's vector working set. The timings are consistent with improved residency during orthogonalization. The campaign did not measure cache hits. [Matvec, Krylov and reorthogonalization profiles](../benchmarks/results/s6_hpc_scaling_summary.json)

### 25.3 Weak scaling and transport traffic

The weak fixtures use three core orbitals on one A800 and six on two A800s. This doubles both sector dimensions and keeps the rows per rank fixed. Each pair below gives the one-GPU and two-GPU halo warm medians for CuPy FP64. All measured weak runs, including the two allgather controls, have **`status="ok"`**. [Weak timings, residuals and per-device VRAM](../benchmarks/results/s6_hpc_scaling_summary.json)

| Weak case | States per sector, one → two GPUs | Matvec (ms) | Fixed Krylov (ms) | Full spectrum (s) | Two-GPU halo spectrum change |
| --- | ---: | ---: | ---: | ---: | ---: |
| v20h6 | 116,280 → 232,560 | 1.8414 → 1.2591 | 63.3992 → 20.5709 | 6.74197 → 2.72751 | 1.50932e-14 |
| v24h7 | 1,038,312 → 2,076,624 | 1.9548 → 5.7112 | 73.9961 → 59.1820 | 19.85095 → 10.23696 | 1.48236e-14 |
| v26h8 | 4,686,825 → 9,373,650 | 3.1891 → 23.5999 | 172.7958 → 232.4037 | 68.83299 → 46.79752 | 1.45541e-14 |

On the `v26h8` challenge the matvec time ratio was **0.13513×**, while the full-spectrum weak efficiency ($T_1/T_2$) was **1.47087**. Peak allocator VRAM was 16,673,187,840 bytes on one GPU and 17,116,535,808 / 17,099,627,008 bytes across the two ranks. The table below gives cumulative profiled exchange bytes. The paired controls measured both transports on the same case. [Traffic and memory profiles](../benchmarks/results/s6_hpc_scaling_summary.json)

| Two-A800 CuPy FP64 case | Halo (bytes) | Allgather (bytes) |
| --- | ---: | ---: |
| Strong v24h6 | 7,162,262,976 | 11,973,206,784 |
| Strong v28h7 | 62,417,426,304 | 105,504,422,400 |
| Strong v32h8 | 582,039,219,552 | unmeasured |
| Weak v20h6 | 12,353,587,200 | 18,530,380,800 |
| Weak v24h7 | 101,671,511,040 | 152,507,266,560 |
| Weak v26h8 | 497,928,288,000 | unmeasured |

### 25.4 Recovery, runtime portability and surrogate release

- **MPI and Slurm.** Four CPU MPI ranks on `c1` recovered the four-task prefix in **5.788322202861309 s** cold-or-resumed wall time. Warm checkpoint recovery took **0.0033088959753513336 s** (median). The generated `a6` array script passed all four element-selection checks. The live CuPy FP64 array `493641_[0-3]` ran on **`c1`** with `--array=0-3%2`. Slurm accounting recorded four `0:0` exits. The four snapshots recovered prefixes 1, 2, 3 and 4. Element 3 published the complete epoch and measured a **0.00681905634701252 s** checkpoint-resume median. [Orchestration records](../benchmarks/results/s6_hpc_scaling_summary.json) · [recovery and archive tests](../tests/test_s6_recovery.py)
- **CUDA and MPI portability.** PyTorch `2.6.0+cu124` cuSPARSE CSR multiplication silently returned incorrect columns for strided multi-vector right-hand sides. Calling `.contiguous()` before `@` reduced the observed error from **5.555 to 4.44e-16**. The CuPy peer probe calls `deviceEnablePeerAccess(peerDevice)` with one positional argument. Conda-forge OpenMPI aborted in `mca_btl_smcuda_add_procs` with the system launcher or an empty `CUDA_VISIBLE_DEVICES`. The successful four-rank run used `/home/user/hnhuang/.conda/envs/mattercu_abinitio/bin/mpirun` with `OMPI_MCA_btl=self,vader,tcp`. [Distributed CSR multiply](../src/mattercu/backends/fock/distributed.py) · [peer probe](../benchmarks/run_s6_hpc_scaling.py) · [runtime evidence](../benchmarks/results/s6_hpc_scaling_summary.json)
- **Surrogate release.** Synthetic fixtures exercise checksummed native-solver evidence for the model, inputs, material, domain and observable. The tests detect overlap between training, acquisition, tuning, calibration and holdout coordinates. They freeze acquisition before checking simultaneous whole-spectrum coverage and exercise both undercoverage and out-of-domain routing to a matching validated native solver. The fallback preserves the physical, numerical and detector error budgets. Material-level surrogate validation remains unevaluated in this campaign. [Release tests](../tests/test_s6_surrogate_release.py) · [multi-fidelity emulator](../src/mattercu/emulator/multi_fidelity.py)
- **Coverage.** The live evidence covers single-node two-GPU NVLink and single-node four-rank MPI fan-out. Multi-node RDMA/RoCE scaling remains unevaluated. CUHK CHPC requires interactive Duo 2FA. JAX was absent on both `phy-gpus` and local macOS. [Negative results and coverage gaps](../benchmarks/results/s6_hpc_scaling_summary.json)

**Test verification.** On two A800s, Slurm job `493583` ran the resident, distributed/precision, dispatch and Issue #7 architecture tests with **56 passed, 11 skipped, 0 failed in 134.34 s**. The skips reflect missing `numba`, `jax`, `mpi4py` and `pyyaml` in `astroai_env`. [Live GPU test record](../benchmarks/results/s6_hpc_scaling_summary.json) · [architecture boundaries](../tests/test_issue7_architecture_boundaries.py)

**Local verification.** The full single-threaded macOS run recorded in the archive finished with **308 passed, 27 skipped, 0 failed** and **4 warnings** in **152.52 s**. The skips required Torch (12), JAX (7), CuPy (5), external `edrixs` (2) or `mpi4py` (1). The warnings concern the deprecated `nickelsim` package and CLI. [Local pytest record](../benchmarks/results/s6_hpc_scaling_summary.json) · [Archive integrity tests](../tests/test_s6_recovery.py)
