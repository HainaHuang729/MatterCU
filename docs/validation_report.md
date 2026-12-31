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
- **Interface & parser bugs caught on live CHPC outputs**: per-site AFM species/Hubbard expansion and `forces_ry_bohr` parsing in [`qe.py`](../src/mattercu/electronic/qe.py); `exclude_bands`/`num_iter`/`dis_num_iter` in [`wannier90.py`](../src/mattercu/electronic/wannier90.py); `POSCAR` alignment + dual-spin Wannier90/TB2J staging in [`workflow.py`](../src/mattercu/electronic/workflow.py); `TB2J 0.9.22` vector-column parser in [`tb2j.py`](../src/mattercu/electronic/tb2j.py); and `edrixs 0.3.0` driver API + core-hole resonance alignment + polarization averaging in [`edrixs_interface.py`](../src/mattercu/rixs/edrixs_interface.py).
- **Numerical diagnostic**: `Ni.pbe-spn-kjpaw` exhibited a PAW one-center charge-ringing artifact (`negative rho` up to `0.22` at `60/480 Ry` and `0.099` at `80/800 Ry`) upon inversion-symmetry breaking in the `2x2x1` supercell; switching `Ni` to `Ni.pbe-spn-rrkjus` removed the artifact cleanly.
- **Physical caveats**: $4f$ electrons are treated in the Nd pseudopotential core; `E_FM < E_AFM` by `-52.43 meV` at `U = 5.0 eV` due to metallic Nd-$5d$ hybridization (and TB2J Green's function linear response gives antiferromagnetic `J1 = +44.67 meV` around the self-consistent AFM state); Phonopy displacements used the unrelaxed experimental $P4/mmm$ lattice; and as throughout NickelSim, no $T_c$ prediction is claimed from spin-wave or cluster models.

---

## 13. Unified A/B/C RIXS Prediction Platform & Live EDRIXS `3d^8` Parity (Issue #2)

The unified A/B/C RIXS prediction platform (`ab_initio`, `literature_constrained`, and `sample_constrained`) was implemented on top of NickelSim's existing Kramers–Heisenberg, LSWT, Phonopy, Electronic, and Uncertainty modules (audited in [`docs/rixs_prediction_audit.md`](rixs_prediction_audit.md)):

- **Mode & Provenance Enforcement ([`prediction_config.py`](../src/mattercu/contracts/prediction_config.py))**: Enforces mode-specific origins (`ab_initio_dft`, `ab_initio_crpa`, `ab_initio_lr`, `atomic_hartree_fock`, `literature_*`, `sample_*`, `target_spectrum_fit`), forbids target XAS edge alignment or empirical spectrum fitting in Mode A (`blind_prediction`), enforces DOI provenance in Mode B, and automatically marks target-fitted runs as `reproduction_or_calibration`.
- **Ab-Initio Parameter Assembly ([`abinitio_params.py`](../src/mattercu/electronic/abinitio_params.py))**: Adds theoretical Cowan/HF core-level reference tables (`Ni_L3`, `Ni_L2`, `Cu_L3`), QE `hp.x` DFPT $U/J$ I/O, `cRPA` parser with explicit double-counting (`FLL`/`AMF`), `Ni:d + O:p` Wannier downfolding, SHA-256 `AbInitioCacheManifest`, and strict `MissingMicroscopicParameterError` refusal unless `dry_run=True` (tagged `synthetic`).
- **Slater–Condon & Ligand-Hole Cluster Multiplet Solver ([`cluster_multiplet.py`](../src/mattercu/quantum/cluster_multiplet.py))**:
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

Implemented in [`joint_inversion.py`](../src/mattercu/inference/joint_inversion.py), tested in [`tests/test_issue3_m5_joint_inversion.py`](../tests/test_issue3_m5_joint_inversion.py), and archived via [`benchmarks/run_issue3_m5_joint_inversion_benchmark.py`](../benchmarks/run_issue3_m5_joint_inversion_benchmark.py) ([JSON archive](../benchmarks/results/issue3_m5_joint_inversion_benchmark.json) · [Figure 15](../benchmarks/results/fig15_issue3_m5_joint_inversion.png)):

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

### 18.3 Cross-observable blind prediction (anti-leakage enforced, `seed=42`)
- **Transfer A (XPS + Raman $B_{1g}$ + XAS XLD $\to$ Blind INS & Blind RIXS)**: without touching target INS or RIXS (all sensitivities linearized strictly around the prior), blind INS $Q=(0.5,0,0)$ peak error dropped from `22.46 meV` to **`0.00 meV`** (`RMSE 0.01521 -> 0.00049`) and blind RIXS $dd$ spectral RMSE dropped from `1.5119` to **`0.7787`** (blind RIXS $dd$ peak error remained `60.0 meV` on the coarse energy grid).
- **Transfer B (INS + exact 3-axis isotropic XAS + XRD $\to$ Blind Raman $B_{1g}$ & Blind XPS)**: blind Raman $B_{1g}$ peak error dropped from `32.67 meV` to **`2.04 meV`** (`RMSE 0.00843 -> 0.00067`) and blind XPS $2p$ RMSE dropped from `0.01670` to **`0.00388`**.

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

---

<a id="s7-correlated-dmft-arpes"></a>

## 26. Wave 2 S7 correlated-electron extension: DMFT, spectral functions, ARPES & dynamical screening (Issue #16)

At 290 K, the five-bath-site Bethe calculation gives a Fermi-level spectral weight $A(0)$ of **0.560796 eV$^{-1}$** at $U/D=2$ and **0.005902 eV$^{-1}$** at $U/D=3$. The archive also contains the material DOS, momentum-resolved spectra and both forward-mode ARPES intensity maps on their energy and momentum grids. Seed 1607, the input and implementation SHA-256 digests, the numerical-library versions and 12-significant-digit serialization identify the calculation. Two original single-threaded invocations took **30.198 s** and **30.547 s** and produced identical bytes, SHA-256 `c30b10e4f7e57503aca95fad94ab28c8f03142d73a28e33bb7d953c349ac6b1a`. A replay with the S8 registry reproduced the scientific payload and updated the registry fingerprint. The current archive has SHA-256 `2d3bc0e38f600cdf3c251263b11c5f5e8471a18f320f0956046c4cb115802877`. [S7 archive](../benchmarks/results/s7_correlated_dmft_arpes_summary.json) · [benchmark driver](../benchmarks/run_s7_correlated_benchmark.py)

### 26.1 Exact limits, double counting & Bethe DMFT cross-validation (ED vs IPT)

The $U=0$ Anderson reference is the analytic star resolvent with three bath poles. The Hubbard-I atomic reference uses the thermal probabilities of the four charge and spin states. Each error below is the maximum absolute deviation on the indicated grid. $G$ is in eV$^{-1}$ and $\Sigma$ is in eV. [Exact-limit inputs and diagnostics](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| Control | $G$ error, Matsubara / real | $\Sigma$ error, Matsubara / real | Independent observable |
| --- | ---: | ---: | --- |
| Free Anderson, $\beta=14$ eV$^{-1}$ | 1.30e−15 / 9.21e−15 | 0 / 0 | Zeroth moment 1.000000. Direct Dyson subtraction gives at most 2.14e−14 eV. |
| Hubbard atom, $U=2.4$, $\mu=1.2$ eV | 5.55e−17 / 1.74e−14 | 2.22e−16 / 9.57e−15 | $n=1$, $(c_0,c_1,c_2)=(1,0,1.44)$ |
| Hubbard atom, $U=2.4$, $\mu=0.32$ eV | 2.78e−17 / 2.95e−14 | 4.44e−16 / 5.69e−14 | $n=0.84838890$, moments $(1,0.69806668,1.89419736)$ |
| Kanamori atom, $U=4$, $J=0.6$, $U'=2.8$ eV | — | — | Two-electron levels 2.2 (×3), 3.4 (×2), 4.6 (×1) eV, maximum error 4.44e−16 eV. Weights $(1,1)$, $n=1.17384652$, partition-function count error 0. |

Both interacting atomic checks use $\beta=3.2$ eV$^{-1}$. The two-orbital Hamiltonian includes the density terms, spin exchange and pair hopping. The minimum causality eigenvalue was zero in both the free and Kanamori retarded checks. Their minimum spectral eigenvalues were $6.50\times10^{-4}$ and $1.21\times10^{-4}$ eV$^{-1}$. The free finite-window integral was 0.991409. The Kanamori integral was 0.996277 per orbital over $[-14,14]$ eV, or 0.9999999964 with the estimated wings. The exact unit weights in the table come from the zeroth moment. [Green-function sum rules](../src/mattercu/contracts/correlated.py) · [ED oracles](../tests/test_s7_contracts_and_dmft.py)

The double-counting check uses $U=4$, $J=0.6$ eV and spin-summed nominal charge **per Ni**. The $e_g$ projection assigns six electrons to $t_{2g}$. All five potentials agree with independent paramagnetic formulas within $3.56\times10^{-15}$ eV. [Double-counting records](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| Material and shell | $n$ | FLL (eV) | AMF (eV) | Held (eV) | nominal (eV) | exact_zero (eV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NdNiO2, five $d$ orbitals | 9 | 31.6 | 30.24 | 22.666667 | 31.6 | 0 |
| NdNiO2, $e_g$ | 3 | 9.4 | 8.55 | 7.5 | 9.4 | 0 |
| La3Ni2O7, five $d$ orbitals | 7.5 | 26.05 | 25.2 | 18.666667 | 26.05 | 0 |
| La3Ni2O7, $e_g$ | 1.5 | 3.85 | 4.275 | 3 | 3.85 | 0 |

**Half-filled Bethe band.** Each row uses $D=1$ eV, 128 positive Matsubara frequencies and a $10^{-6}$ eV self-consistency tolerance. ED uses three or five discrete bath sites. The independent second-order IPT solver uses the continuous Weiss field. The Weiss column gives the final unmixed hybridization change. The bath column gives the frequency-weighted ED projection residual. $Z=[1-\mathrm{Im}\,\Sigma(i\omega_0)/\omega_0]^{-1}$, and $d=\langle n_\uparrow n_\downarrow\rangle$. The real-axis columns use the per-spin ED lattice DOS, $\eta=0.025$ eV and 0.02 eV spacing. $W$ is the integral from −0.1 to +0.1 eV. The gap is the connected interval around zero below 2% of the maximum DOS, using linear interpolation at each crossing. [Bethe and IPT implementations](../src/mattercu/correlated/dmft.py) · [archived scan](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| $U/D$ | Solver, bath sites | Iter. | Weiss (eV) | Bath (eV) | $Z$ | $d$ | $A(0)$ (eV$^{-1}$) | $W$ | Gap (eV) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | ED, 3 | 1 | 0 | 5.50e-3 | 1.000000 | 0.250000 | 0.620903 | 0.123964 | 0.000 |
| 0 | ED, 5 | 1 | 0 | 9.25e-5 | 1.000000 | 0.250000 | 0.620903 | 0.123964 | 0.000 |
| 0 | IPT | 1 | 0 | — | 1.000000 | 0.250000 | — | — | — |
| 1 | ED, 3 | 5 | 7.65e-7 | 6.20e-3 | 0.725696 | 0.164649 | 0.614342 | 0.121999 | 0.000 |
| 1 | ED, 5 | 5 | 8.08e-7 | 2.59e-4 | 0.725684 | 0.165655 | 0.614154 | 0.121927 | 0.000 |
| 1 | IPT | 5 | 6.56e-7 | — | 0.739671 | 0.166671 | — | — | — |
| 2 | ED, 3 | 14 | 7.92e-7 | 8.17e-3 | 0.253035 | 0.076764 | 0.561840 | 0.108346 | 0.000 |
| 2 | ED, 5 | 14 | 9.09e-7 | 2.87e-4 | 0.252943 | 0.078934 | 0.560796 | 0.105845 | 0.000 |
| 2 | IPT | 11 | 5.50e-7 | — | 0.340905 | 0.089415 | — | — | — |
| 3 | ED, 3 | 17 | 9.78e-7 | 1.28e-3 | 0.004431 | 0.015357 | 0.008095 | 0.001283 | 0.881 |
| 3 | ED, 5 | 18 | 4.14e-7 | 5.15e-5 | 0.004405 | 0.015426 | 0.005902 | 0.001171 | 0.730 |
| 3 | IPT | 32 | 4.88e-7 | — | 0.004513 | 0.016036 | — | — | — |
| 4 | ED, 3 | 11 | 2.13e-7 | 4.01e-4 | 0.001924 | 0.008225 | 0.002679 | 0.000510 | 1.957 |
| 4 | ED, 5 | 11 | 2.15e-7 | 7.54e-6 | 0.001921 | 0.008234 | 0.002491 | 0.000500 | 1.811 |
| 4 | IPT | 13 | 3.21e-7 | — | 0.001928 | 0.008357 | — | — | — |

All 15 half-filled runs converged. At $U/D=2$, increasing the bath from three to five sites changes $Z$ by 0.000091, while the difference between five-site ED and IPT is 0.087961. Both ED bath sizes first resolve a gap at $U/D=3$ on this scan. Their 0.151 eV difference in gap width there measures sensitivity to the finite bath at the stated broadening and threshold. IPT supplies Matsubara observables only. [Bethe scan and gap definition](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

**Hole doping.** At $U=2$ eV with five bath sites, chemical-potential bisection gave $\mu=0.517239338$ eV and lattice $n=0.850000089644$, an error of $8.96\times10^{-8}$. After 46 iterations the Weiss and bath residuals were $9.55\times10^{-8}$ and $3.33\times10^{-4}$ eV. The impurity gave $n=0.849991066$, $d=0.0427750$ and $Z=0.375956$. Re-evaluating the same thermal state, bath and $\mu$ on 1,024 frequencies instead of 256 gave $n=0.850005641556$ using the analytic first-moment tail. Truncating this run at one iteration gave **`converged=false`**, a 0.103049 eV Weiss residual and occupancy error 0.095862. [Density refinement and truncated control](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

### 26.2 Analytic continuation (Padé vs regularized Tikhonov/MEM) under noise

The reference is the directly evaluated thermal ED spectrum of a $U=2$ eV Anderson impurity with three bath poles, $\mu=0.94$ eV and $\beta=24$ eV$^{-1}$. Its largest peak is at **−1.325 eV** and its integral over $[-3,3]$ eV is **0.987492** at $\eta=0.05$ eV. Both methods receive the same 40 complex Matsubara data points. One fixed Gaussian realization is scaled by $\sigma$, the standard deviation of each real and imaginary component. Every inference carries `epistemic_status="ill_posed_inference"`. [Exact, inferred and uncertainty spectra](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| $\sigma$ | Method | Finite-window weight | Dominant peak error (eV) | $L_2$ | Pointwise RMSE | Pointwise MAE | Matsubara RMS | Mean $\sigma_A$ |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Padé | 0.994560 | 1.300 | 0.329060 | 0.134059 | 0.082080 | 0.021033 | 0 |
| 0 | Tikhonov/MEM | 0.987521 | 0.000 | 0.223596 | 0.091093 | 0.052936 | 0.021175 | 1.138e-17 |
| 1e-4 | Padé | 0.989318 | 1.300 | 0.364833 | 0.148633 | 0.092126 | 0.022248 | 2.352e-2 |
| 1e-4 | Tikhonov/MEM | 0.987650 | 1.300 | 0.336207 | 0.136971 | 0.083698 | 0.021522 | 5.128e-3 |
| 1e-3 | Padé | 0.887828 | 1.250 | 0.442455 | 0.180270 | 0.109275 | 0.053490 | 0 |
| 1e-3 | Tikhonov/MEM | 0.988223 | 1.325 | 0.384332 | 0.156577 | 0.095369 | 0.020483 | 3.710e-3 |

$L_2$ integrates the squared spectral error over energy before taking the square root. The pointwise errors average over the 241 displayed energies. The Matsubara RMS reconstructs $G(i\omega_n)$ from that broadened finite-window spectrum and compares it with the supplied noisy input. The last column averages the conditional pointwise standard deviation in eV$^{-1}$. [Continuation and quadrature conventions](../src/mattercu/correlated/analytic_continuation.py)

The Vidberg–Serene ensemble tries orders 8, 12, 16, 24 and 32. Only order 8 survived causality screening at zero noise and at $10^{-3}$. The zero spread in those two rows reflects a single retained curve. At $10^{-4}$ every order violated causality and the solver projected the spectra onto nonnegative weight. At $10^{-3}$ Padé lost 0.099664 of the finite-window ED weight. Positive first-derivative Tikhonov inversion retained that weight to within 0.000731, but misplaced the dominant peak by 1.325 eV. Its eight-draw parametric bootstrap is conditional on the selected regularization. The discrepancy criterion was met at both nonzero noise levels. At zero noise the solver exhausted its regularization grid with pre-broadening fit RMS $1.57\times10^{-9}$ eV$^{-1}$. [Order rejection, regularization and bootstrap diagnostics](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

### 26.3 Material $e_g$ DMFT, $A(\mathbf{k},\omega)$ & ARPES forward modeling (NdNiO2 & La3Ni2O7 bilayer)

**NdNiO2.** The supplied five-Wannier model orders the orbitals as $d_{z^2},d_{xz},d_{yz},d_{x^2-y^2},d_{xy}$. DMFT embeds its two-orbital self-energy at indices **(0, 3)** before inverting the five-band Bloch Hamiltonian. The other three orbitals contribute to the path trace. The $6\times6\times1$ mesh, two private bath poles per active orbital, static Kanamori $U=2$, $J=0.3$ eV and nominal double counting $V_{DC}=4.7$ eV define this control. The lattice target is three active electrons. The converged $\mu$ is −1.298853 eV. [Wannier90 input](../data/electronic/ndnio2_wannier90_hr.dat) · [projection and private bath fit](../benchmarks/run_s7_correlated_benchmark.py)

**La3Ni2O7.** The 10-Wannier source gives $t_\perp(d_{z^2})=-0.58724$ eV and $t_\parallel(d_{x^2-y^2})=-0.44320$ eV. One $d_{z^2}$ orbital per layer forms the correlated dimer. Its square-lattice dispersion uses the archived in-plane $d_{x^2-y^2}$ magnitude as a proxy. The calculation uses zero onsite reference, an $8\times8\times1$ mesh, four shared bath poles, layer-local $U=1.6$ eV, $J=0$ and $\mu=0.8$ eV. It describes a half-filled reduced active space. A full 10-band cluster CT-HYB calculation is outside its scope. At X the even and odd layer spectra peak at −0.48 and +0.48 eV. Their **0.96 eV** splitting compares with $2|t_\perp|=1.17448$ eV in the bare band. [Bilayer hopping source](../benchmarks/results/abinitio_la3ni2o7_phy_summary.json) · [parity-resolved spectra](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

Both material runs used 290 K and 128 positive Matsubara frequencies. $n$ is the spin-summed lattice density and $d$ the impurity double occupancy. The last column integrates each active orbital's per-spin DOS over $[-5,5]$ eV with $\eta=0.08$ eV.

| Material and orbital order | Iter. | Weiss / bath residual (eV) | $n$ | $d$ | $Z$ | DOS weights |
| --- | ---: | ---: | --- | --- | --- | --- |
| NdNiO2, $d_{z^2},d_{x^2-y^2}$ | 58 | 8.51e−7 / 0.044011 | 1.999353, 1.000646 | 0.999635, 0.104977 | 0.959257, 0.393104 | 0.978272, 0.987460 |
| La3Ni2O7, layer 1, layer 2 | 13 | 7.84e−7 / 0.103148 | 1.000000, 1.000000 | 0.171539, 0.171539 | 0.725536, 0.725536 | 0.988909, 0.988909 |

The finite bath limits the material estimates. For NdNiO2 the impurity $d_{x^2-y^2}$ density was 0.986435. For the bilayer a two-pole control gave a bath residual of 0.367812 eV, $d=0.139238$ and $Z=0.720405$ per layer. Along $\Gamma$–X–M–$\Gamma$ the full-trace $A(\mathbf{k},0)$ at the three distinct vertices was **0.18464, 0.74796, 0.13761** for NdNiO2 and **0.03194, 0.17986, 0.03194** for the dimer, in eV$^{-1}$ per spin. [Bath controls, DOS and path grids](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

**ARPES.** With `matrix_elements=None`, the forward model emits `approximate_spectral_function_only` and preserves the warning that dipole matrix elements were omitted. The `with_dipole_matrix_elements` arm uses $|M_m(\mathbf{k})|^2$ with specified orbital amplitudes and sinusoidal modulation along the polarization direction. Both arms multiply by the 290 K Fermi function and convolve with Gaussian energy and path-momentum FWHM of 0.12 eV and 0.08 r.l.u. The ratio below divides the largest broadened intensity at $\omega\ge+0.5$ eV by the occupied-side maximum. [ARPES forward model](../src/mattercu/correlated/arpes.py) · [archived intensity maps and warning](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| Material | ARPES mode | Occupied area before / after resolution | Absolute area change | Above-$\mu$ ratio |
| --- | --- | ---: | ---: | ---: |
| NdNiO2 | `approximate_spectral_function_only` | 7.433687 / 7.433687 | 1.78e−15 | 1.15e−9 |
| NdNiO2 | `with_dipole_matrix_elements` | 2.224710 / 2.224710 | 8.88e−16 | 1.24e−9 |
| La3Ni2O7 | `approximate_spectral_function_only` | 1.687630 / 1.687630 | 4.44e−16 | 6.92e−9 |
| La3Ni2O7 | `with_dipole_matrix_elements` | 1.287393 / 1.287393 | 2.22e−16 | 5.98e−9 |

For both materials **`experimental_arpes_comparison = not_evaluated`**. The repository contains no raw public ARPES counts table against which to score these model intensities. [Material provenance and evaluation status](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

### 26.4 Dynamical screening $U(\omega)$, TRIQS/GW-BSE isolation & RIXS two-particle boundary

The retarded plasmon pole uses $U(0)=2.4$, $U_\infty=3.0$, $\Omega_p=1.5$ eV and $g^2=0.45$ eV$^2$. Its largest sampled $\mathrm{Im}\,U(\omega>0)$ was −0.000373 eV. Conjugating the same table changes the maximum to **+12.8554 eV** and the screening evaluator rejected it. The zero-temperature, half-filled Holstein–Hubbard atom has analytical $E_0=-1.2$ eV, coherent weight $Z_B=\exp(-g^2/\Omega_p^2)=0.8187307531$ and first satellites at $\pm2.7$ eV with weight 0.08187308 each. The cutoff includes oscillator occupations from zero through the listed maximum. [Screening and Lehmann implementation](../src/mattercu/correlated/screening.py) · [boson-cutoff archive](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| Maximum boson occupation | $E_0$ (eV) | Coherent weight | Error vs $Z_B$ | First satellites, removal / addition (eV) | First satellite weights | All satellite weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | −1.195570941 | 0.86873411 | 0.05000335 | −2.695571 / 3.536582 | 0.080207 / 0.044274 | 0.131266 |
| 4 | −1.199984460 | 0.82375718 | 0.00502643 | −2.699984 / 2.811797 | 0.081868 / 0.081050 | 0.176243 |
| 8 | −1.200000000 | 0.81873293 | 2.17e−6 | −2.700000 / 2.700143 | 0.081873 / 0.081886 | 0.181267 |
| Static $U(0)$ | −1.200000000 | 1 | — | — | — | 0 |
| Static $U_\infty$ | −1.500000000 | 1 | — | — | — | 0 |

The static atoms are centered at their respective half-filling chemical potentials. Their removal and addition lines are at $\pm1.2$ and $\pm1.5$ eV, respectively, each with weight 0.5. All three dynamical cutoffs have total Lehmann weight 1. The eight-boson ground state has probability $4.94\times10^{-11}$ in its highest oscillator state. [Dynamic and static references](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

**External solvers.** The local macOS interpreter reported `triqs`, `triqs_cthyb` and `triqs_dft_tools` as `unavailable`. The Slice 7C specification reports the same three statuses for `phy-gpus`. The sandbox denied access to the SSH control socket, so the archive labels the remote status as supplied evidence. Both the JSON and HDF5 CT-HYB bundles round-tripped the native ED fixture, including complex $G_0$, $\Delta$, $G$, $\Sigma$, basis, temperature and provenance, with zero numerical error. No CT-HYB Monte Carlo worker ran. [Out-of-process adapter](../src/mattercu/correlated/external_solvers.py) · [offline round trips and runtime provenance](../benchmarks/results/s7_correlated_dmft_arpes_summary.json)

| Platform doctor capability | Recorded status |
| --- | --- |
| `full_dmft_solver_internal` | `implemented_ed_ipt_and_external_bundle` |
| `band_structure_arpes_model` | `implemented_spectral_and_dipole_gated_arpes` |
| `dynamical_screening_rixs_vertex` | `research_exploratory_single_particle_only` |

The RIXS boundary rejected both `single_particle_A` and `bare_bubble_chi0` as Kramers–Heisenberg intensities. A dynamical L-edge response requires intermediate-state core-hole propagation and dipole vertices. The archive records **`two_particle_rixs_vertex="not_implemented_research_task"`**. GW quasiparticle shifts and bare-bubble responses retain distinct interface statuses, and the BSE guard rejected a request without a kernel and screening source. `gw_bse_status="external_interface_only_no_gw_bse_run"` and `tc_prediction_claim="none (exploratory single-particle/screening boundary only)"`. [Boundary assertions](../tests/test_s7_spectral_arpes_and_screening.py) · [capability registry](../src/mattercu/platform/registry.py)

### Local verification

Both Ruff checks passed. The full suite passed 357 tests, skipped 27 optional-backend cases and emitted four deprecation warnings for the legacy package and CLI. The commands ran from the repository root.

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/Users/amadeus/Documents/ChatGPT/工作/NickelSim/src .venv/bin/python benchmarks/run_s7_correlated_benchmark.py --output benchmarks/results/s7_correlated_dmft_arpes_summary.json
ruff check benchmarks/run_s7_correlated_benchmark.py tests/test_s7_spectral_arpes_and_screening.py
ruff format --check --line-length 110 benchmarks/run_s7_correlated_benchmark.py tests/test_s7_spectral_arpes_and_screening.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/Users/amadeus/Documents/ChatGPT/工作/NickelSim/src .venv/bin/python -m pytest -q
```

```text
...............s.......................ss............................... [ 18%]
..................................................................s..... [ 37%]
s....................................................................... [ 56%]
.................................................ssss..............ssss. [ 75%]
.ssss..ssss...ss...ssss................................................. [ 93%]
........................                                                 [100%]
=============================== warnings summary ===============================
tests/test_electronic_and_sensitivity.py:9
  /Users/amadeus/Documents/ChatGPT/工作/NickelSim/tests/test_electronic_and_sensitivity.py:9: DeprecationWarning: The 'nickelsim' package has been renamed to 'mattercu' (MatterCU). Please migrate imports from 'nickelsim' to 'mattercu'; the 'nickelsim' compatibility shim will be removed in v1.0.0.
    import nickelsim as ns

tests/test_issue4_platform_observables.py::test_plugin_registry_and_doctor_cli
  /Users/amadeus/Documents/ChatGPT/工作/NickelSim/tests/test_issue4_platform_observables.py:63: DeprecationWarning: The 'nickelsim' CLI is deprecated and will be removed in v1.0.0. Use 'mattercu' instead.
    rc = cli_main(["doctor", "--json"])

tests/test_scattering_and_api.py::test_cli_info_and_validate
  /Users/amadeus/Documents/ChatGPT/工作/NickelSim/tests/test_scattering_and_api.py:82: DeprecationWarning: The 'nickelsim' CLI is deprecated and will be removed in v1.0.0. Use 'mattercu' instead.
    assert main(["info"]) == 0

tests/test_scattering_and_api.py::test_cli_info_and_validate
  /Users/amadeus/Documents/ChatGPT/工作/NickelSim/tests/test_scattering_and_api.py:83: DeprecationWarning: The 'nickelsim' CLI is deprecated and will be removed in v1.0.0. Use 'mattercu' instead.
    assert main(["validate"]) == 0

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
=========================== short test summary info ============================
SKIPPED [1] tests/test_issue2_unified_rixs.py:338: Optional external `edrixs` package not installed
SKIPPED [1] tests/test_issue3_m3_ad_gpu.py:483: JAX optional on the CPU reference machine
SKIPPED [1] tests/test_issue3_m3_ad_gpu.py:520: JAX optional on the CPU reference machine
SKIPPED [1] tests/test_phase2_hpc.py:124: jax not installed
SKIPPED [1] tests/test_phase3_abinitio.py:396: Optional external `edrixs` package not installed
SKIPPED [3] tests/test_s6_distributed_and_precision.py:257: could not import 'torch': No module named 'torch'
SKIPPED [1] tests/test_s6_distributed_and_precision.py:251: could not import 'mpi4py.MPI': No module named 'mpi4py'
SKIPPED [9] tests/test_s6_resident_fock.py:37: could not import 'torch': No module named 'torch'
SKIPPED [5] tests/test_s6_resident_fock.py:43: could not import 'cupy': No module named 'cupy'
SKIPPED [4] tests/test_s6_resident_fock.py:51: could not import 'jax': No module named 'jax'
357 passed, 27 skipped, 4 warnings in 160.61s (0:02:40)
```

---

<a id="s8-materials-discovery"></a>

## 27. Wave 2 S8 computational materials discovery: ensembles, stability, cross-material OOD & constrained inverse design (Issue #17)

Increasing the basal repeat of a neutral oxygen vacancy in SrCuO2 raised its relaxed O-rich formation energy by **0.149246 eV** and changed the relaxed cell's absolute moment from **0.00 to 1.28 μB**. Across 36 oxide model structures, the grouped holdouts exposed large surrogate errors. Three rank-zero designs passed native recomputation. All three carry `theoretical_candidate`. The archive records `experimental_discovery_claim="none (theoretical candidates only)"`, `tc_prediction_claim="none"` and `full_convex_hull_stability="not_evaluated"`. [S8 archive](../benchmarks/results/s8_materials_discovery_summary.json) · [benchmark driver](../benchmarks/run_s8_discovery_benchmark.py)

### 27.1 Live SrCuO2 pressure series

Slurm job **493677** ran QE 7.6 `pw.x` on `phy-gpus` node `a6` for **01:06:32** with 32 CPU MPI ranks. The PBE+$U$ calculations used $U_{\mathrm{Cu}\,3d}=8.0$ eV and wavefunction/charge-density cutoffs of 50/400 Ry. The pressure series used a $\sqrt{2}\times\sqrt{2}\times1$ cell with eight atoms, two formula units and a $4\times4\times6$ k-grid. Pressures below are applied targets. $a$ is the basal supercell-vector length divided by $\sqrt{2}$. The embedded parsed QE summary preserves all 13 output SHA-256 digests and null fields. Its original file SHA-256 is `e849264021683f7ed2d04bf7f742183a600b2e12e9fa99ff63fa28a39ac9c67d`. [Live results and output fingerprints](../benchmarks/results/s8_materials_discovery_summary.json)

| $P$ (GPa), AFM seed | SCF / BFGS | QE $H$ (Ry/cell) | QE $V$ (Å³), change | $a$, $c$ (Å) | $c/a$ | $M_{\rm abs}$ (μB/cell) | BM3 $V$ (Å³) |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 0 | yes / yes | −1113.5501707877 | 109.829331, 0% | 3.985854, 3.456571 | 0.867210 | 1.44 | 109.829331 |
| 10 | yes / yes | −1113.0670561616 | 101.296112, −7.7695% | 3.908648, 3.315200 | 0.848170 | 1.45 | 103.514403 |
| 20, last ionic step | yes / **no** | unavailable | 95.280178, −13.2471% | 3.852129, 3.210487 | 0.833432 | 1.45 | 98.633858 |

At 10 GPa the basal axis contracted **1.9370%** and the $c$ axis **4.0899%**, a ratio of **2.11146**. The isotropic Birch–Murnaghan trial uses the relaxed zero-pressure volume, $B_0=150$ GPa and $B'_0=4$, and keeps $c/a=0.867210$. Its 10 GPa volume exceeds QE by 2.218291 Å³ (+2.1899% relative to QE). Evaluating $(E+PV)/2$ on the relaxed cells gives −7575.310950 and −7572.024396 eV/f.u. at 0 and 10 GPa. The signed BM-minus-QE enthalpy error at 10 GPa is **+37.6603 meV/f.u.**, including **+69.2274 meV/f.u.** from the $PV$ difference. All three geometries fall inside the policy's 15% volume and 12% relative $c/a$ limits. These limits govern use of a trial geometry. [Pressure policy](../src/mattercu/contracts/discovery.py) · [enthalpy evaluation](../src/mattercu/discovery/stability.py)

The 0 and 10 GPa AFM runs returned **139** in OpenMPI teardown after QE wrote `Begin final coordinates` and `Final enthalpy`. Both met the SCF and BFGS criteria. The 20 GPa AFM run reached the BFGS step cap at $E=-1113.48177432$ Ry and supplied no final enthalpy. All three unconstrained FM seeds exhausted 100 SCF steps, with last absolute moments 1.38, 1.43 and 1.35 μB at 0, 10 and 20 GPa. Only the two converged AFM cells enter the enthalpy evaluator. The FM–AFM splitting and magnetic ground state remain undetermined at every pressure. [Per-seed convergence and exclusions](../benchmarks/results/s8_materials_discovery_summary.json)

### 27.2 Neutral oxygen vacancy and finite-size sensitivity

For one removed oxygen, $E_f=(E_{\rm def}-E_{\rm bulk})\,13.605693122994+\mu_{\rm O}$ in eV when the cell energies are in Ry. The relaxed triplet molecule gave $E_{\rm O_2}=-83.03801483$ Ry and total magnetization $2.00$ μB. The O-rich reservoir is half this energy, −564.894874 eV/O. The illustrative O-poor endpoint subtracts **1.000 eV/O**. The physical oxygen-poor phase boundary remains uncomputed. Each row uses its own matched pristine cell. The signed relaxation energy is relaxed minus unrelaxed. [Formation-energy evaluator](../src/mattercu/discovery/stability.py) · [matched bulk, vacancy and reservoir energies](../benchmarks/results/s8_materials_discovery_summary.json)

| Supercell, bulk → defect atoms | k-grid | $E_f$ unrelaxed, rich / poor (eV) | $E_f$ relaxed, rich / poor (eV) | Relaxation (eV) | Absolute μB/cell, bulk → unrelaxed → relaxed |
| --- | --- | ---: | ---: | ---: | --- |
| 2×1×1, 8 → 7 | 3×6×6 | 2.206451 / 1.206451 | 1.761999 / 0.761999 | −0.444452 | 1.65 → **0.00 → 0.00** |
| 2×2×1, 16 → 15 | 3×3×6 | 2.282096 / 1.282096 | 1.911245 / 0.911245 | −0.370851 | 2.92 → 1.40 → **1.28** |

The larger cell raises $E_f$ by **0.075645 eV before relaxation** and **0.149246 eV after relaxation** at either reservoir endpoint. The broken two-Cu chain in 2×1×1 quenches even before relaxation. The larger cell retains a magnetic solution consistent with intact plaquettes. QE reports a cell-integrated absolute moment here. A two-point fit of the O-rich relaxed energies to $E_0+s/L_{ab}$, using shortest basal repeats of 3.927 and 7.854 Å, gives $s=-1.172176$ eV Å and $E_0=2.060490$ eV. Both cells have the same shortest three-dimensional image distance, $c=3.435$ Å. The magnetic solution also changes with cell size. A three-dimensional dilute limit remains unresolved pending **2×2×2 and 3×3×2** calculations. [Size series and fit scope](../benchmarks/results/s8_materials_discovery_summary.json) · [reference lattice](../data/structures/SrCuO2.cif)

### 27.3 Oxide ensembles, phase crossings and dynamical stability

The native model grid covers 0, 4 and 12 GPa at biaxial strains 0 and −1% for each explicit composition. The table reports means and population standard deviations across the grid. The magnon is the highest LSWT energy at $(1/2,0,0)$ in structural reciprocal coordinates. The $dd$ column is the strongest crossed-polarization local Kramers–Heisenberg transition above 0.15 eV with fewer than 0.5 ligand holes. The charge-transfer column gives the first excitation above that cutoff with at least 0.5 ligand holes. The two ordered SLCO cells contain one and three La atoms per four A sites. The 75%-La calculation transfers the 25%-La microscopic inputs. [Ensemble records and model provenance](../benchmarks/results/s8_materials_discovery_summary.json) · [native exchange and cluster models](../src/mattercu/discovery/_native.py)

| Material | Cells | Mean $J_1$ (meV) | Zone-boundary magnon, mean ± SD (meV) | Mean $dd$ / CT (eV) |
| --- | ---: | ---: | ---: | ---: |
| SrCuO2 | 6 | 204.847 | 409.694 ± 44.846 | 0.634 / 3.441 |
| SLCO, Sr3LaCu4O8 and SrLa3Cu4O8 | 12 | 91.123 | 182.246 ± 19.949 | 0.742 / 3.532 |
| La3Ni2O7 | 6 | 97.502 | 262.085 ± 26.785 | 1.456 / 5.289 |
| NdNiO2, metastable AFM reference | 6 | 52.502 | 105.004 ± 11.494 | 1.900 / 4.660 |
| α-Fe2O3, corundum spin model | 6 | 8.644 | 41.365 ± 3.722 | spin channels only |

In the neutral 2×2×1 SrCuO2 divacancy control, four symmetry orbits account for all 28 site pairs, with multiplicities 4, 16, 4 and 4. At 300 K the geometry-based energy proxy gives a configurational standard deviation of **3.550 meV**. Four seeded shear/displacement realizations per reference give RMS displacement magnitudes from 0.05288 to 0.05531 Å. The La3Ni2O7 20 GPa trial crosses the benchmark's declared 14 GPa structural boundary and the policy sets `requires_vc_relax=true`. This guard uses the reported pressure-induced Amam/Fmmm transition. Determining the competing-phase enthalpies remains a separate calculation. [Ensemble implementations](../src/mattercu/discovery/ensembles.py) · [La3Ni2O7 diffraction study](https://doi.org/10.1093/nsr/nwaf220)

| Archived S2 dynamical check | Optical modes assessed | Minimum optical (cm⁻¹) | Imaginary optical below −5 cm⁻¹ | Evidence level |
| --- | ---: | ---: | ---: | --- |
| SrCuO2, Γ DFPT | 9 | 145.50 | 0 | `phonon_verified_dynamic_only` |
| La3Ni2O7, Γ projected $c$-axis finite differences | 11 | 95.80 | 0 | `phonon_verified_dynamic_only` |

The evidence applies to the evaluated wavevector, displacement subspace and reference cell. Each deformed design still requires its own phonons and competing-phase energies. Both thermodynamic stability fields are null. [S2 signed mode frequencies](../benchmarks/results/abinitio_s2_closure_summary.json) · [mode classification](../src/mattercu/discovery/stability.py)

### 27.4 Grouped transfer, 95% coverage and native fallback

Each split fits independent Gaussian processes to microscopic descriptors of the training groups. Coverage counts the frozen holdout labels inside the pre-fallback mean ± 1.96 standard deviations. An OOD score above 2.5 routes the row to the native solver. The score is the larger of normalized Mahalanobis distance and the GP uncertainty ratio. A pre-fallback magnon error above 15 meV remains a recorded failure after recomputation. Some cells occur in more than one independently fitted split. [Grouped holdout implementation](../src/mattercu/discovery/cross_material.py) · [per-member predictions, intervals and errors](../benchmarks/results/s8_materials_discovery_summary.json)

| Held-out group | Train / held | Magnon MAE before / after (meV) | Empirical 95% coverage | OOD routed | Errors >15 meV | Largest pre-fallback error (meV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Family, α-Fe2O3 | 30 / 6 | 186.890 / 0 | 6/6 (100%) | 6 | 6 | 190.914 |
| Pressure regime, 12 GPa | 24 / 12 | 104.370 / 0 | 10/12 (83.3%) | 12 | 10 | 297.856 |
| Composition, SrLa3Cu4O8 | 30 / 6 | 180.261 / 0 | 2/6 (33.3%) | 6 | 6 | 212.436 |
| Structure type, I4/mmm | 30 / 6 | 100.830 / 0 | 6/6 (100%) | 6 | 6 | 134.613 |

All 30 routed predictions re-executed `LSWTSolver`. Each applicable Cu/Ni cell also re-executed `NiOClusterRIXSModel`. Zero post-fallback error measures agreement with frozen labels generated by those same native models. In the pressure split, neither of the two held-out chiral splittings fell inside its 95% interval (MAE 2.735 meV). In the I4/mmm split, none of six CT gaps were covered (MAE 0.889 eV). The guard tests raised `SplitLeakageError` for an overlapping group and for a renamed duplicate geometry. A target-contaminated holdout raised `ProvenanceViolationError`. [Negative controls and channel-level coverage](../benchmarks/results/s8_materials_discovery_summary.json)

### 27.5 Constrained inverse design and HPC replay

The active loop began with eight native calibration rows and screened 16 proposals. Two upper-confidence-bound acquisitions ($\kappa=2$) increased the calibration set to ten. Objectives maximize the magnon scale and minimize the $dd$ window miss, GP uncertainty and relative compute cost $(N_{\rm atoms}/4)^3$. The benchmark uses an illustrative 1.4–2.3 eV $dd$ window. A 100 meV discrepancy limit applies to either verified target, with $dd$ converted to meV. The local response Jacobian uses biaxial strain, $P/B_0$ and ligand mixing. Each retained front member had rank 3/3. [Constraints, identifiability and Pareto recomputation](../src/mattercu/discovery/inverse_design.py) · [objectives and acquisition history](../benchmarks/results/s8_materials_discovery_summary.json)

| Rank-zero theoretical candidate at 4 GPa | Biaxial strain | GP magnon, 95% interval (meV) | Native magnon (meV) | Native $dd$ / window miss (eV) | Jacobian condition |
| --- | ---: | ---: | ---: | ---: | ---: |
| La3Ni2O7 | 0 | 245.271 [122.042, 368.499] | 247.380 | 1.4073 / 0 | 11.546 |
| SLCO, Sr3LaCu4O8 | 0 | 219.477 [146.188, 292.767] | 168.714 | 0.7119 / 0.6881 | 13.876 |
| SrCuO2 | −1% | 367.861 [244.705, 491.017] | 419.374 | 0.6430 / 0.7570 | 13.742 |

The loop also retained three rank-one alternatives. Seven proposals failed constraints. These include the NdNiO2 magnetic reference (archived $E_{\rm FM}-E_{\rm AFM}=-52.43$ meV), the spin-only hematite model with a local $dd$ objective, a 65 GPa SrCuO2 trial, the 20 GPa La3Ni2O7 phase crossing and the rank-2/3 zero-ligand control. Three additional proposals failed native discrepancy checks. The strained 25%- and 75%-La SLCO magnon discrepancies were 189.719 and 112.744 meV. The strained La3Ni2O7 magnon discrepancy was only 9.801 meV, but its $dd$ discrepancy reached **489.125 meV**. All six surviving proposals have plans for variable-cell relaxation, relaxed SCF and phonons, competing enthalpies and downfolded ED/LSWT. [Candidate-level diagnostics and recomputation plans](../benchmarks/results/s8_materials_discovery_summary.json)

The generated Slurm script uses `#SBATCH --array=0-6%4` with one CPU per task. Six entries run native models and one prepares La3Ni2O7 QE templates for the phase crossing. The three front members ran again through the actual array entry point in fresh local processes. All seven numerical outputs per member matched their Pareto recomputation exactly. The manifest binds seven TaskStore keys, the source fingerprint and the input hash `b30f02066b91202ede40743956f2a1ce37b44755fe08ab576d32ad4c84a19e43`. The generated manifest file SHA-256 is `7b3caaf3df1c782530299f0f22d7b3d1c3201591aa462d8d59899a53fbe8d81a`. Actual UPF files and a new QE submission are pending for the proposed calculations. [Job builder and array worker](../src/mattercu/discovery/workflows.py) · [frozen tasks and worker outputs](../benchmarks/results/s8_materials_discovery_summary.json)

### 27.6 Reproduction and local verification

The archive uses seed 1708, Python 3.11.7, NumPy 1.26.4 and SciPy 1.11.4 with one BLAS thread. An independent checkout can regenerate the archive from its embedded parsed QE snapshot and archived verification measurement. The optional `--qe-summary` imports the original parsed job, and `--manifest-dir` writes the runnable manifest, script and QE input templates. Package-source and harness hashes are independent of Git history. [Reproducible driver](../benchmarks/run_s8_discovery_benchmark.py) · [integrity and provenance assertions](../tests/test_s8_discovery_and_inverse_design.py)

```sh
.venv/bin/python benchmarks/run_s8_discovery_benchmark.py --output /tmp/s8-replay.json
cmp benchmarks/results/s8_materials_discovery_summary.json /tmp/s8-replay.json
ruff check benchmarks/run_s8_discovery_benchmark.py src/mattercu/contracts/_eos.py src/mattercu/contracts/discovery.py src/mattercu/discovery tests/test_s8*.py
ruff format --check --line-length 110 benchmarks/run_s8_discovery_benchmark.py src/mattercu/contracts/_eos.py src/mattercu/contracts/discovery.py src/mattercu/discovery tests/test_s8*.py
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/Users/amadeus/Documents/ChatGPT/工作/NickelSim/src .venv/bin/python -m pytest -q
```

The S8 archive SHA-256 is `7c2b9ee675970bdf7aa33bab578facb506b38cb2a745321e3a5241094ff781db`. Both the embedded snapshot and the explicit QE input reproduced these bytes in a clean checkout. Ruff passed lint and the 110-column format check on all 13 S8 Python files. The full suite after pinning the checksum reported **387 passed, 27 skipped, 4 warnings, 0 failed**. The skips cover optional backends. All four warnings concern the legacy `nickelsim` import or CLI. [Pinned archive and measured verification record](../benchmarks/results/s8_materials_discovery_summary.json)

The archive preserves the elapsed time of the full run immediately before the checksum was pinned. Its measured pytest summary was

```text
387 passed, 27 skipped, 4 warnings in 210.07s (0:03:30)
```

<a id="sc0-sc1-fingerprint-atlas"></a>

## 28. MatterCU-SC Phase SC0 & SC1 (FP0/FP1): superconducting condition protocol, external database audit, high-fidelity fingerprint catalog & matched-accuracy pilot (Issues #18, #19)

The pilot resolves **439 of 864** condition–descriptor pairs. Five matched-accuracy gates passed, the NdNiO2 cross-archive Wannier comparison failed, and EPC/pairing remains deferred to SC3. The FP0/FP1 pilot claims no universal $T_c$ formula, macroscopic $T_c$ prediction or experimental discovery. Its coverage does not establish superiority over mature external databases. [SC0/SC1 archive](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json) · [benchmark driver](../benchmarks/run_sc0_sc1_atlas_benchmark.py)

### 28.1 Conditions, sources and frozen split

SC0 verifies the SHA-256 of 18 bundled files and records 12 metadata-only sources. The 15 experimental conditions span nine independent parents. Each measured transition retains its criterion and uncertainty. Each censored observation retains its measurement floor. The sixteenth condition is a virtual SrCuO2 cell at −1% biaxial strain. The archive preserves the structure used for each specimen, including parent-cell proxies for doped films and the ordered $x=0.25$ model used for nominal $x=0.10$ SLCO. [Condition register and source manifests](../src/mattercu/sc/dataset.py) · [SC0 protocol tests](../tests/test_sc0_dataset_and_protocol.py)

| Frozen assignment | Conditions | Measured / censored / unknown | Parent compounds |
| --- | ---: | ---: | --- |
| Discovery | 8 | 3 / 5 / 0 | La2CuO4, La3Ni2O7, NdNiO2, SmNiO2, α-Fe2O3 |
| Independent holdout | 7 | 3 / 4 / 0 | SrCuO2, PrNiO2, La4Ni3O10, EuAl4 |
| Excluded virtual scan | 1 | 0 / 0 / 1 | SrCuO2 |

The frozen protocol SHA-256 is `017d5dd9b45149465d4cdd1e6f8d5bf28cb4834575b0219acfdb734aa98a38b0`. Within-family validation has three leave-one-parent-out nickelate folds. The cross-family holdouts identify the cuprates, nickelates and intermetallic control separately. Moving one NdNiO2 condition across the split and admitting the virtual scan to the experimental holdout each raised `SplitLeakageError`. Attaching a measured transition to the virtual cell and encoding a censored transition as zero each raised `ValueError`. The descriptor contract raised `ProvenanceViolationError` for both `T/Tc` normalization and a `tc_normalized` input. [Split assignments and negative controls](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json) · [measurement and descriptor contracts](../src/mattercu/contracts/sc.py)

### 28.2 External audit and literature comparators

The eight audit entries cover SuperCon/Stanev, 3DSC, SuperBand, Materials Project, JARVIS-DFT/EPC, Materials Cloud EPC, MAGNDATA and specialist many-body spectroscopy software. Each entry identifies the release, count definition, methods, licensing and gaps. For example, 3DSC records structural matches and derived band gaps, while SuperBand provides computed bands. The specialist entry distinguishes published example artifacts from software capability for a matched cohort. All three literature comparators carry `non_original_literature_baseline`. [FP0 audit and definitions](../src/mattercu/sc/audit.py) · [full matrix and evaluated conditions](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)

| Comparator | Pilot condition | Evaluated quantity | Scope |
| --- | --- | --- | --- |
| Pavarini | NdNiO2 parent and parent-cell film proxy | $r=0.169643$, absolute hopping ratio 0.256757 | With $t=-0.370$ eV and $t'=0.095$ eV, $r=\lvert t'\rvert/(\lvert t\rvert+2\lvert t'\rvert)$. Nickelate analogue of a cuprate trend. |
| Kowalski | SrCuO2 parent | CT-window onset 3.292330 eV, 0.029063 holes per planar $p_\sigma$ orbital | Local CuO4 projection. The $B_{1g}$ ligand contributes 0.116253 holes shared over four planar orbitals. The bulk three-band charge gap and total oxygen occupation remain unresolved. |
| Imada | La3Ni2O7 reference cell, SLCO ordered proxy | $U/\lvert t_1\rvert=21.372067$ and 22.470450, respectively | Projector-dependent $hp.x$ interaction and active-orbital hopping. Both bilayer pressure rows reuse the reference-cell values. |

### 28.3 FP1 coverage and selected observables

The design blueprint allocates 595 possible descriptors across ten categories. It sets no required training dimension. The pilot registers **54 descriptors** comprising 49 implemented, one verified and four planned. The 439 applicable slots include 389 live computations and 50 archived values. [Versioned catalog](../src/mattercu/sc/catalog.py) · [per-condition feature hashes, observables and diagnostics](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)

| Tier | Descriptors | Applicable | Live / reused | Missing upstream | Not applicable | Planned |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L0 | 14 | 199 | 199 / 0 | 6 | 19 | 0 |
| L1 | 15 | 54 | 22 / 32 | 155 | 31 | 0 |
| L2 | 21 | 186 | 168 / 18 | 116 | 34 | 0 |
| L3 | 4 | 0 | 0 / 0 | 0 | 0 | 64 |
| **Total** | **54** | **439** | **389 / 50** | **277** | **84** | **64** |

Six L0 values are `missing_upstream` because the simplified CIFs omit oxygen sites, including outer apical positions. Apical distance and coordination number are each unresolved for ambient La3Ni2O7 and for La4Ni3O10 at 0 and 69 GPa. Of the **277** missing upstream slots, 155 occur at L1 and 116 at L2. Condition-matched QE/Wannier90/TB2J calculations for PrNiO2, SmNiO2 and La4Ni3O10 are absent from the bundled inputs and deferred to FP2 live HPC. The **84** `not_applicable` slots include apical distances in infinite-layer cells, oxide-network descriptors for EuAl4 and Cu/Ni-edge RIXS/XAS in hematite. [Geometry and oxygen-site checks](../src/mattercu/sc/_geometry.py) · [input inventory](../src/mattercu/sc/_inputs.py)

Each condition has four planned L3 slots. `epc_lambda_ep` and `epc_omega_log_k` require an Eliashberg spectrum. `pair_chi_dwave_300k` and `pair_lambda_leading_300k` require a converged pairing solver at a fixed absolute **300 K**. All 64 values are null. The live run produced ten raw spectrum NPZs, nine for Cu/Ni conditions and one for the hematite spin model. The table gives the highest LSWT mode at X, intrinsic RIXS fractions in the $dd$ and CT windows, and the model XAS satellite fraction. [Spectral definitions](../src/mattercu/sc/_spectra.py) · [raw artifact fingerprints](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)

| Ambient reference | TM–O distance (Å) | $J_1$ (meV) | Minimum Γ optical mode (cm⁻¹) | X magnon (meV) | RIXS $dd$ / CT fractions | XAS satellite fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SrCuO2 | 1.9635 | 174.272 | 145.50 | 348.544 | 0.88135 / 0.11865 | 0.02448 |
| NdNiO2 | 1.9600 | 30.000 | unavailable | 76.000 | 0.85842 / 0.14158 | 0.02621 |
| La3Ni2O7 proxy | 1.9165 | 82.949 | 95.80 (projected $c$ axis) | 227.337 | 0.73286 / 0.26714 | 0.06121 |
| α-Fe2O3 | 1.9441 | 8.000 | unavailable | 37.341 | inapplicable | inapplicable |

### 28.4 Matched-accuracy comparisons

The seven records cover five domains. Each scored gate stores both sets of coordinates and their maximum absolute difference. The error budgets distinguish discretization, parameter conventions, physical-model scope and experimental-sample effects. [Gate implementations](../src/mattercu/sc/benchmarks.py) · [reference values, tolerances and caveats](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)

| System and comparison | Maximum error | Tolerance | Result |
| --- | ---: | ---: | --- |
| CIF geometry under rotation, permutation and supercell expansion | $2.84\times10^{-14}$ in native units | $10^{-10}$ | Passed |
| NdNiO2 compact Wannier Hamiltonian vs CHPC five-WF archive | **0.659167 eV** | $10^{-5}$ eV | **Failed** |
| NdNiO2 inverse Fourier moments vs rows of the same input | $4.44\times10^{-16}$ eV | $10^{-5}$ eV | Passed |
| Square and bilayer harmonic LSWT vs analytic branches | $7.78\times10^{-13}$ meV | $10^{-9}$ meV | Passed |
| SrCuO2 five-WF ionic multiplet and $dd$ peak vs EDRIXS | 0.003074 eV | 0.01 eV | Passed |
| Ni2O11 archived XAS peak readback | **0 eV** | $10^{-9}$ eV | Passed |
| EPC and finite-temperature pairing | unavailable | unset | `not_implemented_deferred` to SC3 |

The compact NdNiO2 input gives the $d_{xz},d_{yz}$ crystal-field splitting as 2.200000 eV. The CHPC `nm_5wf_crystal_field_and_edrixs` block gives 1.540833 eV. The two archives use different downfolded coefficients and orbital conventions. Matching the orbital labels and the energy zero still leaves the 0.659167 eV discrepancy. The same-input pass isolates the Fourier and parser arithmetic. [Bundled Wannier Hamiltonian](../data/electronic/ndnio2_wannier90_hr.dat) · [CHPC five-WF reference](../benchmarks/results/abinitio_ndnio2_chpc_summary.json)

For SrCuO2, the matched five-WF ionic $dd$ pole is 1.436926 eV versus the archived 1.44 eV peak. Explicit ligand mixing in the 11-WF model moves the pole to 0.750253 eV, an active-space shift of **-0.686673 eV**. For Ni2O11, both archived parameter sets reproduce their tabulated sigma peaks (852.35 and 853.20 eV) on readback. A fresh full 658,008-state, 32-rank bilayer EDRIXS calculation remains deferred. [SrCuO2 ab-initio reference](../benchmarks/results/abinitio_srcuo2_phy_summary.json) · [Ni2O11 curves and peak table](../benchmarks/results/issue6_m1_ni2o11_edrixs_reproduction.json)

### 28.5 Reproduction and local verification

The run used Python 3.11.7, NumPy 1.26.4 and SciPy 1.11.4 with one BLAS thread. Seed 1901 fixes which NPZ byte is flipped in each tampering control. The structure gate retains its registered permutation seed of 19. Fresh local processes ran the generated Slurm entry point for SrCuO2, NdNiO2 and hematite with `#SBATCH --array=0-2%1`. All three condition hashes and all 162 worker feature hashes matched the serial pilot. The verifier detected three deliberately corrupted NPZ copies, and the worker restored each original digest from its checksummed shard. The archive-run manifest input hash is `65389bc6423ba4a24a489d9e1f3779aa050630fd562a496e92cd145f12505ed3`. [Worker and manifest builder](../src/mattercu/sc/factory.py) · [replay and tampering assertions](../tests/test_sc1_fingerprint_atlas_and_benchmarks.py)

Replay recomputes all 864 records and hashes the ten regenerated NPZ files. The spectral kernel evaluates squared complex amplitudes as the sum of squared real and imaginary parts. This removed a last-bit dependence on the complex-magnitude routine observed in fresh processes. It restores the measured tier timings before checking the batch hash. Each worker validates the current package and task keys. Replay reconstructs the historical manifest hash from its recorded code identity and the current scientific inputs. The archive also preserves the measured pre-pin pytest transcript summary. The optional `--manifest-dir` exports the runnable array and all ten NPZs. [Deterministic driver](../benchmarks/run_sc0_sc1_atlas_benchmark.py) · [archive and verification snapshot](../benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json)

```sh
replay=$(mktemp)
.venv/bin/python benchmarks/run_sc0_sc1_atlas_benchmark.py --output "$replay"
cmp benchmarks/results/sc0_sc1_fingerprint_atlas_summary.json "$replay"
rm "$replay"
set -- benchmarks/run_sc0_sc1_atlas_benchmark.py src/mattercu/contracts/sc.py src/mattercu/sc \
    tests/test_sc0_dataset_and_protocol.py tests/test_sc1_fingerprint_atlas_and_benchmarks.py
ruff check "$@"
ruff format --check --line-length 110 "$@"
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q
```

The pinned archive SHA-256 is `9dc23ebde111c01c59a46a12f2cbc5d5b840d4c4227dd3ef41e5cc17777c2d5b0593374aa`. The archive preserves the full-suite measurement immediately before the checksum was pinned. Its transcript ended with

```text
461 passed, 27 skipped, 4 warnings in 195.08s (0:03:15)
```

The default replay matched the sealed bytes in a clean checkout. Adding an unrelated SC module changed the live Slurm manifest hash and reproduced the same archive bytes. Ruff lint exited 0 and the 110-column format check reported `13 files already formatted`. All 27 skips concern optional backends. The four warnings concern the legacy `nickelsim` import or CLI. The full suite after pinning the checksum and adding this section reported

```text
461 passed, 27 skipped, 4 warnings in 186.07s (0:03:06)
```

<a id="issue22-issue24-secno-mpf"></a>

## 29. Issues #22 & #24: SECNO microscopic RIXS gap closure & Minimal Predictive Physics Fingerprint (MPF)

The zero-target-fit exchange overshoots the two measured anchors by **184.009 meV MAE**. Adding a Sm bath and static ED orbital shifts leaves the dominant inelastic peak **0.314 eV above** the 1.10 eV reference. Damping improves the predicted magnetic line shape. Across four input tiers and four nested models, **0 of 16** MPF points meet the predeclared accuracy thresholds. [Combined archive](../benchmarks/results/issue22_24_secno_mpf_summary.json) · [benchmark driver](../benchmarks/run_issue22_24_secno_mpf_benchmark.py)

### 29.1 Specimens and public measurements

Yan et al. (DOI `10.1038/s41467-026-73083-3`) released 25 MOESM3 plotting workbooks under CC BY 4.0. The manifest records workbook SHA-256 values, sheet names, row counts, team credits and reused literature data. Five bundled CSVs supply 323 XAS points (Figs. 1c,d), 773 high-energy RIXS points (Fig. 1f), 51 fitted poles with errors (Fig. 3e), 1,363 background-subtracted waterfall bins (Fig. 2c) and 26 scan conditions. Full detector frames are unavailable. [Workbook manifest and attribution](../data/benchmarks/yan2026_secno_moesm3_manifest.json) · [observation lineage and specimen conditions](../src/mattercu/mpf/dataset.py)

The 51 poles comprise 26 from optimally doped SECNO (OP), nine from overdoped SECNO (OD) and 16 from optimally doped PSNO. Their nominal dopings are 0.19, 0.31 and 0.20, respectively. Independent carrier densities are unavailable. The SECNO scans used 30 K and 67 meV resolution. The PSNO scans used 16 K and 46 meV on a different substrate. The OP transport onset near 35 K belongs to a separate task. [Dispersion transcription](../data/benchmarks/secno_ccby_dispersions_fig3e.csv) · [source and input-tier contracts](../src/mattercu/contracts/mpf.py)

### 29.2 Gap 1 · Exchange and the charged-cell control

Mode A uses the OP nearest-neighbor hopping (−0.3994 eV), the parent next-neighbor hopping (0.096084 eV), a screened interaction of 4.5 eV and a harmonic ring term of 22.340 meV. The table scores the two measured poles, 127.1 meV at (0.44, 0) and 109.1 meV at (0.25, 0.25). The archive separately scores the zone-boundary proxy at (0.5, 0). Mode C reuses the two fitted exchange constants from #21. [Exchange construction and LSWT replay](../src/mattercu/rixs/secno_closure.py) · [#21 calibration](../benchmarks/results/secno_open_source_data_metrics.json)

| Exchange input | J₁ / J₂ (meV) | Predicted poles at measured anchors (meV) | Anchor MAE (meV) |
|---|---:|---:|---:|
| A · Hubbard + ring, zero SECNO fits | 138.445 / 7.089 | 294.220 / 309.999 | **184.009** |
| B · independent NdNiO₂ literature prior | 63.600 / −10.300 | 196.935 / 174.404 | 67.569 |
| C · two SECNO fit points | 42.620 / −3.609 | 116.965 / 109.100 | 5.067 |

Across the assumed 3.5–5.5 eV interaction range, Mode A still gives 240.7–374.8 meV at (0.5, 0). The OP static charged cell (`tot_charge=+0.36`, 0.18 holes per Ni) yields a ferromagnetic **Jc = −80.5852 meV**. Removing this nearest interlayer bond leaves the 151.072 meV pole at L = 0 unchanged. At the measured L values the OP TB2J replay has 191.739 meV MAE. The parent calculation using unscreened DFPT U = 9.3775 eV collapses to ferromagnetic **J₁ = −194.9302 meV**. Both artifacts remain in the exchange audit. [OP electronic archive](../benchmarks/results/abinitio_secno_op_exp_summary.json) · [parent electronic archive](../benchmarks/results/abinitio_smnio2_phy_summary.json)

### 29.3 Gap 2 · Local charge transfer and the rare-earth bath

The table gives the strongest inelastic peak in the 0.10–2.40 eV search window. The two archived Ni–Sm hopping amplitudes (0.139538 and 0.231264 eV) constrain a diagonal, one-hole bath. Ni+O+Sm carries **0.001283 Sm holes** and yields no resolved peak near 0.7 eV. The static Anderson ED shifts move its peak from 1.588 to **1.414 eV**. [Bath Hamiltonian](../src/mattercu/quantum/cuprate_bath.py) · [orbital shifts, integrated window weights and ground-state occupations](../benchmarks/results/issue22_24_secno_mpf_summary.json)

| Local model | Peak (eV) | Residual from 1.10 eV |
|---|---:|---:|
| A · Ni only | 0.534 | −0.566 |
| A · Ni+O | 1.580 | +0.480 |
| A · Ni+Sm | 0.544 | −0.556 |
| A · Ni+O+Sm | 1.588 | +0.488 |
| A · Ni+O+Sm with ED shifts | 1.414 | **+0.314** |
| C · 0.71 empirical scaling only | 1.104 | +0.004 |
| C · charge-transfer energy of 3.8 eV only | 1.560 | +0.460 |
| C · 0.71 scaling and 3.8 eV charge-transfer energy | 1.120 | +0.020 |

The empirical comparisons use the Ni+O model. Passing the 0.71 scale to strict Mode A raises `ProvenanceViolationError`. The full 5×5 Ni–Sm hopping matrix, d⁸R charge sectors and self-consistent cRPA/DMFT screening remain open for #23 AAC. [Ablation and guard tests](../tests/test_issue22_secno_microscopic_gaps.py)

### 29.4 Gap 3 · Magnetic waterfall line shapes

All four models score the same 24 conditional holdouts among 26 OP scans over 25–340 meV. The causal damped harmonic oscillator (DHO) uses a fixed quality factor of one, with γ = ω₀/2. The score in nats is the cross entropy of jointly normalized observed and predicted intensity mass over the held-out bins. Each directional cosine averages the individual scan shapes. [Fig. 2c intensities](../data/benchmarks/secno_op_fig2c.csv) · [scan conditions](../data/benchmarks/secno_op_scan_conditions.csv)

| Model | (H,0) cosine | (H,H) cosine | Weighted NLL (nats) | Maximum-position MAE (meV) |
|---|---:|---:|---:|---:|
| A · resolution-only LSWT | 0.2805 | 0.2369 | 19.1900 | 160.115 |
| A · causal DHO | **0.6793** | **0.6030** | **7.5877** | 132.511 |
| C · legacy 95 meV Gaussian | 0.9016 | 0.9101 | 7.5047 | 20.243 |
| C · causal DHO | **0.9420** | **0.9601** | **7.2552** | 13.449 |

The calibrated exchange gives the closest waterfall. The strict DHO still misses the magnetic intensity maxima by 132.5 meV on average. The archive retains every scan’s pole, maximum, relative weight, linewidth and score, including the DHO moment checks and the 46 meV resolution sensitivity. The evaluator regenerates the 104 intensity curves on their shared 2,201-point grid. [Waterfall evaluator](../src/mattercu/rixs/secno_closure.py)

### 29.5 MPF identifiability, grouped transfer and adequacy

Tier A uses archived electronic parameters and known conditions. Tier B adds the independent NdNiO₂ bandwidth prior. Tier C adds OP XAS. Tier D admits target-calibrated data. The 52 transfer records comprise 36 blind folds in A–C, 12 grouped Tier D folds and four in-sample Tier D reconstructions. The three outer destinations are OP RIXS, OP-to-OD poles and held-out PSNO poles. Only these outer folds enter the Pareto score. A shared OP momentum group across training and holdout raises `SplitLeakageError`. Supplying the fitted OP J₁ to Tier A raises `ProvenanceViolationError`. [Fold construction and scoring](../src/mattercu/mpf/evaluation.py) · [protocol and negative controls](../tests/test_issue24_mpf_identifiability_and_transfer.py)

| Level | Prospective OP probe rank / named parameters | Tier A OP pole MAE (meV) | Pareto ranks A / B / C / D |
|---|---:|---:|---:|
| H0 · archived DFT | 0 / 0 | 27.743 | 1 / 2 / 1 / 2 |
| H1 · one-band Hubbard + ring | 1 / 4 | 103.150 | 2 / 3 / 3 / 1 |
| H2 · Ni, O and rare-earth baths | 2 / 8 | 103.150 | 3 / 4 / 3 / 1 |
| H3 · orbital self-energy and dynamical response | 2 / 11 | 103.150 | 2 / 3 / 3 / 1 |

H0 has no free parameters. H1–H3 each have fewer identifiable combinations than named parameters. The prospective design combines bandwidth and three XAS features at nominal OP coordinates. For H2, the actual Tier A, B and C fits identify 0, 1 and 2 combinations. The bandwidth prior reduces OP pole MAE from 103.150 to 81.635 meV. Adding XAS reduces the H2 peak error from 0.492 to 0.354 eV. The separate retrospective fit has log-pole RMSE 0.242 with specimen offsets and 0.270 when all specimens are forced identical. [Identifiability and partial pooling](../src/mattercu/mpf/identifiability.py) · [nested forward models](../src/mattercu/mpf/hierarchy.py)

The predeclared OP limits are pole MAE ≤ 12 meV, peak error ≤ 0.12 eV, linewidth MAE ≤ 25 meV and relative-intensity cosine ≥ 0.85. The linewidth gate requires a paired width for every resolved observed scan. OD and PSNO supply pole targets only. All 16 Pareto points have `is_adequate=false`, including the five rank-one points. The recorded conclusion is **`no_adequate_blind_model_found_under_tier_a`**. These results support neither a universal minimal model nor a transport $T_c$ prediction. [Full thresholds, fold scores and Pareto points](../benchmarks/results/issue22_24_secno_mpf_summary.json)

### 29.6 Reproduction and local verification

The driver fixes the seed at 2401 and sets the four BLAS thread limits before importing the numerical libraries. Its provenance covers eight scientific source files, the driver itself and eleven bundled inputs. A fresh process recomputes both issues. Only the measured pre-pin verification record is copied from the archive during replay. Passing `--pytest-log` replaces that record with the summary and SHA-256 of the supplied passing transcript. [Archive driver](../benchmarks/run_issue22_24_secno_mpf_benchmark.py)

Before the determinism fixes, changing numerical stacks moved the Mode C waterfall NLL by $4.0 \times 10^{-8}$ and some fitted MPF coordinates by $2.6 \times 10^{-6}$. Spin-flip intensities now use the projected spin-z basis of the ground doublet. The MPF solver uses finite differences in prior-width coordinates, keeps parameter updates finer than the fit tolerance and fixes the basis of an exactly degenerate kernel using the named coordinates. These choices remove sensitivity to the eigensolver’s doublet rotation and to last-bit differences amplified by differentiation. The study hash covers the MPF report fields. The archive checksum also covers the workbook manifest and executed negative controls. The test checks each study and transfer hash against its own data, compares two same-host replays byte for byte and requires an exact archive match when both the library versions and study hash match. Across stacks, it compares every discrete field and every numerical metric with relative and absolute tolerances of $10^{-10}$. [Replay and integrity assertions](../tests/test_issue24_mpf_identifiability_and_transfer.py)

```sh
replay=$(mktemp)
.venv/bin/python benchmarks/run_issue22_24_secno_mpf_benchmark.py --output "$replay"
cmp benchmarks/results/issue22_24_secno_mpf_summary.json "$replay"
rm "$replay"
set -- benchmarks/run_issue22_24_secno_mpf_benchmark.py src/mattercu/quantum/cuprate_bath.py \
    src/mattercu/rixs/secno_closure.py src/mattercu/contracts/mpf.py src/mattercu/mpf \
    tests/test_issue22_secno_microscopic_gaps.py tests/test_issue24_mpf_identifiability_and_transfer.py
ruff check "$@"
ruff format --check --line-length 110 "$@"
PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q tests/test_issue22* tests/test_issue24*
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD/src" .venv/bin/python -m pytest -q
```

The archive is **359,275 bytes** with SHA-256 `3ca0a2a1ba0957b56d2ca75e0f06228124819ab7dec86a843932573ab7defe4e`. Its pre-pin transcript ended with

```text
517 passed, 28 skipped, 4 warnings in 623.75s (0:10:23)
```

The reference macOS replay (Python 3.11.7, NumPy 1.26.4, SciPy 1.11.4) matched the archive byte for byte (`cmp` exit 0). Numerical and discrete replay checks also passed on a second OpenBLAS build (NumPy 1.25.2, SciPy 1.11.2) and on Apple Accelerate (NumPy 2.5.4, SciPy 1.18.1). Ruff lint exited 0 and the 110-column format check reported `11 files already formatted`.

The default-thread #22/#24 tests reported `47 passed, 1 skipped in 183.23s (0:03:03)`. A separate run with the MOESM3 workbooks mounted verified their hashes and the numeric transcription. The post-pin full single-threaded suite, including S7, S8, SC0, SC1 and the #21 SECNO regression tests, finished with **517 passed, 28 skipped, 4 warnings** and zero failures. The skips cover the optional workbook mount and optional numerical backends. The warnings concern the deprecated `nickelsim` import and CLI.

---

<a id="issue23-adaptive-abinitio-convergence"></a>
## 30. Issue #23 · Adaptive Ab-initio Convergence (AAC) on SECNO and Independent Holdouts

[Issue #23](https://github.com/HainaHuang729/MatterCU/issues/23) advances MatterCU from calibrated retrospective benchmarks to **Adaptive Ab-initio Convergence (AAC)**: a provenance-locked, multi-stage convergence workflow (`L0 -> L6`) built on strict Mode A anti-leakage, systematic escalation of numerical resolution and active-space complexity, multi-solver parity checks, and blind evaluation against frozen experimental RIXS spectra and independent condition holdouts.

### 30.1 Architecture, anti-leakage, and extracted Wannier shells

- **Layer-0 AAC contracts**: [contracts/aac.py](../src/mattercu/contracts/aac.py) defines immutable convergence axes (`ConvergenceDimensionSpec`), tolerances (`ConvergenceToleranceSpec`), compute budgets (`CostBudgetSpec`), computed-only optimization records (`ComputedOptimizationRecord`), explicit 6-state termination diagnostics (`AACExitStatus` + `ConvergenceStatusBreakdown`), pre-evaluation frozen snapshots (`FrozenAACModelSnapshot`), dry-run plans (`AACPlanSpec`), and full pilot reports (`AACRunReport`) with deterministic `scientific_payload_sha256` separated from host wall-clock telemetry.
- **Layer-2 Multi-sector $d^9 + d^{10}\underline{L} + d^8 R^1$ RIXS model**: [ni_o_r_multisector.py](../src/mattercu/quantum/ni_o_r_multisector.py) expands local charge excitations beyond the 1-hole subspace to include the rotationally invariant two-hole $d^8$ Slater-Condon multiplet ($U_{dd}=4.50\text{ eV}$, $J_H=0.70\text{ eV}$) coupled to an explicit rare-earth $5d$ continuum via the full $5\times 5$ Ni–Sm Wannier hybridization matrix, with exact Kronecker-factorized core-hole resolvents ($2p^5 3d^{10} \oplus 2p^5 3d^9 R^1$) and both dense ED and reorthogonalized Lanczos Krylov execution (`NiORMultiSectorRIXSModel`).
- **Layer-5 `mattercu.aac` orchestrator & CLI**: [engine.py](../src/mattercu/aac/engine.py), [levels.py](../src/mattercu/aac/levels.py), and [pilot.py](../src/mattercu/aac/pilot.py) integrate directly with `TaskStore` crash-recoverable checkpoints, `SlurmConfig` dry-run array previews, `DMFTLatticeProblem.from_wannier` + `DMFTSolver`, `TRIQSCTHYBAdapter`, `eval_dynamical_screening`, `check_two_particle_rixs_boundary`, and `benchmark_schur_vs_dense`, exposed via `mattercu aac plan|run|verify-baseline`.
- **Archived Dec 4 Wannier real-space shells**: [secno_wannier_full_shells.json](../data/benchmarks/secno_wannier_full_shells.json) stores the leading real-space $H(\mathbf{R})$ shells (5-WF `r_max=2`, 11-WF `r_max=1`, 16-WF `r_max=1`, `0.00e+00 eV` Hermiticity residual) extracted read-only from the completed Dec 4 `phy-gpus` runs (`smnio2_closure` and `secno_op_exp`) without touching active Slurm jobs.

### 30.2 L0–L4 Numerical, Active-Space, and Solver Parity Convergence

| Stage / Axis | Ladder or Configuration | Measured Quantity / Result | Status / Tolerance Check |
|---|---|---|---|
| **L0 · Parent stability & controls** | `SmNiO2` (`U=5.0`, `U_DFPT=9.3775`), OP charged (`tot_charge=+0.36`), neutral `2x2x2` `Sm6Eu1Ca1Ni8O16` | $E_{\text{FM}} - E_{\text{CAFM}} = -52.278\text{ / }-104.297\text{ meV}$; charged $J_c = -80.585\text{ meV}$; 32-site QE+Slurm control decks | Surrogate marked `reference_stable=False` (`unstable_reference` risk noted) |
| **L1 · 16-WF gauge & `k_mesh`** | Unitary gauge test; `(8, 12, 16, 24, 32)` $k$-ladder on $\Delta_{d_{x^2-y^2}}(i\omega_n)$ | Gauge diff `2.13e-14 eV`; consecutive rel. deltas `0.030893 -> 0.010684 -> 0.002913 -> 0.000266` | `k_mesh_converged=True` (`< 1%` across 2 steps); causal `U(z)` (`crpa=False`) |
| **L2 · `O-bath` & spectral grid** | `n_O = (2, 4, 8)` (`n_R=1`), grid `(10, 5, 2, 1) meV` on `Ni+O+R` | `o_bath` rel. deltas `0.000357 -> 9e-6`; grid rel. deltas `0.000972 -> 0.000251 -> 3.9e-5` | Both `numerical_converged=True` (`dd` peak shift `0.0 meV`) |
| **L3 · Bath discretization** | `fit_bath_parameters` `n_bath = (2, 4, 6, 8)` on 5-WF $\Delta_{d_{x^2-y^2}}$ | Residuals `0.07264 -> 0.00372 -> 8.14e-5 -> 5.75e-6 eV` (`ComputedOptimizationRecord`) | Converged (`< 1%`); zero scalar rescaling |
| **L3 · Wannier ED-DMFT + TRIQS** | `DMFTLatticeProblem.from_wannier` (`n=0.82`, `T=400 K`, `n_bath=3`), Bethe IPT check, CT-HYB JSON export | ED converged in `31` iters (`res=1.33e-5`), $Z=0.2100$, causal, sum rule `c0=1.0`; `mattercu.cthyb.v1` roundtrip OK | `solver_converged=True`; explicit single-site insufficiency flagged |
| **L3 · Solver parity (`nio6_3d8_ct` & `Ni-O-R`)** | Cluster Schur vs Dense; Direct Lanczos vs Dense; Multi-sector `Ni-O-R` (`500/606`) Dense vs Krylov | Schur `rel=1.69e-14`; Lanczos `rel=1.31e-14`; `Ni-O-R` `max_rel=4.85e-12`, `L2_rel=4.72e-12`, peak shift `0.0 meV` | Exact parity (`max_resolvent_residual=1.38e-14`) |
| **L4 · Lindhard/RPA `k_mesh` & boundary** | `nk = (32, 64, 96, 128, 160)` at `q=(0.38,0,0)`, $\eta=0.08\text{ eV}$ | Consecutive rel. deltas `0.084194 -> 0.012674 -> 0.001931 -> 0.000304`; `check_two_particle_rixs_boundary` blocks single-particle masquerade | `rpa_continuum_converged=True`; nonlocal BSE vertex missing |

### 30.3 L2 Active-Space Ablation (`d^9 + d^{10}\underline{L} + d^8 R^1`, Mode A)

| Configuration | `n_d9` | `n_d10L` | `n_d8R` | `dd` peak (eV) | Sub-eV (`0.35–1.0`) / `dd` weight ratio |
|---|---:|---:|---:|---:|---:|
| `Ni-only` ($d^9$) | 1.0000 | 0.0000 | 0.0000 | `None` | 11.4943 |
| `Ni+O` ($d^9 + d^{10}\underline{L}$, `n_O=4`) | 0.8169 | 0.1831 | 0.0000 | 1.580 | 0.0213 |
| `Ni+R` (legacy 2-scalar proxy, `n_R=1`) | 0.9942 | 0.0000 | 0.0058 | `None` | 11.9940 |
| `Ni+R` (full $5\times 5$ Ni–Sm, `n_R=1`) | 0.8070 | 0.0000 | 0.1930 | 1.180 | 2.4230 |
| `Ni+O+R` (full $5\times 5$ Ni–Sm, `n_O=4, n_R=1`) | 0.7548 | 0.1321 | 0.1131 | 1.420 | 0.0280 |

Replacing `#22`'s 2-scalar Ni–Sm proxy (`0.58%` $d^8 R^1$) with the full $5\times 5$ Wannier hybridization matrix (where `Ni dz2 – Sm dxy` reaches `0.6544 eV` RMS vs `0.0893 eV` on $d_{x^2-y^2}$) increases ground-state $d^8 R^1$ self-doping weight to **`11.31%`** (`Ni+O+R`) and `19.30%` (`Ni+R`) purely from first-principles Wannier shells.

### 30.4 L6 Blind OP Evaluation vs Mode B / Mode C and Independent Holdouts

Frozen pre-evaluation snapshot SHA-256: `55684bbef3be67c60cc9a44a2effd7f5fdf3289620504d911686eba4dd0036b9` (`used_target_observables = []`, `numerical_converged = True`, `solver_converged = True`, `model_complete = False`, **`exit_status = "model_incomplete"`**).

| Specimen / Holdout | Instrument FWHM (meV) | Mean Exp. Pole Unc. (meV) | Mode A Blind Pole MAE (meV) | Mode B (`Lu 2021`) Pole MAE (meV) | Mode C (`#21` Calibrated Comp.) Pole MAE (meV) |
|---|---:|---:|---:|---:|---:|
| **`OP_SECNO`** (26 poles, Fig. 3e + Fig. 1f/2c blind) | 67.0 | 7.19 | 138.60 (`184.01` anchor; Fig. 1f `dd=1.417` vs `1.100 eV`) | 47.22 (`67.57` anchor) | 13.47 (`5.07` anchor; `dd=1.12 eV`) |
| **`OD_SECNO`** (9 poles, overdoped holdout) | 67.0 | 5.83 | 181.39 | 71.43 | 6.94 |
| **`PSNO_OP`** (16 poles, $\mathrm{Pr_{0.8}Sr_{0.2}NiO_2}$ Diamond I21) | 46.0 | 7.85 | 118.39 | 31.83 | 31.57 |

**Honest negative results & next-stage resource requirements**: Numerical (`L1/L2/L4`) and solver (`L3` ED-DMFT + Schur/Lanczos/Krylov parity) convergence are verified (`total_wall_time_s = 24.28 s`, `peak_traced_memory_mb = 202.04 MB`, `total_ladder_evaluations = 23`), yet Mode A misses both the OP/OD/PSNO magnon dispersion scale and an isolated `~0.7 eV` rare-earth loss peak without frequency-dependent cRPA $U(\omega)$, explicit neutral $\mathrm{Sm_6 Eu_1 Ca_1 Ni_8 O_{16}}$ supercell DFT+DFPT, and nonlocal cluster/BSE two-particle RIXS vertices (estimated next-stage HPC requirement: 64 CPU cores or 1–4 L40S/H200 GPUs, `60–80 GB` memory). No claim of solved $T_c$ or pairing mechanism from RIXS agreement.

![Issue #23 AAC pilot summary](../benchmarks/results/fig22_issue23_aac_convergence.png)

### 30.5 Reproduction and local verification

```sh
.venv/bin/python benchmarks/run_issue23_aac_pilot.py --output /tmp/m23-replay.json --compare-scientific benchmarks/results/issue23_aac_pilot_summary.json
ruff check src/mattercu/contracts/aac.py src/mattercu/quantum/ni_o_r_multisector.py src/mattercu/aac src/mattercu/cli.py benchmarks/run_issue23_aac_pilot.py tests/test_issue23_adaptive_abinitio_convergence.py
ruff format --check --line-length 110 src/mattercu/contracts/aac.py src/mattercu/quantum/ni_o_r_multisector.py src/mattercu/aac src/mattercu/cli.py benchmarks/run_issue23_aac_pilot.py tests/test_issue23_adaptive_abinitio_convergence.py
.venv/bin/python -m pytest -q tests/test_issue7_architecture_boundaries.py tests/test_issue22_secno_microscopic_gaps.py tests/test_issue23_adaptive_abinitio_convergence.py tests/test_issue24_mpf_identifiability_and_transfer.py
```

Sealed archive: [issue23_aac_pilot_summary.json](../benchmarks/results/issue23_aac_pilot_summary.json) (`66,396` bytes, file SHA-256 `be46c25fe32a9b5345d31e0ce04df9ca41bd59925c6c8c1d276c51c4ddda06d5`, `scientific_payload_sha256 = 224ea15e694b842da63644a24549a8d6a7159b3314037d45181629526bff241c`). [Pilot script](../benchmarks/run_issue23_aac_pilot.py) · [AAC tests](../tests/test_issue23_adaptive_abinitio_convergence.py)

---

<a id="issue25-symmetry-invariant-solver"></a>
## 31. Issue #25 · Symmetry & Invariant Solver (SIS)

[Issue #25](https://github.com/HainaHuang729/MatterCU/issues/25) adds **MatterCU-SIS (Symmetry & Invariant Solver)** to derive, symmetry-reduce, and empirically falsify dimensionless superconducting scaling relations directly from target-$T_c$-blind microscopic pairing and phase-coherence calculations, connecting AAC (`#23`), MPF (`#24`), and `SC0`/`SC1` (`#19`).

### 31.1 Architecture & anti-leakage

- **Layer-0 SIS contracts**: [contracts/sis.py](../src/mattercu/contracts/sis.py) defines validated immutable schemas (`DimensionVector`, `ScalingHypothesisSpec`, `ScalingEvaluationRecord`, `EquivalenceClassReport`, `CrystalSymmetryReport`, `ProjectorAuditRecord`, `PairingHamiltonianContract`, `CoherenceLengthReport`, `PairingChannelResult`, `PhaseCoherenceReport`, `InvariantDiscoveryReport`, `SISPlanSpec`, `SISRunReport`) with `scientific_payload_sha256` separated from runtime telemetry.
- **Modular `mattercu.sis` package & CLI**:
  - [symbolic.py](../src/mattercu/sis/symbolic.py) (`SymbolicInvariantEngine`): CODATA 2018 unit conversions, Buckingham $\Pi$ rational RREF null spaces, `arXiv:2510.25082` evaluation with anisotropic $\xi_a\xi_b(\xi_c)$ & primitive active-site area separation, conditional orbital-GL $B_{c2,\perp}$ elimination ($8 k_B \Phi_0 T_c^* = U a^2 B_{c2,\perp}$), Fisher SVD + profile identifiability, and optional SymPy cross-verification.
  - [symmetry.py](../src/mattercu/sis/symmetry.py) (`SymmetryProjector`): detects true spatial/magnetic/SOC and `Wannier90Hamiltonian` point groups without imposing $D_{4h}$, constructs exact real-$s/p/d$ orbital & $SU(2)$ representations, audits irreducible projectors $P_\Gamma$, classifies symmetry-protected vs accidental degeneracies, and runs matrix-free symmetry-blocked Lanczos.
  - [pairing.py](../src/mattercu/sis/pairing.py) (`TightBindingBand`, `PairingKernelSolver`): symmetry-preserving Gauss–Legendre subcell-integrated pairing weights, FFT-accelerated RPA & separable BCS linearized gap solvers, root bracketing across all $\lambda_\Gamma(T)=1$ crossings, and strictly separated microscopic pair RMS size $\xi_{\mathrm{pair}}$ vs finite-$\mathbf{q}$ pair-susceptibility GL curvature $\xi_{\mathrm{GL}}$.
  - [coherence.py](../src/mattercu/sis/coherence.py) (`PhaseCoherenceSolver`, `integrate_kt_rg`): gauge-consistent diamagnetic/paramagnetic stiffness tensor, normal-state Ward identity & free-energy phase-twist parity checks, vortex-renormalized 2D KT-RG flow $\rho_s^{R}(T)$ ($T_{\mathrm{BKT}}^{\mathrm{RG}} < T_{\mathrm{BKT}}^{\mathrm{bare}} \le T_{\mathrm{pair}}$), and bounded $T_c^{\mathrm{est}}$.
  - [discovery.py](../src/mattercu/sis/discovery.py) & [pilot.py](../src/mattercu/sis/pilot.py) (`InvariantDiscovery`, `run_issue25_sis_pilot`): target-$T_c$-blind sweeps, frozen holdouts, Holm–Bonferroni tests, `SC0` validation-only audit, `TaskStore` checkpointing, `SlurmConfig` HPC previews, and `mattercu sis plan|check-scaling|run`.

### 31.2 Verification & quantitative pilot metrics

| Stage / Check | Configuration / Target | Verified Measurement | Outcome / Guardrail |
|---|---|---|---|
| **P0 · Symbolic & GL elimination** | `arXiv:2510.25082` candidate $\alpha = 1/(16\pi)$ (`proposed_unproven`); SymPy 1.12 | Rescaling & degeneracy rel. err `0.0` / `1.20e-16`; GL elim residual `0.0` (`Tc*=11.71 K` at `Bc2=35 T`); log-space rank `1/3` (`2` null directions) | SymPy `verified=True`; blind circular $T_c$-derived inputs raise `ProvenanceViolationError` |
| **P0 · Crystal & Wannier symmetry** | `SmNiO2`/`NdNiO2`/`PrNiO2` (`P4/mmm`), NGO strain, interface, `Sm6Eu1Ca1Ni8O16`, magnetic SOC, `5wf` Wannier | Detected `D4h` (`16` ops), `D2h` (`8`), `C4v` (`8`), `C1` (`1`), `Subgroup(order=4)`; `NdNiO2` `h_err=8.88e-16 eV`, Dec 4 `5wf` `1.87e-6 eV` | Projector `herm/idem/orth/comp` `0.0`, `comm=1.45e-15`, `full_vs_block=4.00e-15`, FFT matvec `5.15e-14`, `3.21x` memory ratio |
| **P1 · Analytic BCS & Nickelate pairing** | Separable `B1g` BCS; `NdNiO2`, `SmNiO2`, `OP_SECNO` + `#23` ED-DMFT $Z=0.2100$ | Separable BCS `max_rel_err=8.84e-16`; `NdNiO2` $T_{\mathrm{pair}}^{B_{1g}}=156.51\text{ K}$ ($\xi_{\mathrm{GL}}=38.24$, $\xi_{\mathrm{pair}}=27.65\text{ \AA}$); `OP_SECNO+Z` $T_{\mathrm{pair}}^{B_{1g}}=122.68\text{ K}$ ($\xi_{\mathrm{GL}}=18.47$, $\xi_{\mathrm{pair}}=11.11\text{ \AA}$); `SmNiO2` parent `no_crossing` | Nonmonotonic multi-crossing & Stoner bounds preserved; `Z` explicitly flagged as single-particle only |
| **P1 · Phase stiffness & KT-RG** | `NdNiO2_5wf_RPA`, `OP_SECNO_5wf_DMFT_Z_RPA` | Ward err `3.30e-9` / `2.78e-17`; free-energy twist parity `1.62e-4` / `5.06e-6`; $T_{\mathrm{BKT}}^{\mathrm{RG}} = 83.71 < T_{\mathrm{BKT}}^{\mathrm{bare}} = 85.08 < 156.51\text{ K}$ (`OP+Z`: `90.92 < 94.59 < 122.68 K`) | Explicitly separates $T_{\mathrm{pair}}$, $T_{\mathrm{BKT}}^{\mathrm{bare}}$, $T_{\mathrm{BKT}}^{\mathrm{RG}}$, and bounded estimates |
| **P1/P2 · Discovery & falsification** | `5` exact Buckingham $\Pi$ invariants (`0.0` dim residual); `13` blind points (`8` discovery, `5` holdout) | Frozen RMSE ($\log_{10} T_c$) on 3D crossover: `M0` (`1/(16*pi)`) `1.3610` vs `M4` ($\rho_s$) `0.5969`, `M5` ($\Pi$) `0.8906`; BCS control: `M0` `0.6363` vs `M5` `0.3278` | Fixed-$U$ BCS control falsifies constant $\alpha$; `SC0` (`16` rows, `017d5dd9...`) kept strictly validation-only |

### 31.3 Honest negative & falsified findings

1. **Weak-coupling BCS falsification control**: Varying pairing strength at fixed $U=3.2\text{ eV}$ causes $\alpha_{\mathrm{computed}}$ to vary across non-Coulomb regimes (`M0` holdout RMSE `0.6363`), refuting $\alpha = 1/(16\pi)$ as a mechanism-independent universal identity.
2. **Coherence-length inequivalence ($\xi_{\mathrm{pair}} \neq \xi_{\mathrm{GL}}$)**: Pair wavefunction RMS radius ($\xi_{\mathrm{pair}} = 11.11\text{--}27.65\text{ \AA}$) systematically differs from pair-susceptibility GL curvature length ($\xi_{\mathrm{GL}} = 18.47\text{--}38.24\text{ \AA}$), shifting deduced $\alpha$.
3. **Vortex proliferation vs mean-field pairing**: 2D KT-RG vortex unbinding lowers phase ordering (`83.71 K` vs `156.51 K` in `NdNiO2`; `90.92 K` vs `122.68 K` in `OP_SECNO+Z`).
4. **Interaction-convention dependence & planned live HPC scope**: RPA $U_{\mathrm{eff}}$ vs bare/cRPA Hubbard $U$ shifts $\alpha$ linearly; full live `chpc`/`phy-gpus` QE neutral supercells, Respack cRPA $U(\omega)$, and CT-QMC/BSE two-particle vertices remain **planned, not executed live** in this offline CPU pilot (`SlurmConfig` preview recorded).

![Issue #25 SIS pilot summary](../benchmarks/results/fig23_issue25_sis_summary.png)

### 31.4 Reproduction and verification

```sh
.venv/bin/python benchmarks/run_issue25_sis_pilot.py --output /tmp/m25-replay.json --compare-scientific benchmarks/results/issue25_sis_pilot_summary.json
ruff check src/mattercu/contracts/sis.py src/mattercu/contracts/__init__.py src/mattercu/__init__.py src/mattercu/cli.py src/mattercu/sis benchmarks/run_issue25_sis_pilot.py tests/test_issue25_symmetry_invariant_solver.py
ruff format --check --line-length 110 src/mattercu/contracts/sis.py src/mattercu/contracts/__init__.py src/mattercu/__init__.py src/mattercu/cli.py src/mattercu/sis benchmarks/run_issue25_sis_pilot.py tests/test_issue25_symmetry_invariant_solver.py
.venv/bin/python -m pytest -q tests/test_issue7_architecture_boundaries.py tests/test_issue25_symmetry_invariant_solver.py tests/test_issue23_adaptive_abinitio_convergence.py
```

Sealed archive: [issue25_sis_pilot_summary.json](../benchmarks/results/issue25_sis_pilot_summary.json) (`86,478` bytes, file SHA-256 `0e3ae616775e6cd3f96adbca07995e215b6822e61fe05654c6a68627bb1a71cf`, `scientific_payload_sha256 = 67801c22cc8bf8f55b6f33eb0e9f1bf8a25a82837789b218da7c246cd9abb6c1`). [Pilot script](../benchmarks/run_issue25_sis_pilot.py) · [SIS tests](../tests/test_issue25_symmetry_invariant_solver.py)

---

<a id="issue26-cu-transfer-autonomous-sc"></a>
## 32. Issue #26 · CU-Transfer & Autonomous Superconductivity Research (`mattercu.cu_transfer`)

- **Goal & Guardrails**: Implement a bounded, scientifically audited CU-Transfer suite (`M0`–`M5`, `mattercu sc explore`) adapting algorithmic patterns from pinned `UniverseCU` repositories into native MatterCU superconductivity physics (`La3Ni2O7` Pilot A and deferred `MgB2` Pilot B), without duplicating `#18/#23/#25` solvers, copying `NONE`-licensed code, equilibrating normal-state probes with the full pairing vertex, converting finite-cluster ED binding into macroscopic $T_c$, or claiming universal $T_c$ closure.

| Stage | Core Module | Primary Quantitative Metric | Outcome & Honest Guard |
| --- | --- | --- | --- |
| **M0 Transfer & License Audit** | [`cu_transfer/audit.py`](../src/mattercu/cu_transfer/audit.py) | 7 pinned repos; `freeknot-pk-cu` (`5554c06370b5`, `SPDX=NONE`) | Enforces `clean_room_math_idea_only` (rejects code reuse) + 3 `FidelityErrorBudget`s |
| **M1 `PairingAD`** | [`cu_transfer/pairing_ad.py`](../src/mattercu/cu_transfer/pairing_ad.py) | Separable BCS AD err `7.81e-11`; bilayer `A1g`/`B1g` AD vs FD `1.71e-7`/`2.43e-7`; L/R err `5.65e-14`/`1.59e-15`; FP32 err `<= 3.13e-8` (order preserved) | Implicit fixed-filling $\mu(\theta)$; `B1g` $T_{\mathrm{pair}}=65.71\text{ K}$ (`isolated_simple_crossing`, $d\lambda/dP = -0.0165\text{ GPa}^{-1}$); flat-slope/no-crossing guards |
| **M2 `FreeKnotPairing`** | [`cu_transfer/freeknot_pairing.py`](../src/mattercu/cu_transfer/freeknot_pairing.py) | Injection RMSE `0.0427`, $\Delta\log Z = 69.90$, $p_{\mathrm{global}} = 0.0164$ (`1/61` null mocks); Null $\Delta\log Z = -6.79$, $p=0.459$; off-grid $\log Z = -112.47$ | Clean-room GP inference across 12 RIXS/INS/ARPES/Raman channels; spin probes add `+1.891` identifiable rank (`3.515 -> 5.406`) |
| **M3 `QuantumZoom`** | [`cu_transfer/quantum_zoom.py`](../src/mattercu/cu_transfer/quantum_zoom.py) | Bilayer Schur ($P=336, Q=384$) vs full resolvent `1.70e-15`; naive static O $2p$ drop `0.3668`; $L=(16,24,32)$ stiffness drift `0.83%` | Proves complement feedback necessity ($\|\Sigma_P\|=5.376$); 2-site Kanamori ED explicitly blocked from macroscopic $T_c$ conversion |
| **M4 `ActiveMatterDiscovery`** | [`cu_transfer/active_discovery.py`](../src/mattercu/cu_transfer/active_discovery.py) | Uncalibrated LF RMSE `0.1415` $\to$ CRN Sobol `0.0360`, Active EIG `0.1084`; ESS `7.59/12` (`0.633 >= 0.25`); OOD rejected | Space-filling Sobol outperforms 4-seed EIG on the small 8-point 4D budget while both beat uncalibrated LF; `SlurmConfig` dry-run only |
| **M5 Pilots (`La3Ni2O7`, `MgB2`)** | [`cu_transfer/pilot.py`](../src/mattercu/cu_transfer/pilot.py) | Pilot A DFT baseline separated from `6` synthetic sweeps; `#25` SIS $T_{\mathrm{pair}}=22.80\text{ K}$, $T_{\mathrm{BKT}}^{\mathrm{RG}}=23.02\text{ K}$ | `blind_mode=True` (`target_tc_used_in_fit=False`); Pilot B `MgB2`/hydrides strictly `deferred_epc_interface_pending` pending `#18 SC3` EPW |

- **Telemetry & Determinism**: Full cold run completes in `6.17 s` (`peak_traced_memory_mb = 60.12 MB`). `TaskStore` warm checkpoint replay hits all `7/7` stages and preserves exact `scientific_payload_sha256` (`measured_peak_traced_mb` is excluded from scientific hash computation).

![MatterCU Issue #26 CU-Transfer Pilot](../benchmarks/results/fig24_issue26_cu_transfer_summary.png)

Sealed archive: [issue26_cu_transfer_pilot_summary.json](../benchmarks/results/issue26_cu_transfer_pilot_summary.json) (`37,119` bytes, file SHA-256 `096d2c69f062e3526c245b2dc3a8fe3f16be312d51896b738cd169522f900859`, `scientific_payload_sha256 = 57a1a4da8d2490cbe17343b49cdb210e954d05cc0f6daf451bfccf4885defa0d`). [Pilot script](../benchmarks/run_issue26_cu_transfer_pilot.py) · [CU-Transfer tests](../tests/test_issue26_cu_transfer_autonomous_sc.py)

---

<a id="issue27-epistemic-physics-inference"></a>
## 33. Issue #27 · Epistemic Physics Inference (`mattercu.epi`)

- **Goal & Guardrails**: Implement **MatterCU-EPI (`EPI0`–`EPI5`)** as an uncertainty-aware discrepancy attribution, evidence-DAG, and falsification layer across computational models, upstream archives, and experimental inversions — without claiming experiment is unconditional ground truth, equating algorithmic parity with physical correctness, double-counting shared evidence, or declaring new physics from unexplained residuals alone.

| Stage | Core Module | Primary Quantitative Metric | Outcome & Honest Guard |
| --- | --- | --- | --- |
| **EPI0 Estimands, Budgets & Evidence DAG** | [`contracts/epi.py`](../src/mattercu/contracts/epi.py), [`epi/evidence_dag.py`](../src/mattercu/epi/evidence_dag.py) | `5` versioned `EstimandSpec`s; `6`-node SECNO DAG reduces $N_{\mathrm{raw}} = 6 \to N_{\mathrm{eff}} = 2.57$ (`57.1%` shared redundancy) | Blocks unit/convention/intrinsic-vs-fitted mismatches, Gaussian magnitudes on `unknown_unquantified`, and blind quadrature |
| **EPI1 `PhysicsConsistencySuite` & Registry** | [`epi/consistency.py`](../src/mattercu/epi/consistency.py) | `7/7` solver checks pass (`0.00e+00` to `1.28e-5`) and catch `7/7` injected bugs/out-of-regime counterexamples (`2.73e-3` to `1.180`); `8` methods | Explicit guardrail `establishes_physical_truth=False`; prohibits averaging incompatible approximations |
| **EPI2 & EPI3 `DiscrepancyInferenceEngine`** | [`epi/inference.py`](../src/mattercu/epi/inference.py) | Single pair rank `1/2` (`non_identifiable`); multi-modality `3/3` (`RMSE=0.382`); shared-source var inflation `61.65x`; Student-$t$ IRLS `1.843 -> 0.309` | Returns explicit null direction `[-0.707, +0.707]` for collinear model-vs-exp blame; BH FDR + null rejection ($\Delta\log Z=-3.67$) |
| **EPI4 `DiagnosticAcquisition` & Gate** | [`epi/decisions.py`](../src/mattercu/epi/decisions.py) | Ranks `diag_2_strain_only_p0_supercell` first (`0.621 bits/cost`) vs neutral supercell (`0.104`) and cRPA+DMFT+BSE (`0.045`) | Selects discriminating checks per cost (never target proximity); New-Physics gate rejects uncorroborated residuals (`accepted=False`) |
| **EPI5 Pilot A (`SECNO`)** | [`epi/pilots.py`](../src/mattercu/epi/pilots.py) | Archived `J1 = [62.7514, 81.455, 47.1+/-4.7, 42.620] meV` (gap `34.355 meV`); `-8x` convention & `0.083 meV` $k$-mesh `ruled_out` | Flags charged $p=0.18$ `Jc = -80.585 meV` double-exchange artifact (`compatible`), target `0.71` proxy & missing `~0.7 eV` honestly |
| **EPI5 Pilot B (`Pairing & EPC`)** | [`epi/pilots.py`](../src/mattercu/epi/pilots.py) | Separable BCS `7.81e-11`, `La3Ni2O7` `B1g` $\lambda=1.0000$ ($T_{\mathrm{pair}}=65.71\text{ K}$), `NdNiO2` $T_{\mathrm{BKT}}^{\mathrm{RG}}=83.71\text{ K}$, ED `comparable=False` | Holds target $T_c$ out strictly (`blind_mode=True`); retains `MgB2` `#18 SC3` EPW/Eliashberg cleanly as `insufficient_data` |

- **Telemetry & Determinism**: Full cold diagnostic run completes in `2.63 s` (`peak_traced_memory_mb = 62.47 MB`), with `TaskStore` warm checkpointing hitting `5/5` stages and preserving identical `scientific_payload_sha256`.

![MatterCU Issue #27 EPI Pilot](../benchmarks/results/fig25_issue27_epi_summary.png)

Sealed archive: [issue27_epi_pilot_summary.json](../benchmarks/results/issue27_epi_pilot_summary.json) (`50,526` bytes, file SHA-256 `d68e4ebaef41393e08516938bcb0c7101f656617a39467d6dfbe9f061ab2ee50`, `scientific_payload_sha256 = 2e586e8ee7f9650a38dc64deec7aba327c4f189de8810ef10cdeb6aac0caa518`). [Pilot script](../benchmarks/run_issue27_epi_pilot.py) · [EPI tests](../tests/test_issue27_epistemic_physics_inference.py)

---

<a id="issue28-sc-research-roadmap-cycle1"></a>
## 34. Issue #28 · SC Research Roadmap — Bounded Research Cycle 1 (`mattercu.research`)

- **Goal & Guardrails**: Operationalize the stepwise North Star discovery roadmap (`R0`–`R5`, `mattercu sc research`) with persistent lightweight knowledge records ([contracts/research.py](../src/mattercu/contracts/research.py)) and a live local CPU **First Bounded Research Cycle** reusing existing `#18/#25/#26/#27` solvers — without fabricating ambient room-temperature discoveries (`ambient_room_temp_candidates_promoted = 0`, `experimental_discovery_claimed = False`), conflating finite-cluster ED with macroscopic $T_c$, or bypassing missing Track A `#18 SC3` EPW/Eliashberg physics with toy proxies.

| Stage | Core Module / Artifacts | Key Quantitative Findings | Status & Epistemic Bound |
| --- | --- | --- | --- |
| **R0 Evidence Map & Controls** | [`research/cycle.py`](../src/mattercu/research/cycle.py) | `16` SC0 conditions (`6` measured SC, `9` censored `no_sc_observed` floors `1.8–4.2 K`, `1` excluded virtual scan); `7/7` EPI checks | Track A (`MgB2`/hydrides) strictly `blocked_pending_sc3_epw_eliashberg`; target $T_c$ withheld |
| **R1 Regime Discrimination** | [`research/cycle.py`](../src/mattercu/research/cycle.py) | Live `PairingAD` `B1g`: `La3Ni2O7` baseline ($\lambda = 1.000, T_{\mathrm{pair}} = 65.71\text{ K}$) vs weak control ($\lambda = 0.030$, `no_crossing`) | Plus 3 condition-matched intra-family contrasts (`La3Ni2O7`, `La2CuO4`, `NdNiO2`) |
| **R2 `H-R2-1` ($t_\perp$ Crossover)** | `PairingAD` + Kanamori 2-site ED | ED $\|S_z^{d_{z^2}} S_z^{d_{z^2}}\|$ rises monotonically (`0.501 -> 0.527`); RPA `B1g` peaks at $t_\perp = 0.587\text{ eV}$ (`0.934 -> 0.624`), `A1g` peaks at `0.75 eV` (`0.993 -> 0.934`) | **Refuted** naive monotone `t_perp` claim at fixed filling (`n=1.50`); finite-mesh $\Delta_{e_g}$ diff `0.470` (`12x12` vs `14x14`) logged |
| **R2 `H-R2-2` ($Z$ Stiffness Dome)** | `PairingAD` + `PhaseCoherenceSolver` | Narrowing $Z$ (`1.00 -> 0.21`) lifts $\lambda_{B_{1g}}$ (`0.310 -> 2.367`) while cutting $5\text{ K}$ $\rho_s$ (`0.0844 -> 0.0335 eV`) | `supported_in_domain`: locates intermediate-$Z$ ideal window `[0.35, 0.70]` (peak proxy scale at $Z=0.55$, NOT experimental $T_c$) |
| **R4–R5 Frontier & Journal** | [Research Journal](sc_research_journal.md) | `2` baseline references (`La3Ni2O7 20 GPa`, `NdNiO2 5WF`), `1` deferred (`MgB2`), `1` excluded (`2-site dimer ED`), **`0` RT-ambient promoted** | Next Cycle 2 via `#27 EPI`: `cycle2_secno_strain_only_p0_vs_crpa_u` (`0.621 bits/cost`) |

- **Telemetry & Determinism**: Cold bounded cycle finishes in `0.96 s` (`peak_traced_memory_mb = 17.00 MB`) with `4/4` `TaskStore` warm checkpoint replay matching `scientific_payload_sha256` exactly.

![MatterCU Issue #28 SC Research Cycle 1](../benchmarks/results/fig26_issue28_sc_research_cycle1.png)

Sealed archive: [issue28_sc_research_cycle1_summary.json](../benchmarks/results/issue28_sc_research_cycle1_summary.json) (`29,692` bytes, file SHA-256 `a867d1961d96d4263ad01cdc7397d045158bafc6c16873a79cbb7a4ddb5554e9`, `scientific_payload_sha256 = 5371815f4175193f4e988ebf220e7cb1884bccdcae39f288cf741c4e60eb1104`). [Cycle 1 script](../benchmarks/run_issue28_sc_research_cycle.py) · [Research journal](sc_research_journal.md) · [Issue #28 tests](../tests/test_issue28_sc_research_roadmap.py)

---

<a id="issue29-digital-superconductor-lab"></a>
## 35. Issue #29 · MatterCU Digital Superconductor Lab (`mattercu.dsl`, DSL0–DSL5)

- **Goal & Three-Tier Guardrail**: Operationalize reproducible virtual superconductor experiments (`mattercu sc digital-lab`) separating **Tier A Phenomenology** (`DSL3` London/GL & `DSL4` relaxational TDGL), **Tier B Microscopic Emergence** (`DSL0` BCS, `DSL1` attractive Hubbard ED, `DSL2` stiffness/KT-RG, `DSL4` Kubo $\sigma(\omega)$), and **Tier C Material Prediction** (`DSL5`), with `macroscopic_tc_claimed_from_finite_ed = False`, `room_temp_ambient_material_claimed = False`, and `phenomenology_used_as_microscopic_proof = False` enforced in [contracts/dsl.py](../src/mattercu/contracts/dsl.py).

| Stage | Core Module | Primary Quantitative Benchmark & Controls | Tier & Verification Status |
| --- | --- | --- | --- |
| **DSL0 Audit & BCS** | [`dsl/audit.py`](../src/mattercu/dsl/audit.py), [`dsl/bcs.py`](../src/mattercu/dsl/bcs.py) | Separates classical spin MC vs missing fermionic DQMC (`pending_external_solver`). BCS ($\lambda=0.3, \omega_c=40\text{ meV}$): $\Delta(0)=2.8576\text{ meV}$, $T_c^{\mathrm{MF}}=18.7759\text{ K}$, $2\Delta(0)/k_B T_c=3.5322$; GL-256 vs `quad` `2.84e-14 K`, $\Delta F<0$, $\lambda\le 0$ vanish | Tier B (`mean_field_instability`) · `validated_in_domain` |
| **DSL1 Attractive Hubbard ED** | [`dsl/hubbard_lab.py`](../src/mattercu/dsl/hubbard_lab.py) | 2-site analytic parity `6.66e-16`, `t=1e-4` atomic limit `0.0`, JW $2\times 2$ parity `2.66e-15`, decoupled 8-site bilayer `3.38e-14`, canonical-vs-matched-GC ($n=0.5$), exact half-filling Shiba `|P_s - S_CDW(pi,pi)| = 8.10e-15`, non-monotonic bilayer $t_\perp$ crossover (`H-DSL-3` flagged `ambiguous`) | Tier B (`finite_cluster_pairing`) · `finite_size_diagnostic_only` |
| **DSL2 Stiffness & KT-RG** | [`dsl/coherence.py`](../src/mattercu/dsl/coherence.py) | `ring_4site` Peierls twist vs Kubo parity `1.75e-7`, $\Phi_0$ periodicity `2.66e-15`, 2-site pair hopping $2t^2/|U|$ rel err `0.0098` at $|U|/t=20$, `#25 SIS` Ward `1.33e-4`, KT-RG jump verified | Tier B (`thermodynamic_phase_transition`) · `validated_in_domain` |
| **DSL3 EM Phenomenology** | [`dsl/electromagnetic.py`](../src/mattercu/dsl/electromagnetic.py) | 1D bulk London slab max err `3.84e-5` ($\chi_{\mathrm{eff}}=-0.8000$ vs thin-film `-0.0131`, normal `0.0`); 1D ring $h/(2e)$ periodicity `0.0` & gauge `8.88e-16`; 2D $25\times 25$ Type-II GL vortex ($\kappa=2.0, B_{\mathrm{ext}}=0.25$): `w=1.0`, $|\psi_{\mathrm{core}}|=2.24e-14$, gauge `0.0`, `div(j)=1.01e-6`, radial ODE RMSE `0.0016` | Tier A (`macroscopic_electromagnetic_phenomenology`) · `phenomenological_reference_only` |
| **DSL4 Kubo & TDGL** | [`dsl/transport.py`](../src/mattercu/dsl/transport.py) | Exact Kubo optical f-sum rule max err `2.22e-16` across 4 clean/dirty regimes (`U=0` clean Drude `1.0000` $\to$ disorder `0.6361x`); GL $J_c = 2/(3\sqrt{3})$ parity `5.55e-17`; real-time TDGL `dt` convergence `6.92e-11`, Lyapunov dissipation balance `6.36e-6`, $q=1.40$ collapse to `3.46e-3` | Tier B Kubo / Tier A TDGL · `validated_in_domain` |
| **DSL5 Autonomous & EPI** | [`dsl/autonomous.py`](../src/mattercu/dsl/autonomous.py) | Evaluates `5` falsifiable hypotheses (`4 supported_in_domain`, `1 ambiguous` non-monotonic `H-DSL-3`), `#27 EPI` ranks `dsl_next_ed_6site_disorder_kubo` (`1.7231 bits/cost`), `dsl_next_dqmc_sign_free_attractive_6x6_8x8` (`0.8016 bits/cost`), `dsl_next_sc3_epw_mgb2_track_a` (`0.5734`); **`0` ambient RT promoted** | Tier C (`finite_cluster_pairing`) · `pending_external_solver` |

- **Telemetry, Determinism & HDF5**: All `14/14` validation checks pass in `2.77 s` (`peak_rss_mb = 226.125 MB`), with `TaskStore` warm checkpointing, HDF5 raw array export, and exact same-host `scientific_payload_sha256` replay verified.

![MatterCU Issue #29 Digital Superconductor Lab](../benchmarks/results/fig27_issue29_dsl_pilot.png)

Sealed archive: [issue29_dsl_pilot_summary.json](../benchmarks/results/issue29_dsl_pilot_summary.json) (`483,193` bytes, file SHA-256 `c8b4a5bc67947d7f6c053425a931ee8e5095cfba8b588ed552c97ccf3c1d80b1`, `scientific_payload_sha256 = 603b1b520d3f6e97fad2f616372f6eae4e8b6e09de8a21a0a2b828b207704942`). [Pilot script](../benchmarks/run_issue29_dsl_pilot.py) · [Research journal](sc_research_journal.md) · [Issue #29 tests](../tests/test_issue29_digital_superconductor_lab.py)

---

<a id="issue30-gqmc-solver"></a>
## 36. Issue #30 · Gravity-Inspired Quantum Many-Body Solver (`mattercu.gqmc`)

Bounded implementation and reproducible validation of [Issue #30](https://github.com/HainaHuang729/NickelSim/issues/30) across Layer-0 contracts ([contracts/gqmc.py](../src/mattercu/contracts/gqmc.py)), two-sided column-pivoted QR UDT stabilization & $2N \times 2N$ block-preconditioned unequal-time Green's matrices ([stabilization.py](../src/mattercu/gqmc/stabilization.py)), `HubbardDQMCSolver` ([dqmc.py](../src/mattercu/gqmc/dqmc.py)), `ContinuousHubbardHMC` ([hmc.py](../src/mattercu/gqmc/hmc.py)), 2D FFT / off-diagonal SVD kernels ([kernels.py](../src/mattercu/gqmc/kernels.py)), CLI (`mattercu gqmc audit|run`), and pilot orchestration ([pilot.py](../src/mattercu/gqmc/pilot.py)).

![MatterCU Issue #30 GQMC Pilot](../benchmarks/results/fig28_issue30_gqmc_pilot.png)

### Epistemic Status & Explicit Guardrails (`GQ0–GQ6`)

| Stage / Capability | Epistemic Label | Observed Verification / Guardrail |
| --- | --- | --- |
| `GQ0_ed_and_dqmc_reference` | `baseline` | Exact $U=0,\beta t=20$ equal/unequal-time UDT errors `7.77e-16` / `2.22e-16`; $t=0,\beta=1$ atomic $\langle n_\uparrow n_\downarrow\rangle = 0.4361 \pm 0.0231$ vs `0.4404`; `2x2` 4-chain DQMC (`dtau=0.05`) agrees with exact grand-canonical `ExactFermionCluster` ED across all 7 observables (`P_s = 0.6754 +/- 0.0223` vs ED `0.6660`, `<n> = 0.5271 +/- 0.0217` vs ED `0.5107`, $\chi_{\mathrm{pair}} = 0.9218 \pm 0.1785$ vs ED `0.9402`); half-filling Shiba `|P_s - S_CDW|` = `6.66e-16` (ED) / `0.0763 +/- 0.0450` (DQMC). |
| `GQ1_woodbury_delayed_gemm` | `validated_optimization` | RNG-locked `2x2` parity: bit-identical HS fields, `0.00e+00` Green's diff across `full_recompute`, `sherman_morrison_rank1`, and `woodbury_delayed_gemm` (`k=4`), UDT drift `<= 8.19e-14`. On `4x4` ($\beta t=2$): `288.9 sweeps/s` (`95.0 ESS/s`, rank-1) and `238.9 sweeps/s` (`78.6 ESS/s`, delayed `k=8`) vs `5.1 sweeps/s` (`full_recompute`); on `8x8`: `46.2`/`46.7 sweeps/s` (`k=8`/`k=16`, `32.4`/`32.7 ESS/s`) vs `37.3 sweeps/s` (`rank-1`). |
| `GQ2_continuous_hmc` | `research_hypothesis` | Analytical gradient vs central FD max error `1.28e-09`; Leapfrog/Omelyan time-reversibility `2.71e-16` / `2.64e-16` (`acc=1.000`, `2x2` $P_s = 0.6273 \pm 0.0313$ / $0.6313 \pm 0.0352$ vs ED `0.6660`). Fictitious HMC time is strictly a sampling coordinate, not physical dynamics. |
| `GQ3_fft_poisson_screened_kernel` | `validated_optimization` | 2D periodic screened Yukawa `rfft2` vs $O(N^2)$ direct max parity error `1.22e-15`; `2.59x` speedup at `32x32` (`N=1024`, `0.212 ms -> 0.082 ms`). Applies only when explicit long-range screened terms are present. |
| `GQ4_block_low_rank_compression` | `research_hypothesis` | `8x8` off-diagonal `16x16` SVD ranks at `tol=1e-4` (`1e-2`): metallic $U=0$ `16/16` (`15/16`), intermediate $U=-4$ `13/16` (`7/16`), gapped $U=-6$ `13/16` (`6/16`). Honestly rejects unconditional $\mathcal{H}$-matrix compression in metallic regimes. |
| `GQ6_attractive_sign_free_and_repulsive_sign` | `baseline` | Sign-free balanced attractive `4x4` (`U=-4, mu=-2.5`): `<sign> = 1.0000`, $P_s = 0.7658 \pm 0.0199 \to 1.1205 \pm 0.0477$ and $\chi_{\mathrm{pair}} = 0.9963 \to 2.1483$ ($\beta t = 2 \to 4$), `8x8`: $P_s = 0.7563 \pm 0.0123 \to 1.5124 \pm 0.2598$. Repulsive doped `4x4` (`U=+8, mu=+2.0`): `<sign>` decays from `1.0000` ($\beta t=1$) $\to 0.9429 \pm 0.0404$ ($\beta t=2$) $\to 0.7857 \pm 0.0360$ ($\beta t=3$) $\to 0.2714 \pm 0.0821$ ($\beta t=4$). |
| `external_smoqydqmc_jl_and_cuda_gpu` | `unsupported` | Local environment has no Julia / `SmoQyDQMC.jl` or CUDA/JAX GPU backend; anti-overclaim flags (`claims_fmm_or_gpu_eliminates_sign_problem`, `claims_imaginary_or_hmc_time_is_real_dynamics`, `claims_toy_model_solves_real_material_tc`) all enforced `False`. |

Sealed archive (`7/7` checks passed in `40.29 s`, peak RSS `220.4 MiB`, deterministic same-OS replay `replay_match=True`): [issue30_gqmc_pilot_summary.json](../benchmarks/results/issue30_gqmc_pilot_summary.json) (`89,665` bytes, file SHA-256 `64e064a4b0e75bc267e73a6bd123ee5463fcb33c32a7999e9edcc5c2acd4cbcd`, `scientific_payload_sha256 = 441d4afb369f478679b0079f08499c7e657f898ebf6cf15d19129c2679ea0672`). [Pilot script](../benchmarks/run_issue30_gqmc_pilot.py) · [Research journal](sc_research_journal.md) · [Issue #30 tests](../tests/test_issue30_gqmc_solver.py)

---

<a id="issue31-sc3-predictive-loop"></a>
## 37. Issue #31 · Predictive Superconductivity Loop (`mattercu.sc3`)

Bounded implementation and reproducible validation of [Issue #31](https://github.com/HainaHuang729/MatterCU/issues/31) across Layer-0 contracts ([contracts/sc3.py](../src/mattercu/contracts/sc3.py)), Matsubara Migdal–Eliashberg solvers ([eliashberg.py](../src/mattercu/sc3/eliashberg.py)), real Quantum ESPRESSO `7.6` (`phy-gpus`, PseudoDojo NC-SR-04 PBE) DFPT conventional loop ([conventional.py](../src/mattercu/sc3/conventional.py)), multi-size fermionic DQMC superfluid stiffness & Track B causal $U(i\nu_n)$ BSE ([manybody.py](../src/mattercu/sc3/manybody.py)), `#19`-wrapped P1 promotion gates ([promotion.py](../src/mattercu/sc3/promotion.py)), CLI (`mattercu sc3 audit|run`), and pilot orchestration ([pilot.py](../src/mattercu/sc3/pilot.py)).

![MatterCU Issue #31 SC3 Predictive Superconductivity Loop](../benchmarks/results/fig29_issue31_sc3_predictive_loop.png)

### 37.1 P0-A Blind Conventional Superconductivity Loop (Fixed $\mu^*=0.10$, Zero Target-$T_c$ Fitting)

All conventional benchmarks decouple target-blind DFPT/Eliashberg prediction (`predict_conventional_epc_blind`, `blind_prediction_sha256`) from unblinded evaluation (`evaluate_conventional_epc_predictions`) using real Quantum ESPRESSO `7.6` DFPT (`pw.x`, `ph.x`, `q2r.x`, `matdyn.x`) $\alpha^2 F(\omega)$ spectra executed on `phy-gpus` ([Slurm templates](../benchmarks/sc3_epc_slurm/), [harvested archive](../data/sc3_epc/sc3_epc_manifest.json)) with fixed $\mu^*=0.10$ and `[0.10, 0.13]` sensitivity bounds. Numerics check passes at `0.0` relative drift (`240` vs `360` Matsubara frequencies), weak-coupling BCS ratio `3.611` at $\lambda=0.28$, and `0.0 K` sub-threshold control at $\lambda=0.05$.

| Material (`split`) | $\lambda_{\mathrm{ep}}$ | $\omega_{\log}$ (K) | $T_c^{\mathrm{AD}}$ (K) | $T_c^{\mathrm{iso}}$ / $T_c^{\mathrm{aniso}}$ (K) | $T_c^{\mathrm{primary}}$ `[band]` (K) | $T_c^{\mathrm{exp}}$ (K) | Rel. err | Bare cov. | Validation tier & honest `#27 EPI` note |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| `Al` (`calibration`) | 0.4525 | 295.71 | 2.38 | 2.19 / — | `2.19` `[1.13, 2.19]` | 1.18 | 85.7% | Yes | `model_validated`; `ec60/q4` (`1.024 K`) vs `ec80/q6` (`2.191 K`, $\Delta T_c=1.167\text{ K}$) |
| `Cu` (`calibration`) | 0.1566 | 207.42 | 1.28e-9 | 0.00 / — | `0.00` `[0.00, 0.00]` | None | 0.0% | Yes | `model_validated`; non-SC negative control ($\le 0.01\text{ K}$) |
| `Pb` (`sealed_holdout`) | 0.9843 | 60.21 | 4.37 | 4.35 / — | `4.35` `[3.51, 4.35]` | 7.19 | 39.4% | No | `model_validated`; scalar-rel PBE omits strong spin-orbit coupling |
| `Nb` (`sealed_holdout`) | 1.4729 | 97.20 | 12.51 | 15.90 / — | `15.90` `[13.39, 15.90]` | 9.25 | 71.9% | No | `model_validated`; harmonic PBE omits spin fluctuations / Kohn softening |
| `MgB2` (`sealed_holdout`) | 0.6534 | 748.82 | 22.48 | 21.79 / `30.79` | `30.79` `[26.74, 30.79]` | 39.20 | 21.4% | No | `model_validated`; `uses_empirical_projection=True` (2-band coarse `4x4x2` `q`-grid; EPW rank-10 segfaulted after `Calculating kgmap`) |
| `H3S` `200 GPa` (`sealed_holdout`) | 3.3450 | 405.78 | 120.06 | 203.73 / — | `203.73` `[177.50, 203.73]` | 195.00 | 4.5% | Yes | `model_validated`; `is_dynamically_stable=False` (`-708.5 cm-1` boundary mode; see `268 GPa` check below) |
| `D3S` `200 GPa` (`sealed_holdout`) | 3.5222 | 234.09 | 72.18 | 147.26 / — | `147.26` `[127.83, 147.26]` | 147.00 | 0.2% | Yes | `model_validated`; `is_dynamically_stable=False` (`-503.5 cm-1` boundary mode) |
| `LaH10` `170 GPa` (`sealed_holdout`) | — | — | — | — | `None` | 250.00 | — | — | `pending`; `129` imaginary harmonic modes down to `-364.0 cm-1` (requires anharmonic SSCHA) |

- **Holdout Summary**: `7/8` evaluated with real DFPT (`5` holdouts evaluated: MAE `5.38 K`, overall holdout MRE `27.49%`, **non-hydride holdout MRE `44.26%`**, hydride isotope-pair MRE `2.32%`, independent-family MRE `33.78%`). Pure holdout bare `[mu* + num + exp]` coverage is **`40.0%` (`2/5`: `H3S`, `D3S`)** vs calibration `100%` (`2/2`) and all-evaluated `57.14%` (`4/7`). Strict stability/empirical-projection gating yields **`material_blind_validated_count = 0`** (`p0a["status"] = "model_validated"`), so strict check `p0a_sealed_holdout_physical_adequacy` **honestly fails (`5/6` overall)**.
- **Zero-Imaginary-Mode Hydride Pressure Audit (`268.01 GPa`, `06b_h3s_d3s_stable`)**: Harmonic-stable (`n_imaginary = 0` across `4,956` modes) `H3S` yields $\lambda=1.860, \omega_{\log}=1260.5\text{ K}, T_c^{\mathrm{iso}}=215.76\text{ K}$ (`2\Delta_0/k_B T_c = 4.50`), and `D3S` yields $\lambda=1.852, \omega_{\log}=954.7\text{ K}, T_c^{\mathrm{iso}}=158.61\text{ K}$ (`H/D` $T_c$ isotope ratio `1.360`).

### 37.2 P0-B Many-Body Superfluid Stiffness, Pairing Domain & Causal `U(iw)` BSE

- **Multi-Size Fermionic DQMC Stiffness ($U=-4t$, `L=4,6,8` local + `L=12` `phy-gpus`)**: Exact Ward residual `|<-Kx> - Lambda_L| <= 0.000553` across `L=4,6,8` and `<= 0.000106` on `L=12` (`phy-gpus`), `U=0` normal-metal `8x8` control gives $D_s/\pi = -0.00373$ vs finite-$\omega_1$ `Drude = 0.1262` (`ward = 0.000283`), `4`-site ring twist vs Kubo parity error `6.82e-7`, and half-filling `4x4` Shiba control maintains `P_s = 1.550 +/- 0.334` vs `S_CDW(pi,pi) = 1.326 +/- 0.350` (`D_s/pi = -0.0017 +/- 0.0266`), with explicit scope disclosures (`bkt_transition_crossed = False`, `trotter_extrapolation_performed = False`, `autocorrelation_ess_computed = False`).
- **Pairing-vs-Coherence & Track B Causal `U(iw)` BSE**: Fixed-bandwidth (`t=1`) $|U|/t = 1 \to 16$ scan confirms $D_s^{\mathrm{Kubo}}/t$ decreases with strong pair localization while $|E_{\mathrm{bind}}|/t$ rises; the `966.7 K` proxy is explicitly rejected (`claims_966k_proxy_as_tc = False`). On `NdNiO2` (`ndnio2_wannier90_hr.dat`, 5 WF), particle-number bisection constrains Ni $3d$ band-4 filling to `(9.0, 8.8, 8.5)` (`d^9` `n=9.0` at $\mu=-0.2437\text{ eV}$: `lambda_RPA=0.468`, `lambda_BSE=0.536`, flagging the former unconstrained median shift `-2.00 eV` as a `9.22x` low-filling artifact) and scopes the causal plasmon-pole kernel honestly as `numerical_verified` (`is_material_specific_crpa = False`, `claims_eigenvalue_is_tc = False`).

### 37.3 P1 Unified Promotion Gates & Reproducible Verification

- **P1 Gate Matrix**: `24` total conditions audited (`#19` correlated-oxide atlas wrapped read-only + `8` Track A specs): `0` `material_blind_validated`, `7` `model_validated`, `17` `pending` (preserving all unresolved `U(w)`/stiffness/hull fields as explicit `solver_pending` without default-fill), `10` `excluded`, `11` `deferred`, `3` `experimental_verification_required`, and **`0` ambient room-temperature computational discoveries promoted**. Uses numeric `pressure_gpa`, Goldberg `compute_pareto_ranks`, and `5/5` synthetic positive/negative gate discriminator controls (`all_discriminator_controls_passed = True`).

```sh
VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m mattercu.cli sc3 run --compare-scientific benchmarks/results/issue31_sc3_validation_summary.json
ruff check --line-length 110 src/mattercu/contracts/sc3.py src/mattercu/sc3 benchmarks/run_issue31_sc3_pilot.py tests/test_issue31_sc3_predictive_loop.py
ruff format --check --line-length 110 src/mattercu/contracts/sc3.py src/mattercu/sc3 benchmarks/run_issue31_sc3_pilot.py tests/test_issue31_sc3_predictive_loop.py
.venv/bin/python -m pytest -q tests/test_issue7_architecture_boundaries.py tests/test_issue31_sc3_predictive_loop.py
```

Sealed archive (`5/6` checks passing with `p0a_sealed_holdout_physical_adequacy=False`, deterministic same-OS replay `replay_match=True`): [issue31_sc3_validation_summary.json](../benchmarks/results/issue31_sc3_validation_summary.json) (`123,572` bytes, file SHA-256 `e961d5ffe8c6b234927f46c52c995c0931d3f506c83c9ef9b3b979074e8dd124`, `scientific_payload_sha256 = dcba54bd55687129d458d55d4166349ac85a54e7b09c54ce9e734bd770a4291b`). [Pilot script](../benchmarks/run_issue31_sc3_pilot.py) · [Research journal](sc_research_journal.md) · [Issue #31 tests](../tests/test_issue31_sc3_predictive_loop.py)
