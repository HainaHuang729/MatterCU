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
