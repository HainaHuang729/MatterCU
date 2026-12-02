# Issue #4 & #5 · MatterCU (formerly NickelSim) Platform Architecture Audit & Capability Matrix

This document audits MatterCU's (`src/mattercu/`, formerly `NickelSim`) existing modules against the CU-Suite-inspired 8-layer architecture proposed in Issue #4, defines strict module dependency boundaries, records technical debt, and separates **Implemented**, **Planned**, and **Unverified** capabilities.

---

## 1. Eight-Layer Architecture Mapping & Dependency DAG

```mermaid
flowchart TB
    Discovery["Discovery (screening, phase)"] --> Inference["Inference (uncertainty, sample_constraints, joint_inversion)"]
    Discovery --> Emulator["Emulator (backends, gpu_backend, emulator)"]
    Inference --> Spectroscopy["Spectroscopy (rixs, lswt, scattering, platform.observables)"]
    Spectroscopy --> Quantum["Quantum (hamiltonian, cluster_multiplet, schur_embedding, bilayer_embedding, differentiable)"]
    Spectroscopy --> Dynamics["Dynamics (spin, montecarlo)"]
    Quantum --> Electronic["Electronic (qe, wannier90, tb2j, phonopy, abinitio_params)"]
    Dynamics --> Quantum
    Electronic --> Structure["Structure (crystal, materials, strain, symmetry)"]
    Contracts["Platform Core (platform.contracts, platform.registry)"] -. cross-cutting .-> Spectroscopy
    Contracts -. cross-cutting .-> Inference
    Contracts -. cross-cutting .-> Discovery
```

### Dependency Rules
1. **Acyclic upward dependencies**: `structure -> electronic -> hamiltonian/spin/montecarlo -> spectroscopy/rixs/platform.observables -> uncertainty/joint_inversion/emulator -> phase/screening/platform.materials_discovery`.
2. **Cross-cutting contracts without circular imports**: `mattercu.platform.contracts` (`MaterialState`, `HamiltonianSpec`, `ExperimentSpec`, `ObservableResult`, `ProvenanceRecord`) depends only on stdlib + `numpy` + `constants`/`prediction_config`. Deprecated `nickelsim.*` imports alias `mattercu.*` with zero physics divergence.
3. **External GPL isolation**: `qe.py`, `wannier90.py`, `edrixs_interface.py` communicate solely via input/output files and subprocesses; no GPL library is linked or vendored into BSD-3-Clause code.

---

## 2. Module Audit & Technical Debt

| Layer | Existing Modules | Audit Finding & Boundaries |
| :--- | :--- | :--- |
| **Structure** | `structure/` | 3D lattice, CIF/POSCAR/XYZ, supercells, strain/doping, neighbor shells cleanly isolated. |
| **Electronic** | `electronic/` | Real CHPC QE 7.6 + Wannier90 3.1.0 + TB2J 0.9.22 + Phonopy 4.13.0 verified on $\mathrm{NdNiO_2}$. Debt: `La3Ni2O7` live CHPC `hp.x` + Wannier run pending. |
| **Quantum** | `hamiltonian/`, `rixs/` (`cluster_multiplet`, `schur_embedding`, `bilayer_embedding`, `differentiable`) | FP64 ED, exact Slater–Condon ($1.63\times 10^{-13}$ eV vs live EDRIXS 0.3.0), Feshbach/Schur + Block Lanczos ($7.58\times 10^{-14}$), 23-parameter Daleckii–Krein + implicit AD ($3.33\times 10^{-8}$). Note: full $\mathrm{Ni_2O_{11}}$ Quanty basis reproduction remains open due to $O(10^6+)$ Hilbert size without truncated CI/DMRG. |
| **Dynamics** | `spin/`, `montecarlo/`, `spectroscopy/lswt.py` | Implicit-midpoint LLG (verified on NVIDIA L40S JAX), Parallel Tempering, Colpa LSWT, Parseval FFT $S(\mathbf{q}, \omega)$. |
| **Spectroscopy** | `spectroscopy/`, `rixs/`, `platform/observables.py` | Distinct transition operators per technique: RIXS (Kramers–Heisenberg), XAS (dipole $2p\to 3d$), XPS (sudden $2p$ photoemission into $2p^5 3d^n$ + screening CT), Raman (Fleury–Loudon $B_{1g}/A_{1g}$ two-magnon + Elliott–Thorpe interaction & Stokes/anti-Stokes phonon), INS (transverse form factor). |
| **Inference** | `uncertainty/`, `rixs/joint_inversion.py` | Woodbury rank-$r$ GP ($2.34\times 10^{-13}$ parity), Poisson CCD, MCMC / HMC / IS / SBI, SBC uniformity, PPC, 6-probe ablation, `FreeGPMasqueradeError`. |
| **Emulator & HPC** | `backends/`, `rixs/gpu_backend.py`, `rixs/emulator.py` | Orthogonal numerical modes (`strict`/`balanced`/`fast`/`ensemble`), L40S CUDA parity (`2.22\times 10^{-16}`), ResMLP + ARD-GP multi-fidelity emulator with OOD native fallback. |
| **Discovery** | `phase/`, `screening/` | 2D PhaseDiagramEngine + Pareto screening. Debt: inverse-design loop using cross-observable targets stays planned until M4/M5 of Issue #4. |

---

## 3. Explicit Capability Matrix (`Implemented` / `Planned` / `Unverified`)

| Capability | Status | Evidence / Boundaries |
| :--- | :--- | :--- |
| Crystal / Supercell / Strain / Presets | **Implemented & Verified** | `tests/test_structure.py` + CHPC $\mathrm{NdNiO_2}$ |
| QE / Wannier90 / TB2J / Phonopy pipeline | **Implemented & Verified** | CHPC `NdNiO2` live run (`d967bd7`) |
| Colpa LSWT, LLG (CPU & CUDA L40S JAX), PT MC | **Implemented & Verified** | L40S `2.19e-14` trajectory parity (`fig10`) |
| Ni $L_3$ RIXS & XAS (`Atomic`, `NiOCluster`, `FeshbachSchur`) | **Implemented & Verified** | `1.63e-13` eV vs live CHPC EDRIXS `0.3.0`; FP64 Schur parity `7.58e-14` |
| Unified Contracts & `nickelsim doctor` | **Implemented (Issue #4 M0)** | `nickelsim.platform.contracts`, `nickelsim.platform.registry` |
| Independent XPS ($2p$), Raman (Two-Magnon + Phonon), INS | **Implemented (Issue #4 M2)** | Sudden sum rule (`6.0`), Fleury–Loudon $B_{1g}/A_{1g}$, Stokes/anti-Stokes ratio |
| Cross-Observable Blind Prediction (XPS/Raman $\leftrightarrow$ INS/RIXS) | **Implemented & Verified Synthetically** | Validated on shared microscopic ground truth; anti-leakage enforced |
| Raw Experimental Counts Blind Benchmark on $\mathrm{La_3Ni_2O_7}$ | **Unverified** | Evaluated against published peak landmarks (`1.60 eV`) & virtual CCD; raw beamline counts not yet imported |
| Real-space ARPES / Electronic DMFT Internal Solver | **Planned** | External Wannier/DFT downfolding only; no native DMFT impurity solver |
| Automated Cross-Material Inverse Design (`#4 M5`) | **Implemented (Issue #4 M5)** | Pareto inverse design (`run_inverse_materials_design`), 6-channel cost-aware beamtime EIG optimizer & OOD anomaly trigger (`optimize_experimental_beamtime`) |
| Cross-Material Extrapolation Suite (`#4 M4`) | **Implemented (Issue #4 M4)** | Verified across bilayer $\mathrm{La_3Ni_2O_7}$, $\mathrm{NdNiO_2}$, $\mathrm{La_2CuO_4}$, and $d$-wave altermagnet (`<1e-13` nodal/C4T); explicit $P=20$ GPa & cross-family negative results |

---

## 4. M5 Ecosystem Modularity Evidence Decision (Single Monorepo vs Multi-Repo Split)
Based on Issues #2, #3, #4, and #5 evidence:
- All 8 architectural layers (`Structure -> Electronic -> Quantum/Dynamics -> Spectroscopy -> Inference -> Emulator -> Discovery`) execute cleanly with zero circular imports and optional external isolation (`jax`, `edrixs`, `phonopy`).
- Splitting `platform` or solvers into separate repositories prematurely would weaken atomic cross-layer provenance enforcement (`ProvenanceRecord`) and complicate editable HPC deployments on CHPC.
- **Decision**: Retain the **single-repository modular monorepo (`MatterCU`)** under strict acyclic DAG rules and reassess external core extraction only after `v1.0.0`.
