# Issue #4 & #5 · MatterCU (formerly NickelSim) Platform Architecture Audit & Capability Matrix

This document audits MatterCU's (`src/mattercu/`, formerly `NickelSim`) existing modules against the CU-Suite-inspired 8-layer architecture proposed in Issue #4, defines strict module dependency boundaries, records technical debt, and separates **Implemented**, **Planned**, and **Unverified** capabilities.

---

## 1. Eight-Layer Architecture Mapping & Dependency DAG

```mermaid
flowchart TB
    Discovery["Discovery (phase, screening, discovery)"] --> Inference["Inference (inference, uncertainty)"]
    Discovery --> Emulator["Emulator (emulator, backends)"]
    Inference --> Spectroscopy["Spectroscopy (rixs, lswt, scattering, platform.observables)"]
    Spectroscopy --> Quantum["Quantum (quantum, hamiltonian)"]
    Spectroscopy --> Dynamics["Dynamics (spin, montecarlo)"]
    Quantum --> Electronic["Electronic (qe, wannier90, tb2j, phonopy, abinitio_params)"]
    Dynamics --> Quantum
    Electronic --> Structure["Structure (crystal, presets, io)"]
    Contracts["Contracts (contracts, platform.registry)"] -. acyclic foundation .-> Structure
    Contracts -. acyclic foundation .-> Quantum
    Contracts -. acyclic foundation .-> Spectroscopy
    Contracts -. acyclic foundation .-> Inference
    Contracts -. acyclic foundation .-> Discovery
```

### Dependency Rules (Enforced by CI in `tests/test_issue7_architecture_boundaries.py`)
1. **Acyclic upward dependencies**: `contracts/constants -> structure -> electronic -> hamiltonian/quantum/spin/montecarlo -> spectroscopy/rixs/platform.observables -> backends/inference/emulator -> discovery/workflows/cli`. Zero top-level `electronic <-> rixs` cycle (`run_edrixs_spectrum` in `mattercu.electronic` loads lazily via PEP 562 `__getattr__`).
2. **PEP 562 lazy package facades**: `mattercu`, `mattercu.rixs`, `mattercu.contracts`, `mattercu.quantum`, `mattercu.inference`, `mattercu.emulator`, `mattercu.backends`, `mattercu.discovery`, and legacy `nickelsim` resolve exports lazily (`import mattercu` never eagerly loads `matplotlib`, `joint_inversion`, `emulator`, or `workflows`).
3. **Pure compatibility stubs**: legacy `mattercu.rixs.<moved>` submodules (`atomic`, `cluster_multiplet`, `schur_embedding`, `bilayer_embedding`, `prediction_config`, `schemas`, `differentiable`, `sample_constraints`, `joint_inversion`, `emulator`, `gpu_backend`) and `mattercu.platform.contracts` are `< 40`-line PEP 562 re-export shims.
4. **External GPL isolation**: `qe.py`, `wannier90.py`, `edrixs_interface.py` communicate solely via input/output files and subprocesses; no GPL library is linked or vendored into BSD-3-Clause code.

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

## 4. M5 / Issue #7 Ecosystem Modularity & Split-Threshold Decision
Based on Issues #2–#7 evidence:
- All 8 architectural layers (`contracts -> structure -> electronic -> quantum/dynamics -> spectroscopy/rixs -> backends/inference/emulator -> discovery`) are now cleanly separated in-repo with CI import-boundary tests and PEP 562 lazy facades.
- **Objective Thresholds for Future Multi-Repo Extraction (Not Prematurely Split Now)**: Extract a dedicated repository only when any of the following concrete triggers occurs: (a) native compiled C++/CUDA/Rust extension kernels with independent build toolchains, (b) 100 MB–GB pre-trained weights or public beamline archives, or (c) direct library linking to GPL solvers requiring license separation. Until then, retain the **single-repository modular monorepo (`MatterCU`)**.
