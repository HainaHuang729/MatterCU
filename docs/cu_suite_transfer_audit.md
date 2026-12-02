# Issue #3 M0 · CU-Suite source audit and frozen bilayer reference

The audit covers the eight repositories named in Issue #3 and one supporting repository under its redirected name. All repository metadata, source paths and descriptions below come from the supplied `cu_suite_audit_facts.json` (SHA-256 `3b407c14d9c4544140aa19c0800831bbd5412a03e9c233196fe35cce0d42b6b6`). The snapshot contains file excerpts for some modules and directory inventories for others. An inventory establishes a path's existence. Transfer decisions below are NickelSim design judgments.

## Pinned sources

Commit links use the full SHA. “Direct” means the requested name resolved without a redirect. The language column reproduces the repository-level classification, which can differ from the language of a listed file.

| Requested repository | Commit | Archive / redirect | SPDX | Primary language | Verified source paths (selection) |
| --- | --- | --- | --- | --- | --- |
| CosmoCU | [2553a4b774ce](https://github.com/HainaHuang729/CosmoCU/tree/2553a4b774ce0bf32d9c23eaa05fcc52a767b468) | Unarchived, direct | MIT | C++ | `include/cosmocu/ad_boltzmann.hpp`, `include/cosmocu/banded_ode.hpp`, `include/cosmocu/gpu_boltzmann_kernel.hpp`, `include/cosmocu/dual.hpp` |
| 21cmCU | [1b86d536d399](https://github.com/HainaHuang729/21cmCU/tree/1b86d536d399e71d0edf5fa6e5a7120a10a3dcfc) | Unarchived, direct | MIT | Python | `benchmarks/calibrate_strict_vs_fast.py`, `src/py21cmcu/batch.py`, `src/py21cmcu/interop.py` |
| ICU | [58fd999f1292](https://github.com/HainaHuang729/ICU/tree/58fd999f1292032b9b6d12278c96c60d1ba5cfb0) | Unarchived, direct | MIT | C++ | `include/icu/memory_plan.hpp`, `include/icu/lpt_pipeline.hpp`, `src/engine_cpu.cpp`, `src/engine_cuda.cu` |
| gravityCU | [eace4fad1a4f](https://github.com/HainaHuang729/gravityCU/tree/eace4fad1a4ff6c29133cde390088d4b245f4503) | Unarchived, direct | MIT | Cuda | `src/grav_checkpoint_io.h`, `src/grav_treepm_hydro.cuh`, `src/grav_cuda_fof.cu` |
| ObsCU | [4cff52c01603](https://github.com/HainaHuang729/ObsCU/tree/4cff52c016032f3f8676c3f507e46de35cc5487c) | Unarchived, direct | MIT | Python | `src/obscu/calibration.py`, `src/obscu/sbi.py`, `src/obscu/forecast.py` |
| CU-Suite | [0272559496f2](https://github.com/HainaHuang729/CU-Suite/tree/0272559496f2e342f39cc51b91066253828e079b) | Unarchived, direct | MIT | Python | `src/cu_suite/contract.py`, `src/cu_suite/cli.py`, `ARCHITECTURE.md` |
| freeknot-pk-cu | [5554c06370b5](https://github.com/HainaHuang729/freeknot-pk-cu/tree/5554c06370b592004fbeee2635dd29849a2851c8) | Unarchived, direct | NONE | Python | `src/freeknot_pk/knots.py`, `src/freeknot_pk/mcmc.py`, `scripts/run_phase1_ablations.py` |
| 21cm-reionization-emulator | [da117fc0a3eb](https://github.com/HainaHuang729/21cm-reionization-emulator/tree/da117fc0a3eba01333d6cd7b0a1fac09b3cd4ca7) | **Archived**, direct | NONE | HTML | `src/bt_history/contracts.py`, `src/bt_history/exact_history_adapter.py`, `src/bt_history/metrics.py` |
| early-galaxies-reionization-bt (supporting record) | [48fa44ad0780](https://github.com/HainaHuang729/small-scale-power-21cm/tree/48fa44ad07801ea0295acfc4f016c69ca9d8b2c8) | Unarchived, **redirects to small-scale-power-21cm** | NONE | Python | `emulator/src/bt_history/__init__.py`, `emulator/src/bt_history/contracts.py`, `scripts/audit_sampling_validation.py`, `scripts/redrawn_20261121/qa_summary.json` |

## Transferability by module

Each column gives a separate decision. “Reusable Pattern” covers general numerical or software practices. “Adapt for Many-Body RIXS” identifies the replacement physics, input or validation criterion. The final column **excludes the named cosmological kernels** from the NickelSim solver.

| Source modules | Reusable Pattern | Adapt for Many-Body RIXS | Not Applicable (Cosmology Specific) |
| --- | --- | --- | --- |
| CosmoCU · banded ODE / multipole elimination | Eliminate a structured complement while retaining its feedback on the core. | Use the retarded many-body self-energy and retain both dipole vertices and the direct complement amplitude. Test against the full FP64 resolvent. | Boltzmann multipole equations, recombination and **CMB lensing**. |
| CosmoCU · forward-mode dual numbers / host–GPU header | A small numerical kernel can have a common mathematical definition across backends. | Check parameter sensitivities against finite differences of recomputed cluster observables if derivatives are introduced. | Cosmological gradients and background integrators. |
| 21cmCU · strict/fast calibration benchmark / batching | Compare numerical modes on fixed cases and archive their measured errors. | Evaluate dense, Schur and Lanczos on identical clusters, energies, polarisations and broadening. | **21cmFAST** and reionization heating kernels. |
| ICU · memory plan / CPU and CUDA engines | Estimate workspace from problem dimensions and verify it empirically. | Count Hilbert states, nonzeros, block ranks and retained Krylov vectors. | **1LPT/2LPT/3LPT** initial-condition generation. |
| gravityCU · checkpoint I/O / TreePM and halo-finding modules | Separate persistent state and compute kernels. | A future checkpoint would identify the Hamiltonian, sector ordering, seeds and tolerance before reusing a Krylov basis. | **TreePM**, **FoF**, particle gravity and halo catalogues. |
| ObsCU · calibration / SBI / forecasting | Separate forward-model evaluations from diagnostic reports and input provenance. | Compare intensity, peak energies and integrated weights under the same RIXS geometry. | Survey likelihoods, baryon feedback and lensing models. |
| CU-Suite · contract / CLI / architecture | Identify engine revisions and hash parameter configurations. | Store the cluster convention, energy grids, polarisation and approximation used for each result. | Cross-engine cosmological transfers and Mpc-based exchange schemas. |
| freeknot-pk-cu · MCMC / ablation scripts (inventory) | Change a specified part of the calculation and identify the reference run. | Reimplement a fixed parameter sensitivity study with no fit to target RIXS. | Matter-power knots and cosmological probe likelihoods. |
| 21cm-reionization-emulator · contracts / exact-history adapter / metrics (inventory) | Define the reference quantity and its comparison metric before judging an approximation. | Use dense ED as the numerical reference and a separately sourced experimental peak for physical discrepancy. | Neutral-hydrogen history emulation and 21-cm power spectra. |
| small-scale-power-21cm · emulator subtree / figure QA records (inventory) | Link a displayed result to a numerical validation record. | Generate the RIXS figure and its tabulated values from the same archived run. | Early-galaxy constraints and reionization figures. |

**Complexity.** CosmoCU's $O(\ell_{\max})$ block-tridiagonal Schur sweep uses a narrow-banded ODE Jacobian and fixed-size multipole couplings. Its banded LU header gives $O(N k_l(k_l+k_u))$ work for lower and upper bandwidths $k_l,k_u$. Many-body Hilbert partitions can produce dense blocks or sparse factors with fill-in. For example, dense factorization of the shifted $Q$ block costs $O(N_Q^3)$ before solving for the coupling columns. Krylov work depends on matvec cost, block rank, iteration count and reorthogonalization. The cosmological result gives **no general $O(N)$ guarantee** for RIXS. Measure wall time and memory for each model and solver. Python allocation peaks measured with `tracemalloc` have a different scope from process RSS or accelerator memory.

**Licensing and attribution.** NickelSim uses BSD-3-Clause. MIT repositories permit reuse with attribution and preservation of their copyright and permission notices when copying substantial portions. The snapshot lists `NONE` for three repositories under `HainaHuang729`. Use those only as inspiration for independently written, clean-room numerical algorithms unless the author relicenses the material or grants explicit permission. Public visibility and shared authorship supply no license grant by themselves. [NickelSim license](../LICENSE)

## Frozen nickelate reference

**Published Ni2O11 calculation.** Chen et al. observed an excitation near 1.6 eV in La₃Ni₂O₇ Ni $L_3$ RIXS with stronger intensity for incident π polarisation. Their Quanty calculation used two corner-sharing NiO₆ octahedra, Ni $3d$ and O $2p$ orbitals, core and valence spin–orbit coupling and Slater integrals scaled from atomic Hartree–Fock values. The paper reports a less prominent high-energy peak in its own calculation and associates the calculated 1.3–1.5 eV features with several $3d$ orbitals. Its illustrated XAS uses a charge-transfer energy $\Delta=0.5$ eV. That number belongs to the authors' cluster convention. [Chen et al., *Nature Communications* 15, 9597 (2024)](https://www.nature.com/articles/s41467-024-53863-5)

**NickelSim reference.** Commit `4e6747633c42c721f28044830bfe60cd8931d060` fixes `NiOClusterRIXSModel(model_type="bilayer_ni2o_ct")`. It retains two $e_g$ orbitals on each Ni, one bridging apical O $p_z$ orbital and a Ni1 $2p$ core shell. Four valence holes span 210 initial states. Three valence holes and one core hole span 720 intermediate states. The projected model omits the other ten oxygen sites and the $t_{2g}$ orbitals of the published cluster. [NickelSim cluster Hamiltonian](../src/nickelsim/rixs/cluster_multiplet.py)

| Frozen parameter | Value (eV) | Definition in the reduced model |
| --- | --- | --- |
| `t_perp_ev` | 0.65 | Ni1–apical O and Ni2–apical O $d_{z^2}$ hoppings have signs $+$ and $-$, respectively. |
| `delta_apical_ev` | 2.0 | Apical hole on-site energy equals the mean Ni $e_g$ hole energy plus $F^0_{dd}+\Delta_{\rm apical}$. |
| `F0_dd_ev`, `F2_dd_ev`, `F4_dd_ev` | 6.0, 9.0, 5.6 | Slater–Condon integrals on each Ni, projected onto local $e_g$. |
| `F0_dp_ev`, `F2_dp_ev`, `G1_dp_ev`, `G3_dp_ev` | 6.8, 5.6, 4.2, 2.4 | Direct and exchange core–valence integrals on Ni1. |
| Crystal field / $10Dq$ | (0.35, 1.45, 1.45, 0.00, 1.30) | Diagonal hole energies in $(z^2,xz,yz,x^2-y^2,xy)$ order. In the tetragonal convention $10Dq=E_{xy}^{h}-E_{x^2-y^2}^{h}=1.30$ eV. The projected dimer uses only the $e_g$ pair and its 0.35 eV splitting. |
| `zeta_3d_ev`, `zeta_2p_ev` | 0.083, 11.51 | Cluster input defaults. Within the pure $e_g$ projection the local $3d$ orbital angular momentum matrix vanishes. |
| `gamma_ev`, `edge_energy_ev` | 0.30, 853.0 | Retarded core-hole half-width in $z=\omega+i\Gamma$. The lowest intermediate eigenvalue is placed at 853.0 eV. |
| `zeeman_splitting_ev` | 0.000001 | Signed spin splitting used to resolve degeneracies reproducibly. |

**Reproduction checks.** Fresh FP64 dense ED with those constructor defaults gives initial excitation energies $E_1-E_0=0.005442597685$ eV and $E_9-E_0=1.732543487751$ eV (zero-based indices), and ground-state mean apical occupation $\langle n_{\rm ap}\rangle=0.071643579090$. At 20 K the model's unnormalised $z$-polarised XAS at 853.0 eV is 0.157702196851 in internal intensity units. The quoted eigenvalue differences are fingerprints of the Hamiltonian. A RIXS peak also depends on its matrix element, incident energy and broadening.

The M2 label `literature_baseline_frozen` records the target-aware selection of a reference system before the ablations. The 1.60 eV experimental landmark enters the evaluation metric. No target-spectrum fit or independent blind prediction follows from this comparison. The existing external EDRIXS check covers an atomic $3d^8$ manifold. Independent external-code reproduction of the full published Ni₂O₁₁ spectrum remains open. [Existing validation](validation_report.md)
