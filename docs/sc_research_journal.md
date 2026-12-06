# MatterCU Superconductivity Research Journal (Issue #28)

> **Active Cycle**: `cycle_001_lno_z_tradeoff_and_r0_audit` · **Sealed Scientific SHA-256**: `5371815f4175193f4e988ebf220e7cb1884bccdcae39f288cf741c4e60eb1104`
> **Scope Guardrail**: Zero ambient-pressure room-temperature candidates promoted (`0`); Track A (`MgB2`/hydrides) remains explicitly deferred until `#18 SC3` DFPT/EPW/Eliashberg integration.

# MatterCU-SC Research Cycle 1 Note (Issue #28)

## 1. Hypotheses Tested
- **H-R2-1 (`refuted` in domain)**: Increasing isolated interlayer hopping `t_perp` monotonically raises `La3Ni2O7` bilayer pairing.
- **H-R2-2 (`supported_in_domain`)**: Reducing quasiparticle weight `Z` increases dimensionless pairing `lambda_B1g` while suppressing superfluid stiffness `rho_s`, yielding an intermediate-`Z` dome.

## 2. Live Computational Evidence & Controls
- **t_perp sweep (T=60 K, n=1.50)**: As `t_perp` rises from `0.00 -> 0.90 eV`, 2-site Kanamori ED `dz2` interlayer spin correlation strengthens monotonically (`-0.501 -> -0.527`), whereas weak/moderate bilayer RPA behaves non-monotonically: `B1g` peaks at `t_perp=0.587 eV` (`0.934`) and falls to `0.624` at `0.90 eV`, while `A1g` overtakes `B1g` at `0.75 eV` (`0.993`) before falling to `0.934`.
- **Z-renormalization sweep (L=24 stiffness @ 5 K)**: Decreasing `Z` (`1.00 -> 0.21`) lifts `lambda_B1g` (`0.310 -> 2.367`) while compressing superfluid stiffness `rho_s` (`0.0844 -> 0.0335 eV`), placing the model-conditional energy-scale trade-off peak near `Z = 0.55` (`966.7 K` upper proxy scale, NOT an experimental Tc prediction).
- **R0 / Track A Blocker**: `MgB2` and hydrides remain `deferred_solver_pending` until `#18 SC3` DFPT/EPW + anisotropic Eliashberg is integrated (scalar Allen-Dynes not used as closure).

## 3. Negative Findings & What Changed
- Refuted single-parameter exchange maximization (`H-R2-1`): bonding-antibonding splitting depletes Fermi-level DOS when `t_perp` grows excessively at fixed filling.
- Confirmed `0` ambient-pressure room-temperature candidates promoted (`experimental_discovery_claimed=False`).

## 4. Next Discriminating Calculation (EPI Bits/Cost)
1. `cycle2_secno_strain_only_p0_vs_crpa_u` (`0.621` bits/cost): isolate epitaxial strain from `p=0.18` charged jellium artifact.
2. `cycle2_integrate_sc3_epw_mgb2` (`0.217` bits/cost): unlock Track A conventional benchmark on `MgB2`.

## Frontier Candidates (Non-Collapsed Multi-Metric View)

| Candidate ID | Formula | P (GPa) | Stability Class | Pairing $T_{\mathrm{pair}}$ / Bound (K) | Status | Discovery Claimed |
| --- | --- | ---: | --- | --- | --- | --- |
| `CAND-La3Ni2O7-I4mmm-20GPa-baseline` | La3Ni2O7 | 20.0 | `equilibrium_bulk` | 65.71 / 23.02 | `baseline_reference` | `False` |
| `CAND-NdNiO2-5wf-ambient-baseline` | Nd1-xSrxNiO2 (5-WF proxy) | 0.0 | `substrate_stabilized_film` | 156.51 / 83.71 | `baseline_reference` | `False` |
| `CAND-MgB2-ambient-TrackA` | MgB2 | 0.0 | `equilibrium_bulk` | deferred/excluded | `deferred_solver_pending` | `False` |
| `CAND-La3Ni2O7-2site-dimer-ED-only` | La3Ni2O7 (2-site cluster) | N/A | `ideal_hamiltonian_hypothesis` | deferred/excluded | `rejected_or_excluded` | `False` |

## Tracked Hypotheses

| ID | Stage | Status | Summary |
| --- | --- | --- | --- |
| `H-R2-1_interlayer_tperp_monotone` | `R2` | `refuted` | Increasing interlayer dz2 hopping t_perp monotonically enhances La3Ni2O7 RPA pairing eigenvalue lambda. |
| `H-R2-2_correlation_pairing_vs_coherence_ceiling` | `R2` | `supported_in_domain` | Strong correlation narrowing (smaller quasiparticle Z) boosts dimensionless pairing lambda while suppressing superfluid stiffness rho_s, creating a finite intermediate-Z Tc dome. |
| `H-R0-A_conventional_epc_closure` | `R0` | `proposed` | Conventional phonon-mediated MgB2 / hydride benchmarks can validate Track A predictive EPC accuracy. |

---

# MatterCU Digital Superconductor Lab — Pilot 1 (Issue #29, DSL0–DSL5)

> **Experiment ID**: `issue29_dsl_bounded_pilot_v1` · **Input Spec SHA-256**: `b4c290f9f1b70837...` · **Sealed Scientific SHA-256**: `603b1b520d3f6e97fad2f616372f6eae4e8b6e09de8a21a0a2b828b207704942`
> **Tier Discipline**: Tier A (`DSL3`/TDGL phenomenology), Tier B (`DSL0`/`DSL1`/`DSL2`/`DSL4` models & ED), Tier C (`DSL5` material bounds — `room_temp_ambient_material_claimed = False`, `macroscopic_tc_claimed_from_finite_ed = False`).

## DSL0–DSL5 Quantitative Summary
- **DSL0 BCS (`lambda=0.3, wc=40 meV`)**: $\Delta(0) = 2.857556$ meV, $T_c^{\mathrm{MF}} = 18.7759$ K, $2\Delta(0)/(k_B T_c) = 3.5322$ (GL-256 vs `quad` diff `2.84e-14` K; sub-$T_c$ $\Delta F < 0$; $\lambda \le 0$ controls vanish).
- **DSL1 Attractive Hubbard ED (`model units kBT/t`)**: 2-site analytic parity `6.66e-16`, independent JW matrix parity `2.66e-15`, decoupled bilayer limit `3.38e-14`, exact half-filling Shiba `|P_s - S_CDW(pi,pi)| = 8.10e-15`. Fermionic DQMC explicitly flagged `pending_external_solver` (distinct from classical spin MC).
- **DSL2 Phase Coherence & Pair Hopping**: `ring_4site` twist-vs-Kubo stiffness parity `1.75e-07`, $\Phi_0$ gauge periodicity `2.66e-15`, 2-site strong-coupling pair hopping vs $2t^2/|U|$ rel err `0.0098` at $|U|/t=20$, `#25 SIS` Ward `1.33e-04` / KT-RG bound verified.
- **DSL3 Tier A Electromagnetic Lab**: 1D London bulk slab max error `3.84e-05`, 1D ring $h/(2e)$ periodicity `0.00e+00`, 2D $25\times 25$ Type-II GL vortex (`kappa=2.0`) winding `1.000000`, $|\psi_{\mathrm{core}}|=2.24e-14$, gauge invariance `0.00e+00`, radial ODE RMSE `0.0016`.
- **DSL4 Transport & Real-Time TDGL**: Kubo optical f-sum rule max error `2.22e-16` across clean/disordered normal & attractive regimes (`U=0` clean Drude control `1.0000`); GL $J_c$ parity `5.55e-17`; TDGL quench `dt` diff `6.92e-11`, dissipation balance `6.36e-06`, supercritical $q=1.40$ collapse `|psi| -> 3.46e-03`.
- **DSL5 Next Discriminating Calculation (`#27 EPI` bits/cost)**: `dsl_next_ed_6site_disorder_kubo`.

## Tracked DSL5 Hypotheses

| ID | Stage | Status | Summary |
| --- | --- | --- | --- |
| `H-DSL-1_strong_pairing_stiffness_tradeoff` | `DSL2` | `supported_in_domain` | Strong local pairing (large |U|/t) monotonically increases pair binding while suppressing phase stiffness D_s as effective pair hopping drops toward 2 t^2 / |U|. |
| `H-DSL-2_intermediate_coupling_and_z_coherence_ceiling` | `DSL2` | `supported_in_domain` | Bandwidth narrowing (smaller Z) or overly strong |U|/t lowers KT-RG phase-ordering temperature T_BKT^RG/t relative to mean-field pairing scale T_pair/t. |
| `H-DSL-3_bilayer_tperp_competition` | `DSL1` | `ambiguous` | Turning on interlayer hopping t_perp/t=0 -> 1.0 in 8-site bilayer_2x2 attractive Hubbard weakens on-site pair binding E_bind (less negative) at |U|/t=4 due to kinetic delocalization. |
| `H-DSL-4_half_filling_pseudospin_cdw_degeneracy` | `DSL1` | `supported_in_domain` | At bipartite half-filling (n=1.0), Shiba pseudospin SU(2) locks s-wave SC and staggered CDW equally (preventing BKT Tc), whereas doping to n=0.5 breaks degeneracy in favor of pairing. |
| `H-DSL-5_real_material_constraint_guardrail` | `DSL5` | `supported_in_domain` | Virtual Hubbard/BCS energy scales (kB*T/t or model lambda) must be bounded by real-material Wannier bandwidths, structural stability, and #18 SC3 EPW/Eliashberg before claiming ambient RT candidates. |
