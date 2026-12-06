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
