# Paired RIXS counts and the next acquisition

`mattercu rixs-scan next` returns one offline suggestion for a previously cleared line. It has no beamline interface. Use [scan planning and calibration](rixs_scan.md) separately. Check every proposed motion locally. Check sample stability, incident flux, detector linearity, elastic alignment and the control spectrum independently before considering a shorter dwell.

## Quick check

The example contains five coordinates from Supplementary Fig. 9 of [Yan et al.](https://doi.org/10.1038/s41467-026-73083-3), adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example counts were simulated from the fitted components. A five-point line keeps every position.

See [elastic standards and joint background estimation](rixs_joint.md) for blockwise calibration, uncertainty propagation and two-read exposure allocation.

```sh
mattercu rixs-scan next examples/rixs_pair_candidates.csv --out first
mattercu rixs-scan next examples/rixs_pair_candidates.csv \
  --frames examples/rixs_pair_first.csv --mode batch --out second
mattercu rixs-scan next examples/rixs_pair_candidates.csv \
  --mode fixed --fixed-pairs 6 --line-tolerance-mev 5 --out fixed
```

Read `decision.json` after each run. Keep the settings identical and supply the entire observed history at each step. Save each decision to a new directory.

## Acquisition contract

- Candidate CSV has `scan_id,H,K,L,sample,series_id,temperature_k,resolution_mev`. Use unique IDs and strictly increasing nonnegative H on a single (H,0) or (H,H) line with a fixed trajectory in L. Use one temperature, resolution FWHM, polarization, incident energy and geometry. Optional columns `polarization,two_theta_deg,incident_ev` must be constant if present. Split incompatible trajectories. The operator determines feasibility.
- Frame CSV has `scan_id,pair,loss_mev,counts,control_counts`. One row per bin at a completed paired read. Both channels must be independent nonnegative integer counts, collected on the same intensity scale with equal live time. The control must reproduce the entire nonmagnetic signal without the mode of interest. A dark frame alone generally cannot do this. Do not feed in normalized spectra or a background fitted from the same counts.
- `pair` is the cumulative number of elapsed time units for that point. Counts are the **increments** since the previous read. For reads at 1 and 4, provide counts for unit 1 then totals for units 2–4. In fixed mode a single read at 6 can hold six integrated units. One unit lasts `--pair-live-s` seconds across both channels combined (60 by default). Use a constant unit, exposure ratio and calibrated grid. A scan requires at least 16 ascending bins in 0–500 meV, starting at ≤25 and reaching ≥280 meV, with gaps ≤25 meV. Temperature range is 0–400 K and resolution range is 25–100 meV.
- `--mode fixed --fixed-pairs N` integrates once per point. `--mode each` inspects each unit. Default `--mode batch` forecasts the next read from squared relative uncertainty, limited to four times the current duration. The cap is 12 units unless changed via `--max-pairs`. Finish a point before starting the next one.
- The dynamic stop requires two consecutive acceptable estimates **one unit apart**. Both must meet the peak SE (default 4 meV) and normalized line SE (default 0.007 times the numerical peak target). Peak change must be ≤5 meV and normalized shape change ≤0.05 RMS. Errors come from a local fit of a convolved damped oscillator to paired counts. They exclude systematic uncertainty and do not certify accuracy under repeated looks. A valid fixed measurement has no adaptive precision test.
- The default visits all candidates. On lines with more than five points, a positive `--line-tolerance-mev` requests alternating points plus both ends, then an independent midpoint check. Revisit all gaps on invalid fits, a check peak discrepancy above 8 meV or normalized RMS discrepancy above 0.055. Otherwise revisit gaps using local slope change and shape distance. The tolerance controls a heuristic, not an error bound. Always pass IDs of physically important or potentially sharp features via `--required`. Single-point anomalies can escape both the check and interpolation.
- `action=expose` suggests the next ID and additional live seconds **per channel**. `review` lists invalid fits and unconfirmed dynamic points at the cap, including while further acquisitions are pending. Examine these manually. After the last suggestion the action is `review` or `complete`. `measurements.csv` lists statuses for acquired points. `interpolated.csv` lists omitted peaks with their two neighbors at completion. Keep these estimates out of measured datasets and absolute spectral weights.

## Retrospective checks

Compare paired schedules on independent repetitions, score every planned momentum including omitted points and account for readout, exchange, angle travel, reversals, setup, reference and review time. The `TimeCosts` helper accounts for acquisition and overheads. Add local manual review or repeat acquisitions separately. Test a shortened uniform full line on the same validation data. Real count rates, background mismatch and detector overheads determine which schedule is useful. Run in shadow mode with complete acquisitions before acting on recommendations.
