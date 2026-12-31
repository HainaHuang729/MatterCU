# Paired elastic standards and joint estimation

`mattercu rixs-scan next` can update its recommendation from each completed block of a calibrated line. It writes files for offline review. It has no instrument connection. Start with full acquisitions, record all short frames, and compare the recommendations with the full records before adopting a shorter schedule. See [the paired input contract](rixs_adaptive.md) for line and sample CSV fields.

## Try an incremental acquisition

The five coordinates are adapted from [Yan et al.](https://doi.org/10.1038/s41467-026-73083-3) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). All elastic and sample counts in these examples are synthetic. The example uses one minute of combined exposure per unit.

```sh
mattercu rixs-scan next examples/rixs_joint_line.csv --mode pilot \
  --pilot-pairs 3 --allocation 0.55 --out need_reference

mattercu rixs-scan next examples/rixs_joint_line.csv --mode pilot \
  --pilot-pairs 3 --allocation 0.55 --standards examples/rixs_joint_standard.csv \
  --out first_read

mattercu rixs-scan next examples/rixs_joint_line.csv --mode pilot \
  --pilot-pairs 3 --allocation 0.55 --standards examples/rixs_joint_standard.csv \
  --frames examples/rixs_joint_pilot.csv --out second_read
```

The first decision requests a standard at OD00. The next requests 90 s per channel and the third requests a further 30 s per channel. The optional `--refresh` requests another independent standard between reads. Use a new directory for every decision. Preserve settings and submit all records acquired so far.

## Observations and checks

- `--joint` requests a preceding reference at every point. Pilot mode and the `--standards` option also enable joint estimation. Other modes, including `--mode fixed --fixed-pairs 6`, remain available. Without joint options the previous procedure is unchanged.
- The independent standard CSV has columns `scan_id,first_pair,loss_mev,counts,control_counts`. Each block contains a complete pair of **isolated elastic standard** spectra, taken just before the indicated unit. The optional `first_pair` defaults to 1. If sample reads end at 3 and 7, new standards can start at 1 and 4. Inputs omit future records. A later valid standard cannot change the pilot calculation.
- Use equal exposures, stable illumination, the same detector configuration and count scale as the transfer being calibrated. Standard counts are integer increments over the entire standard exposure. The standard live time can differ from the sample live time. Provide an unsaturated, nearly background-free, Gaussian reference on a uniform two-sided grid spanning at least ±1.9 FWHM. The moment estimator checks counts (at least 2,500 per arm), wing strength, centroid, width and residuals. No standard is inferred from the sample peak.
- The sample still needs its own nonmagnetic control, aligned in binning and duration. The elastic reference cannot replace it. Both arm offsets and the reference intensity ratio are evaluated at the point, with 0.10 meV and 0.003 log-ratio transfer floors. Do not interpret these defaults as calibrated instrument limits. `--free-ratio` uses the standard for the zeros and fits the background ratio from sample and control only. This trades precision for less reliance on radiometric transfer. The reference still has to pass quality checks.
- The fitted expectations are `E[F] = A S(x − z) + B` and `E[C] = r T(c − z) B`. Positive offsets move features to higher instrument readings. S is a broadened damped oscillator. T linearly maps the foreground grid to the control grid. The fit uses a first-order shift of S, a nonnegative local background estimate from both arms and a Gaussian constraint on log r unless free. A projected weighted estimating equation updates amplitude, pole, damping and r. The covariance propagates counting noise with interpolation correlations and separate reference errors. Calibration errors shared by many points and changes of background shape require separate tests.
- The small-shift approximation accepts absolute offsets up to 6 meV and relative offsets up to 0.65 times the minimum sample grid spacing. With repeated standards the program combines only the calibrations preceding each read, weighted by interval duration. This assumes constant flux and stable underlying spectra within a point. The uncertainty calculation assumes independent transfer errors. For jumps between standards or common drift errors, inspect the individual standards and repeat the affected blocks.

## Decision and timing

`action=reference` reports `reference_before_pair`, with zero sample exposure requested. `action=expose` reports additional units and live seconds for each arm. The measured live seconds cover sample and control only. Add reference exposures, readout, positioning, setup and review time separately. `measurements.csv` records measured zeros, fitted response ratios, marginal peak errors and calibration contributions. `review` includes questionable endpoints. It remains the operator's responsibility to resolve them.

Pilot mode uses all positions. The first integration has k units. The requested final cumulative units are the ceiling of `allocation × sqrt(k) × max(statistical peak SE, statistical shape SE / 0.007)`, bounded between k+1 and the cap. Calibration variance is removed from this time allocation proxy and retained in reported uncertainty. A failed pilot requests the cap. A weak or invalid final fit, peak SE above 8 meV, shape SE above 0.06 or large inter-read peak shift triggers review. This two-read allocation is distinct from the adjacent stability checks of batch mode. Thresholds and allocations must be validated against a held-out set.

An example using 15 s combined units and 100 foreground counts/s uses `--mode pilot --pair-live-s 15 --max-pairs 48 --pilot-pairs 12 --allocation 1.175`. Frames in that protocol must use the new unit indices. For the same exposure budget, `--joint --mode fixed --pair-live-s 15 --max-pairs 48 --fixed-pairs 21` gives a single integrated pair totaling 5.25 minutes. Use measured costs to decide between the two.
