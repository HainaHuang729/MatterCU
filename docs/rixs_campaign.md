# Signed energy RIXS and adaptive line scans

Both commands write into fresh directories. They are offline advisors. They never operate hardware. Use one temperature, polarization, scattering angle, incident energy, resolution and instrument setup per series. The examples are synthetic.

## Refit an unsubtracted intensity table

```sh
mattercu rixs-scan invert examples/rixs_balance.csv --model balanced --out signed
mattercu rixs-scan invert examples/rixs_balance.csv --model balanced --phonon-mev 65 --check-phonon-mev 55 75 --out sensitivity
```

Use the [intensity schema](rixs_unpaired.md) with measured gain bins. At least four bins below zero extending to −55 meV or lower are required. Cover the loss branch from below 55 through at least 315 meV with at least 16 bins. Stay within −250 to 500 meV. Use distinct IDs and finite unweighted intensity values without a supplied continuum. Preserve the relative scale of both sides. Never synthesize negative observations by reflecting the loss wing.

The balanced model assumes equilibrium and equivalent responses at opposite momenta in the measured geometry. It applies the thermal factor to the odd magnetic susceptibility before resolution convolution. The intrinsic gain to loss ratio is exp(−E/kBT) for E > 0. Neither the elastic line nor the sloping background is constrained by this ratio. An optional sharp shoulder has a fixed center and its own thermal partner. Check those assumptions independently. At low temperature a measured negative wing can primarily constrain the elastic tail.

Inspect fits.csv, components.csv and sensitivity.csv together. The positive_only comparison retains the thermal model but drops measured gain bins. The no_gain comparison uses all bins but drops intrinsic anti-Stokes weight, preserving the positive branch. Large peak changes warrant review. Local spread and model sensitivity are diagnostics. A good total fit does not establish a magnetic peak.

## Plan and replay one line

```sh
mattercu rixs-scan campaign examples/rixs_campaign.json --out decision
```

The example is a partial record. For a fresh line start with an empty events array. Re-run with a new output directory after each change. Consume action.csv and inspect visits.csv if present.

* Supply points in strictly increasing H with unique scan_id and numeric H. Set required to true for anchors and suspected anomalies. Set reference_required to true to demand a standard if that point is visited. Reset the log on setup changes.
* Supply loss_mev as uniform nominal detector bin centers in meV, spacing 1–17, covering at least −75 to 320, within −225 to 475. Supply temperature_k (0–400), resolution_mev (Gaussian FWHM, 25–100), optional elastic_factor (elastic width divided by instrumental width) and optional phonon_mev (35–95). Calibrate these independently.
* For inspect, append one event for the requested scan_id in acquisition order. Add the pre-exposure monitor_mev and monitor_se_mev when available. For reference, add reference_mev and reference_se_mev from an independent standard to that event. A missing required standard blocks exposure.
* For pilot, supply pilot_seconds and a pilot_counts array of nonnegative integer counts. For top_up, add the requested additional_seconds, then supply total_seconds and cumulative_counts including the pilot, on the same detector channels. Complete that event before appending the next one. The additive correction is axis_origin_mev minus the accepted zero. The optional combined_origin_mev overrides the origin for cumulative counts. The origin defaults to zero. Never subtract the same standard twice.
* For done, inspect visits flagged review and distinguish interpolated peaks (status imputed) from observations. Retain raw frames to check within-exposure drift. Stop for manual review if the transfer calibration, line smoothness or detector assumptions fail.

The optional rule object takes pilot_ticks (3), max_ticks (12), target_mev (4.05), gap_tolerance_mev (8), max_interval (4) and jump (2.65). One tick is 30 s. To disable interpolation set gap_tolerance_mev to null. For uniform exposure set pilot_ticks equal to max_ticks. One pilot supports at most one top-up based on both shape and peak uncertainty. An invalid pilot is flagged for review and gets no extra ticks by default. Inspect review rows before acting on a next step. Set the top-level JSON boolean stop_on_invalid to false only to reproduce the phase 7 cap-on-invalid study. A missing or dead detector requires intervention. The target is a control parameter, not a confidence bound. The point planner checks intermediate gaps and can return for additional measurements. Unseen sharp structures can escape these checks.

The online estimator fit_signed_counts uses count statistics, a calibrated Gaussian elastic width, a local elastic-shift penalty (0.30 meV) and a profiled background. Its errors are conditional on these choices. Validate it with representative controls and time-stamped standards before adopting a time budget. The intensity inversion above allows additional elastic freedom and does not accept these count assumptions by default.
