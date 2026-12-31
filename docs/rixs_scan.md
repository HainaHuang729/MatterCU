# Magnetic RIXS scan planning and review

Use [paired counting and adaptive sampling](rixs_adaptive.md) with `mattercu rixs-scan next` for offline recommendations during a calibrated scan. It requires an independent matched background.

The two commands work offline on calibrated 1D scans. They do not contact a beamline or move equipment. Open [the viewer](../examples/rixs_scan_review.html) in a browser and load the generated `review.json`. Use a fresh output directory for each run. Each `run.json` records input file name, SHA-256, units implicit in the field names, thresholds and parameters. The example plan has data_category = unverified_prediction.

## Before acquisition

```sh
mattercu rixs-scan plan examples/rixs_pilot.csv --out pilot \
  --energy-ev 847.5 --a-ang 3.86 --c-ang 3.27 --min-grazing-deg 10 \
  --budget 14 --strategy uniform --required OP11 OP22
```

Use a single film, temperature and polarization per candidate set. CSV columns are `scan_id,H,K,two_theta_deg`. Optional fields are `cost` (1), `noise` (0.2), `weight` (1) and `setup` (scattering angle). Enter measured exposure plus fixed overhead per point in consistent units. Use `--change-cost` to account for switching setups. The algorithm charges each transition, including a return to an earlier setup. `--required` schedules reference points first and charges for them. `--completed` conditions the design on accepted scans at no additional cost. Its last ID sets the initial setup. Both options take space-separated IDs. Budget means new spending only.

- `geometry.csv` covers every point. `plan.csv` contains affordable scans in suggested order and is omitted for an empty plan. The tetragonal (001) elastic-limit calculation uses the existing RIXS geometry. The output reports |L|. Internally Q = k_in − k_out has negative L. Incidence and exit angles are measured from the surface. The default uses grazing exit. For fixed positive HK this reverses the scattering plane by 180° relative to the grazing-incidence branch. `phi_deg` follows the internal convention. Confirm actual sample orientation, angle zeros, clearances and permitted detector angles at the station. The adjustable 10° margin is a planning assumption.
- `uniform` first honors required points. It allocates the remaining count equally to (H,0) and (H,H) where possible, then samples evenly by index along each sorted line. Use a single setup with equal costs and a suitably spaced candidate grid.
- `variance` (default) estimates the reduction in spatially weighted variance per unit cost, using a unit-variance Matérn 3/2 covariance on HK and a period-one chord distance in L. The prior length scales are 0.12 and 0.30 r.l.u. by default. Noise is the expected observation standard deviation divided by the prior standard deviation of the selected observable. Weight determines where prediction accuracy matters. Supply values based on the pilot. The routine optimizes the next step greedily. The dimensionless variance is a design criterion. It is not a measurement error or a guarantee of time savings. The implementation stores a dense candidate covariance. Use modest grids.
- `mattercu.rixs.predict_scan_values(candidates, measured)` uses the same covariance with a fitted constant mean. Use one scalar at a time. Check held-out regions before relying on interpolation. A new L, temperature, or polarization can require its own measurement.

## During acquisition

```sh
mattercu rixs-scan fit scans.csv --out review --compare-phonon-mev 70
mattercu rixs-scan fit magnetic.csv --out cleaned --background-order -1 --subtracted
```

Use one row per energy bin. The required header is

```csv
scan_id,sample,H,K,L,temperature_k,resolution_mev,polarization,loss_mev,intensity
```

Each ID identifies one spectrum. Keep its metadata constant and its energy grid increasing. Supply measured L when available. The fit command preserves `two_theta_deg,alpha_deg,incident_ev` if present. It analyzes scans independently even at repeated HKL. Incident polarization is a label. Do not infer polarization or absorption matrix elements from fitted amplitudes.

- An optional constant `zero_offset_mev` is subtracted from the energy grid. Measure this offset from the elastic reference.
- Optional per-bin `monitor` and `transmission` divide intensity, absolute standard deviation `sigma` and optional measured continuum template `continuum`. Provide positive monitor values, transmission in (0,1], and a nonnegative template in the same units as the input spectrum. Omitted correction factors are unity. Use the separate film option below to compute attenuation from absolute coefficients. Include uncertainty in those factors separately.
- The base model is a positive damped oscillator and a resolution-limited elastic line plus a polynomial background. With `--subtracted --background-order -1`, both elastic and background are omitted. Set the initial pole and damping, and the search limits, to suit the instrument and material. The defaults of 20–320 and 8–260 meV are example bounds for nickelates.
- `--compare-phonon-mev` adds a second fit with a nonnegative resolution-limited line and its anti-Stokes counterpart. A peak shift above 5 meV, or a change above 30% in pole, damping or magnetic area triggers review. These cutoffs are editable. The comparison is a sensitivity check. It cannot assign the total nonmagnetic weight.
- Inspect `fits.csv` and `components.csv`. The magnetic peak is the maximum of the convolved component in the observed window, sampled at approximately 0.25 meV on ordinary RIXS windows. E₀ is the unconvolved oscillator frequency. Gamma multiplies −2iω. The coefficient of −iω equals twice this value. Verify the convention of each published table before conversion. The fitted area integrates the convolved magnetic component across the actual sampled window. Only compare compatible absolute scales and windows.
- Exactly equal raw energy and intensity arrays are tagged `quarantine` on **both** scan IDs. The outputs retain both for audit. Exclude these from model selection until resolved. A bound, ill conditioning, weak precision, high reduced chi-square with supplied sigma, a truncated peak or a sensitive alternative fit triggers `review`. A scan with limited negative-loss coverage is `provisional` if no other flag fires. `ok` means only that no implemented check fired. Perform separate zero, sample-drift and calibration checks.
- Errors are local linear estimates. Without `sigma`, the noise scale comes from residuals. The reported 3×3 covariance of E₀, γ and area includes the profiled response and conditional amplitude variance. It excludes systematic calibration and model uncertainty. Bounds or poor rank give blank errors.

## Independent elastic standards and film corrections

```sh
mattercu rixs-scan fit scans.csv --references standards.csv --max-reference-gap-s 900 \
  --film-attenuation --out registered
```

All three flags are optional. To use `--references`, add constant `time_s,calibration_id` columns to each sample spectrum. Use the same time origin and settings for the standards and sample. The standards table has `scan_id,calibration_id,time_s,resolution_mev,loss_mev,intensity` and optional absolute `sigma`. Supply a unique ID per measured reference and a new calibration ID whenever the instrument changes. Each scan must fall between matching measured standards or coincide exactly with one. An optional maximum gap in seconds limits the length of an interpolation interval. The example value is illustrative. No extrapolation or double correction with `zero_offset_mev` is permitted.

The reference model fits a Gaussian and linear baseline using robust least squares. It expects well resolved, unsaturated, two-sided, isolated elastic lines. Checks include a minimum of 13 bins, wings on both sides, centroid within half the nominal FWHM, width between 70% and 130% of nominal and SNR at least 8. Review the measured line shape for residual asymmetry or satellites. Failed reference checks stop the batch before publishing fits. `reference_fits.csv` records centroids, widths, local errors, SNR and leave-one-out interpolation discrepancies. For three or more standards in a series, discrepancies above both 1 meV and three local standard errors flag adjacent scans for review. A jump between two observations can still go undetected. Interpolated zero errors assume independent endpoint noise and exclude systematic drift. Scans sharing references have correlated errors. Preserve the original detector and calibration records.

With `--film-attenuation`, supply `thickness_nm,alpha_deg,two_theta_deg,mu_in_nm_inv` per scan and `mu_out_nm_inv` for each energy. Use absolute linear intensity attenuation coefficients at the actual energies and polarizations. A uniform slab in coplanar reflection has optical depth τ = d [μᵢ / sin(α) + μₒ / sin(2θ − α)]. Relative to the same unattenuated emitting volume, the depth average is −expm1(−τ) / τ with limit 1. Intensity, absolute sigma and continuum in detector units are divided by this factor. The per-bin factor is recorded in `components.csv`. Never supply a separate `transmission` at the same time. Account for footprint, refraction, caps, other emitting layers and coefficient errors separately. The thick-limit forward model retains its original convention.

## Prioritizing scans for manual review

```sh
mattercu rixs-scan fit scans.csv --suggest-anchors 3 --out first
mattercu rixs-scan fit scans.csv --anchor-spectra refined.csv --out reviewed
```

Keep any calibration and film options identical in both commands. Provide `two_theta_deg` or a `series_id` identifying fixed optics. Split different samples, temperatures, resolutions, polarizations, incident energies, angular settings and independent repeats. Separate (H,0) and (H,H) lines are supported at H > 0. A series may follow the geometric variation of L. Do not mix different L trajectories. Repeated raw traces are excluded. Each line starts with its extremal H values, then recursively splits its largest remaining index gap. At least one check is left on lines of three or more points. A two-point line has no interior check.

Independently refine selected points from `suggested_anchors.csv` and save nonnegative magnetic components on the calibrated energy axis as `scan_id,loss_mev,magnetic`. Supply only approved references, with at least two per included line. The peak estimate interpolates quadratic sub-bin maxima in H. Normalized shapes are interpolated separately on common energy support. They cannot determine weights, damping or absolute rates. The target intensity is used in its original fit and duplicate check only. Results are never extrapolated. Short windows and out-of-range scans have no reference prediction. Abrupt dispersion changes can invalidate interpolation.

Inspect `review_queue.csv` for unresolved peaks and the largest absolute differences first. `--max-peak-shift-mev` controls the discrepancy warning. The original fits are preserved. Check other flags, unbracketed scans and randomly selected low-discrepancy scans separately. `anchor_check.csv` includes both endpoint IDs and weights, and `anchor_shapes.csv` contains relative curves. Load `review.json` into the viewer and filter to scans with interpolated references to see the queue in order.

## Python interface

The [joint fitter](magnon_fit.md) supports a shared pole and per-q width for repeat spectra. Use `MagnonScan((h,k,l), ...)` with `model="free", damping="per_q"` to keep different L separate. Use either pairs or triples throughout a fit. Exchange dispersions remain 2D. The output `line_covariance` orders all poles, all gammas and all areas by input order. `phonon_mev` and `continuum` are optional per-scan inputs to MagnonScan. Group repeats by specimen and temperature before invoking the joint fitter.

For a single calibrated path use the following pattern with training data only.

```python
from mattercu.rixs import fit_directional_magnons

fit = fit_directional_magnons(magnetic_scans, bare_mev, peak_mev=training_peaks)
pole, gamma = fit.predict(new_hk, new_bare_mev)
print(fit.real_mev2, fit.imag_mev, fit.issues)
```

The path model accepts (H,K) pairs at fixed temperature, angle, polarization and resolution with a calibrated bare dispersion. It cannot resolve an independent L effect. Use the full HKL fitter above for multi-angle data. The directional fit uses the following empirical model with a = sin²(πH), b = sin²(πK), f = (a+b)/2 and C = (a²−6ab+b²)/[(a+b)²+0.05²].

```text
E₀² = gap² + scale² × bare² + R f C
γ   = γ₀(1−f) + γ₁ f + I(1−f) C
```

It compares unit-norm nonnegative magnetic shapes in 25–340 meV with scale 0.1, optional same-scan peak labels with scale 5 meV, and optional `dho_constraints` rows (E₀, σ_E₀, γ, σ_γ). These labels are regularizers from the same data. No independent likelihood is claimed. The benchmark bounds limit |R| to 5000 meV² and further restrict it when needed to keep the full training box above 30 meV. The convolution step defaults to 1 meV. Check smaller steps, other backgrounds, and held-out scans. The API rejects exact duplicate spectra in a fit.

The pilot grid is adapted from [Yan, Chan, Hong et al.](https://doi.org/10.1038/s41467-026-73083-3) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figure2c.xlsx sheet h0 reports identical 54-bin energy and intensity vectors at H = 0.05 and 0.32 with different peak labels. Both are left out of this example. The original archives remain unchanged. Use the sample grid as a retrospective benchmark and recheck the disputed points separately on the instrument.
