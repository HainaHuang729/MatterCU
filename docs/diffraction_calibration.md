# Calibrating a laboratory pattern

Use [the measured comparisons](../benchmarks/diffraction/calibration.md) to see the error with and without independent standards. These methods require an explicit choice of source spectrum, instrument and phase model. Wavelengths and direct-cell lengths are in Å, angles and widths in degrees of 2θ.

## Group a known wavelength multiplet

```bash
mattercu xrd index scan.xye --wavelength 1.5406 --secondary-wavelength 1.54439 \
    --satellite-wavelength 1.39222 --companion-tolerance 0.0197448 --out-dir indexed
mattercu xrd cubic scan.xye --a-start 4.16 --wavelength 1.5406 \
    --secondary-wavelength 1.54439 --fwhm 0.11 --out-dir cubic-fixed
```

`group_wavelength_peaks` predicts each companion from a stronger peak by $\sin\theta_2=(\lambda_2/\lambda_1)\sin\theta_1$, after subtracting the known zero. A longer wavelength must produce a weaker maximum. A shorter satellite must have less than 5% of the parent prominence. The function keeps ambiguous associations and rejects chains of secondary assignments. The CLI saves `unfiltered_peaks`, `possible_companions` and the retained `peaks`. Check for chance coincidences with other phases. Use the satellite option only when leakage is plausible. The default single-wavelength search keeps all maxima.

## Fit an indexed primitive cubic phase

`refine_cubic` enumerates distinct $n=h^2+k^2+l^2$ for a primitive cubic cell near `a_start`. It fits a split pseudo-Voigt and linear background in a local window around each candidate. Both wavelengths share a spacing, width, skew and a fixed peak height ratio (`--secondary-ratio`, default 0.5). Positions of different shells are fitted independently. The fit rejects weak, truncated, overlapping and unstable windows and records why. Inspect `lines` and `rejected_shells` for extinctions and contamination, especially in mixed samples.

The predicted angle is $2\arcsin(\lambda\sqrt n/(2a))$ converted to degrees. A robust loss combines residuals scaled by their center errors. The cell search permits a ±1% change in the supplied starting cell. The following options depend on the actual geometry.

| Option | Term added to 2θ | When to check it |
|---|---|---|
| `--displacement` | $D\cos\theta$ | Flat specimen displacement in reflection geometry |
| `--refine-zero` | $Z$ | A shared constant offset, mutually exclusive with displacement |
| `--axial` | $A\cot(2\theta)$ | Empirical angular correction for asymmetric lines |
| `--estimate-scatter` | Added angular SD $\tau$ in quadrature | Excess line-to-line scatter |

The last option iteratively targets a median absolute standardized residual of 0.67449, the half-normal median. Identify outliers beyond five working SDs in `outlier_shells`. Results include local curvature and delete-one-shell SDs. The latter reruns the angular fit, including any scatter estimate. A short scan can constrain only a few combinations of angular terms. Compare fixed and corrected fits, review boundary warnings, and keep wavelength fixed. These SDs omit absolute wavelength uncertainty, sample temperature and unknown systematic shifts.

For a **separate** spacing calibration, supply at least two physical standard groups measured in the same configuration. Group replicate preparations together. Set `reference_a` at the scan temperature and `reference_sd` to its standard uncertainty. Specify a separate approximate starting cell for the standards.

```json
{
  "instrument_id": "diffractometer-1/Cu/reflection/setup-3",
  "a_start": 4.16,
  "reference_a": 4.156826,
  "reference_sd": 0.000040,
  "standards": [
    {"id": "unit-A", "patterns": ["a1.xye", "a2.xye"]},
    {"id": "unit-B", "patterns": ["b1.xye", "b2.xye"]}
  ]
}
```

These example reference values apply to [SRM 660c at 22.5 °C, k = 2](https://tsapps.nist.gov/srmext/certificates/660c.pdf). File names are illustrative and relative to the manifest.

```bash
mattercu xrd cubic sample.xye --a-start 4.16 --wavelength 1.5406 \
    --secondary-wavelength 1.54439 --displacement --axial --estimate-scatter \
    --standards cubic.json --instrument-id 'diffractometer-1/Cu/reflection/setup-3' \
    --sample-id unit-C --out-dir calibrated
```

`CubicScaleCalibration.from_standards` divides the reference by the mean of equally weighted group means. Its uncertainty includes shared reference uncertainty and the larger of group scatter in the mean or propagated individual fit errors. `apply` multiplies by that scale, using the larger target fit SD. Inspect `calibration.result` together with the original `a_angstrom`. This transfer assumes a common fractional error. A different temperature, a drift or a specimen-specific distortion can invalidate it. The separate `check_cubic_scale` helper uses disjoint windows within one scan for an internal consistency check only.

## Fit a mixture and calibrate phase response

```bash
mattercu xrd quantify sample.xye --profile bragg-brentano \
    --cif examples/diffraction/corundum.cif examples/diffraction/fluorite.cif \
          examples/diffraction/zincite.cif \
    --wavelength 1.54056 --secondary-wavelength 1.54439 --satellite-wavelength 1.39222 \
    --monochromator-two-theta 26.6 --out-dir lab-fit
```

`fit_bragg_brentano` requires a nonconstant scan covering at least 30° with maximum 2θ at most 165°. It is intended for resolved lines over a wide angular range. The [constant profile](diffraction_phases.md) remains the default. In the laboratory profile the linear fit solves nonnegative phase scales after projecting out a Chebyshev background (degree six by default) and a low-angle $10/(2\theta)$ term. Nonlinear parameters are shared across all reflections as follows.

- **Intensity.** `powder_reflections(anomalous=True)` adds Gemmi's energy-dependent $f'+i f''$ to neutral IT92 form factors and averages squared Friedel mate amplitudes before doubling the result. The polarization numerator is $1+\cos^2(2\theta_m)\cos^2(2\theta)$. The monochromator argument is the full scattering angle $2\theta_m$. A fitted Kα₂/Kα₁ area ratio may vary by ±30% from its supplied value. A short-wavelength satellite has a fitted ratio between 0 and 0.02.
- **Positions and widths.** A shared zero and $D\cos\theta$ shift combine with small phase-specific isotropic dilations (±0.2%). Dilation changes angles and cell volumes. The width of phase $j$ is $\sqrt{(u\tan\theta-v)^2+w_j^2}$. A split, area-normalized pseudo-Voigt has common angular skew and a phase-specific Lorentz fraction with a linear trend in log odds versus $\sin\theta$. Tails are truncated at ±4° about the nominal line. An extra isotropic $B_j$ attenuates the areas by $\exp(-2B_j s^2)$.
- **Diagnostics.** The fit tests support from the primary component after subtracting companions. For unexplained residuals it checks visibility against all modeled wavelengths at their local widths. A bound-limited profile or isolated residual suppresses reportable fractions. A vanishing optional satellite is allowed. Review `structured_positive_residual` even when the fit reports masses. Local mass SDs use the joint linearization, including scale, background, profile and volume changes. They do not capture errors from unmodeled phases, texture, extinction or absorption.

To correct response differences, repeat the command with `--standards mixtures.json --instrument-id lab-1 --sample-id unknown-3` and a new output directory. A mixture manifest uses one scan per weighed standard, with all mass fractions strictly positive and summing to one within 0.0005.

```json
{
  "instrument_id": "lab-1",
  "standards": [
    {"id": "standard-A", "patterns": ["a.xye"],
     "mass_fractions": {"corundum": 0.20, "fluorite": 0.40, "zincite": 0.40}},
    {"id": "standard-B", "patterns": ["b.xye"],
     "mass_fractions": {"corundum": 0.60, "fluorite": 0.15, "zincite": 0.25}}
  ]
}
```

For a measured composition $w$, `PhaseResponseCalibration` minimizes squared composition errors on the weighed standards after applying $w'_j=f_j w_j/\sum_i f_i w_i$ with $f_1=1$. A delete-one-standard SD is available with three or more standards. It covers calibration variation only. Report the raw and corrected values together.

```python
from mattercu.diffraction import PhaseResponseCalibration, fit_bragg_brentano

settings = dict(wavelength=1.54056, secondary_wavelength=1.54439,
                instrument_id="lab-1", monochromator_two_theta_deg=26.6)
standards = {
    key: (fit_bragg_brentano(cells, scan, **settings), weights)
    for key, (scan, weights) in weighed_scans.items()
}
cal = PhaseResponseCalibration.from_standards(standards)
fit = fit_bragg_brentano(cells, unknown_scan, **settings)
result = cal.apply(fit, sample_id="unknown-3")
print(result.mass_fractions, result.warnings)
```

Both calibration APIs reject duplicated standard scans, targets sharing a standard ID or intensity digest, and incompatible instrument settings. Mixture response also requires the same ordered structures, grid and weighting convention. Nominally uniform grids tolerate export jitter up to 0.1% of a step. Fractions withheld by the underlying fit remain withheld. The CLI records standard file digests, warnings and the manifest digest. Provide optional `data_category` on each standard row or a category header in each file. Calibration cannot detect an undeclared change of optics or a relabeled and transformed copy of a measurement.
