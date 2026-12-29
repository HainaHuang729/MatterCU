# Quantifying supplied powder phases

Use `fit_phase_mixture` when candidate structures and the incident spectrum are available. It compares their diffraction profiles jointly to one measured scan. It can flag missing signal and candidates with little support. It cannot identify a substance outside the supplied library.

The [IUCr CPD 1a replay](../benchmarks/diffraction/cpd_1a.md) includes a measured mixture and three deliberately incomplete fits. The example below runs offline with synthetic data from two of the same cells.

For resolved wide-angle scans, [`fit_bragg_brentano` and `PhaseResponseCalibration`](diffraction_calibration.md) support phase-specific widths, skew, anomalous dispersion, a monochromator, multiple wavelengths and separate weighed standards. [Measured results](../benchmarks/diffraction/calibration.md) compare both models. The rest of this page describes the default constant-width model.

## Example

Run in the repository root after installing `mattercu[diffraction]`.

```python
from pathlib import Path
import numpy as np
from mattercu.diffraction import PowderPattern, PowderStructure, fit_phase_mixture, simulate_pattern

root = Path("examples/diffraction")
cells = {name: PowderStructure.from_cif(root / f"{name}.cif")
         for name in ("corundum", "fluorite", "zincite")}
x = np.linspace(15, 90, 3751)
y = 20 + np.random.default_rng(42).normal(size=x.size)
for name, scale in {"corundum": 0.0004, "fluorite": 0.001}.items():
    y += simulate_pattern(cells[name], x, scale=scale, zero_deg=0.09).intensity
scan = PowderPattern(x, y, np.ones_like(x), data_category="synthetic")
fit = fit_phase_mixture(cells, scan)
print(fit.warnings, fit.residual_peaks_deg)
for p in fit.phases:
    print(p.name, p.supported, p.intensity_fraction, p.mass_fraction, p.mass_fraction_sd)
```

This scan contains no zincite. Expect `unsupported_candidate` and a missing mass estimate for that candidate. For real XY or XYE data use `PowderPattern.read(path, data_category="published_experiment")` with a documented source. Set `wavelength` in Å. For a known doublet, also supply the longer `secondary_wavelength` and its positive intensity ratio `secondary_ratio` relative to the primary. The default ratio is 0.5 when a second wavelength is present.

## Model and scale conventions

The [kinematic forward model](diffraction.md) produces unnormalized peak areas for each structure. The fit adds a Chebyshev background of degree 0–6 on a scan coordinate rescaled to [−1, 1]. Every phase has its own nonnegative scale. The model shares one angular offset (±0.5°) and one constant FWHM in degrees. The initial `fwhm_deg` must exceed both 0.01° and twice the median sampling interval, and lie below 2° or the short-wavelength form-factor limit. The fixed `lorentz_fraction` sets the Lorentzian area fraction in a unit-area pseudo-Voigt profile. Zero gives Gaussian lines. The precomputed line list extends beyond the scan by the zero bound and eight Gaussian standard deviations at the maximum width. Lorentzian tails from more distant lines are neglected.

At each nonlinear trial, the solver projects out the weighted background, solves for nonnegative phase scales and reconstructs the unrestricted background. A grid search initializes the offset before local joint refinement with the width. XYE data use inverse-variance weights. XY data use uniform weights. The calculation limits the product of candidate and channel counts to four million. Use physically complete CIFs, including all relevant atoms and occupancies.

| Field | Interpretation |
|---|---|
| `scale` | Coefficient multiplying one unnormalized theoretical phase profile |
| `intensity_fraction` | Trapezoid-integrated fitted contribution divided by total fitted peak area inside this scan, excluding background |
| `conditional_mass_fraction` | Fraction of the modeled crystalline mass under the supplied structure and instrument assumptions, withheld for indistinguishable profiles |
| `mass_fraction` | Same value after the support and residual checks below, with `None` for withheld values |
| `mass_fraction_sd` | Local linearized standard deviation in fraction units, conditional on the positive scales and assumed noise model |

The [Hill–Howard relation](https://doi.org/10.1107/S0021889887086199) gives

$$
w_i=\frac{S_i m_i V_i}{\sum_j S_j m_j V_j},\qquad
m_i=\sum_{a\in\text{cell }i} o_a M_a.
$$

Here $S_i$ is the profile scale, $m_i$ is the mass of the full symmetry-expanded cell in atomic mass units, and $V_i$ is its absolute volume in Å³. Each atom contributes its Gemmi atomic weight $M_a$ times occupancy $o_a$. This convention includes the number of formula units per cell. Renormalizing each calculated peak list independently would destroy the scale convention. The formula assumes that all relevant phases are crystalline and correctly modeled, with comparable absorption and random orientation. It provides no amorphous fraction or empirical calibration.

## Checks before interpreting the fit

1. **Support.** Removing each candidate in turn and refitting the other scales and background at the fitted width and offset gives `omission_snr`, the square root of the weighted residual sum-of-squares increase divided by the estimated noise. Support requires a value of at least 5, no near-duplicate and at least two corroborated peak groups. Within one FWHM either side of a predicted maximum, the local phase template and the data projected onto that template after subtracting the other contributions must each exceed three noise units. The projection must reach at least 25% of the predicted strength. Groups closer than two widths and secondaries consistent with a primary within one width count only once.
2. **Separation.** Inspect `ambiguous_with` and `indistinguishable_candidates`. An absolute cosine similarity of 0.995 or more between weighted background-projected templates, or a ratio of smallest to largest singular values below 10⁻⁶ for normalized visible columns, suppresses all mass assignments. A zero projected template triggers `candidate_without_signal` and also withholds all mass assignments. A missing estimate does not establish absence.
3. **Residuals.** On uniform grids a Gaussian matched filter with its local mean removed searches for peaks in the standardized residual. Its half-window is two fitted widths and its squared norm is one. Irregular grids use channel-wise residuals. The detector requires height and prominence of five noise units and at least 1.5 channels or one-quarter of the fitted width, whichever is larger. Noise is estimated from the median absolute deviation divided by 0.67449, with a floor at 10⁻⁷ of the largest standardized modeled intensity and a lower bound of one for XYE. A feature at least two widths from significant predicted peaks raises `unexplained_positive_residual` and withholds all reportable mass estimates. `structured_positive_residual` also covers peaks close to calculated lines. Inspect `calculated`, `residual`, `background` and the named `components` on the original grid.
4. **Uncertainty.** A bound on either profile parameter also suppresses reportable masses. Otherwise, when at least two scales are positive, the solver propagates their joint covariance with background, offset and width through the mass formula. XY noise variance comes from residuals. XYE uses the stated absolute variances. Rank deficiency suppresses the SD. Unsupported components remain in the conditional normalization, so the reported subset may sum to less than one.

The diagnostic thresholds are screening rules. Peak overlap, texture, microabsorption, fluorescence, incorrect lattice constants, and angle-dependent widths can hide real phases or mimic additional ones. Statistical SDs omit these systematic errors. A low weighted profile error alone cannot establish the composition.

Run `python -m pytest -q tests/test_diffraction_phases.py` for the synthetic ternary recovery, absent and omitted phases, profile degeneracy, doublet, uncertainty and unit checks.
