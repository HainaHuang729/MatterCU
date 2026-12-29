# Powder X-ray diffraction

[Issue #34](https://github.com/HainaHuang729/MatterCU/issues/34) covers forward simulation, peak assignment, phase mixtures, refinement and propagation of cell uncertainty. See the [measured scans, paired XRD/RIXS results and failure controls](../benchmarks/diffraction/README.md) before choosing a method.

| Input and question | Tool | Output |
|---|---|---|
| CIF or explicit sites, known structure | `xrd simulate` | Reflection table and Gaussian profile |
| XY/XYE and one fixed atomic model | `xrd fit` | Shift **or** common lattice scale, fitted width, residuals and covariance |
| Scan with or without candidate CIFs | [`xrd index`](diffraction_indexing.md) | Ranked matches or a bounded cubic/tetragonal search, unindexed lines and ambiguities |
| Indexed primitive cubic scan | [`xrd cubic`](diffraction_calibration.md) | Local line fits, angular terms, uncertainty and optional spacing calibration |
| Isolated film peak | [`fit_film_reflection`](diffraction_uncertainty.md#measured-thin-films) | Apparent c from an assigned (00l) line |
| Wide-angle mixture plus standards | [`xrd quantify --profile bragg-brentano`](diffraction_calibration.md) | Phase-specific profiles and response calibration |
| Candidate mixture | [`xrd quantify`](diffraction_phases.md) | Profile contributions, intensity shares, mass estimates when supported, and residual checks |
| One phase and a CW X-ray instrument file | [`xrd rietveld`](diffraction_rietveld.md) | Staged external GSAS-II projects, failed trials, refined sites and direct-cell covariance |
| Cell covariance and independent probes | [`compare_xrd_constraints`](diffraction_uncertainty.md) | Paired Mode C predictions with a withheld RIXS target |

## Reproduce the nickelate example

From the repository root, choose a fresh output directory for each run.

```bash
python -m pip install -e ".[diffraction]"
python examples/10_powder_xrd.py nd-example
mattercu xrd fit data/structures/NdNiO2.cif nd-example/ndnio2.xye --out-dir nd-fit
```

The [example](../examples/10_powder_xrd.py) uses the [NdNiO₂ model](../data/structures/NdNiO2.cif) and a synthetic 4,001-point scan. It adds a +0.143° offset, a 0.178° FWHM, Gaussian noise with standard deviation 1 in intensity units and an extra peak at a measured angle of 17.50°. The random seed is 134. The program saves the XYE data and plots in PNG and PDF.

The fit recovers about +0.143° and 0.178° with $R_{\mathrm{wp}}$ near 0.86%. Check `residual_peaks_deg` in `nd-fit/summary.json`. The extra peak is visible at 17.50° even though it contributes little to the full-pattern error. The matching example subtracts the fitted offset before assigning peaks, so it reports the same unassigned line around 17.36°. This is a synthetic recovery test. The measured benchmarks below use different materials.

## Simulate or fit your own scan

```bash
mattercu xrd simulate data/structures/NdNiO2.cif \
    --wavelength 1.5406 --two-theta 10 90 --step 0.02 --fwhm 0.15 --out-dir nd-sim
mattercu xrd fit data/structures/NdNiO2.cif nd-sim/pattern.xy \
    --wavelength 1.5406 --refine lattice_scale --out-dir nd-cell
```

- `simulate` writes `pattern.xy`, `reflections.json` and `summary.json`. A reflection contains the ideal Bragg angle, shifted center, spacing, full list of signed Miller indices and integrated intensity. The table includes lines with tails reaching into the scan. The grid stops at the last step within the requested interval.
- `fit` accepts whitespace-separated 2θ in degrees, intensity and an optional **positive standard deviation**. Supply a strictly increasing angle axis in (0°, 180°). Negative background-subtracted observations are allowed. Comments begin with `#`. Use `--data-category` to identify the source of untagged files. The first-line header `# data_category: synthetic` survives a round trip and conflicting categories raise an error. Untagged inputs default to `unverified_prediction`.
- `fit.tsv` saves observed, calculated and observed-minus-calculated intensities on the original grid. The JSON summary includes input file hashes, the fitted lattice, the trial history, residual warnings and covariance information. A successful run only establishes that computation finished. Inspect the difference curve and assumptions before using the fit.

## Other commands

The two examples below use the simulated scan above. The second candidate in the mixture is deliberately absent. See the [eight weighed mixtures](../benchmarks/diffraction/cpd_1a.md) for a copper doublet and measured data.

```bash
mattercu xrd index nd-sim/pattern.xy --out-dir nd-index
mattercu xrd quantify nd-sim/pattern.xy \
    --cif data/structures/NdNiO2.cif data/structures/SrCuO2.cif --out-dir nd-mixture
python examples/11_xrd_rixs.py
```

Use the [Rietveld instructions](diffraction_rietveld.md) for engine installation and the experimental lead sulfate example. For all commands, write to a new directory to preserve previous results.

## Python

```python
import numpy as np
from mattercu.diffraction import (
    PowderStructure, fit_profile, match_peaks, powder_reflections, simulate_pattern,
)

cell = PowderStructure.from_cif("data/structures/NdNiO2.cif")
lines = powder_reflections(cell, two_theta_range=(10.0, 90.0))
pattern = simulate_pattern(cell, np.linspace(10, 90, 4001), zero_deg=0.08)
fit = fit_profile(cell, pattern, refine="zero_deg")
print(fit.parameters, fit.warnings)

# Synthetic candidate check in calibrated 2θ coordinates.
assignment = match_peaks([17.5, 22.67, 27.16], lines, tolerance_deg=0.06)
for pair in assignment.matches:
    print(pair.observed_two_theta, pair.reflection.hkls, pair.residual_deg, pair.ambiguous)
print(assignment.unmatched_observed)
```

The one-to-one assignment maximizes the number of pairs inside the angular tolerance, then minimizes the total absolute angular error. Inspect unmatched observations, unmatched predicted lines and local alternatives. Weak lines, overlaps and other phases can all affect the assignment. `rms_error_deg` measures only assigned pairs.

## Native single-phase physics and assumptions

Use Å for direct lattice vectors, spacing and wavelength, Å² for isotropic $B$, and degrees for 2θ, shifts and widths. Given row lattice vectors $A$, the reciprocal vector in cycles per Å is $g=hA^{-T}$ and $s=|g|/2=\sin(\theta)/\lambda$. The kinematic structure factor is

$$
F_h = \sum_j o_j f_{0j}(s) \exp(-B_j s^2)\exp(2\pi i h\cdot r_j).
$$

Each signed reflection contributes $|F_h|^2(1+\cos^2(2\theta))/(\sin^2\theta\cos\theta)$ for an unpolarized Bragg–Brentano scan of a random powder. Equal-spacing contributions add as intensities, including both Friedel partners. Multiplicity is already counted. Areas are in arbitrary units. The sampled profile uses unit-area Gaussians truncated at eight standard deviations without edge renormalization.

[Gemmi](https://gemmi.readthedocs.io/en/latest/scattering.html) supplies neutral IT92 form factors for $s<2$ Å⁻¹ and [CIF symmetry expansion](https://gemmi.readthedocs.io/en/latest/chemistry.html#small-molecules). Supply one small-molecule CIF block with a complete cell and fractional sites. Without symmetry information the sites are treated as a full P1 cell. Missing occupancy and displacement columns imply unit occupancy and zero $B$. Isotropic $U$ converts via $B=8\pi^2U$. Unknown numeric entries, ambiguous symmetry expansion and anisotropic displacement parameters are rejected. `PowderStructure.from_material` uses the explicit sites of a MatterCU `Material` with unit occupancy and zero $B$. Load the CIF directly when those fields matter.

The default Gaussian model omits anomalous dispersion, preferred orientation, absorption, wavelength doublets, anisotropic broadening and angle-dependent instrumental effects. Use `powder_reflections(anomalous=True, ...)` for dispersion and the [laboratory profile](diffraction_calibration.md) for angle-dependent doublets and phase response. The fitted width alone cannot separate instrument resolution, crystallite size and strain. Numerical limits on enumeration and assignment prevent excessive allocation for large cells or peak lists.

## Single-phase profile fit interpretation

1. Fit nonnegative scale and constant background. The background allows either sign.
2. Search and refine **one** position parameter. Use `zero_deg` for a rigid shift within ±0.5°, or `lattice_scale` for a uniform multiplier between 0.99 and 1.01 on an independently zero-calibrated scan. A positive offset moves peaks toward larger 2θ. The uniform multiplier preserves all cell angles and axial ratios.
3. Release the common Gaussian FWHM, bounded below by the greater of 0.01° and twice the median grid step, and above by 2° or the IT92 range. Each stage retains the previous result on failure or a numerical increase in weighted error beyond tolerance. The recorded acceptance concerns the numerical objective only.

For XYE the weights are $1/\sigma_i^2$. For XY they are uniform. The reported percentage is $100\sqrt{\sum_i w_i(y_i-\hat y_i)^2/\sum_i w_i y_i^2}$. The local linearized covariance assumes independent errors. XY estimates the error variance from the remaining degrees of freedom. XYE uses the supplied absolute variances. Matrices follow `parameter_order`. Bound-limited, rank-deficient or incomplete final fits suppress covariance. Correlations above 0.98 in magnitude trigger review.

Three consecutive positive residuals over five standard deviations flag a region. With no supplied errors the threshold uses a robust median absolute deviation estimate and a numerical floor. Each reported position is the sampled residual maximum in one flagged region. This diagnostic can miss weak features and can respond to model error. It cannot establish a second phase.

## Checks

```bash
python -m pip install -e ".[dev,diffraction]"
python -m pytest -q tests/test_diffraction*.py
```

The tests cover analytical positions and multiplicities, body-centred extinctions, skew cells, independent Gemmi structure factors, profile area, noise, unit scaling, bounds, ambiguity and CLI replay. The silicon check uses the lattice parameter from Table 1 and all 11 **computed** Cu Kα positions from Table A1 of the [NIST SRM 640g certificate](https://tsapps.nist.gov/srmext/certificates/640g.pdf#page=3). It checks agreement within half the published 0.001° rounding interval.
