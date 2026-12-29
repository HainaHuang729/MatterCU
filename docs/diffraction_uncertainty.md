# From powder XRD to a held-out RIXS spectrum

[Example 11](../examples/11_xrd_rixs.py) asks how adding a single diffraction measurement changes a prediction when all other evidence stays fixed. Both runs use Mode C. The experiment is a synthetic consistency check with a known answer.

```bash
python -m pip install -e ".[diffraction]"
python examples/11_xrd_rixs.py
```

The script writes a JSON report to stdout. It runs locally without an external diffraction engine, a network connection or an LLM.

## Use the cell covariance

For a zero-calibrated powder scan with a single phase, fit a uniform lattice multiplier. Keep the covariance from the whole fit, including the uncertainty induced by the scale of the intensity, background and peak width.

```python
from mattercu.diffraction import fit_profile
from mattercu.diffraction.uncertainty import CellEstimate, compare_xrd_constraints

fit = fit_profile(structure, observed, refine="lattice_scale")
cell = CellEstimate.from_profile_fit(
    fit, source_id="sample-17-xrd", data_category=observed.data_category
)
```

The adapter rejects a zero-shift-only fit, missing covariance, an unaccepted final stage and unresolved diagnostic warnings. If the original direct-cell lengths are the vector $d$ and the fitted multiplier is $s$, the lengths have mean $s d$ and covariance $\mathrm{Var}(s) d d^T$. All three lengths carry one independent measurement. The initial cell ratios and angles are fixed. Instrument calibration and model errors need a separate treatment.

For a [GSAS-II export](diffraction_rietveld.md), check the status and any warnings. The adapter rejects incomplete runs and requires explicit review of warnings before propagation.

```python
cell = CellEstimate.from_rietveld(result, phase_name)
# Example for a tetragonal model that predicts a and c independently.
cell = cell.subset("a", "c")
```

Supply lengths in Å and angles in degrees, with covariance in products of those units. Keep the original order of `names`, `values` and both matrix axes. Reciprocal metric coefficients, standard deviations alone and a correlation matrix cannot replace the direct-cell covariance. A subset selects a marginal covariance. Removing dimensions is valid only when the remaining parameters describe the question being tested.

## Fit two matched posteriors

```python
without_xrd, with_xrd = compare_xrd_constraints(
    prior, independent_probes, cell,
    predict_cell=lambda p: {"a": p["a"], "c": p["c"]},
    target_id="sample-17-rixs", seed=34, n_samples=512,
)
```

Here the prior is a `mattercu.inference.JointInversionPrior` on parameters that include `a` and `c`. The example script instead uses one common multiplier and charge-transfer energy. The cell model returns named physical dimensions from latent parameters. The two runs use the same prior, independent auxiliary probes, random seed and proposal budget. Both call MatterCU's existing importance sampler, which fits a separate local proposal in each arm. Check effective sample size before using the weighted samples.

For a residual $r = d_{model} - d_{obs}$ and covariance $C$, the squared whitened residual is $r^T C^+ r$ on the allowed subspace. The implementation first standardizes the axes, then retains modes above $10^{-12}$ of the largest eigenvalue of the standardized covariance. A prediction that breaks fixed or tied directions raises an error. This prevents duplicated evidence and false precision. The sampler sees dimensionless, unit-variance components. Absolute evidence estimates across arms with different observations or units are unsuitable for ranking the models.

Give each auxiliary measurement a unique source ID in its `name` field. Reusing the withheld target ID, including another XRD measurement in the baseline, declaring correlated auxiliary groups or selecting Mode A or B raises an error. The inversion API receives the target ID only. Callers must still verify dataset ancestry and ensure that the model, prior, callbacks and instrument parameters were frozen without consulting the target. Arbitrary Python closures and renamed copies cannot be audited from IDs alone.

## What the nickelate test measures

- **Reference inputs.** The example reads the repository [NdNiO₂ cell](../data/structures/NdNiO2.cif) and reuses the reference crystal-field splittings from [MatterCU's earlier NdNiO₂ transfer study](../src/mattercu/inference/joint_inversion.py). No experimental spectrum enters this test.
- **Synthetic observations.** The generator uses $s=0.993$ and $\Delta_{CT}=4.1$ eV. It creates a Gaussian powder profile with independent unit-variance noise and two noisy scalar proxies for XAS and XPS. Their assumed mean functions are $\sqrt{\Delta_{CT}^2 + (2.8\,\mathrm{eV})^2}$ and $0.35\Delta_{CT}$. Both arms use the same proxy values with standard deviations of 0.08 and 0.06 eV.
- **Assumed physics.** Local crystal-field splittings scale as $s^{-5}$ with fixed hopping. The same single-site `NiOClusterRIXSModel` generates the noiseless target and all posterior spectra. This deliberately favorable test omits uncertainties in that relation, collective excitations, detector noise in RIXS and model discrepancy.
- **Inferred quantities.** Independent Gaussian priors on $s$ and $\Delta_{CT}$ have means 1 and 4.2 eV, standard deviations 0.008 and 0.5 eV, and truncation intervals [0.96, 1.04] and [2, 6.5] eV. Each arm draws 128 proposals. The script evaluates the cluster solver for every positive-weight draw, area-normalizes each curve over 1–2.3 eV, and calculates the weighted mean and pointwise 2.5% and 97.5% quantiles before scoring.
- **Withheld target.** The Ni L-edge calculation uses 853 eV incident energy, σ incidence, both outgoing polarizations, 20 K, 80 meV intrinsic FWHM and a 10 meV energy-loss grid. The peak score is the distance between the grid maxima. An error of zero means the maxima occupy the same bin.

A run with seed 34 gave a powder $R_{wp}$ of 1.968% and a fitted multiplier of 0.993022. The rank-one cell covariance reduced the posterior standard deviation of the multiplier from 0.00796 to 0.0000340.

| Synthetic result | XAS + XPS | Same probes + XRD |
|---|---:|---:|
| Effective sample size out of 128 | 117.1 | 117.1 |
| RIXS shape RMSE (eV⁻¹) | 0.5122 | 0.01149 |
| Peak distance (meV) | 10 | 0 |
| Mean pointwise 95% band width (eV⁻¹) | 1.3505 | 0.06184 |

The target lay inside both pointwise bands at all grid points. A single simulated spectrum cannot establish interval calibration or performance on real samples. A material-level test needs matched independent scans, a physically validated structure-to-Hamiltonian map and a frozen experimental RIXS holdout.

## Measured thin films

[Four nickelate series](../benchmarks/diffraction/paired_films.md) provide measured counterparts to the synthetic example, including a direct cluster calculation and a Mode C comparison using real XAS, XRD and held-out RIXS. Use a symmetric film reflection only when the (00l) assignment is known independently.

```python
from mattercu.diffraction import PowderPattern, fit_film_reflection

scan = PowderPattern.read("film.xy", data_category="published_experiment")
peak = fit_film_reflection(
    scan, order=2, window_deg=(52.9, 57.6), wavelength=1.5406,
    source_id="film-17-XRD-002", angle_floor_deg=0.02,
)
print(peak.center_deg, peak.cell.values, peak.cell.covariance)
```

The example window is specific to a reduced PrNiO₂ film. The estimator fits a Gaussian plus a linear baseline to at least twelve points and rejects poorly resolved, truncated, gapped or bound-limited results. A known zero may be supplied via `zero_deg`. With $\theta=(2\theta_\mathrm{obs}-Z)/2$, the inferred direct length is $c=l\lambda/(2\sin\theta)$. The model assumes an orthogonal c axis normal to the film. In quadrature, the local center SD and supplied angular error floor contribute $\sigma_c=c\,\sigma_{2\theta}/(2\tan\theta)$ with the angular error in radians.

`peak.input_category` identifies the observation. `peak.cell` is a one-length `CellEstimate` tagged `unverified_prediction`. Check other orders, substrate interference, finite-thickness fringes and background sensitivity before using its variance in inversion. An apparent c from a symmetric scan alone cannot establish in-plane strain or oxygen vacancy concentration. Use distinct IDs for every measured source and withhold the entire target spectrum. The [replay](../benchmarks/diffraction/README.md#replay-the-calibration-and-film-tests) preserves both improvements and degradations.
