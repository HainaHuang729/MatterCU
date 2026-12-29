# IUCr CPD 1a · powder-mixture replay

This [benchmark](cpd_1a.py) fits a measured pattern of a weighed mixture of corundum, fluorite and zincite. **The candidate phases are known.** The fit uses their fixed structural models. The weighed fractions enter only when scoring the completed fit. This is a development example. The peak-support diagnostic was developed with this scan.

## Reproduce locally

Run from the repository root using a fresh output directory. The benchmark itself is offline.

```bash
python -m pip install -e ".[diffraction]"
curl -fL https://raw.githubusercontent.com/diffpy/pyobjcryst/d7def9200bbec0c1205dda85f130bfe3f4bb5703/docs/examples/data/cpd-1a.prn -o cpd-1a.prn
python benchmarks/diffraction/cpd_1a.py cpd-1a.prn --out-dir cpd-replay
```

The script checks the [pyobjcryst mirror](https://github.com/diffpy/pyobjcryst/blob/d7def9200bbec0c1205dda85f130bfe3f4bb5703/docs/examples/data/cpd-1a.prn) against SHA-256 `34f00ddb8c80b841df26fa93ee2a224adff466001e6365d5b003d8a07daa1903`. Its header attributes the scan to the [IUCr Commission on Powder Diffraction](https://www.iucr.org/__data/iucr/powder/QARR/col/cpd-1a.prn). The repository does not include the scan.

`summary.json` records scan and structure hashes, settings, estimated fractions and uncertainties, flags and numerical failures. The four CSV files contain the input counts, assumed standard deviations, calculated pattern, residual, background and phase contributions for each completed fit. Incomplete computations return a nonzero process status. A completed run can still carry a scientific warning.

## Acquisition and assumptions

- [Madsen et al. (2001), §3.1.1](https://journals.iucr.org/j/issues/2001/04/00/hw0085/hw0085.pdf#page=4) describe a Philips X’Pert copper source at 40 kV and 40 mA, a graphite monochromator after the sample, 0.02° steps and 3 s per step. They report a 15–145° interval. **The mirrored file spans 5–150°**, and this replay uses all 7,251 points. The origin of the range discrepancy remains unresolved.
- The file contains no uncertainties. This calculation uses the counting-noise approximation $\sigma_i=\sqrt{\max(y_i,1)}$. Its fitted uncertainties omit model bias, mixing error, uncertainty in the structures, and correlations between detector channels.
- We model Cu Kα with 1.54056 and 1.54439 Å wavelengths and secondary-to-primary intensity ratio 0.5. A fixed 50% Lorentzian pseudo-Voigt mixture shares a fitted constant width and a zero offset across phases. A fourth-degree Chebyshev curve accounts for background. These are modeling choices. The reflection library has no preferred orientation, anomalous dispersion or microabsorption correction.
- The [three CIFs](../../examples/diffraction/) encode the conventional cells from the [pyobjcryst QPA tutorial](https://github.com/diffpy/pyobjcryst/blob/d7def9200bbec0c1205dda85f130bfe3f4bb5703/docs/examples/QPA-Quantitative%20phase%20analysis.ipynb). The zincite oxygen parameter uses $u=0.3819$ from [Mora-Fonz et al., Fig. 1](https://doi.org/10.1021/acs.chemmater.7b01487). All sites have full occupancy and the model assumes zero isotropic displacement. The cells expand to Al₁₂O₁₈, Ca₄F₈ and Zn₂O₂.

## Results

[Madsen et al., Table 1](https://journals.iucr.org/j/issues/2001/04/00/hw0085/hw0085.pdf#page=2) give the weighed values without standard deviations. They report separate uncertainties for replicate analytical determinations. We leave the weighing uncertainties unspecified.

| Phase | Weighed wt% | Fitted wt% | Fit SD in percentage points | Error in percentage points | Share of fitted peak area |
|---|---:|---:|---:|---:|---:|
| Corundum | 1.15 | 1.425 | 0.052 | +0.275 | 0.91% |
| Fluorite | 94.81 | 95.415 | 0.056 | +0.605 | 92.28% |
| Zincite | 4.04 | 3.160 | 0.027 | −0.880 | 6.81% |

The mean absolute error is **0.587 percentage points**. The fit gives a −0.01574° zero shift, 0.14696° FWHM and 28.73% weighted profile residual. All three phases have support in the model. The `structured_positive_residual` warning and the composition errors above the local fit SD indicate that the model misses systematic effects. Zincite is underestimated by about 22% relative to its weighed fraction.

### Leave one candidate out and refit

| Omitted phase | Rwp | Isolated residual maxima | First two positions in 2θ |
|---|---:|---:|---|
| None | 28.73% | 0 | — |
| Corundum | 28.98% | 2 | 25.58°, 35.18° |
| Fluorite | 80.90% | 19 | 28.28°, 32.76° |
| Zincite | 33.20% | 8 | 31.78°, 34.44° |

Removing trace corundum raised Rwp by only 0.25 percentage points. The local residual still flagged two lines. Each omitted-phase fit suppressed reportable mass fractions. The retained model-only normalization illustrates what the incomplete model would imply if taken literally. See [phase analysis](../../docs/diffraction_phases.md) for formulas and diagnostic rules.

## Frozen replay on samples 1b–1h

The [holdout script](cpd_holdout.py) uses the same CIFs, doublet, profile, fitting options and decision thresholds as 1a. Each scan has its own fitted offset, width, background and scales. Running it requires the original `cpd-1a.prn` from the first example plus the [eight mirrored RietX files](https://github.com/yue-here/rietx/tree/223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/qarr). Preserve the original bytes, including line endings.

```bash
mkdir cpd-scans
curl -fL 'https://raw.githubusercontent.com/yue-here/rietx/223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/qarr/cpd-1[a-h].prn' -o 'cpd-scans/cpd-1#1.prn'
python benchmarks/diffraction/cpd_holdout.py cpd-scans --original cpd-1a.prn --out-dir cpd-holdout
```

The script checks each SHA-256 digest before fitting. The two 1a files differ in headers and formatting. All 7,251 numeric angle and count pairs agree exactly. Sample 1a is excluded from the following scores. These are separate mixtures from the same experiment and instrument, with all three phases present in every scan. Generalization to other instruments and false-positive rates for absent phases require additional tests.

| Sample | Rwp | Conditional corundum wt% | Fluorite wt% | Zincite wt% | Mean absolute error in percentage points | Reportable mass fractions |
|---|---:|---:|---:|---:|---:|---|
| 1b | 37.65% | 94.37 | 4.28 | 1.35 | 0.039 | Withheld |
| 1c | 26.20% | 7.30 | 1.94 | 90.76 | 1.887 | Withheld |
| 1d | 27.60% | 14.70 | 57.11 | 28.19 | 3.137 | Available |
| 1e | 32.40% | 54.76 | 31.60 | 13.64 | 1.318 | Available |
| 1f | 26.97% | 30.09 | 20.15 | 49.76 | 3.642 | Available |
| 1g | 28.11% | 32.65 | 37.31 | 30.04 | 2.783 | Available |
| 1h | 28.55% | 36.21 | 37.27 | 26.53 | 2.442 | Withheld |

All seven fits completed. All 21 candidate entries passed the support screen, and all seven fits showed structured residuals. Three scans had additional unexplained peaks, which withheld their mass fractions. The table includes those conditional estimates to show errors before screening. The script compares each value to its published weighed percentage and preserves the source rounding.

Across all 21 conditional estimates, the mean absolute error was **2.178 percentage points** and the root mean square error was 2.670. Zincite was underestimated on all seven scans. The largest error was −5.464 percentage points on 1f. For the 12 values from the four scans with reportable masses, the mean absolute error was **2.720 percentage points**. The residual check therefore failed to select a more accurate subset in this experiment. It diagnoses missing or mismodeled features, and provides no guarantee of a small composition error.
