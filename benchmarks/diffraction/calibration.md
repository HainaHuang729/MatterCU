# Powder calibration on measured data

Run the [offline or download-assisted replay](README.md#replay-the-calibration-and-film-tests). The [calibration guide](../../docs/diffraction_calibration.md) describes the public Python and command-line interfaces. All inputs here are `published_experiment`. Model outputs are `unverified_prediction`. These are retrospective comparisons on public files.

![Signed zincite errors, unexplained residual in 1b, Bruker multiplet candidates and 20 paired NIST calibration residuals](calibrated.png)

**A–B** show the signed composition errors and the persistent residual on sample 1b. **C** labels candidate companions by wavelength. **D** compares angular fits and calibrated errors against the NIST reanalysis. Each pair of adjacent points corresponds to preparations a and b of one bottle. The x positions follow bottle labels 100 through 1000 in steps of 100.

## Does the zincite shortfall survive calibration?

[IUCr CPD sample 1](cpd_1a.md) comprises eight mixtures of corundum, fluorite and zincite. The original constant-width model was developed on 1a. We keep the primary evaluation on 1b–1h for comparability. The laboratory model was developed after inspecting this series. Leave-one-mixture-out fitting isolates the **response factors** from the test weighing, while the choice of profile and checks remains retrospective.

[`cpd_calibration.py`](cpd_calibration.py) verifies the [eight scans](https://github.com/yue-here/rietx/tree/223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/qarr) and reports input structure digests. It uses the weighed fractions from [Madsen et al., Table 1](https://journals.iucr.org/j/issues/2001/04/00/hw0085/hw0085.pdf#page=2), which give no weighing SD. All files cover 5–150° in 0.02° steps, wider than the 15–145° reported in the paper. We retain all 7,251 points of each file and use $\sqrt{\max(I,1)}$ as a working uncertainty.

The laboratory model uses Cu Kα₁ and Kα₂ at 1.54056 and 1.54439 Å, with initial ratio 0.5, an assumed 26.6° graphite monochromator angle and a possible [Cu Kβ](https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?element=Cu&trans=KM3&units=eV) contribution at 1.39222 Å. Calibration uses six or seven other mixtures with all three masses reportable. For each fold the solver sees neither the target weighing nor the target scan as a standard. The same factors multiply every point estimate in that fold before closure. Calibration leaves the fitted pattern unchanged.

| Metric on 1b–1h | Constant width | Laboratory | Laboratory + standards |
|---|---:|---:|---:|
| MAE across 21 conditional fractions (percentage points) | 2.178 | 0.529 | 0.182 |
| RMSE across all 21 | 2.670 | 0.680 | 0.217 |
| Largest absolute error | 5.464 | 1.348 | 0.386 |
| Mean signed ZnO error | −3.207 | −0.706 | +0.003 |
| Mixtures with ZnO below weighing | 7/7 | 7/7 | 2/7 |
| Mixtures with three reportable masses | 4/7 | 6/7 | 6/7 |
| MAE on each model's reportable subset | 2.720 | 0.612 | 0.188 |

The subset in the last row changes across models. Compare all 21 conditional fractions first. A nearly zero mean signed error can conceal errors of opposite sign.

| Scan | Laboratory Rwp (%) | ZnO error, constant | Laboratory | With standards | Screening after calibration |
|---|---:|---:|---:|---:|---|
| 1a | 13.87 | −0.880 | −0.231 | −0.124 | Review |
| 1b | 11.38 | −0.011 | −0.038 | +0.041 | Withhold, 26.96° |
| 1c | 9.06 | −2.825 | −0.188 | +0.140 | Review |
| 1d | 11.09 | −4.705 | −0.812 | +0.021 | Review |
| 1e | 10.73 | −1.611 | −0.821 | −0.226 | Review |
| 1f | 9.66 | −5.464 | −1.348 | −0.201 | Review |
| 1g | 10.41 | −4.174 | −0.801 | +0.237 | Review |
| 1h | 10.61 | −3.663 | −0.932 | +0.009 | Review |

All eight residuals retain structure near modeled peaks. Omitting the satellite restores isolated residuals at 28.64° and 32.66° on 1c. Their agreement with a shorter wavelength is suggestive. The 26.96° residual on 1b survives both choices. Its origin remains unknown. All 24 deliberate omissions (three phases × eight scans) complete, flag isolated positive residuals and withhold all masses. Only the candidate set and relative responses on this instrument were tested.

## Does the Bruker scan support a cubic cell?

[`cubic_validation.py`](cubic_validation.py) repeats the [baseline scan](../../docs/diffraction_indexing.md) from the [GSAS-II laboratory tutorial](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials/blob/a9218206342c50ea89ae6442d4edc5760cad08b4/MDtutorials/CWInstDemo/FindProfParamCW.md). The original 14 maxima favor a tetragonal metric. With the RAW header wavelengths and one-step tolerance (0.0197448°), five maxima are consistent with Kα₂ and one at 27.4066° is consistent with a weak Kβ companion of the 30.3936° maximum. The retained eight peaks all match the top primitive cubic candidate, $a=4.15618$ Å. No reference lattice enters the grouping.

The local two-wavelength profile fit on 10–70° gives 4.1560688 Å with fixed geometry. The trial angular model also misses the nominal interval. The tutorial identifies the material as [SRM 660b](https://www.nist.gov/publications/certification-standard-reference-material-660b) and starts at 4.15689 Å. We compare against 4.15691 ± 0.00008 Å at 22.5 °C. The file lacks verified bottle identity and sample temperature. The scan alone cannot determine the absolute length scale to the certificate precision.

An **internal** scale check assigns alternate shells to the reference calibration and applies that scale to the remaining four disjoint peak windows. The corrected test means are 4.1569554 and 4.1568646 Å, each about 0.000045 Å from the supplied reference. The propagated SD is about 0.000100 Å using the full quoted half-width as a conservative input SD. These are two directions of the same check. Individual lines can deviate more, and the shared standard precludes an independent accuracy claim.

## How sensitive are other LaB₆ scans to geometry?

| File or run | Included shells | Fixed a (Å) | Angular a (Å) | Reference at 295.65 K (Å) |
|---|---:|---:|---:|---:|
| [Wide laboratory GSAS](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials/tree/a9218206342c50ea89ae6442d4edc5760cad08b4/MDtutorials/CWInstDemo/data) | 20 | 4.1588994 | 4.1569497 | Revision unknown |
| [APS 11-BM 3844](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials/tree/a9218206342c50ea89ae6442d4edc5760cad08b4/FitPeaks/data) | 103 | 4.1568727 | 4.1569149 | [660a](https://tsapps.nist.gov/srmext/certificates/archives/660a.pdf), 4.1569162 ± 0.0000097 |
| [APS 11-BM 3095, with cBN](https://github.com/yue-here/rietx/blob/223d44ff64d87c708e3c66876baffc2dd150dd9e/tests/data/README.md) | 58 | 4.1568977 | 4.1568608 | [660b](https://www.nist.gov/publications/certification-standard-reference-material-660b), 4.15691 ± 0.00008 |
| [NIST DBD 100a](https://catalog.data.gov/dataset/diffraction-data-for-srm-660c) | 24 | 4.1560801 | 4.1567251 | [660c](https://tsapps.nist.gov/srmext/certificates/660c.pdf), 4.156826 ± 0.000080 |

For these known phases, use 4.16 Å as the initial search seed. Angular fits use $D\cos\theta+A\cot(2\theta)$ for wide laboratory scans and $Z+A\cot(2\theta)$ for APS, allowing excess scatter. The working scatter is 0.000212° and 0.000082° for 3844 and 3095. APS files use 0.413128 and 0.413680 Å at 295 K. The 3095 identification follows the contributor. Both angular point estimates fall inside the respective quoted intervals before temperature correction, although 3095 is closer with fixed geometry. The 3844 local fit SD is 0.000015 Å, larger than the reference half-width. The NIST file reports 294 K. None of these numerical comparisons removes the temperature difference. See the JSON for rejected lines, local shape limits, residuals and delete-one-shell errors.

## Can spacing calibration transfer to another bottle?

[`nist_transfer.py`](nist_transfer.py) uses [NIST's original 20 profiles](https://catalog.data.gov/dataset/diffraction-data-for-srm-660c) of two preparations per bottle from ten bottles. The archive's 100a is byte-identical to the scan in the table, so this gives 24 distinct LaB₆ scans overall. The fitting loop reads only measured angles, intensities and inverse variances from the `_meas` blocks. It does not import NIST's computed intensities, reference lattice, displacement or indices.

In each fold the spacing calibration uses the remaining nine bottles with identical optics and reported temperature. Its reference is the mean of the 18 training CIFs' separate fundamental-parameters reanalyses at 294 K. The two test entries are compared against their corresponding reanalyses after freezing the scale. A shared reference SD of 0.000040 Å, half the [k = 2 certificate half-width](https://tsapps.nist.gov/srmext/certificates/660c.pdf), is assumed for propagation. The certified value itself is at a different temperature.

| Error against same-temperature reanalysis | Fixed | Angular | Angular + other bottles |
|---|---:|---:|---:|
| MAE (Å) | 0.0005576 | 0.0000733 | 0.0000178 |
| RMSE (Å) | 0.0006177 | 0.0000765 | 0.0000228 |
| Maximum absolute error (Å) | 0.0013092 | 0.0001146 | 0.0000437 |

This tests agreement across preparations within a single certification pool. The comparator and experiment share the measured profile. Independent metrology, transfer to a different material and correction of an unrelated Bruker instrument require separate standards.
