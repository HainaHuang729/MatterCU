# Joint XRD and RIXS validation on nickelate films

[Replay all four studies](README.md#replay-the-calibration-and-film-tests) with public inputs and frozen file digests. The question is whether measured structural information improves a prediction for a held-out RIXS curve when all other inputs stay fixed. The repository includes one direct quantum calculation, matched empirical transfers, and negative controls. They answer different questions and have different error scales.

| Material | Pairing evidence | RIXS curves used | Data origin |
|---|---|---:|---|
| La₃Ni₂O₇₋δ / LAO | Explicit annealed sample numbers #1 and #2 | 2 spin spectra, plus 2 separated components | [Zhong et al., Figs. 1b, 2f,g, 3a](https://doi.org/10.1088/0256-307X/43/6/060717) |
| PrNiO₂ | Reduced PNO112 on STO or LSAT | 32 σ and 2 π | [Gao's measured CSV tables](https://doi.org/10.6084/m9.figshare.26003392.v1), [article](https://doi.org/10.1038/s41467-024-49940-4) |
| LaPr₂Ni₂O₇ | Insulator, SC2 and Metal on SLAO | 3 | [Zhang et al., Fig. 3f and Fig. 2a–d](https://arxiv.org/pdf/2604.14701v2#page=3) |
| La₂NiO₄ | 12 nm films on STO, NGO or LAO | 6 | [Biało et al., Figs. 1a, 2b,c](https://arxiv.org/pdf/2306.05828v2#page=2), [published article](https://doi.org/10.1038/s42005-024-01701-x) |

There are ten film labels and 45 measured RIXS traces in the tested regions. Two author-separated components are counted separately. Reusing energy windows, reversing directions, changing models or sampling more momenta does not create independent specimens. Only the first study has explicit preparation numbers for the pair. The other studies support matching by the stated sample labels within a paper. Physical serial numbers, laboratory chain of custody and identical illuminated areas are unavailable. The pairing relies on more than composition alone.

`published_experiment` denotes measurements, including digitized plotted observations. Fitted cells and predictions carry `unverified_prediction`. A symmetric isolated $(00l)$ peak gives an apparent $c=l\lambda/(2\sin\theta)$ under the assumptions in [the film guide](../../docs/diffraction_uncertainty.md#measured-thin-films). Do not infer in-plane dimensions from that peak alone.

![Measured XRD windows and held-out RIXS for each of the four published film series](paired.png)

**Left** shows each XRD trace after subtracting its window minimum and dividing by its range for display. **Right** compares one measured RIXS target per series with the matched prediction arms. The concentrated theoretical peak in D misses much of the measured spectral width. The comparisons below use all eligible targets.

## Numbered samples on the same substrate

[`oxygen_series.py`](oxygen_series.py) pairs two five-unit-cell La₃Ni₂O₇₋δ films on LaAlO₃. The as-grown RIXS reference was taken from an earlier study and is excluded. Fig. 1b uses monochromated Cu Kα₁ at 1.5406 Å. The fit tests six orders. Both samples resolve (006), (0010) and (0012) above five residual RMS. Lower-contrast or truncated lines are recorded separately. The reported working error combines the across-order sample SD and RMS per-line error, retaining a 0.04° angular floor.

| Film | Vacuum anneal | Mean apparent c (Å) | 1.6 eV fitted center (eV) | Refit area | Approximate Fig. 2h area |
|---|---|---:|---:|---:|---:|
| #1 | 300 °C, 30 min | 20.632 ± 0.030 | 1.591 ± 0.010 | 8.27 | 8.51 |
| #2 | 400 °C, 60 min | 20.645 ± 0.036 | 1.608 ± 0.019 | 7.30 | 7.15 |

For the high-energy feature, only the open-square data of the separated component within 1.35–1.80 eV were fitted to a Gaussian, independently of the published blue fit. Center errors are local regression SDs. Fig. 2h is a consistency check on those same data. ID32 used π polarization at 20 K. The Fig. 2 caption gives 23° incidence, whereas the text gives 20°. Neither value is needed for the digitization. The low-energy comparison uses the full Fig. 3a traces at (0.06,0), 856.4 eV, 90° scattering angle, approximately 32 meV resolution.

Using #1 to predict #2 and vice versa, a trial $c^{-10}$ rescaling gives a mean shape RMSE of 0.723 versus 0.735 eV⁻¹ without shifting over 40–120 meV. The measured traces include the elastic tail. The separate $c^{-5}$ test moves the fitted dd component and its width, preserving its training area. Error against the held-out square markers increases from 8.46 to 8.64 in plotted intensity units. The apparent difference in c, 0.012 ± 0.046 Å, is unresolved. Neither the apical bond length nor vacancy concentration follows from the measured c alone.

### Does uncertainty in the cell difference change the result?

Run [the paired sensitivity check](oxygen_sensitivity.py) on the saved curves after the film replay. It needs no downloads.

```bash
python benchmarks/diffraction/oxygen_sensitivity.py "$scratch/results/oxygen" \
    --output "$scratch/numbered-film-sensitivity.json"
```

The two transfers reuse one log ratio $r=\log(c_2/c_1)$ with opposite signs. Set $s_i=\sigma_i/c_i$ for the working errors above. Use 8,192 midpoint quantiles of a normal error in $r$ with variance $s_1^2+s_2^2-2\rho s_1s_2$. The correlation $\rho$ is unknown. Check three assumed values. Recompute both directions together and compare their mean error at each quantile with the unshifted baseline.

| Assumed correlation | SD in log ratio | Scenarios with lower spin RMSE | Scenarios with lower dd RMSE |
|---|---:|---:|---:|
| 0 | 0.002250 | 39.1% | 38.9% |
| 0.5 | 0.001604 | 51.3% | 35.4% |
| 0.9 | 0.000763 | 77.5% | 21.5% |

These fractions describe the assumed error model. They provide neither experimental success rates nor significance tests. For independent errors, the 5th and 95th percentiles of the spin RMSE change are −2.05% and +29.98%. The point estimate alone hides this sensitivity.

A second comparison averages predictions **before** scoring. Give both arms identical log-ratio spread, centered on zero or the measured ratio. With independent errors, mean-curve spin RMSE is 0.7046 versus 0.6900 eV⁻¹ (−2.07%), while dd error is 8.42 versus 8.59 (+2.11%). This isolates the effect of moving the center from broadening alone. Halving the number of nodes changes the three pairs of relative effects by less than 0.00005 percentage points. No target spectrum determines the prior spread or the point predictions.

## Author-supplied numerical data on PrNiO₂

[`prnio2.py`](prnio2.py) reads [Qiang Gao's archive, version 1](https://doi.org/10.6084/m9.figshare.26003392.v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It selects the reduced phase (PNO112) on each substrate and rejects the precursor (PNO113). Each XRD trace has 1,302 points. The (002) centers, 55.354° and 54.940°, agree with the rounded values 55.4° and 55.0° in [Supplementary Note 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC11220032.1/41467_2024_49940_MOESM1_ESM.pdf#page=2). With nominal Cu Kα 1.5406 Å, the apparent c values are 3.317 and 3.340 Å. The (001) values, 3.349 and 3.399 Å, disagree beyond local fitting errors. The substrate (002) spacing ratio gives −0.893% as a proxy for the change of in-plane spacing under coherent epitaxy. Partial relaxation is reported for LSAT.

The STO σ table repeats some momentum headers. The script fixes a column map and checks its identity against the experimental black markers in all 32 panels of [Fig. 2](https://publications.diamond.ac.uk/pubman/downloadpublicationdocument?publicationDocumentId=12807#page=3). Each expected column wins uniquely with correlation above 0.9999. The check rejects inconsistent files. It never changes a model parameter. `matched_rixs.csv` retains the source column, original header, q, polarization, loss in meV and supplied intensity. None of these intensities are read from the PDF.

### Magnetic-band transfer

SIX measured 16 shared in-plane momenta per film at 40 K, 150° scattering angle, σ polarization, 34 meV resolution. Test the paper's simple strain hypothesis $J\propto a^{-10}$ by rescaling the training loss axis and compensating the intensity Jacobian. Smooth each arm to the same 40 meV resolution **after accounting for the change in width under scaling**. Keep the test energy axis unchanged. Normalize separately over the common 110–350 meV band. The statistic is the mean of per-q shape RMSEs in eV⁻¹.

| Direction | Unshifted | Scaled | Improved momenta |
|---|---:|---:|---:|
| STO → LSAT | 1.0682 | 1.2572 | 0/16 |
| LSAT → STO | 1.0682 | 1.0281 | 14/16 |

The STO → LSAT error increases across all four tested windows. The reverse improvement disappears at 150–350 meV. At I21 the common π point (0.25,0.25) at 16 K and 154° gives 0.5013 → 0.6982 eV⁻¹, matching to 60 meV resolution. Other π momenta differ. The supplementary spin-wave model evaluated with the authors' fitted exchange parameters gives a separate energy MAE of 10.65 → 25.61 meV. Those values enter only after spectral prediction. Shifting a whole band also moves the tails and backgrounds. This tests that assumption rather than isolating exchange.

### Direct charge-transfer cluster calculation

[`prnio2_cluster.py`](prnio2_cluster.py) uses MatterCU's `NiOClusterRIXSModel` with `nio6_3d9_ct`. It transfers the [existing NdNiO₂ field](../../src/mattercu/inference/joint_inversion.py), $[1.8024,1.5408,1.5408,0,1.4654]$ eV, and charge-transfer energy 4.2 eV. Both arms use the same nominal 853 eV incident energy, 0.3 eV core half-width, incoming σ, both outgoing polarizations, CSV incidence angles, and azimuth 0° or 45°. Broaden with an 80 meV Lorentzian and the 34 meV Gaussian resolution. Use all 32 σ spectra on 1–4 eV support with unit area. No RIXS spectrum of either film enters the solver input. No alignment, fitted amplitude or target background subtraction is performed.

The baseline keeps the field fixed. The primary XRD arm multiplies by $s^{-5}$ with $s=(a^2c/a_0^2c_0)^{1/3}$, using the film and substrate (002) results and the [Nd reference cell](../../data/structures/NdNiO2.cif). This effective isotropic relation is a trial borrowed from [the synthetic example](../../examples/11_xrd_rixs.py). It is a transfer assumption across rare-earth species.

| Change to the field | Mean shape RMSE (eV⁻¹) | Centroid MAE (meV) |
|---|---:|---:|
| Unchanged | 0.80474 | 174.31 |
| XRD volume-equivalent length | 0.80273 | 167.46 |
| Film c alone, a fixed | 0.80684 | 207.65 |
| (001) instead of (002) | 0.80513 | 200.53 |
| Matched cell spread centered at s = 1 | 0.76556 | 173.88 |
| Same spread centered on XRD | 0.76349 | 167.03 |

For the last two rows, integrate over log length with 15 Gauss–Hermite nodes. Estimate its working spread from disagreement between the two orders and local c uncertainty. Comparing equally smoothed predictions leaves a 0.27% gain. Intrinsic widths of 0.20 and 0.40 eV affect shape error much more than adding XRD. These comparisons indicate model sensitivity and do not establish quantitative spectral accuracy.

## XAS with and without XRD in LaPr₂Ni₂O₇

[`nickelate_curves.py`](nickelate_curves.py) digitizes the vector paths of [Zhang et al., page 3](https://arxiv.org/pdf/2604.14701v2#page=3). The XRD traces retain their plotting offsets. Fit the film peak near 26° as (006), using the long-c convention and nominal 1.5406 Å. The per-film working error combines the regression error, a 0.02° floor and the maximum displacement across four fit windows. XAS uses the grazing-incidence data markers, with an endpoint baseline for the 850.2–855.8 eV centroid. The RIXS curves are π-polarized Ni L₃ spectra at 70 K, 90° scattering angle and (0.1,0.1,L), with about 85 meV resolution. SC1 differs in plane and temperature and is excluded.

[`joint_nickelate.py`](joint_nickelate.py) withholds one entire film. Both arms use only the other two spectra as references. Their mixture weight is $w=\mathrm{logistic}(z)$ with $z\sim N(0,1)$. Interpolate the corresponding training XAS centroids and c values with the same weight. Compare against the target XAS centroid (working SD 0.10 eV) with or without the target XRD constraint. Its variance sums the target variance, the larger training variance and $(0.05\ \mathrm{Å})^2$ for model discrepancy. Apply the posterior mean weight to the training spectra before accessing the test spectrum. Normalize each spectrum separately over 0.25–2.2 eV.

| Withheld film | c (Å) | XAS centroid (eV) | XAS RMSE (eV⁻¹) | XAS + XRD RMSE (eV⁻¹) |
|---|---:|---:|---:|---:|
| Insulator | 20.582 ± 0.016 | 852.442 | 0.14106 | 0.14139 |
| SC2 | 20.804 ± 0.027 | 852.656 | 0.04983 | 0.03621 |
| Metal | 20.793 ± 0.045 | 852.672 | 0.07157 | 0.06035 |
| Mean | | | 0.08749 | 0.07932 |

The posterior mean is computed by one-dimensional quadrature and verified with `compare_xrd_constraints` in Mode C, 4,096 draws and seed 34. Each fit has effective sample size above 3,925. The prior-only and XRD-only means are 0.09564 and 0.08319 eV⁻¹. The main shape gain is 9.34%, but the centroid MAE increases from 8.04 to 8.43 meV. All nine uncertainty combinations and four energy windows retain a positive mean shape gain. Two of six XRD label permutations perform at least as well as the observed pairing. With three films this is exploratory evidence. The test does not separate thickness, oxygen content and epitaxial strain.

## Independent La₂NiO₄ series

[`strained_films.py`](strained_films.py) extracts the 300 K (00l) scans from [Biało et al., Fig. 1a](https://arxiv.org/pdf/2306.05828v2#page=2) and the blue experimental markers from Fig. 2b,c. The film peaks near 43° are assigned to (006) at nominal 1.5406 Å. The apparent lengths are 12.599, 12.702 and 12.779 Å for STO, NGO and LAO. Table 1 gives 12.62, 12.71 and 12.78 Å. The STO discrepancy is larger than the working local error. Treat the pixel and profile errors as approximate.

I21 measured the three 12 nm films at 16 K, 154° and 37–41 meV resolution. Exclude LSAT because the beamline and temperature differ. XAS is unavailable for LAO. Compare equal weights against c-constrained weights on the other two films, separately at (0.25,0.25) and (0.45,0). Both momenta from the target film are excluded together. The spectra have undergone elastic subtraction. Use common area over 20–290 meV.

| Momentum | Equal weights (eV⁻¹) | XRD weights (eV⁻¹) |
|---|---:|---:|
| (0.25,0.25) | 0.74233 | 0.73405 |
| (0.45,0) | 0.75011 | 0.73383 |
| Mean | 0.74622 | 0.73394 |

Five of six shapes improve. Three of the six label permutations do at least as well as the actual assignment. Reducing the structural discrepancy floor from 0.05 to 0.025 Å reverses the mean gain. Count three film labels for this experiment, with two repeated momenta each.

## Reading the saved data

- Each `summary.json` records provenance, exact processing choices and full scores. For measured curves with only plotted units, local errors are working uncertainties. The tests do not manufacture Poisson error bars for digitized traces.
- Each prediction CSV contains the measured curve and the paired predictions on one support. The PrNiO₂ magnetic axis is in meV. The other energy axes are in eV. Unit-area densities are in eV⁻¹. Unnormalized extracted dd markers for the numbered films retain their own intensity units.
- All sweeps are sensitivity checks. Compare each treatment with its matched baseline within that study. Energies, normalizations, resolutions, model families and signal content differ across studies, so a pooled RMSE or pooled accuracy would be misleading.
