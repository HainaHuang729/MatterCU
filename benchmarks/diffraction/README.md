# Measured diffraction and joint spectroscopy

- [Powder calibration](calibration.md) compares the laboratory and constant profiles on eight weighed mixtures and checks lattice estimates on 24 distinct LaB₆ scans. The original Bruker scan and CPD series recur in this comparison.
- [Paired XRD and RIXS](paired_films.md) covers ten nickelate film labels across four papers, including two explicitly numbered preparations and one author-supplied numerical dataset. The tests include 45 measured spectra and two separately extracted components. They preserve negative results and model sensitivity.
- [The calibration guide](../../docs/diffraction_calibration.md) shows how to run the CLI or Python APIs on your own data.

## Replay the calibration and film tests

Install the diffraction extra and the pinned PDF reader from a checkout. The following command explicitly downloads missing files, checks all SHA-256 digests and runs the seven experiments. Keep the cache outside the checkout. New output directories preserve earlier runs.

```bash
python -m pip install -e ".[diffraction]" "pdfplumber==0.11.11"
scratch=$(mktemp -d)
python benchmarks/diffraction/replay.py --download \
    --data-dir "$scratch/data" --out-dir "$scratch/results"
```

Omit `--download` for offline use. Omit `--out-dir` to verify inputs only. Choose `--only films` or `--only powder` to limit the work. Powder replay does not use pdfplumber. No cluster, external refinement engine or network service is required for computation. The full cache is about 19 MiB, the derived tables about 10 MiB. A changed file fails verification without overwriting it. See [replay.py](replay.py) for the exact URLs and the per-study modules for the digests.

To include the measured regressions in a local test run with pytest installed, use the same input directory.

```bash
MATTERCU_POWDER_DATA="$scratch/data" MATTERCU_FILM_DATA="$scratch/data/joint" \
    python -m pytest -q tests/test_diffraction*.py
```

`inputs.json` records all source URLs and digests. Each of `cpd`, `cubic`, `nist`, `prno`, `oxygen`, `lpno` and `la214` contains a `summary.json`. The raw files stay in the local cache. Redraw the two figures as PDF and PNG with `python benchmarks/diffraction/plot_validation.py "$scratch/results" --out-dir "$scratch/figures"`. To propagate the layer-spacing errors through both directions of the numbered-film transfer, run the [supplementary sensitivity check](paired_films.md#does-uncertainty-in-the-cell-difference-change-the-result). The original ten-scan exercise below, including the optional PbSO₄ refinement in GSAS-II, has its own separate replay.

## Original ten measured powder scans

The three experiments answer different questions. The table summarizes the measured data and separates the development scan from the seven held-out mixtures. The [nickelate transfer example](../../docs/diffraction_uncertainty.md) is synthetic and excluded from this count.

| Measurement | Question | Outcome | Limitation |
|---|---|---|---|
| [LaB₆](../../docs/diffraction_indexing.md) | Which lattice accounts for the peaks without a CIF? | Primitive cubic ranks first after grouping close maxima using the recorded Cu Kα doublet. Eight of nine peaks match. | The default separation gives an incorrect tetragonal candidate. The grouped estimate of 4.15618 Å differs from the [NIST SRM 660b reference](https://www.nist.gov/publications/certification-standard-reference-material-660b) by −0.00073 Å, outside the reference interval. |
| [PbSO₄](../../docs/diffraction_rietveld.md) | Can the engine refine an orthorhombic structure and reject invalid changes? | The fixed-occupancy run completes with Rwp 13.04%. Four of five optional site trials are rejected. | Correlated residuals remain. The free Pb occupancy is strongly correlated with scale. |
| [IUCr CPD 1a](cpd_1a.md) | Can the supplied phases be detected and does omitting each leave evidence? | All three supported. Each omission triggers unexplained lines and withholds masses. Mean absolute error on the complete model is 0.587 percentage points. | The support diagnostic was developed on this pattern. |
| [IUCr CPD 1b–1h](cpd_1a.md) | How well do the same rules transfer to different proportions? | All seven complete. Mean absolute error across 21 conditional fractions is 2.178 percentage points. | ZnO is underestimated on all seven. Three scans withhold masses. The four remaining scans give a higher error of 2.720 percentage points. |

![Measured XRD, calculated patterns, differences and conditional errors](measured.png)

Open symbols in panel D are conditional predictions for scans that failed the residual check. They are included to avoid selecting only favorable cases. Neither the instrument nor the candidate phases change across the IUCr composition series. These data cannot establish performance on unknown phases or a new instrument.

## PbSO₄ results and reference

The [IUCr round robin, Hill (1992), §2 and Table 7](https://journals.iucr.org/j/issues/1992/05/00/gl0234/gl0234.pdf#page=13) describes CSIRO's 294 K Bragg–Brentano measurement on a PW1050 goniometer with a graphite diffracted-beam monochromator. The reported range was 10–160° in 0.025° steps at 10 s per step. The [GSAS-II copy](https://github.com/AdvancedPhotonSource/GSAS-II/tree/dba7ffb13acc41c1d2d8d054c3c0351710fb7b93/tests/testinp) has a title ending at 159° and a bank declaring 6,001 points. Its header date differs from the paper's August 1989 acquisition date. The fitted window follows the GSAS-II test and uses 3,761 points from 16° through 110°. The instrument file specifies 1.5405 and 1.5443 Å with a 0.5 secondary ratio.

| Length | Fit (Å) | Conditional fit SD (Å) | Round-robin mean (Å) | Mean e.s.d. (Å) | Fit − mean (Å) |
|---|---:|---:|---:|---:|---:|
| a | 8.481398 | 0.000168 | 8.4804 | 0.0004 | +0.000998 |
| b | 5.399517 | 0.000108 | 5.3989 | 0.0003 | +0.000617 |
| c | 6.961258 | 0.000136 | 6.9605 | 0.0004 | +0.000758 |

The means and their estimated standard deviations describe 16 analyses of the same X-ray dataset. This is a reproducibility comparator. All three lengths lie within the published participant ranges but differ from their means by more than one reported mean e.s.d. The final goodness of fit is 2.90, lag-one weighted residual correlation is 0.721, and 16 regions have three or more consecutive positive residuals above five weighted units. The formal fit SD alone understates the uncertainty relevant to transfer.

The Rwp sequence (%) is 96.35 → 41.19 → 28.74 → 14.74 → 14.46 → 13.04 for initial calculation, scale and background, cell, broadening and specimen shift, positions, then displacements. The **primary model fixes occupancies**. Each stress test starts over and adds one final occupancy variable while holding U fixed.

| Trial | Attempted occupancy | Attempted Rwp (%) | Status |
|---|---:|---:|---|
| Pb | 0.98285 | 13.0259 | Completed with scale correlation −0.978. No vacancy claim. |
| S | 1.00466 | 13.0349 | Incomplete, overoccupied |
| O1 | 1.05838 | 13.0195 | Incomplete, overoccupied despite lower Rwp |
| O2 | 1.00640 | 13.0351 | Incomplete, overoccupied |
| O3 | 1.02193 | 13.0310 | Incomplete, overoccupied |

No run failed before an accepted stage. Rejected stages retain their records, while the last accepted project remains the fixed-occupancy fit. The earlier indexing control completed computationally and failed the scientific comparison.

## Reproduce the original ten-scan comparison

Run the [LaB₆](../../docs/diffraction_indexing.md), [PbSO₄](../../docs/diffraction_rietveld.md) and [CPD 1a and holdout](cpd_1a.md) recipes from the repository root. They pin public sources and verify digests. The repository contains the small starting structures and derived figure. To redraw it from the four replays, keep the same shell variables and run

```bash
python benchmarks/diffraction/plot_experiments.py "$scratch/LaB6_Jan2018.raw" \
    pb-replay cpd-replay cpd-holdout plots
```

The plotting script writes a PNG and PDF. The development and holdout replays save per-channel curves as CSV and the refinement saves TSV and per-stage GSAS-II records. Preserve the original data files separately for replay.
