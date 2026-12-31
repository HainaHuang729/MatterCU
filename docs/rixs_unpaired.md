# RIXS without a matched background

Two advisory workflows run on local CSV files. Neither talks to a beamline. The inversion uses a complete momentum line and can borrow information from later points. The drift check uses a prefix of the log and can be run before each exposure.

## Inspect magnetic components

```sh
mattercu rixs-scan invert examples/rixs_unpaired.csv --out inspect
mattercu rixs-scan invert examples/rixs_unpaired.csv --model extended --phonon-mev 65 --check-phonon-mev 55 70 75 --out shoulder
```

See [the scan format](rixs_scan.md). The example has three synthetic spectra. Provide unique scan IDs, one row per ordered energy bin, unsubtracted total intensities and a calibrated positive-loss axis. Use at least 16 bins in 0–500 meV, starting at or below 55 and ending at or above 315 meV, with no gap above 105 meV. Cover the elastic region on real scans. Resolution is 25–100 meV FWHM and temperature is 0–400 K. This estimator uses an internal robust noise scale. Omit supplied sigma and continuum columns. Optional monitor, transmission and zero_offset_mev work as in the scan workflow.

Each series is split by sample, polarization, temperature, resolution, optional incident energy and scattering angle, and direction (H,0) or (H,H). H must be unique per group. H=K=0 is assigned to (H,0). Separate inequivalent L branches or changed settings with series_id. Inspect the grouping before interpretation.

The default linear or optional quadratic model profiles nonnegative Bernstein continuum coefficients, a Voigt elastic response and a nonnegative magnetic amplitude. At each DHO grid point an active-set solve removes nuisance amplitudes. The elastic library covers 1–1.1 times nominal width, Lorentzian fractions from 0 to 0.7 and offsets of −2, 0 or 2 meV. A robust second-difference noise estimate and the median high-energy intensity set the scale. Continuum regularization is updated once using the median of other traces on the line. Bidirectional chain messages favor nearby poles and widths without forcing continuity. The pole grid is 40–180 meV, damping 25–205 meV, in 5 meV steps. Damping is gamma in the term −2i gamma omega.

The exploratory extended variant broadens the elastic library to 1.4 times nominal width, changes the priors and allows a signed local quadratic. Only the sum of nonmagnetic components has a physical interpretation in this variant. An optional nonnegative resolution-limited shoulder must have a fixed center in 35–95 meV. An assumed center is a sensitivity parameter, never an identified phonon. The CLI does not automatically assign a phonon from the sample name.

- `fits.csv` gives the peak of the resolution-broadened magnetic mixture, mean pole and damping, diagnostics and status. A weak mode has an empty peak_mev. The trial maximum, pole and damping remain for diagnostics. Spread measures model sensitivity. Support is a penalized cost improvement over the zero-amplitude solution. Neither is a calibrated probability or confidence interval.
- `components.csv` decomposes the observed total and reports residuals. Relative intensities do not determine absolute weights.
- `sensitivity.csv` compares the primary model with another continuum. With a specified phonon center the fit is also repeated without that shoulder. Use --check-phonon-mev for further explicit centers. Inspect any shift larger than the configured tolerance (5 meV by default).
- `run.json` records settings and an input digest. `review.json` includes every output table. Use a fresh directory for each run.

A weak mode (support below 20 or negligible amplitude) is unresolved. A broad range, an elastic overlap, high grid-edge mass, negative nonmagnetic sum, weak alternative or strong model sensitivity prompts review. The candidate label only indicates that these checks did not trip. A good total prediction can still conceal a biased magnetic peak. Collect negative-loss elastic wings, independent width checks or a nonmagnetic control before using ambiguous results. In Python use `mattercu.rixs.invert_unpaired_line` with ordered H, lists of energies and observed intensities. For cross-validation omit the same window from every input trace, then pass the original grids via predict_at. Single-model Python results omit CLI comparisons.

## Check the zero before an exposure

```sh
mattercu rixs-scan drift examples/rixs_drift.csv --max-interval 5 --out check
```

One row per planned exposure in acquisition order. Supply series_id, scan_id, monitor_mev, monitor_se_mev, reference_mev and reference_se_mev. The synthetic example ends at a request for a new standard. Change series_id on every reset, changed setup, interruption or long gap. Intervals are counted in points, so time gaps cannot be detected from this log. Monitor centroids must be available before exposure on a separately validated zero scale with a stable transfer to the sample path. They cannot be inferred from a positive-loss sample wing. The standard is a high-quality independent elastic zero, not a matched nonmagnetic spectrum.

The signed score is the difference between the monitor and the last standard divided by their combined standard errors including 0.10 meV transfer uncertainty in quadrature. A jump at |z| >= 3.8 or either cumulative sum reaching 6.5 requests a reference. The sums update as max(0, prior + signed z − 0.9). Missing or imprecise monitors (SE above 0.50 meV) require a standard. A reference must have positive SE at most 0.25 meV. The CLI requests a new reference at least every five points by default. The first point of each series always needs one. A user-supplied early reference also resets the sums.

Read `decisions.csv` and the pending ID in run.json. At request_reference, obtain the standard, fill the two empty reference fields on that row and rerun to a fresh directory. Later rows do not affect the pending decision. With refresh or hold, subtract the returned zero_offset_mev from the raw energy axis once, or supply this column for all bins of that scan. The reported reference SE excludes process drift. Only the measured standard updates the zero. A monitor does not apply a correction.

For streaming in Python, call `mattercu.rixs.monitor_zero` with the last accepted state or None at line start. Keep the old state until a pending point is resubmitted with a standard. The default call has a five-exposure guard. When explicitly building a DriftConfig, set max_interval=5 to retain this guard. An explicit None disables the cap for offline comparisons.

All thresholds are illustrative. Validate the monitor jointly with pointwise standards first. Underreported monitor noise, downstream motion invisible to the monitor and within-exposure drift can invalidate the inference. Use full references and split frames under such conditions. Retain raw data, timestamps, exposure durations and rejected points. No magnetic precision or actual time saving is guaranteed.
