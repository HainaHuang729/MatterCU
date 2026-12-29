# Staged Rietveld refinement with GSAS-II

Use this adapter for one constant-wavelength X-ray histogram, one starting CIF with isotropic sites, and a compatible instrument file. It builds a fresh project using [GSASIIscriptable](https://gsas-ii.readthedocs.io/en/latest/GSASIIscriptable.html). MatterCU's native Gaussian profile fit and phase-mixture fit remain available without this external engine.

## Run the measured example

Install [GSAS-II](https://github.com/AdvancedPhotonSource/GSAS-II) with the compiled libraries for your Python, NumPy and OS. Install MatterCU into that same environment. The tested combination was Python 3.11, NumPy 1.26.4, Gemmi 0.7.3, GSAS-II 5.12.0 at [dba7ffb](https://github.com/AdvancedPhotonSource/GSAS-II/tree/dba7ffb13acc41c1d2d8d054c3c0351710fb7b93) and [buildtools v1.0.1](https://github.com/AdvancedPhotonSource/GSAS-II-buildtools/releases/tag/v1.0.1) macOS arm64 binaries. GSAS-II and its binaries are external dependencies. Run in a separate process for each job because the engine uses global state.

From the repository root, download three files to a fresh directory. This is the **X-ray** histogram only. The GSAS-II combined tutorial also fits a neutron histogram.

```bash
python -m pip install -e ".[diffraction]"
python -c 'from GSASII import GSASIIscriptable'
data=pb-input
mkdir "$data"
base=https://raw.githubusercontent.com/AdvancedPhotonSource/GSAS-II/dba7ffb13acc41c1d2d8d054c3c0351710fb7b93/tests/testinp
for file in PbSO4-Wyckoff.cif PBSO4.XRA INST_XRY.PRM
do
    curl -fL "$base/$file" -o "$data/$file"
done
mattercu xrd rietveld "$data/PbSO4-Wyckoff.cif" "$data/PBSO4.XRA" \
    --instrument "$data/INST_XRY.PRM" --two-theta 16 110 --refine-shift \
    --data-category published_experiment --out-dir pb-fit
python benchmarks/diffraction/pbso4.py "$data" --out-dir pb-replay
MATTERCU_GSASII_TESTDATA="$data" python -m pytest -q tests/test_diffraction_rietveld.py
```

The [replay](../benchmarks/diffraction/pbso4.py) verifies the three input hashes and fits the primary model plus five site-occupancy variants. Read [measured results and reference values](../benchmarks/diffraction/README.md). Use `--occupancy-site O1` and a new directory to reproduce one rejected attempt from the CLI.

The native GSAS powder importer handles the supplied bank. For a whitespace-separated `.xy` or `.xye` scan, the adapter checks the header, ascending 2θ in degrees, positive intensity and, if supplied, positive standard deviations. GSAS-II's Topas importer would give nonpositive points zero weight. The adapter rejects such scans to avoid silent omissions. The external engine uses inverse counts for XY and inverse variance for XYE. The native `xrd fit` uses uniform weights for XY. The instrument file supplies wavelengths, profile parameters and zero. Use files appropriate to the actual measurement.

## Interpretation

1. Validate the starting CIF in Gemmi. Import to GSAS-II, compare expanded element counts, check site symmetry and multiplicities, then compute an unrefined baseline. Specify isotropic U or B explicitly for reproducibility. GSAS-II can initialize a missing U to 0.01 Å² while the native forward model assumes B = 0.
2. Refine histogram scale and six background coefficients. Add independent cell terms under the supplied symmetry.
3. Release isotropic microstrain. Optionally release the Bragg–Brentano specimen displacement via `--refine-shift`. This angle-dependent displacement differs from a constant instrument zero. Wavelength and instrument zero must stay fixed.
4. Refine symmetry-allowed positions, then positions and isotropic U together. With `--occupancy-site LABEL`, hold U fixed at the previous values and allow the selected occupancy to vary with positions. The default fixes all occupancies.
5. Stop at the first failed or rejected stage. Numerical checks cover fresh output, convergence, singularity, finite variances, active points, positive scale and non-increasing Rwp. Check identities, site symmetry, multiplicities and summed occupancies after expansion. The adapter imposes review limits of 10% volume change, 0.1 fractional coordinate change per axis modulo lattice translations, and 0–0.25 Å² for U. These limits describe this fitting protocol. Inspect chemistry, interatomic distances and phase purity separately.

A fresh output directory contains input snapshots, SHA-256 digests, `engine.log`, per-stage GPX and listing files, `summary.json` and the most recent accepted `fit.tsv`. Use the latter for observed, calculated, observed minus calculated, background and weights on included channels. Read only trusted GPX files. The CLI exits nonzero for incomplete and failed runs. The Python API returns their records so a batch can retain the failure reason and move on. A rejected result never replaces the last accepted curve or exports a final cell.

```python
from mattercu.diffraction import refine_rietveld, CellEstimate

report = refine_rietveld(
    "pb-input/PbSO4-Wyckoff.cif", "pb-input/PBSO4.XRA", "pb-input/INST_XRY.PRM",
    out_dir="pb-python", two_theta_range=(16, 110), refine_shift=True,
    data_category="published_experiment",
)
if report["status"] == "completed" and not report["warnings"]:
    cell = CellEstimate.from_rietveld(report, "PbSO4-Wyckoff")
else:
    print(report.get("error"), report.get("warnings"), report.get("last_accepted"))
```

The adapter records warnings for three consecutive positive residuals over five weighted units, absolute lag-one residual correlation above 0.3, or absolute refined-parameter correlation above 0.95. These diagnostics depend on sampling and the weight model. The measured example triggers warnings. Review the fit and its uncertainty model before choosing `reviewed=True` in `CellEstimate.from_rietveld`.

Each completed run stores direct-cell estimates in a, b, c, α, β, γ order in Å and degrees. A centered numerical derivative of the symmetry-expanded reciprocal metric transformation converts the fitted covariance to direct coordinates as $J C J^T$. Fixed directions have zero variance. The adapter checks the resulting standard deviations against GSAS-II and keeps the correlations. The covariance is conditional on the model and fixed parameters. It omits instrumental calibration errors and unmodeled physics. See [sample-constrained propagation](diffraction_uncertainty.md).
