# Powder peak detection and indexing

Use `compare_cells` when you have crystal structures and `index_peaks` when you have only peak angles. Both rank candidates using all supplied peak positions, including peaks that remain unexplained. Neither ranking determines chemical composition. Treat close alternatives and unindexed lines as reasons to inspect the pattern.

For known radiation, [group wavelength companions and refine a primitive cubic cell](diffraction_calibration.md). The [new Bruker comparison and 20 NIST preparations](../benchmarks/diffraction/calibration.md) extend the original separation-only exercise below.

## Measured LaB₆ exercise

The [GSAS-II instrument profile tutorial](https://github.com/AdvancedPhotonSource/GSAS-II-tutorials/blob/a9218206342c50ea89ae6442d4edc5760cad08b4/MDtutorials/CWInstDemo/FindProfParamCW.md) publishes a Bruker laboratory scan and models it using SRM 660b. The [replay script](../benchmarks/diffraction/index_lab6.py) checks the file digest and reads the original counts and angular grid. It needs only base MatterCU. Run the following from the repository root with MatterCU installed. The commands keep the source scan and derived report in a temporary directory.

```bash
scratch=$(mktemp -d)
curl -fL https://raw.githubusercontent.com/AdvancedPhotonSource/GSAS-II-tutorials/a9218206342c50ea89ae6442d4edc5760cad08b4/MDtutorials/CWInstDemo/data/LaB6_Jan2018.raw -o "$scratch/LaB6_Jan2018.raw"
python benchmarks/diffraction/index_lab6.py "$scratch/LaB6_Jan2018.raw" > "$scratch/lab6.json"
cat "$scratch/lab6.json"
```

The 22 January 2018 scan has 3,040 points from 10° to 70.0044472° in steps of 0.0197448°. The RAW1.01 header records a Cu anode, a 250 mm radius, Kα₁ and Kα₂ wavelengths of 1.5406 and 1.54439 Å and a nominal intensity ratio of 0.5. No valid sample temperature or individual uncertainty vector is recorded. SHA-256 is `6482abcac512d5779ec80b25f0a61b9e40e9b99bee7b792e1a6f120e48abf93b`. The reader is restricted to this file and follows the [GSAS-II RAW reader](https://github.com/AdvancedPhotonSource/GSAS-II/blob/main/GSASII/imports/G2pwd_BrukerRAW.py) field layout.

The search used the Kα₁ wavelength and the default family and length ranges, with no CIF, reference spacing, assigned indices, zero shift or specimen-displacement correction. Both runs used the same prominence rule and 0.1° matching tolerance. Only the minimum separation between detected peaks changed.

| Peak selection | Leading candidate | Matched | RMS residual | Interpretation |
|---|---|---:|---:|---|
| Default 0.1° separation | Tetragonal, a = 4.15528 Å, c = 2.07067 Å | 11/14 | 0.02918° | Incorrect family. The monochromatic model treats several doublet components as distinct lattice lines. |
| 0.217272° separation | Primitive cubic, a = 4.15618 Å | 8/9 | 0.00281° | All eight predicted lines match. A weak maximum at 27.40662° remains unindexed. |

The second run keeps the more prominent local maximum over a distance set by the largest expected doublet splitting in the scan plus one grid step. For the upper angle $T$, the splitting is $2\arcsin[(\lambda_2/\lambda_1)\sin(T/2)]-T$. This heuristic is useful on this sparse pattern. It can erase genuine neighbors in crowded patterns. Both sets of detected peaks and their ranked assignments remain in the JSON. A body-centered cubic alternative at 5.87773 Å also matches eight measured peaks, but leaves an extra predicted line unobserved.

The [NIST certification report](https://www.nist.gov/publications/certification-standard-reference-material-660b) gives 4.15691 ± 0.00008 Å at 22.5 °C. The tutorial uses 4.15689 Å as its starting value. The script compares against the NIST report only after indexing. The measured estimate differs by −0.00073 Å, **outside the reported reference interval**. The NIST uncertainty describes the standard. It excludes uncertainties in this scan, its temperature, the instrument alignment and the inferred cell. The sample bottle is not independently identified in the scan header. This is a single retrospective check of family selection, with a documented failure control. It cannot establish metrological accuracy or an experimental success rate.

## Command line

These commands generate a synthetic scan, index it without the starting structure and compare two supplied candidates in a separate run. Install `.[diffraction]` for the structure-dependent commands. Use fresh output directories.

```bash
mattercu xrd simulate data/structures/NdNiO2.cif --zero 0.08 --out-dir nd-scan
mattercu xrd index nd-scan/pattern.xy --zero 0.08 --out-dir nd-blind
mattercu xrd index nd-scan/pattern.xy --zero 0.08 --out-dir nd-compare \
    --cif data/structures/NdNiO2.cif data/structures/SrCuO2.cif
```

Review the detected peaks, assignments, and alternatives in each `summary.json`. Use `--prominence` and `--separation` for peak selection and `--tolerance` for matching. In blind mode, `--systems`, `--a-range` and `--c-range` restrict the search.

## Python example with synthetic data

Install `.[diffraction]` for the structure-dependent functions. The following uses the bundled NdNiO₂ cell, an independently specified instrument shift and an extra peak at 17.5°.

```python
import numpy as np
from mattercu.diffraction import PowderPattern, PowderStructure, simulate_pattern
from mattercu.diffraction.indexing import compare_cells, detect_peaks, index_peaks

cell = PowderStructure.from_cif("data/structures/NdNiO2.cif")
x = np.linspace(10, 90, 4001)
scan = simulate_pattern(cell, x, zero_deg=0.08, scale=0.001)
extra = 35 * np.exp(-0.5 * ((x - 17.5) / 0.08) ** 2)
peaks = detect_peaks(PowderPattern(x, scan.intensity + extra))
observed = [p.two_theta for p in peaks]
settings = dict(wavelength=1.5406, two_theta_range=(x[0], x[-1]), zero_deg=0.08)
known = compare_cells(observed, {"NdNiO2": cell}, min_relative_intensity=0.0025, **settings)
blind = index_peaks(observed, **settings)
for result in (*known, *blind):
    print(result.name, result.a, result.c, result.score, result.warnings)
    print(result.assignments.unmatched_observed)
```

Supply the **measured** 2θ values and the scan limits in degrees, including the zero offset. Use the independently calibrated `zero_deg` once. A positive offset places peaks at higher measured angles. Each assignment retains the measured angle, ideal Bragg angle, all signed Miller indices in that line and a residual equal to measured minus offset minus ideal. Unindexed peaks are reported in their original coordinates and order. A supplied pattern may also be read with `PowderPattern.read("scan.xye")`.

## Interpreting the diagnostics

- **Detection.** The default minimum prominence is the greater of 0.25% of the intensity range and eight point standard deviations. For XY data the noise estimate is the median absolute deviation of first differences divided by $0.67449\sqrt{2}$. An explicit `min_prominence` replaces both thresholds. A local quadratic vertex gives a subgrid angle on the actual grid. Flat tops use the plateau center. Width in degrees comes from interpolation at [half prominence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.peak_widths.html), which approximates FWHM for an isolated peak on a flat baseline. Endpoints cannot be maxima. The `unresolved` flag marks plateaus, undersampling, close neighbors and peaks within one apparent width of a scan boundary. Blends can still appear as one ordinary maximum.
- **Known structures.** Each crystal is tested independently. The default `min_relative_intensity=0.01` omits lines with less than 1% of the largest predicted area in the corrected scan window. Set it to zero to keep every allowed line. Measured intensities and widths do not enter the ranking. Retain the scan window when comparing cells, since a narrower search can remove predicted yet unseen lines.
- **Assignment.** The one-to-one matcher maximizes the number of pairs within the angular tolerance and then minimizes total absolute residual. Alternative lines and competing observations within tolerance are recorded. RMS uses matched pairs only. Coverage is the matched fraction of observations. Completeness is the matched fraction of included calculated lines.
- **Ranking.** For $M$ matches among $N_o$ observations and $N_c$ calculated lines, RMS $r$ and tolerance $t$, the heuristic score is $[2M/(N_o+N_c)]\exp[-(r/t)^2/2]$, or zero without matches. The score is not a probability. A warning marks a gap smaller than 0.02 between the two leading scores. Equivalent cells can fit the same finite peak list. The search never selects a phase mixture.

## Blind search and limits

The metric search uses [Bragg's law](https://dictionary.iucr.org/Bragg%27s_law) with $q=1/d^2$. Primitive cubic, BCC, FCC and diamond use $q=(h^2+k^2+l^2)/a^2$. Primitive and body-centered tetragonal use $q=(h^2+k^2)/a^2+l^2/c^2$. The [centering conditions](https://dictionary.iucr.org/Reflection_conditions) require even $h+k+l$ for body centering and unmixed index parity for face centering. The diamond model also removes all-even FCC lines with $h+k+l=4n+2$ because two identical sublattices displaced by $(1/4,1/4,1/4)$ cancel. A trial metric has no atomic basis for intensity calculations. Its `MetricLine.intensity` is `None`.

Default systems are `cubic`, `bcc`, `fcc`, `diamond`, `tetragonal`, `hexagonal` and `hcp`. Add `bct` for body-centered tetragonal. Lengths are bounded to 2–10 Å for a and 2–15 Å for the independent c by default. For a long tetragonal cell, try `systems=("tetragonal", "bct"), c_range=(2, 25)`. At least three distinct measured lines must match a cubic hypothesis. Tetragonal and hexagonal/HCP hypotheses require at least four matches and two independent metric constraints.

1. Cubic seeds pair the lowest 24 measured angles with the allowed integer shells. Tetragonal seeds pair the first eight peaks with independent low-index equations satisfying $h^2+k^2\le16$ and $|l|\le8$. Missing low-order lines can prevent a useful seed.
2. Seeds within a 1% margin in reciprocal squared lengths are clipped to the bounds. Near duplicates are grouped in log coordinates, retaining at most 8,192 seeds per family. A broad nearest-neighbor screen favors distinct peak hits per visible line.
3. Up to 24 seeds per family undergo alternating one-to-one assignments and bounded angular least-squares updates. Final scoring uses the requested tolerance, all supplied peaks and the entire permitted line list. Up to five results are returned by default. No result means the restricted search found no supported cell.

Blind indexing accepts at most 256 peaks and 50 results. The enumeration rejects grids exceeding 200,000 unsigned triples or 2,048 distinct metric terms per family. This bounded search is not exhaustive. Low-symmetry cells, multiple phases, unresolved doublets, preferred orientation and additional extinctions can produce incorrect rankings. Inspect residuals and alternatives before using a proposed cell for refinement.
