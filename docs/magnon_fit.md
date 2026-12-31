# Joint magnetic RIXS fits

Use `mattercu.rixs.fit_magnon_spectra` for energy-calibrated one-dimensional scans. It fits every measured bin. It does not reduce raw detector images. Align the elastic zero before fitting. Energies and widths are in meV, temperature in K and momentum in structural square-lattice reciprocal lattice units.

See [scan planning and review](rixs_scan.md) for 3D momentum groups, scan-local phonons, continuum templates, magnetic area covariance and offline CSV workflows.

## Reproducible example

```python
import numpy as np
from mattercu.rixs import MagnonScan, compute_dynamical_magnetic_rixs, fit_magnon_spectra

data_category = "synthetic"
rng = np.random.default_rng(42)
scans = []
for q, pole in [((0.5, 0), 210), ((0.25, 0.25), 190), ((0.25, 0), 2 * np.sqrt(95**2 - 42.5**2))]:
    x = np.linspace(-100, 400, 101)
    response = compute_dynamical_magnetic_rixs(
        x / 1000, pole, 32, instrument_fwhm_ev=0.067, temperature_k=30
    )["convolved_intensity"]
    elastic = 1.2 * np.exp(-4 * np.log(2) * (x / 67)**2)
    y = response / response.max() + elastic + 0.2 + rng.normal(0, 0.01, x.size)
    scans.append(MagnonScan(q, x, y, 67, 30, sigma=0.01))

fit = fit_magnon_spectra(scans, model="j1j2", initial=(80, -8), background_order=1)
print(fit.parameters, fit.stderr, fit.issues)
print(fit.rss / fit.dof)
```

Each scan may have its own increasing energy grid, resolution and uncertainty. Provide absolute independent standard deviations (scalar or per bin) on all scans for a chi-square fit. Omit them on all scans for ordinary least squares with a common residual variance. Only the former makes `rss / dof` a reduced chi-square.

For spectra already stripped of elastic scattering and background, pass `elastic_hwhm_mev=None, background_order=-1`. Fitting these terms again can distort the low-energy response. For spectra containing the elastic line, its Gaussian FWHM is the measured resolution. Its Lorentzian HWHM can be fixed (default zero) or jointly optimized with `elastic_hwhm_mev="fit"`. Choose background degree 0, 1 or 2 (default). The separate magnetic and elastic intensities are constrained to be nonnegative. At each iteration a bounded linear solve profiles these intensities and the background for each scan. Inspect `fit.spectra[i]` for the components and the residual in the measured units.

## Choosing parameters

| model | initial | interpretation |
| --- | --- | --- |
| `free` | 150 or one value per unique q | Independent positive DHO frequency at each distinct q |
| `j1j2` | (80, -10) | Spin-1/2 square-lattice Néel LSWT with fixed `zc` (default 1). The fit optimizes J1 and J2/J1 and reports J1, J2 |
| `hubbard` | (250, 8) | t in meV and U/t. The exchange terms and Z(q) are recomputed for each trial |

The DHO denominator uses `-2i gamma omega`. The output `omega0_mev` is the undamped frequency, which can differ from the measured maximum. For the damping convention in [Yan et al., Eq. (2)](https://arxiv.org/pdf/2507.18373#page=5), the algebraic coefficient is `fit.secno_gamma_mev` with twice `gamma_stderr_mev`. Verify numerical table conventions against reconstructed spectra before rescaling any published widths. The thermal factor precedes Gaussian convolution in MatterCU. An optional fixed-energy phonon and a user-supplied continuum template can test sensitivity to overlapping peaks. They do not guarantee unique separation.

* `damping="constant"` fits a shared width.
* `damping="per_q"` fits one width for each distinct (h,k) pair, in order of first appearance. Equal pairs share poles and widths across repeated scans. In free mode, supplying (h,k,l) throughout groups by the full triple.
* `damping="lattice"` interpolates between two fitted positive widths with weight $f=[(\cos 2\pi h-\cos 2\pi k)/2]^2$. This phenomenological basis uses $\gamma=(1-f)\gamma_{diag}+f\gamma_X$. Supply two starting widths or a scalar. Sampling the diagonal alone cannot constrain both widths.

## Range of the Hubbard approximation

The half-filled model fixes `hopping_ratios=(t'/t, t''/t)`, defaulting to (-0.4, 0.2) as in [the PrNiO₂ and SrCuO₂ study, Table I](https://arxiv.org/pdf/2511.09460#page=4). It uses the truncated spin Hamiltonian in [Wang et al., Eq. (1)](https://arxiv.org/pdf/2311.16553#page=7). For $a=4t^2/U$ and $b=4t^4/U^3$, the exchanges in order are $a-6b$, $a(t'/t)^2+b$, $a(t''/t)^2+b$ and $20b$ for the plaquette. Mixed fourth-order paths are omitted. Hopping signs are external assumptions. The fit enforces U/t ≥ 5 and positive bare spin stiffness.

The zero-temperature [Katanin–Kampf equations (5)–(12)](https://arxiv.org/pdf/cond-mat/0111533#page=2) dress the exchanges on a midpoint mesh. Two plaquettes touch each edge and one touches each diagonal. The common nearest-neighbor coefficient in A and B preserves the Goldstone modes. Increase `mesh` from 64 to 128 to check convergence. The spin-wave calculation assumes a stable single-layer Néel state. Temperature enters only in the scattering law. This is an independent truncation and has not been validated against the authors' original fit code. For forward calculations use `mattercu.spectroscopy.square_magnons` or `hubbard_magnons`.

Inspect `fit.z_q`, `fit.derived_mev` and `fit.derived_stderr_mev` for the Hubbard outputs. The covariance follows the order of `fit.parameters` and uses the local Jacobian of the profiled residual. Propagated errors are conditional on the chosen dispersion, fixed hopping ratios, calibrated resolution and noise assumptions. A fit on a bound or with a poorly conditioned Jacobian returns issues and NaN errors. Check the residuals, vary initial values and validate on independent scans before drawing physical conclusions.
