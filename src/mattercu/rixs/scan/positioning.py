"""Offline RIXS registration. Millimetres, signed degrees, +X beam, +Z axis.

Reference A and B must be independently focused. The sample face is YZ at
zero. All XYZ readbacks must already be in an orthonormal convention. No IO
to instruments. A receiver supplies measured data or records a pending query.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import uniform_filter


class Review(ValueError):
    """The next estimate is not supported by the evidence."""


def rotation(deg):
    x = np.deg2rad(deg)
    c, s = np.cos(x), np.sin(x)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def subpixel_shift(reference, moving, *, max_shift_px=None):
    """Return the skimage alignment correction in input axis order, in pixels."""
    from skimage.registration import phase_cross_correlation

    x = np.asarray(reference, float)
    y = np.asarray(moving, float)
    if (
        x.ndim not in (1, 2)
        or x.shape != y.shape
        or min(x.shape) < 8
        or not np.isfinite([x, y]).all()
    ):
        raise ValueError("unmatched arrays")
    if min(np.std(x), np.std(y)) < 1e-7:
        raise Review("flat registration")
    delta = phase_cross_correlation(x, y, upsample_factor=10, normalization=None)[0]
    if np.any(abs(delta) >= np.asarray(x.shape) * 0.4) or (
        max_shift_px is not None and np.linalg.norm(delta) > max_shift_px
    ):
        raise Review("ambiguous or excessive shift")
    shifted = ndi.shift(y, delta, order=1, mode="constant")
    denom = np.linalg.norm(x) * np.linalg.norm(shifted)
    if denom == 0 or np.sum(x * shifted) / denom < 0.72:
        raise Review("low overlap")
    return delta


@dataclass(frozen=True)
class Pivot:
    frame: str
    center_mm: tuple
    radius_vector_mm: tuple
    range_deg: tuple
    holdout_um: float
    baseline_um: float

    def reference(self, theta):
        if not self.range_deg[0] <= theta <= self.range_deg[1]:
            raise Review("angle outside calibration")
        return (
            self.center_mm
            + rotation(-theta if self.frame == "co" else theta) @ self.radius_vector_mm
        )

    def to_motor(self, theta, delta):
        """Lab displacements, relative to the reference A, as XYZ readbacks."""
        a = np.asarray(delta, float)
        return self.reference(theta) + (
            a @ rotation(theta) if self.frame == "co" else a
        )

    def target(self, theta, point):
        return self.to_motor(theta, -rotation(theta) @ point)


def calibrate(reference):
    """Rows: signed theta, Axyz, Bxyz, test (0 fit, 1 withheld reverse revisit)."""
    a = np.asarray(reference, float)
    if (
        a.ndim != 2
        or a.shape[1] != 8
        or not np.isfinite(a).all()
        or not np.isin(a[:, 7], [0.0, 1.0]).all()
    ):
        raise ValueError("need finite 8-column reference")
    tr = a[a[:, 7] == 0]
    te = a[a[:, 7] == 1]
    if (
        len(np.unique(tr[:, 0])) < 5
        or len(np.unique(te[:, 0])) < 2
        or np.ptp(tr[:, 0]) < 55
        or np.ptp(te[:, 0]) < 30
        or np.ptp(tr[:, 0]) > 180
    ):
        raise Review("insufficient reference coverage")
    interval = (float(min(tr[:, 0])), float(max(tr[:, 0])))
    if min(te[:, 0]) < interval[0] or max(te[:, 0]) > interval[1]:
        raise Review("holdout outside calibration")

    def baseline(rows, frame):
        d = rows[:, 4:7] - rows[:, 1:4]
        if frame == "co":
            return d
        return np.array([rotation(-t) @ v for t, v in zip(rows[:, 0], d)])

    models = []
    for frame in ("co", "lab"):
        b = baseline(tr, frame)
        err = np.linalg.norm(b - b.mean(0), axis=1).max()
        if err < 0.009 and np.linalg.norm(b.mean(0)[:2]) >= 0.1:
            models.append((frame, b.mean(0)))
    if len(models) != 1:
        raise Review("ambiguous marker spacing, handedness or kinematics")
    frame, base = models[0]
    berr = np.linalg.norm(baseline(te, frame) - base, axis=1).max()
    sign = -1 if frame == "co" else 1

    def matrix(rows):
        return np.vstack(
            [np.c_[np.eye(3), rotation(sign * t)[:, :2]] for t in rows[:, 0]]
        )

    design = matrix(tr)
    if np.linalg.cond(design) > 12:
        raise Review("ill-conditioned center")
    sol = np.linalg.lstsq(design, tr[:, 1:4].ravel(), rcond=None)[0]

    def error(rows):
        return np.linalg.norm(
            (matrix(rows) @ sol).reshape(-1, 3) - rows[:, 1:4], axis=1
        ).max()

    hold = error(te)
    if max(hold, error(tr)) > 0.006 or berr > 0.009:
        raise Review("reference mismatch or backlash")
    return Pivot(
        frame,
        tuple(sol[:3]),
        tuple(np.r_[sol[3:], 0.0]),
        interval,
        float(hold * 1000),
        float(berr * 1000),
    )


@dataclass(frozen=True)
class Packet:
    name: str
    theta_deg: float
    xyz_mm: np.ndarray
    seconds: float  # per point per energy
    focus: bool = False  # independent calibrated axial counts, one channel


def _signal(raw, n, focus):
    a = np.asarray(raw, float)
    if a.shape != (n, 1 if focus else 3) or not np.isfinite(a).all():
        raise ValueError("expected N x 1 focus or N x 3 (on, off, I0 ratio)")
    counts = a[:, : 1 if focus else 2]
    if (counts < 0).any() or (counts != np.floor(counts)).any():
        raise ValueError("need raw finite nonnegative integer counts")
    if focus:
        return a[:, 0], a[:, 0] + 1
    on, off, r = a.T
    if np.any((r < 0.5) | (r > 2.0)):
        raise Review("invalid flux ratio")
    return on - r * off, on + r * r * off + 1


def _candidate(d, v, grid):
    """Matched square and elongated windows. Require a distinct detection, including on retry."""
    best = 0.0
    shapes = [(n, n) for n in (2, 3, 5, 8, 12, 16, 20)]
    for k in shapes + [(2, 16), (16, 2), (3, 20), (20, 3), (5, 12), (12, 5)]:
        z = (
            np.sqrt(k[0] * k[1])
            * uniform_filter(d, k, mode="constant")
            / np.sqrt(np.maximum(uniform_filter(v, k, mode="constant"), 1.0))
        )
        if z.max() > best:
            best = float(z.max())
            i, j = np.unravel_index(z.argmax(), z.shape)
            half = (grid[1] - grid[0]) * 0.5
            y = grid[j] - (k[1] % 2 == 0) * half
            z0 = grid[i] - (k[0] % 2 == 0) * half
    if best < 6.0:
        raise Review("insufficient map contrast")
    return np.array([0.0, y, z0])


def _bounds(x, d, v, pilot):
    """Single interval in a through-scan, with blank background on both sides."""
    # Maximize the box likelihood for a constant per-point variance using
    # partial sums. Use observed Poisson variance for the significance gate.
    n = len(x)
    a, b = np.triu_indices(n + 1, 6)
    keep = (a >= 4) & (b <= n - 4)
    a, b = a[keep], b[keep]
    cs = np.r_[0.0, np.cumsum(d)]
    j = np.argmax((cs[b] - cs[a]) / np.sqrt(b - a))
    lo, hi = a[j], b[j]
    if d[lo:hi].sum() < max(8, (3.8 if pilot else 1.8) * np.sqrt(hi - lo)) * np.sqrt(
        v[lo:hi].sum()
    ):
        raise Review("uncertain through-scan")
    if lo == 4 or hi == n - 4:
        raise Review("clipped footprint")
    return np.array([(x[lo - 1] + x[lo]) * 0.5, (x[hi - 1] + x[hi]) * 0.5])


def _edge(x, d, v, side):
    """Two-level change point. side=-1 is a rising edge, +1 a falling edge."""
    n = len(x)
    k = np.arange(4, n - 3)
    s = np.cumsum(d)
    gap = side * (s[k - 1] / k - (s[-1] - s[k - 1]) / (n - k))
    j = np.argmax(gap * np.sqrt(k * (n - k)))
    a = k[j]
    noise = np.sqrt(v[:a].sum() / a**2 + v[a:].sum() / (n - a) ** 2)
    if gap[j] < 5 * noise or a in (4, n - 4):
        raise Review("edge contrast or range")
    return (x[a - 1] + x[a]) * 0.5


def _axial(x, y, sigma):
    """Check a calibrated axial template including flat background."""
    grid = np.linspace(-0.05, 0.05, 101)
    template = np.exp(-0.5 * ((x[None, :] - grid[:, None]) / sigma) ** 2)
    q = template - template.mean(1)[:, None]
    q /= np.linalg.norm(q, axis=1)[:, None]
    score = q @ y
    j = int(score.argmax())
    fit = y.mean() + score[j] * q[j]
    if (
        abs(grid[j]) > 0.035
        or score[j] < 6 * np.sqrt(max(y.mean(), 1.0))
        or np.sum((y - fit) ** 2 / np.maximum(fit, 1.0)) > 24
    ):
        raise Review("axial focus unverified")
    return grid[j]


class Locator:
    """One mount per instance. The receiver only sees the current query."""

    def __init__(
        self, pivot, limits_mm, focus_sigma_mm, receiver, *, edge_method="change"
    ):
        if edge_method not in ("change", "pcc"):
            raise ValueError("expected change or pcc")
        self.edge_method = edge_method
        limits = np.asarray(limits_mm, float)
        if (
            limits.shape != (2, 3)
            or not np.isfinite(limits).all()
            or np.any(limits[0] >= limits[1])
        ):
            raise ValueError("need finite 2 x 3 authorized coordinate box")
        if not 0.020 <= focus_sigma_mm <= 0.055:
            raise ValueError("unsupported axial standard width")
        self.pivot = pivot
        self.low, self.high = limits
        self.sigma = focus_sigma_mm
        self.receive = receiver
        self.point = None
        self.size = None
        self.grid = np.linspace(-1.2, 1.2, 49)

    def query(self, name, t, offset, seconds, focus=False):
        xyz = self.pivot.to_motor(t, np.atleast_2d(offset))
        if (
            not np.isfinite(xyz).all()
            or (xyz < self.low).any()
            or (xyz > self.high).any()
        ):
            raise Review("outside fixture limits")
        p = Packet(name, float(t), xyz, seconds, focus)
        return _signal(self.receive(p), len(xyz), focus)

    def _through(self, t, start, axis):
        x = np.linspace(-1.2, 1.2, 201)
        a = np.tile(start, (len(x), 1))
        a[:, axis] = x
        for seconds in (0.04, 0.27):
            d, v = self.query("section", t, a, seconds)
            try:
                e = _bounds(x, d, v, seconds < 0.1)
                return e.mean(), np.ptp(e)
            except Review:
                if seconds > 0.1:
                    raise

    def _edges(self, t, start, widths, *, coarse=False):
        # Four partial lines around predicted edges, one batch per energy.
        step = np.linspace(-0.05, 0.05, 21)
        probes = []
        for axis, width in enumerate(widths, 1):
            for side in (-1, 1):
                probes.append(
                    start + (step + side * width * 0.5)[:, None] * np.eye(3)[axis]
                )
        for seconds in (0.035, 0.25):
            d, v = self.query("edges", t, np.vstack(probes), seconds)
            try:
                loc = np.array(
                    [
                        _edge(step, y, w, s)
                        for y, w, s in zip(
                            d.reshape(4, -1), v.reshape(4, -1), (-1, 1, -1, 1)
                        )
                    ]
                ).reshape(2, 2)
                shift = loc.mean(1)
                delta = loc[:, 1] - loc[:, 0]
                if (
                    np.max(abs(delta)) > (0.040 if coarse else 0.023)
                    or np.linalg.norm(shift) > 0.036
                ):
                    raise Review("inconsistent edge separation or jump")
                if self.point is not None and self.edge_method == "pcc":
                    # Preserve contrast zero. Concatenate opposite edges without
                    # demeaning, which could introduce a half-period twin peak.
                    template = np.r_[
                        np.clip(0.5 + step / 0.01, 0, 1),
                        np.clip(0.5 - step / 0.01, 0, 1),
                    ]
                    estimate = np.array(
                        [
                            -subpixel_shift(template, c, max_shift_px=7)[0] * 0.005
                            for c in d.reshape(2, -1)
                        ]
                    )
                    if np.linalg.norm(estimate - shift) > 0.010:
                        raise Review("edge and correlation disagree")
                    shift = estimate
                return start + np.r_[0.0, shift], widths + delta
            except Review:
                if seconds > 0.1:
                    raise

    def _unique(self, d, v, center, size):
        y, z = np.meshgrid(self.grid, self.grid)
        mask = (np.abs(y - center[1]) > size[0] / 2 + 0.04) | (
            np.abs(z - center[2]) > size[1] / 2 + 0.04
        )
        try:
            _candidate(np.where(mask, d, 0), v, self.grid)
        except Review:
            return
        raise Review("multiple islands")

    def register(self):
        """Discover the center of one isolated rectangular patch. No per-film input."""
        self.point = self.size = None
        for t in (0.0, 40.0, -35.0):
            self.pivot.reference(t)
        y, z = np.meshgrid(self.grid, self.grid)
        raster = np.c_[np.zeros(y.size), y.ravel(), z.ravel()]
        for sec in (0.022, 0.26):
            d, v = self.query("survey", 0.0, raster, sec)
            d, v = d.reshape(y.shape), v.reshape(y.shape)
            try:
                guess = _candidate(d, v, self.grid)
                break
            except Review:
                if sec > 0.1:
                    raise
        front = guess.copy()
        coarse = np.zeros(2)
        for axis in (1, 2):
            front[axis], coarse[axis - 1] = self._through(0.0, front, axis)
        front, size = self._edges(0.0, front, coarse, coarse=True)
        if (
            (size < 0.095).any()
            or (size > 1.12).any()
            or np.any(abs(front[1:]) + size / 2 > 1.12)
        ):
            raise Review("size or footprint beyond supported window")
        self._unique(d, v, front, size)
        r = rotation(40.0)
        side = front.copy()
        side[1], span = self._through(40.0, front, 1)
        if abs(span - size[0] * r[0, 0]) > 0.046:
            raise Review("width inconsistent at second view")
        side, _ = self._edges(40.0, side, size * [r[0, 0], 1.0])
        point = np.array(
            [
                (front[1] * r[0, 0] - side[1]) / r[1, 0],
                -front[1],
                -(front[2] + side[2]) / 2,
            ]
        )
        if abs(point[0]) > 0.35 or abs(side[2] - front[2]) > 0.012:
            raise Review("depth or vertical inconsistency")
        test = rotation(-35.0)
        expected = -test @ point
        observed, _ = self._edges(-35.0, expected, size * [test[0, 0], 1.0])
        residual = np.linalg.norm(observed - expected)
        if residual > 0.014:
            raise Review("held-out view mismatch")
        self.point, self.size = point, size
        return dict(
            point_mm=point.tolist(),
            size_mm=size.tolist(),
            test_um=float(residual * 1000),
        )

    def recover(self, theta):
        """Predict from the original registration, then require fresh local evidence."""
        if self.point is None:
            raise Review("unregistered mount")
        if not -60 <= theta <= 60:
            raise Review("unsupported incidence")
        r = rotation(theta)
        expected = -r @ self.point
        projected = self.size * [r[0, 0], 1.0]
        if projected.min() < 0.068:
            raise Review("insufficient projected width")
        stage, actual = self._edges(theta, expected, projected)
        if np.max(abs(actual - projected)) > 0.016:
            raise Review("shape mismatch")
        x = np.linspace(-0.072, 0.072, 9)
        for sec in (0.18, 0.70):
            counts, _ = self.query(
                "focus", theta, stage + x[:, None] * [1.0, 0.0, 0.0], sec, True
            )
            try:
                stage[0] += _axial(x, counts, self.sigma)
                break
            except Review:
                if sec > 0.5:
                    raise
        d, v = self.query("verify", theta, stage, 0.90)
        if d[0] < 4 * np.sqrt(v[0]):
            raise Review("center contrast unverified")
        return dict(
            status="candidate",
            theta_deg=float(theta),
            xyz_mm=self.pivot.to_motor(theta, stage).tolist(),
            predicted_mm=self.pivot.to_motor(theta, expected).tolist(),
            correction_um=(1000 * (stage - expected)).tolist(),
            widths_mm=actual.tolist(),
        )


def assess_witness(candidate, witness, *, mount_id, target_id, index):
    """Check an optional independent, post-settling registration of the marked area.

    residual_um = (u, v, depth), projected into the film coordinates and lab
    beam by the independent metrology. Uncertainty is a commissioned total
    error bound including drift to the exposure, not a one-sigma error bar.
    """
    if witness is None:
        return "candidate"
    if not isinstance(witness, dict):
        raise ValueError("invalid witness")
    if (
        candidate.get("status") != "candidate"
        or witness.get("mount_id") != mount_id
        or witness.get("target_id") != target_id
        or witness.get("index") != index
        or witness.get("theta_deg") != candidate["theta_deg"]
        or witness.get("independent") is not True
    ):
        return "review"
    e = np.asarray(witness.get("residual_um"), float)
    bound = float(witness.get("bound_um", np.nan))
    if e.shape != (3,) or not np.isfinite(e).all() or not 0 < bound < 25:
        raise ValueError("invalid witness or bound")
    if max(np.linalg.norm(e[:2]), abs(e[2])) + bound > 25.0:
        return "review"
    return "corroborated"


def check_outline(registration, outline, *, mount_id, target_id):
    """Challenge the contrast centroid against an independently segmented silhouette.

    The external image must include the full fixture search area, transformed
    to a regular material YZ grid at theta zero, Z increasing with row number.
    The silhouette never enters the position estimator.
    """
    from scipy.ndimage import label

    if (
        not isinstance(outline, dict)
        or outline.get("independent") is not True
        or outline.get("mount_id") != mount_id
        or outline.get("target_id") != target_id
    ):
        raise Review("independent outline identity mismatch")
    mask = np.asarray(outline.get("mask"))
    pitch = float(outline.get("pixel_um", np.nan))
    origin = np.asarray(outline.get("origin_yz_mm"), float)
    bound = float(outline.get("bound_um", np.nan))
    if (
        mask.ndim != 2
        or min(mask.shape) < 5
        or not np.isin(mask, [0, 1]).all()
        or origin.shape != (2,)
        or not np.isfinite(origin).all()
        or not 0 < pitch <= 20
        or not pitch / np.sqrt(2) <= bound < 25
    ):
        raise ValueError("invalid outline grid or uncertainty bound")
    if (origin > -1.12).any() or (
        origin + (np.array(mask.shape[::-1]) - 1) * pitch / 1000 < 1.12
    ).any():
        raise Review("cropped fixture image")
    if label(mask)[1] != 1 or mask[[0, -1]].any() or mask[:, [0, -1]].any():
        raise Review("missing, multiple or clipped outlines")
    z, y = np.nonzero(mask)
    extent = np.array([np.ptp(y) + 1, np.ptp(z) + 1])
    fill = len(z) / np.prod(extent)
    if fill < 0.94:
        raise Review("irregular silhouette")
    center = origin + np.array([y.min() + y.max(), z.min() + z.max()]) * pitch / 2000
    error = np.linalg.norm(center - registration["point_mm"][1:]) * 1000
    mismatch = np.max(np.abs(extent * pitch - np.array(registration["size_mm"]) * 1000))
    if error + bound > 25 or mismatch + 2 * bound > 50:
        raise Review("outline disagrees with resonant area")
    return dict(
        center_residual_um=float(error),
        size_residual_um=float(mismatch),
        fill=float(fill),
    )
