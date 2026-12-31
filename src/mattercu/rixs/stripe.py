"""Offline stripe tracking in a small calibrated field. No instrument interface.

Angles in signed degrees from normal. Lab +X beam, +Z rotation. Images in
oriented RGB, 0..255, with (u,v) = (column,row). Distances are mm.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi

from .positioning import Review, rotation

COLOURS = ("red", "yellow", "green", "cyan", "blue", "magenta")


def _rgb(array):
    a = np.asarray(array)
    if (
        a.ndim != 3
        or a.shape[2] != 3
        or min(a.shape[:2]) < 20
        or not np.isfinite(a).all()
        or a.min() < 0
        or a.max() > 255
    ):
        raise ValueError("expected a finite H x W x 3 RGB image in 0..255")
    return a.astype(np.float32, copy=False)


def _component(mask, min_area, ratio=0.12):
    labels, n = ndi.label(mask, np.ones((3, 3)))
    areas = np.bincount(labels.ravel())[1:]
    if n == 0 or areas.max() < min_area:
        raise Review("no resolved region")
    if (areas >= max(min_area, ratio * areas.max())).sum() > 1:
        raise Review("multiple plausible regions")
    best = labels == (1 + areas.argmax())
    if best[[0, -1]].any() or best[:, [0, -1]].any():
        raise Review("region clipped by image boundary")
    return best


def _centre(mask):
    yy, xx = np.nonzero(mask)
    return np.array([xx.mean(), yy.mean()])


def find_mark(image):
    """Isolated, bright achromatic A fiducial on a dark calibration field."""
    a = _rgb(image)
    lum = a.mean(2)
    thresh = np.median(lum) + 0.60 * (lum.max() - np.median(lum))
    if lum.max() - np.median(lum) < 50:
        raise Review("marker contrast")
    mask = _component((lum > thresh) & (np.ptp(a, axis=2) < 38), 9)
    y, x = np.nonzero(mask)
    if mask.mean() > 0.04 or (np.ptp(x) + 1) * (np.ptp(y) + 1) > 2.2 * len(x):
        raise Review("invalid reference marker")
    w = lum[y, x] - thresh + 1.0
    return np.array([np.average(x, weights=w), np.average(y, weights=w)])


@dataclass
class Stripe:
    outline: np.ndarray
    labels: np.ndarray
    target: np.ndarray
    centre: np.ndarray
    colour: str
    minor_px: float

    def summary(self):
        return dict(
            target=self.colour,
            uv_px=self.centre.tolist(),
            minor_px=float(self.minor_px),
            outline_pixels=int(self.outline.sum()),
            band_pixels={
                c: int((self.labels == i + 1).sum()) for i, c in enumerate(COLOURS)
            },
        )


def segment_bands(image):
    """Foreground from border colour. Segment hue sectors and preserve target identity.

    This expects one isolated sample, a representative background at the
    perimeter, and separable opponent hues. No target name or pixel seed.
    """
    rgb = _rgb(image)
    # Reject clipped glare and estimate a background RGB noise floor.
    b = np.vstack(
        [
            rgb[:3].reshape(-1, 3),
            rgb[-3:].reshape(-1, 3),
            rgb[:, :3].reshape(-1, 3),
            rgb[:, -3:].reshape(-1, 3),
        ]
    )
    base = np.median(b, axis=0)
    noise = np.median(np.max(abs(b - base), axis=1))
    foreground = np.max(abs(rgb - base), axis=2) > max(29.0, 4.5 * noise)
    body = _component(ndi.binary_closing(foreground, border_value=0), 44)
    y, x = np.nonzero(body)
    if min(y.min(), x.min(), len(rgb) - 1 - y.max(), rgb.shape[1] - 1 - x.max()) < 2:
        raise Review("film clipped by image boundary")
    body = ndi.binary_fill_holes(body)
    if body.mean() > 0.65:
        raise Review("background not separable")
    y, x = np.nonzero(body)
    c = rgb[y, x]
    red, green, blue = c.T
    # Opponent hue angle, independent of a common grey offset.
    hue = np.mod(
        np.arctan2(np.sqrt(3) * (green - blue), 2 * red - green - blue) * 3 / np.pi, 6.0
    )
    sector = np.floor(hue + 0.5).astype(int) % 6
    good = (np.ptp(c, axis=1) > np.maximum(27.0, c.max(1) * 0.22)) & (c.min(1) < 225)
    labels = np.zeros(body.shape, np.uint8)
    labels[y[good], x[good]] = sector[good] + 1
    return body, labels


def segment_stripe(image, target="green"):
    """Use a named scientific target without providing its location."""
    if target not in COLOURS:
        raise ValueError("unknown target hue")
    body, labels = segment_bands(image)
    key = COLOURS.index(target) + 1
    mask = _component(labels == key, 12, ratio=0.10)
    v, u = np.nonzero(mask)
    cov = np.cov(np.vstack([u, v]), bias=True)
    low, high = np.linalg.eigvalsh(cov)
    minor = float(np.sqrt(max(0.0, 12 * low + 1)))
    fill = mask.sum() / np.sqrt((12 * max(0.0, low) + 1) * (12 * high + 1))
    if minor < 2.8 or fill < 0.75 or mask.sum() > 0.89 * body.sum():
        raise Review("stripe unresolved or irregular")
    if (labels[body] > 0).mean() < 0.60:
        raise Review("surface contrast unreliable")
    return Stripe(body, labels, mask, _centre(mask), target, minor)


def _vec(v, n):
    x = np.asarray(v, float)
    if x.shape != (n,) or not np.isfinite(x).all():
        raise ValueError("invalid coordinates")
    return x


def lab_offset(pivot, theta, xyz):
    d = _vec(xyz, 3) - pivot.reference(theta)
    return rotation(theta) @ d if pivot.frame == "co" else d


@dataclass
class Camera:
    matrix: np.ndarray
    origin: np.ndarray
    span: np.ndarray
    holdout_um: float

    def project(self, x):
        return self.matrix @ x + self.origin

    def transverse(self, uv):
        return np.linalg.solve(self.matrix[:, 1:], uv)

    def check(self, x):
        if (np.abs(x) > self.span + 1e-6).any():
            raise Review("outside calibrated camera field")


def fit_camera(pivot, observations):
    """Fit an affine lab-to-camera matrix from readbacks of focused mark A.

    Each record contains theta_deg, xyz_mm, withheld and either image or uv_px.
    Held-out observations never participate in the fit. Reject planar data.
    """
    design = []
    obs = []
    test = []
    for row in observations:
        if not isinstance(row, dict) or not isinstance(row.get("withheld"), bool):
            raise ValueError("label independent calibration holdouts")
        if ("uv_px" in row) == ("image" in row):
            raise ValueError("supply one marker image or its centroid")
        xy = find_mark(row["image"]) if "image" in row else _vec(row["uv_px"], 2)
        d = lab_offset(pivot, float(row.get("theta_deg", np.nan)), row.get("xyz_mm"))
        design.append(np.r_[d, 1.0])
        obs.append(xy)
        test.append(row["withheld"])
    x = np.asarray(design)
    y = np.asarray(obs)
    h = np.asarray(test, bool)
    if sum(h) < 3 or sum(~h) < 8:
        raise Review("need 8 training and 3 independent check positions")
    tr = x[~h]
    if np.linalg.cond(tr) > 30 or np.linalg.matrix_rank(tr) != 4:
        raise Review("calibration needs noncoplanar XYZ readbacks")
    if np.linalg.matrix_rank(x[h, :3] - x[h, :3].mean(0)) < 2:
        raise Review("degenerate holdout positions")
    coef = np.linalg.lstsq(tr, y[~h], rcond=None)[0]
    a = coef[:3].T
    if np.linalg.cond(a[:, 1:]) > 5:
        raise Review("camera cannot resolve both transverse axes")
    residual = np.linalg.solve(a[:, 1:], (x @ coef - y).T).T
    err = 1000 * np.linalg.norm(residual, axis=1)
    if err.max() > 9:
        raise Review("camera residual exceeds 9 um")
    span = np.minimum(tr[:, :3].max(0), -tr[:, :3].min(0))
    if (span <= 0).any() or (abs(x[h, :3]) > span + 1e-6).any():
        raise Review("unbracketed calibration")
    return Camera(a, coef[3], span, float(err[h].max()))


@dataclass
class View:
    theta_deg: float
    xyz_mm: np.ndarray
    stripe: Stripe


def _plane(camera, theta):
    mat = camera.matrix @ rotation(theta)[:, 1:]
    if np.linalg.cond(mat) > 3:
        raise Review("grazing or degenerate projection")
    return mat


def _patch(view, camera, uv):
    # Rectify both images at the same pitch in material coordinates.
    h = _plane(camera, view.theta_deg)
    pitch = 1 / np.sqrt(abs(np.linalg.det(camera.matrix[:, 1:])))
    half = int(np.clip(np.sqrt(view.stripe.target.sum()) * 1.65, 18, 120))
    return _resample(view.stripe.target, uv, h, pitch, half), pitch, half


def _resample(mask, uv, h, pitch, half):
    y, x = np.mgrid[-half : half + 1, -half : half + 1]
    u, v = (h @ np.vstack([x.ravel(), y.ravel()])) * pitch + uv[:, None]
    return ndi.map_coordinates(
        mask.astype(np.float32), [v, u], order=1, mode="constant"
    ).reshape(y.shape)


@dataclass
class Registration:
    point: np.ndarray
    colour: str
    template: np.ndarray
    pitch: float
    half: int
    check_um: float
    condition: float

    def summary(self):
        return dict(
            point_mm=self.point.tolist(),
            colour=self.colour,
            withheld_um=self.check_um,
            condition=self.condition,
        )


def register_views(pivot, camera, views):
    """Recover material (X,Y,Z) from >=2 views. The final view is always withheld."""
    if len(views) < 3:
        raise Review("two independent views plus a withheld view required")
    design = []
    b = []
    shapes = []
    for v in views:
        if (
            v.stripe.colour != views[0].stripe.colour
            or v.stripe.target.shape != views[0].stripe.target.shape
        ):
            raise Review("different target or image dimensions")
        offset = lab_offset(pivot, v.theta_deg, v.xyz_mm)
        design.append(camera.matrix @ rotation(v.theta_deg))
        b.append(v.stripe.centre - camera.project(offset))
        shapes.append(
            v.stripe.target.sum() / abs(np.linalg.det(_plane(camera, v.theta_deg)))
        )
    if max(shapes) > 1.48 * min(shapes):
        raise Review("apparent stripe area changed")
    mat = np.vstack(design[:-1])
    cond = np.linalg.cond(mat)
    if cond > 5 or np.linalg.matrix_rank(mat) < 3:
        raise Review("depth not observable")
    p = np.linalg.lstsq(mat, np.concatenate(b[:-1]), rcond=None)[0]
    err = []
    for v, a, m in zip(views, design, b):
        camera.check(
            lab_offset(pivot, v.theta_deg, v.xyz_mm) + rotation(v.theta_deg) @ p
        )
        err.append(np.linalg.norm(camera.transverse(a @ p - m)) * 1000)
    if max(err) > 16:
        raise Review("independent stripe reprojection failed")
    anchor = views[-1]
    im, pitch, half = _patch(anchor, camera, anchor.stripe.centre)
    return Registration(
        p, anchor.stripe.colour, im, pitch, half, float(err[-1]), float(cond)
    )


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


def stripe_correction(pivot, camera, registration, view):
    """An XY image provides two transverse corrections. Depth stays unverified."""
    if view.stripe.colour != registration.colour:
        raise Review("target changed")
    t = view.theta_deg
    h = _plane(camera, t)
    pos = lab_offset(pivot, t, view.xyz_mm) + rotation(t) @ registration.point
    camera.check(pos)
    uv = camera.project(pos)
    observed = view.stripe.centre
    centre_shift = np.linalg.solve(h, uv - observed)
    if np.linalg.norm(centre_shift) > 0.16:
        raise Review("outside local reacquisition range")
    # Remove the coarse shift before estimating the fractional residual.
    moving = _resample(
        view.stripe.target, observed, h, registration.pitch, registration.half
    )
    if not 0.72 < moving.sum() / max(1.0, registration.template.sum()) < 1.35:
        raise Review("stripe area mismatch")
    dv, du = subpixel_shift(registration.template, moving, max_shift_px=2.0)
    residual = registration.pitch * np.array([du, dv])
    if np.linalg.norm(residual) > 0.012:
        raise Review("centroid and correlation disagree")
    # uv is the expected pixel at the *reported* motor pose. Account for
    # both its nominal offset and the measured residual. Target camera origin.
    optical = camera.origin - observed + h @ residual
    d = camera.transverse(optical)
    origin = lab_offset(pivot, t, view.xyz_mm)
    delta = np.r_[0.0, d]
    out = pivot.to_motor(t, origin + delta)
    return dict(
        status="transverse_only",
        theta_deg=float(t),
        xyz_mm=out.tolist(),
        delta_lab_um=(1000 * delta).tolist(),
        subpixel_uv=[float(du), float(dv)],
        depth_verified=False,
    )


def check_return(pivot, camera, registration, view, *, depth_residual_um, bound_um):
    """Require independent axial metrology and a final same-stripe image.

    bound_um includes final metrology, registration and motion to exposure.
    """
    if not np.isfinite([depth_residual_um, bound_um]).all() or not 0 < bound_um < 25:
        raise ValueError("finite independent depth and a positive error bound required")
    check = stripe_correction(pivot, camera, registration, view)
    h = _plane(camera, view.theta_deg)
    # Undo depth parallax at the *intersection* with the incident beam.
    delta = np.asarray(check["delta_lab_um"])[1:]
    e = np.linalg.solve(
        h, camera.matrix[:, 1:] @ delta + camera.matrix[:, 0] * depth_residual_um
    )
    if max(np.linalg.norm(e), abs(depth_residual_um)) + bound_um > 25:
        raise Review("final displacement over tolerance")
    # Check the beam center against the measured mask.
    u, v = np.rint(
        camera.origin + camera.matrix[:, 0] * depth_residual_um / 1000
    ).astype(int)
    mask = view.stripe.target
    if not (0 <= v < mask.shape[0] and 0 <= u < mask.shape[1] and mask[v, u]):
        raise Review("beam intersection outside stripe")
    return dict(
        status="witness_consistent",
        estimated_surface_um=float(np.linalg.norm(e)),
        measured_depth_um=float(depth_residual_um),
        bound_um=float(bound_um),
    )


def check_camera_origin(camera, anchor_uv_px):
    """Static independent reticle, registered at the beam/acceptance origin."""
    delta = camera.transverse(_vec(anchor_uv_px, 2) - camera.origin)
    residual = float(1000 * np.linalg.norm(delta))
    if residual > 9:
        raise Review("camera reference drift")
    return residual
