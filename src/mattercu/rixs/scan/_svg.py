"""Shared offline inline SVG and number-formatting primitives for RIXS scan reports."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

__all__ = ["SvgBox", "fmt_num", "svg_polyline"]


def fmt_num(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    """Format a finite float with optional suffix, or return an em dash for missing/non-finite values."""
    if val is None or not math.isfinite(val):
        return "—"
    return f"{val:{spec}}{suffix}"


@dataclass(frozen=True)
class SvgBox:
    """Plot area geometry and linear coordinate mapping for offline inline SVG charts."""

    width: int
    height: int
    left: float
    right: float
    top: float
    bottom: float

    @property
    def plot_w(self) -> float:
        return self.right - self.left

    @property
    def plot_h(self) -> float:
        return self.height - self.top - self.bottom

    def sx(self, v: float, x0: float, x1: float) -> float:
        return self.left + (v - x0) / max(x1 - x0, 1e-12) * self.plot_w

    def sy(self, v: float, y0: float, y1: float) -> float:
        return (self.height - self.bottom) - (v - y0) / max(y1 - y0, 1e-12) * self.plot_h

    def polyline(
        self,
        xs: Sequence[float] | np.ndarray,
        ys: Sequence[float] | np.ndarray,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        *,
        clamp_y: bool = False,
    ) -> str:
        pts: list[str] = []
        for xv, yv in zip(xs, ys):
            fx, fy = float(xv), float(yv)
            if not (math.isfinite(fx) and math.isfinite(fy)):
                continue
            if clamp_y:
                fy = min(max(fy, y0), y1)
            pts.append(f"{self.sx(fx, x0, x1):.1f},{self.sy(fy, y0, y1):.1f}")
        return " ".join(pts)


def svg_polyline(
    xs: Sequence[float] | np.ndarray,
    ys: Sequence[float] | np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    pad_l: float,
    pad_t: float,
    plot_w: float,
    plot_h: float,
) -> str:
    """Convert numeric (x, y) arrays to an SVG polyline ``points`` string."""
    box = SvgBox(
        width=int(round(pad_l + plot_w)),
        height=int(round(pad_t + plot_h)),
        left=pad_l,
        right=pad_l + plot_w,
        top=pad_t,
        bottom=0.0,
    )
    return box.polyline(xs, ys, x0, x1, y0, y1)
