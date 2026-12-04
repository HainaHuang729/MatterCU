"""Scalar third-order Birch–Murnaghan relations shared by contracts and electronic structure."""

from math import copysign, sqrt


def _pressure(strain, b0_gpa, a):
    # Eulerian finite strain f = ((V0/V)^(2/3) - 1)/2.
    return 3 * b0_gpa * strain * (1 + 2 * strain) ** 2.5 * (1 + a * strain)


def bm3_pressure_gpa(volume_ratio, b0_gpa, b0_prime):
    strain = (volume_ratio ** (-2 / 3) - 1) / 2
    return _pressure(strain, b0_gpa, 1.5 * (b0_prime - 4))


def bm3_volume_ratio(pressure_gpa, b0_gpa, b0_prime):
    """Invert the positive-bulk-modulus branch connected continuously to V/V0 = 1."""
    if pressure_gpa == 0:
        return 1.0
    a = 1.5 * (b0_prime - 4)
    # The sign of dP/df is the sign of 1 + (7 + 2a)f + 9af².
    if a == 0:
        turning_points = (-1 / 7,)
    else:
        b = 7 + 2 * a
        q = -(b + copysign(sqrt(b * b - 36 * a), b)) / 2
        turning_points = (q / (9 * a), 1 / q)
    if pressure_gpa < 0:
        lo = max([-0.5, *(f for f in turning_points if f < 0)])
        hi = 0.0
    else:
        lo = 0.0
        limit = min((f for f in turning_points if f > 0), default=float("inf"))
        hi = min(1.0, limit)
        while hi < limit and _pressure(hi, b0_gpa, a) < pressure_gpa:
            hi = min(2 * hi, limit)
    if not _pressure(lo, b0_gpa, a) <= pressure_gpa <= _pressure(hi, b0_gpa, a):
        raise ValueError("Pressure outside the ambient Birch-Murnaghan branch")
    for _ in range(64):
        mid = (lo + hi) / 2
        if _pressure(mid, b0_gpa, a) < pressure_gpa:
            lo = mid
        else:
            hi = mid
    return (1 + lo + hi) ** -1.5
