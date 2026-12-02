"""Canonical soft X-ray scattering geometry contract (shared across RIXS, quantum embeddings, and AD)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

HBAR_C_EV_ANG: float = 1973.269804  # hbar * c in eV * Angstrom


@dataclass
class RIXSGeometry:
    """Soft X-ray RIXS scattering geometry at incident energy `omega_in_ev` and angle `two_theta_deg`.

    Convention:
        - Sample c-axis is along +z; a-b sample surface lies in x-y plane.
        - `theta_deg` is the grazing incidence angle relative to the sample surface (0 < theta < two_theta).
        - `phi_deg` is the azimuthal rotation of the scattering plane around +z.
    """

    omega_in_ev: float
    two_theta_deg: float
    theta_deg: float
    phi_deg: float = 0.0
    omega_loss_ev: float = 0.0

    @property
    def k_in_mag(self) -> float:
        return float(self.omega_in_ev) / HBAR_C_EV_ANG

    @property
    def k_out_mag(self) -> float:
        return max(float(self.omega_in_ev - self.omega_loss_ev), 1.0) / HBAR_C_EV_ANG

    def _rot_z(self) -> np.ndarray:
        ph = np.deg2rad(self.phi_deg)
        c, s = np.cos(ph), np.sin(ph)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    @property
    def k_in(self) -> np.ndarray:
        th = np.deg2rad(self.theta_deg)
        v0 = np.array([np.cos(th), 0.0, -np.sin(th)], dtype=np.float64)
        return self.k_in_mag * (self._rot_z() @ v0)

    @property
    def k_out(self) -> np.ndarray:
        exit_ang = np.deg2rad(self.two_theta_deg - self.theta_deg)
        v0 = np.array([np.cos(exit_ang), 0.0, np.sin(exit_ang)], dtype=np.float64)
        return self.k_out_mag * (self._rot_z() @ v0)

    @property
    def q_cart(self) -> np.ndarray:
        """Momentum transfer Q = k_in - k_out in inverse Angstroms."""
        return self.k_in - self.k_out

    def polarization_in(self, pol: str) -> np.ndarray:
        """Return complex unit polarization vector eps_in for 'pi', 'sigma', 'CL', or 'CR'."""
        p = pol.strip().lower()
        R = self._rot_z()
        th = np.deg2rad(self.theta_deg)
        eps_sigma = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        eps_pi = R @ np.array([-np.sin(th), 0.0, -np.cos(th)], dtype=np.float64)
        if p == "sigma":
            return eps_sigma.astype(np.complex128)
        if p == "pi":
            return eps_pi.astype(np.complex128)
        if p in ("cl", "circular_left"):
            return ((eps_sigma + 1j * eps_pi) / np.sqrt(2.0)).astype(np.complex128)
        if p in ("cr", "circular_right"):
            return ((eps_sigma - 1j * eps_pi) / np.sqrt(2.0)).astype(np.complex128)
        raise ValueError(f"Unknown incoming polarization '{pol}'. Expected 'pi', 'sigma', 'CL', or 'CR'.")

    def polarization_out(self, pol: str) -> np.ndarray:
        """Return complex unit polarization vector eps_out for 'pi' or 'sigma'."""
        p = pol.strip().lower().rstrip("'")
        R = self._rot_z()
        exit_ang = np.deg2rad(self.two_theta_deg - self.theta_deg)
        eps_sigma = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
        eps_pi = R @ np.array([np.sin(exit_ang), 0.0, -np.cos(exit_ang)], dtype=np.float64)
        if p == "sigma":
            return eps_sigma.astype(np.complex128)
        if p == "pi":
            return eps_pi.astype(np.complex128)
        raise ValueError(f"Unknown outgoing polarization '{pol}'. Expected 'pi' or 'sigma'.")
