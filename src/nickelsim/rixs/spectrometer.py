"""VirtualSpectrometer and exact soft X-ray RIXS scattering geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from scipy.integrate import trapezoid

from nickelsim.rixs.operator import ScatteringOperator
from nickelsim.rixs.response import CollectiveResponse, contract_rixs_response
from nickelsim.rixs.schemas import CollectiveResponseTensor, RIXSSpectrum
from nickelsim.spectroscopy.scattering import convolve_resolution
from nickelsim.structure.crystal import Material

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


def geometry_for_inplane_q(
    q_rlu: Sequence[float] | np.ndarray,
    material: Material,
    omega_in_ev: float,
    two_theta_deg: float,
) -> tuple[RIXSGeometry, float]:
    """Solve exact `(theta_deg, phi_deg)` and coupled out-of-plane `L` for target in-plane `(H, K)`.

    Returns `(RIXSGeometry, qz_rlu_actual)`. Raises `ValueError` if `|Q_parallel|` exceeds
    the kinematic limit `2 * k * sin(two_theta / 2)`.
    """
    q_arr = np.asarray(q_rlu, dtype=np.float64)
    recip = material.reciprocal_lattice
    # In-plane target vector (use H, K components; L is determined by Ewald sphere)
    q_inplane_cart = q_arr[0] * recip[0] + q_arr[1] * recip[1]
    q_par = float(np.linalg.norm(q_inplane_cart[:2]))
    k = float(omega_in_ev) / HBAR_C_EV_ANG
    half_2th = np.deg2rad(0.5 * two_theta_deg)
    q_max_par = 2.0 * k * np.sin(half_2th)
    if q_par > q_max_par + 1e-9:
        raise ValueError(
            f"In-plane |Q_par|={q_par:.4f} A^-1 exceeds kinematic limit {q_max_par:.4f} A^-1 "
            f"at omega_in={omega_in_ev} eV, 2theta={two_theta_deg} deg."
        )

    # Note Q_par = 2 k sin(half_2th) * sin(half_2th - theta) along phi direction:
    # Let delta = half_2th - theta in [-half_2th, +half_2th]
    sin_delta = np.clip(q_par / (2.0 * k * np.sin(half_2th)), -1.0, 1.0)
    delta = np.arcsin(sin_delta)
    # Grazing incidence convention: theta <= half_2th (positive delta)
    theta_deg = float(np.rad2deg(half_2th - delta))
    phi_deg = float(np.rad2deg(np.arctan2(q_inplane_cart[1], q_inplane_cart[0]))) if q_par > 1e-12 else 0.0

    geom = RIXSGeometry(
        omega_in_ev=float(omega_in_ev),
        two_theta_deg=float(two_theta_deg),
        theta_deg=theta_deg,
        phi_deg=phi_deg,
    )
    # Compute coupled L component along recip[2]
    q_rlu_actual = geom.q_cart @ np.linalg.inv(recip)
    return geom, float(q_rlu_actual[2])


class VirtualSpectrometer:
    """Forward soft X-ray RIXS spectrometer combining local amplitudes, collective response, geometry, and resolution."""

    def __init__(
        self,
        scattering_operator: ScatteringOperator,
        collective_response: CollectiveResponseTensor | Callable[[np.ndarray], CollectiveResponseTensor],
        material: Material,
        omega_in_ev: float,
        two_theta_deg: float = 150.0,
        resolution_fwhm_mev: float = 35.0,
        resolution_kernel: str = "gaussian",
        normalization: str = "none",
    ) -> None:
        self.scattering_operator = scattering_operator
        self.collective_response = collective_response
        self.material = material
        self.omega_in_ev = float(omega_in_ev)
        self.two_theta_deg = float(two_theta_deg)
        self.resolution_fwhm_mev = float(resolution_fwhm_mev)
        self.resolution_kernel = str(resolution_kernel)
        if normalization not in ("none", "max", "area"):
            raise ValueError("normalization must be 'none', 'max', or 'area'.")
        self.normalization = normalization

    def _broaden_mode_spectrum(
        self,
        mode_energies: np.ndarray,
        mode_weights: np.ndarray,
        omega_loss_grid: np.ndarray,
    ) -> np.ndarray:
        """Broaden mode-resolved delta peaks onto `omega_loss_grid`."""
        w = np.asarray(omega_loss_grid, dtype=np.float64)
        fwhm = max(self.resolution_fwhm_mev, 1e-3)
        diff = w[None, None, :] - mode_energies[:, :, None]
        if self.resolution_kernel == "gaussian":
            sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            prof = np.exp(-0.5 * (diff / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
        elif self.resolution_kernel == "lorentzian":
            gamma = 0.5 * fwhm
            prof = (gamma / np.pi) / (diff ** 2 + gamma ** 2)
        else:
            raise ValueError(f"Unknown resolution_kernel '{self.resolution_kernel}'")
        return np.sum(mode_weights[:, :, None] * prof, axis=1)

    def measure_map(
        self,
        q_rlu_list: np.ndarray,
        omega_loss_grid: np.ndarray,
        pol_in: str = "pi",
        pol_out: str = "unpolarized",
        channels: Sequence[str] = ("dipole",),
        geometries: Sequence[RIXSGeometry] | None = None,
        couple_l_from_geometry: bool = False,
    ) -> RIXSSpectrum:
        """Simulate momentum-, energy-, and polarization-resolved RIXS map I(q, omega)."""
        q_in = np.asarray(q_rlu_list, dtype=np.float64)
        if q_in.ndim == 1:
            q_in = q_in[None, :]
        w_grid = np.asarray(omega_loss_grid, dtype=np.float64)
        nq = q_in.shape[0]

        if geometries is None:
            geom_list: list[RIXSGeometry] = []
            q_eval = q_in.copy()
            for iq in range(nq):
                g, l_actual = geometry_for_inplane_q(q_in[iq], self.material, self.omega_in_ev, self.two_theta_deg)
                geom_list.append(g)
                if couple_l_from_geometry:
                    q_eval[iq, 2] = l_actual
        else:
            geom_list = list(geometries)
            if len(geom_list) != nq:
                raise ValueError(f"Expected {nq} geometries, got {len(geom_list)}")
            q_eval = q_in.copy()

        resp = (
            self.collective_response(q_eval)
            if callable(self.collective_response)
            else self.collective_response
        )
        if not np.allclose(resp.q_rlu, q_eval, atol=1e-6):
            raise ValueError("Precomputed CollectiveResponseTensor q_rlu does not match evaluated q points.")

        p_out_list = ["pi", "sigma"] if pol_out.strip().lower() == "unpolarized" else [pol_out]
        total_intensity = np.zeros((nq, len(w_grid)), dtype=np.float64)

        last_amp_meta: dict[str, Any] = {}
        max_proj_res = 0.0
        max_dd_out = 0.0

        for iq, geom in enumerate(geom_list):
            ein = geom.polarization_in(pol_in)
            for p_out in p_out_list:
                eout = geom.polarization_out(p_out)
                amp = self.scattering_operator.evaluate(self.omega_in_ev, ein, eout, include_scalar=False)
                max_proj_res = max(max_proj_res, float(np.max(amp.projection_residual)))
                max_dd_out = max(max_dd_out, float(np.max(amp.dd_weight_outside_manifold)))
                last_amp_meta = amp.metadata

                energies_q, weights_q = contract_rixs_response(
                    amp, resp, channels=channels, q_indices=[iq]
                )
                if resp.representation == "mode_resolved":
                    spec_q = self._broaden_mode_spectrum(energies_q, weights_q, w_grid)[0]
                else:
                    # Grid-resolved: interpolate onto w_grid, then convolve instrumental FWHM
                    raw_q = np.interp(w_grid, energies_q, weights_q[0], left=0.0, right=0.0)
                    spec_q = convolve_resolution(w_grid, raw_q, self.resolution_fwhm_mev, self.resolution_kernel)
                total_intensity[iq] += np.maximum(spec_q, 0.0)

        if self.normalization == "max" and np.max(total_intensity) > 0:
            total_intensity /= float(np.max(total_intensity))
        elif self.normalization == "area":
            area = float(np.sum(trapezoid(total_intensity, w_grid, axis=1)))
            if area > 0:
                total_intensity /= area

        q_cart = q_eval @ self.material.reciprocal_lattice
        approx = sorted(set(last_amp_meta.get("approximations", []) + resp.metadata.get("approximations", [])))
        missing = sorted(set(last_amp_meta.get("missing_channels", []) + resp.metadata.get("missing_channels", [])))

        meta: dict[str, Any] = {
            "data_category": resp.metadata.get("data_category", last_amp_meta.get("data_category", "synthetic")),
            "parameter_source": resp.metadata.get("parameter_source", last_amp_meta.get("parameter_source", "synthetic")),
            "reference": f"{last_amp_meta.get('reference', '')}; {resp.metadata.get('reference', '')}".strip("; "),
            "approximations": approx,
            "missing_channels": missing,
            "max_projection_residual": max_proj_res,
            "max_dd_weight_outside_manifold": max_dd_out,
            "requested_channels": list(channels),
            "normalization": self.normalization,
        }

        geom_info = {
            "two_theta_deg": self.two_theta_deg,
            "theta_deg": [float(g.theta_deg) for g in geom_list],
            "phi_deg": [float(g.phi_deg) for g in geom_list],
            "couple_l_from_geometry": couple_l_from_geometry,
        }

        return RIXSSpectrum(
            q_rlu=q_eval,
            q_cart=q_cart,
            omega_loss_mev=w_grid,
            intensity=total_intensity,
            omega_in_ev=self.omega_in_ev,
            pol_in=pol_in,
            pol_out=pol_out,
            resolution_fwhm_mev=self.resolution_fwhm_mev,
            geometry_info=geom_info,
            metadata=meta,
        )


def self_absorption_factor(
    mu_in: np.ndarray | float,
    mu_out: np.ndarray | float,
    geometry: RIXSGeometry,
) -> np.ndarray | float:
    """Compute thick-sample soft X-ray self-absorption factor:
        SA = 1 / [1 + (mu_out / mu_in) * (sin(theta_in) / sin(theta_out))]
    using positive sin(theta_in) and sin(two_theta - theta_in).
    """
    sin_in = max(float(np.sin(np.deg2rad(geometry.theta_deg))), 1e-4)
    sin_out = max(float(np.sin(np.deg2rad(geometry.two_theta_deg - geometry.theta_deg))), 1e-4)
    ratio = np.asarray(mu_out, dtype=np.float64) / np.maximum(np.asarray(mu_in, dtype=np.float64), 1e-12)
    factor = 1.0 / (1.0 + ratio * (sin_in / sin_out))
    return float(factor) if np.ndim(mu_in) == 0 and np.ndim(mu_out) == 0 else factor


def apply_instrument_response_2d(
    eloss_ev: np.ndarray | Sequence[float],
    intensity_2d: np.ndarray,
    resolution_fwhm_mev: float = 40.0,
    kernel: str = "gaussian",
    detector_efficiency: np.ndarray | float | None = None,
    self_absorption_weights: np.ndarray | None = None,
    normalization: str = "none",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply area-preserving instrumental broadening, self-absorption, and detector weighting.

    Separates intrinsic/core-hole broadening (contained in `intensity_2d`) from instrumental
    spectrometer resolution (`resolution_fwhm_mev`), returning `(convolved_2d, metadata)`.
    """
    el_arr = np.asarray(eloss_ev, dtype=np.float64)
    spec = np.maximum(np.asarray(intensity_2d, dtype=np.float64), 0.0)
    if spec.ndim != 2 or spec.shape[1] != el_arr.shape[0]:
        raise ValueError(f"intensity_2d shape {spec.shape} incompatible with eloss_ev length {len(el_arr)}")

    if self_absorption_weights is not None:
        sa = np.asarray(self_absorption_weights, dtype=np.float64)
        spec = spec * sa
    if detector_efficiency is not None:
        spec = spec * np.asarray(detector_efficiency, dtype=np.float64)

    out = np.zeros_like(spec)
    w_mev = el_arr * 1000.0
    for i in range(spec.shape[0]):
        conv_i = convolve_resolution(w_mev, spec[i], resolution_fwhm_mev, kernel)
        if len(conv_i) != len(w_mev):
            w_up = np.linspace(w_mev[0], w_mev[-1], len(conv_i))
            conv_i = np.interp(w_mev, w_up, conv_i)
        out[i] = np.maximum(conv_i, 0.0)

    if normalization == "max":
        mx = float(np.max(out))
        if mx > 0:
            out = out / mx
    elif normalization == "area":
        area = float(np.sum(trapezoid(out, el_arr, axis=1)))
        if area > 0:
            out = out / area
    elif normalization not in ("none", "absolute"):
        raise ValueError(f"Unsupported normalization '{normalization}'")

    meta = {
        "instrument_resolution_fwhm_mev": float(resolution_fwhm_mev),
        "instrument_kernel": str(kernel),
        "self_absorption_applied": bool(self_absorption_weights is not None),
        "detector_efficiency_applied": bool(detector_efficiency is not None),
        "normalization": str(normalization),
    }
    return out, meta
