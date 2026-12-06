"""Nested SECNO forward models. Energies are eV locally and meV in the spin problem."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import trapezoid

from mattercu.contracts.geometry import RIXSGeometry
from mattercu.contracts.mpf import NestedPhysicsLevelSpec
from mattercu.electronic.abinitio_params import get_atomic_edge_reference
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.rixs.secno_closure import (
    _compute_abinitio_orbital_self_energy,
    _hoppings,
    _spin_flip_weight,
    _spin_waves,
    _square,
    _strong_coupling,
    compute_dynamical_magnetic_rixs,
)
from .dataset import OP_ARCHIVE, PARENT_ARCHIVE, data_location

BOUNDS = {
    "t1_ev": (-0.52, -0.23),
    "t2_ev": (0.025, 0.15),
    "u_eff_ev": (3.0, 7.0),
    "gamma_over_w0": (0.15, 1.3),
    "delta_ct_ev": (2.8, 6.0),
    "v_pd_scale": (0.65, 1.35),
    "v_dr_scale": (0.35, 1.65),
    "cf_scale": (0.55, 1.40),
    "sigma_dz2_shift_ev": (-0.75, 0.75),
    "sigma_dx2y2_shift_ev": (-0.75, 0.75),
    "zc_scale": (0.8, 1.3),
}
CHANNELS = ("xas_l3", "high_energy_rixs", "dispersion_fig3e", "waterfall_fig2c")
# Fixed design scales for independent Gaussian feature errors. No detector noise model is supplied.
FEATURE_SIGMA = {
    "zb_pole_mev": 12.0,
    "diagonal_pole_mev": 12.0,
    "gamma_mev": 12.5,
    "j1_mev": 8.0,
    "j2_mev": 5.0,
    "j_ring_mev": 8.0,
    "u_over_abs_t1": 1.0,
    "dd_peak_ev": 0.12,
    "sub1ev_re_weight_frac": 0.04,
    "dd_weight_frac": 0.06,
    "ct_onset_ev": 0.2,
    "xas_centroid_ev": 0.15,
    "xas_satellite_to_main_ratio": 0.06,
    "xas_pre_edge_weight": 0.03,
    "xas_l3_l2_ratio": 0.15,
    "rare_earth_weight": 0.005,
}
PROBE_FEATURES = {
    "xas_l3": ("xas_centroid_ev", "xas_satellite_to_main_ratio", "xas_pre_edge_weight", "xas_l3_l2_ratio"),
    "high_energy_rixs": ("dd_peak_ev", "sub1ev_re_weight_frac", "dd_weight_frac", "ct_onset_ev"),
    "dispersion_fig3e": ("zb_pole_mev", "diagonal_pole_mev"),
    "waterfall_fig2c": ("gamma_mev",),
}


def default_nested_hierarchy():
    derived = (
        ("j1_mev", "w0_h0_0p5_mev", "dd_peak_ev"),
        ("j1_mev", "j2_mev", "j_ring_mev", "zb_pole_mev", "dd_peak_ev"),
        ("j1_mev", "j2_mev", "dd_peak_ev", "xas_centroid_ev", "rare_earth_weight"),
    )
    names = (
        "Archived DFT",
        "One-band Hubbard and harmonic ring exchange",
        "Local Ni 3d, O 2p and R 5d baths",
        "Orbital self-energy and dynamical magnetic response",
    )
    scopes = (
        "Archived in-plane TB2J shells and a frozen local Wannier spectrum.",
        "Fourth-order harmonic exchange; U/|t1| is also a single-band correlation proxy.",
        "Two oxygen quadrature nodes and one rare-earth node per orbital; one-hole KH response.",
        "Static orbital shifts plus a causal single-pole self-energy and a resolution-convolved DHO. Auxiliary poles approximate frequency dependence.",
    )
    levels = []
    for i, n in enumerate((0, 4, 8, 11)):
        free = tuple(BOUNDS)[:n]
        levels.append(
            NestedPhysicsLevelSpec(
                f"H{i}",
                names[i],
                free,
                derived[min(i, 2)],
                ("spin_half", "square_neel"),
                {k: BOUNDS[k] for k in free},
                (1.0, 2.0, 5.0, 9.0)[i],
                1.0,
                ("Tetragonal in-plane paths", "Retarded response and positive thermal spectral weight"),
                scopes[i],
            )
        )
    return tuple(levels)


def peak_position(x, y, low, high):
    """Maximum in a declared energy window with a local quadratic sub-bin estimate."""
    idx = np.flatnonzero((x >= low) & (x <= high))
    i = idx[np.argmax(y[idx])]
    if i in (idx[0], idx[-1]):
        return float(x[i])
    a, b, _ = np.polynomial.polynomial.polyfit(x[i - 1 : i + 2] - x[i], y[i - 1 : i + 2], 2)[::-1]
    return float(x[i] + np.clip(-b / (2 * a), x[i - 1] - x[i], x[i + 1] - x[i])) if a < 0 else float(x[i])


def _area(x, y, lo, hi):
    sel = (x >= lo) & (x <= hi)
    return float(trapezoid(y[sel], x[sel]))


def _xas_window(energy, intensity, edge, low, high):
    # Resample both solver and TEY points on the same relative-energy axis.
    x = np.linspace(low, high, 201)
    y = np.interp(edge + x, energy, intensity)
    return x, np.maximum(y - np.interp(x, x[[0, -1]], y[[0, -1]]), 0.0)


def xas_branching_ratio(energy, intensity, edge):
    integrals = []
    for lo, hi in ((-2.0, 3.0), (15.0, 20.0)):
        x, y = _xas_window(energy, intensity, edge, lo, hi)
        integrals.append(trapezoid(y, x))
    return float(integrals[0] / integrals[1])


def xas_features(energy, intensity, edge):
    x, intensity = _xas_window(energy, intensity, edge, -1.7, 2.5)
    main = _area(x, intensity, -0.55, 0.55)
    norm = _area(x, intensity, -1.5, 2.5)
    return {
        "xas_centroid_ev": edge + _area(x, x * intensity, -1.5, 2.5) / norm,
        "xas_satellite_to_main_ratio": _area(x, intensity, 0.65, 1.65) / main,
        "xas_pre_edge_weight": _area(x, intensity, -1.5, -0.45) / norm,
    }


class _RetardedBath(CuO4BathRIXSModel):
    """Hermitian auxiliary realization of a diagonal retarded self-energy.

    In the initial (unshifted) orbital basis each active orbital receives
    V²[(z-Ep)^-1 + 1/Ep]. Positive residue gives -Im Sigma >= 0, while
    Sigma(0) is exactly the independently specified static orbital counterterm.
    """

    def _build_bath_cluster(self):
        super()._build_bath_cluster()
        size = len(self._H_init)
        pole = self.config.delta_ct_ev
        shifts = np.asarray(self.config.orbital_self_energy_ev)[[0, 3]]
        # One auxiliary doublet per shifted orbital. The signed static part is in the configuration.
        v = np.repeat(shifts, 2)
        orbitals = [0, 1, 6, 7]
        h = np.zeros((size + 4, size + 4), complex)
        h[:size, :size] = self._H_init
        h[orbitals, orbitals] += v**2 / pole
        aux = np.arange(size, size + 4)
        h[aux, aux] = pole
        h[orbitals, aux] = v
        h[aux, orbitals] = v
        self._H_init = h
        self._H_dd, self._V_d_bath, self._H_bath = h[:10, :10], h[:10, 10:], h[10:, 10:]
        self._D_abs = np.pad(self._D_abs, ((0, 0), (0, 0), (0, 4)))
        eig, self.evecs_init = np.linalg.eigh(h)
        self._gs_energy_ev = float(eig[0])
        self.evals_init_ev = eig - eig[0]
        self._D_eig = self.evecs_inter.conj().T @ self._D_abs @ self.evecs_init


class MPFForwardModel:
    """Forward evaluator with independently selectable probes and explicit specimen geometry."""

    def __init__(self, root=None):
        self.root = data_location(root)

        def archive(name):
            return json.loads((self.root / "benchmarks/results" / name).read_text())

        op, parent = archive(OP_ARCHIVE), archive(PARENT_ARCHIVE)
        self.t1, self.t2, _ = _hoppings(op, parent)
        self.edge = get_atomic_edge_reference("Ni_L3")
        self.config = CuO4BathConfig.from_wannier_16wf_ni_o_r(
            op["wannier_5wf"],
            op["wannier_11wf"],
            op["wannier_16wf"],
            n_bath_per_orbital=2,
            n_rare_earth_bath_per_orbital=1,
            gamma_ev=self.edge.core_hole_gamma_ev,
            edge_energy_ev=self.edge.atomic_edge_energy_ev,
        )
        self.shifts = _compute_abinitio_orbital_self_energy(op["wannier_5wf"])
        shells = op["tb2j_32wf_u5_froz_k13"]["shells"]
        self.tb_exchange = tuple(
            min(shells, key=lambda s: abs(s["distance_ang"] - d))["j_ns_mean_mev"]
            for d in (3.86, 3.86 * np.sqrt(2))
        )
        self.levels = {level.level_id: level for level in default_nested_hierarchy()}
        # Per-instance bounded caches avoid retaining study instances or arbitrary parameter grids.
        self._local = lru_cache(maxsize=32)(self._build_local)
        self._spectra = lru_cache(maxsize=96)(self._local_spectra)

    def nominal_params(self, level_id, specimen=None):
        level = self.levels[level_id]
        # Harrison in-plane hopping scaling is a transferred structural prior.
        strain = (3.86 / specimen.lattice_a_ang) ** 3.5 if specimen else 1.0
        values = (
            self.t1 * strain,
            self.t2 * strain,
            4.5,
            0.5,
            self.config.delta_ct_ev,
            1.0,
            1.0,
            1.0,
            float(self.shifts[0]),
            float(self.shifts[3]),
            1.0,
        )
        return dict(zip(level.free_parameter_names, values))

    def parameters(self, level_id, params, specimen):
        nominal = self.nominal_params(level_id, specimen)
        if set(params) - nominal.keys():
            raise ValueError(f"Unexpected or derived coordinates: {sorted(set(params)-nominal.keys())}")
        nominal.update(params)
        for k, v in nominal.items():
            lo, hi = self.levels[level_id].parameter_bounds[k]
            if not lo <= v <= hi:
                raise ValueError(f"{k} outside its declared bounds")
        return nominal

    def exchange(self, level_id, p):
        if level_id == "H0":
            return (*self.tb_exchange, 0.0)
        exchange = _strong_coupling(p["t1_ev"], p["t2_ev"], p["u_eff_ev"])
        return tuple(exchange[k] for k in ("j1_eff_mev", "j2_eff_mev", "j_ring_mev"))

    def poles(self, level_id, p, q):
        """Vectorized eigenvalue of the same two-sublattice square LSWT matrix used in evaluate."""
        j1, j2, _ = self.exchange(level_id, p)
        cx, cy = np.cos(2 * np.pi * np.asarray(q)).T
        a = j1 - j2 * (1 - cx * cy)
        b = j1 * (cx + cy) / 2
        return 2 * p.get("zc_scale", 1.0) * np.sqrt(np.maximum(a * a - b * b, 0.0))

    def _local_key(self, level_id, p):
        return (
            level_id == "H3",
            p.get("delta_ct_ev", self.config.delta_ct_ev),
            p.get("v_pd_scale", 1.0),
            p.get("v_dr_scale", 1.0),
            p.get("cf_scale", 1.0),
            p.get("sigma_dz2_shift_ev", 0.0),
            p.get("sigma_dx2y2_shift_ev", 0.0),
        )

    def _build_local(self, dynamic, delta, vpd, vdr, cf, dz, dx):
        cfg = replace(
            self.config,
            delta_ct_ev=delta,
            v_pd_ev=np.asarray(self.config.v_pd_ev) * vpd,
            v_dr_ev=np.asarray(self.config.v_dr_ev) * vdr,
            bare_cf_hole_ev=np.asarray(self.config.bare_cf_hole_ev) * cf,
            orbital_self_energy_ev=(dz, 0.0, 0.0, dx, 0.0) if dynamic else None,
        )
        return (_RetardedBath if dynamic else CuO4BathRIXSModel)(config=cfg)

    def _local_spectra(self, key, channel, temperature, angle, pol, edge_offset):
        local = self._local(*key)
        incident = 847.8 - edge_offset
        geom = RIXSGeometry(847.8, angle, 118.3)
        eps = geom.polarization_in(pol)
        if channel == "xas_l3":
            edge = local.edge_energy_ev
            axis = edge + np.arange(-100, 251) / 10
            curve = local.compute_xas(axis, eps, temperature)
            normal = local.compute_xas(axis, RIXSGeometry(847.8, angle, 90).polarization_in(pol), temperature)
            features = xas_features(axis, normal, edge)
            features["xas_centroid_ev"] += edge_offset
            features["xas_l3_l2_ratio"] = xas_branching_ratio(axis, curve, edge)
            return dict(
                **features,
                energy_ev=axis + edge_offset,
                spectrum=curve / curve.max(),
                normal_incidence_spectrum=normal / normal.max(),
            )
        axis = np.linspace(0.0, 6.0, 501)
        curve = local.compute_rixs_2d(
            [incident],
            axis,
            eps,
            [geom.polarization_out(k) for k in ("sigma", "pi")],
            intrinsic_fwhm_ev=0.16,
            temperature_k=temperature,
            outgoing_aggregation="sum",
            exclude_gs_manifold_dim=2,
        )[0]
        area = _area(axis, curve, 0.35, 4.0)
        sel = axis >= 2.4
        cumulative = np.cumsum((curve[sel][:-1] + curve[sel][1:]) * np.diff(axis[sel]) / 2)
        return dict(
            loss_ev=axis,
            spectrum=curve / curve.max(),
            dd_peak_ev=peak_position(axis, curve, 1.0, 2.4),
            sub1ev_re_weight_frac=_area(axis, curve, 0.35, 1.0) / area,
            dd_weight_frac=_area(axis, curve, 1.0, 2.4) / area,
            ct_onset_ev=float(np.interp(0.1 * cumulative[-1], cumulative, axis[sel][1:])),
        )

    def features(self, level_id, params, specimen, names, *, edge_offset_ev=0.0):
        p = self.parameters(level_id, params, specimen)
        wanted = set(names)
        j1, j2, ring = self.exchange(level_id, p)
        zb, diagonal = self.poles(level_id, p, [[0.5, 0], [0.25, 0.25]])
        values = {
            "j1_mev": j1,
            "j2_mev": j2,
            "j_ring_mev": ring,
            "zb_pole_mev": zb,
            "w0_h0_0p5_mev": zb,
            "diagonal_pole_mev": diagonal,
            "gamma_mev": zb * p.get("gamma_over_w0", 0.5),
            "u_over_abs_t1": p.get("u_eff_ev", 4.5) / abs(p.get("t1_ev", self.t1)),
        }
        key = self._local_key(level_id, p)
        if "rare_earth_weight" in wanted:
            local = self._local(*key)
            start = local._o_stop
            end = start + 10 * local.config.n_rare_earth_bath_per_orbital
            values["rare_earth_weight"] = np.sum(abs(local.evecs_init[start:end, :2]) ** 2) / 2
        for channel in ("xas_l3", "high_energy_rixs"):
            if wanted.intersection(PROBE_FEATURES[channel]):
                values.update(
                    self._spectra(
                        key,
                        channel,
                        specimen.temperature_k,
                        specimen.scattering_angle_deg,
                        specimen.incident_polarization,
                        float(edge_offset_ev),
                    )
                )
        return np.array([values[n] for n in names], dtype=float)

    def evaluate(
        self,
        level_id,
        params_dict,
        specimen,
        *,
        channels=CHANNELS,
        q_points=None,
        alpha_deg=None,
        loss_ev=None,
        edge_offset_ev=0.0,
    ):
        """Evaluate normalized local spectra and LSWT/DHO paths in structural r.l.u.

        Relative KH intensities share one normalization across the waterfall. For
        unconstrained beam energy zeros the archived atomic reference is retained.
        """
        p = self.parameters(level_id, params_dict, specimen)
        if set(channels) - set(CHANNELS):
            raise ValueError("Unknown MPF channel")
        key = self._local_key(level_id, p)
        result = {}
        for channel in ("xas_l3", "high_energy_rixs"):
            if channel in channels:
                block = self._spectra(
                    key,
                    channel,
                    specimen.temperature_k,
                    specimen.scattering_angle_deg,
                    specimen.incident_polarization,
                    float(edge_offset_ev),
                )
                result[channel] = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in block.items()}
        if not set(channels).intersection(CHANNELS[2:]):
            return result
        q = np.asarray(
            q_points
            if q_points is not None
            else [(h, 0.0) for h in np.linspace(0.05, 0.5, 10)]
            + [(h, h) for h in np.linspace(0.05, 0.325, 12)],
            dtype=float,
        )
        if q.ndim != 2 or q.shape[1] != 2 or not np.all(np.isfinite(q)) or not len(q):
            raise ValueError("Expected nonempty finite (H,K) pairs")
        spin = _spin_waves(_square(*self.exchange(level_id, p)[:2]), np.column_stack([q, np.zeros(len(q))]))
        poles = p.get("zc_scale", 1.0) * spin.energies_mev.mean(axis=1)
        if "dispersion_fig3e" in channels:
            result["dispersion_fig3e"] = {"q_rlu": q.copy(), "pole_mev": poles.copy()}
        if "waterfall_fig2c" in channels:
            # Invert the elastic in-plane momentum at the nominal incident energy when no measured angle is supplied.
            two_theta = specimen.scattering_angle_deg
            qpar = 2 * np.pi * np.linalg.norm(q, axis=1) / specimen.lattice_a_ang
            k = RIXSGeometry(847.8, two_theta, 90.0).k_in_mag
            angles = (
                np.asarray(alpha_deg)
                if alpha_deg is not None
                else two_theta / 2
                + np.rad2deg(np.arcsin(np.clip(qpar / (2 * k * np.sin(np.deg2rad(two_theta / 2))), 0, 1)))
            )
            if angles.shape != (len(q),) or not np.all(np.isfinite(angles)):
                raise ValueError("One finite incidence angle per momentum is required")
            axis = np.asarray(loss_ev if loss_ev is not None else np.linspace(-0.12, 0.55, 269))
            curves, weights = [], []
            local = self._local(*key)
            for (h, kq), pole, intensity, alpha in zip(q, poles, spin.s_trace.sum(axis=1), angles):
                geom = RIXSGeometry(847.8, two_theta, alpha, np.rad2deg(np.arctan2(kq, h)))
                weights_q = _spin_flip_weight(
                    local, geom, 847.8 - edge_offset_ev, specimen.incident_polarization
                )
                dho = compute_dynamical_magnetic_rixs(
                    axis,
                    pole,
                    pole * p.get("gamma_over_w0", 0.5),
                    amplitude=2 * (pole / 1000) * intensity / np.pi,
                    temperature_k=specimen.temperature_k,
                    instrument_fwhm_ev=specimen.instrument_fwhm_mev / 1000,
                    kh_weight=weights_q,
                )
                curves.append(dho["convolved_intensity"])
                weights.append(weights_q)
            spectra = np.asarray(curves)
            result["waterfall_fig2c"] = {
                "q_rlu": q.copy(),
                "loss_ev": axis.copy(),
                "intensity": spectra,
                "spectrum": spectra / max(spectra.max(), np.finfo(float).tiny),
                "kh_weight": np.array(weights),
                "instrument_fwhm_mev": specimen.instrument_fwhm_mev,
            }
        return result
