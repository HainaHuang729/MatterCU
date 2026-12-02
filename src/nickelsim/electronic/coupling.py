"""Pressure-, strain-, and geometry-coupled structure-to-exchange workflows."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from scipy.optimize import brentq

from nickelsim.constants import validate_data_category
from nickelsim.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from nickelsim.structure.crystal import Material


@dataclass(frozen=True)
class BirchMurnaghanEOS:
    """3rd-order Birch-Murnaghan isothermal equation of state P(V).

    All volumes in Angstrom^3 per unit cell and moduli/pressures in GPa.
    """

    v0_ang3: float
    b0_gpa: float
    b0_prime: float = 4.0

    def __post_init__(self) -> None:
        if float(self.v0_ang3) <= 0.0 or float(self.b0_gpa) <= 0.0:
            raise ValueError("BirchMurnaghanEOS requires positive v0_ang3 and b0_gpa.")

    def pressure_gpa(self, volume_ang3: float) -> float:
        """Compute hydrostatic pressure P(V) in GPa."""
        v = float(volume_ang3)
        if v <= 0.0:
            raise ValueError(f"Volume must be positive, got {v}")
        eta = float(self.v0_ang3) / v
        x = eta ** (1.0 / 3.0)
        x7 = x ** 7
        x5 = x ** 5
        x2 = x ** 2
        return 1.5 * float(self.b0_gpa) * (x7 - x5) * (1.0 + 0.75 * (float(self.b0_prime) - 4.0) * (x2 - 1.0))

    def volume_at_pressure(self, pressure_gpa: float, v_min_frac: float = 0.4, v_max_frac: float = 1.4) -> float:
        """Invert P(V) = pressure_gpa via Brent root finding."""
        p_target = float(pressure_gpa)
        v_lo = v_min_frac * float(self.v0_ang3)
        v_hi = v_max_frac * float(self.v0_ang3)
        if abs(p_target) < 1e-14:
            return float(self.v0_ang3)
        return float(brentq(lambda v: self.pressure_gpa(v) - p_target, v_lo, v_hi, xtol=1e-12, rtol=1e-12))

    def deform_material_hydrostatic(
        self,
        material: Material,
        pressure_gpa: float,
        anisotropy_ratios: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> Material:
        """Deform unit cell to match EOS volume V(P) with linear compressibility ratios (r_a, r_b, r_c)."""
        v_target = self.volume_at_pressure(pressure_gpa)
        v_rel = v_target / float(material.volume)
        r = np.asarray(anisotropy_ratios, dtype=np.float64)
        if np.any(r <= 0.0):
            raise ValueError("anisotropy_ratios must all be strictly positive.")
        # Solve prod_i (1 - r_i * t) = v_rel for scalar t in [-0.5, 0.5]
        if np.allclose(r, r[0]):
            scales = np.full(3, v_rel ** (1.0 / 3.0), dtype=np.float64)
        else:
            t_max = min(0.95 / float(np.max(r)), 0.5)
            t = float(brentq(lambda tau: float(np.prod(1.0 - r * tau)) - v_rel, -0.5, t_max, xtol=1e-12))
            scales = 1.0 - r * t

        strains = scales - 1.0
        deformed = material.apply_strain(strains)
        deformed.metadata["pressure_gpa"] = float(pressure_gpa)
        deformed.metadata["eos_volume_ang3"] = float(v_target)
        deformed.metadata["anisotropy_ratios"] = tuple(float(x) for x in r)
        return deformed


def apply_epitaxial_biaxial_strain(
    material: Material,
    inplane_strain: float,
    poisson_ratio: float,
) -> Material:
    """Apply biaxial in-plane strain (exx = eyy = eps) with elastic Poisson c-axis relaxation.

    Uses plane-stress isotropic elasticity:
        ezz = -(2 * nu / (1 - nu)) * eps.
    """
    nu = float(poisson_ratio)
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"poisson_ratio must lie in [0, 0.5), got {nu}")
    eps = float(inplane_strain)
    ezz = -(2.0 * nu / (1.0 - nu)) * eps
    deformed = material.apply_strain((eps, eps, ezz))
    deformed.metadata["inplane_strain"] = eps
    deformed.metadata["outplane_strain"] = ezz
    deformed.metadata["poisson_ratio"] = nu
    return deformed


def bond_geometry_with_bridging_oxygen(
    material: Material,
    bond: ExchangeBond,
    bridging_species: str = "O",
    max_mo_dist: float = 2.6,
) -> dict[str, Any]:
    """Compute exact M-M distance, bridging M-O lengths, and M-O-M bond angle [deg] from `Material`."""
    mag_sites = material.magnetic_sites
    r_a = mag_sites[bond.sub_a].frac_coords @ material.lattice
    r_b = (mag_sites[bond.sub_b].frac_coords + np.asarray(bond.dR, dtype=np.float64)) @ material.lattice
    d_mm = float(np.linalg.norm(r_b - r_a))
    midpoint = 0.5 * (r_a + r_b)

    best_o: dict[str, Any] | None = None
    best_sum_dist = np.inf
    o_sites = [s for s in material.sites if s.species == bridging_species]
    shifts = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.float64)
    shift_cart = shifts @ material.lattice

    for o_site in o_sites:
        o_base = o_site.frac_coords @ material.lattice
        o_imgs = o_base[None, :] + shift_cart
        da = np.linalg.norm(o_imgs - r_a[None, :], axis=1)
        db = np.linalg.norm(o_imgs - r_b[None, :], axis=1)
        mask = (da <= float(max_mo_dist)) & (db <= float(max_mo_dist)) & (da > 1e-6) & (db > 1e-6)
        for idx in np.where(mask)[0]:
            total_d = float(da[idx] + db[idx])
            if total_d < best_sum_dist:
                best_sum_dist = total_d
                v_oa = r_a - o_imgs[idx]
                v_ob = r_b - o_imgs[idx]
                cos_th = float(np.dot(v_oa, v_ob) / (np.linalg.norm(v_oa) * np.linalg.norm(v_ob)))
                cos_th = float(np.clip(cos_th, -1.0, 1.0))
                angle_deg = float(np.rad2deg(np.arccos(cos_th)))
                best_o = {
                    "d_mm_ang": d_mm,
                    "d_mo_a_ang": float(da[idx]),
                    "d_mo_b_ang": float(db[idx]),
                    "angle_deg": angle_deg,
                    "bridging_label": o_site.label,
                    "midpoint_dist_ang": float(np.linalg.norm(o_imgs[idx] - midpoint)),
                }

    if best_o is None:
        return {
            "d_mm_ang": d_mm,
            "d_mo_a_ang": None,
            "d_mo_b_ang": None,
            "angle_deg": 180.0,
            "bridging_label": None,
            "midpoint_dist_ang": None,
        }
    return best_o


@dataclass
class AbInitioCouplingTable:
    """Tabulated DFT/TB2J Hamiltonians at discrete pressure/strain points with piecewise interpolation."""

    parameter_name: str
    control_values: np.ndarray
    materials: list[Material]
    hamiltonians: list[SpinHamiltonian]
    reference: str = "Ab-initio pressure/strain parameter table"

    def __post_init__(self) -> None:
        vals = np.asarray(self.control_values, dtype=np.float64)
        if vals.ndim != 1 or len(vals) < 2:
            raise ValueError("AbInitioCouplingTable requires at least 2 sorted or distinct control points.")
        if len(self.materials) != len(vals) or len(self.hamiltonians) != len(vals):
            raise ValueError("control_values, materials, and hamiltonians must have identical length.")
        order = np.argsort(vals)
        self.control_values = vals[order]
        self.materials = [self.materials[i] for i in order]
        self.hamiltonians = [self.hamiltonians[i] for i in order]

        ref_keys = self._bond_keys(self.hamiltonians[0])
        for h in self.hamiltonians[1:]:
            if self._bond_keys(h) != ref_keys:
                raise ValueError("All Hamiltonians in AbInitioCouplingTable must share identical bond topology.")

    @staticmethod
    def _bond_keys(ham: SpinHamiltonian) -> list[tuple[int, int, tuple[int, int, int]]]:
        return [(b.sub_a, b.sub_b, b.dR) for b in ham.bonds]

    def hamiltonian_at(self, val: float, allow_extrapolation: bool = False) -> SpinHamiltonian:
        """Linearly interpolate exchange matrices, anisotropy, and lattice at `val`."""
        x = float(val)
        xs = self.control_values
        if not allow_extrapolation and (x < xs[0] - 1e-12 or x > xs[-1] + 1e-12):
            raise ValueError(
                f"{self.parameter_name}={x} is outside tabulated ab-initio range [{xs[0]}, {xs[-1]}]. "
                "Pass `allow_extrapolation=True` only for exploratory extrapolation."
            )
        xc = float(np.clip(x, xs[0], xs[-1])) if not allow_extrapolation else x
        if x <= xs[0]:
            idx = 0
        elif x >= xs[-1]:
            idx = len(xs) - 2
        else:
            idx = int(np.searchsorted(xs, xc, side="right") - 1)

        t = (x - xs[idx]) / (xs[idx + 1] - xs[idx])
        m0, m1 = self.materials[idx], self.materials[idx + 1]
        h0, h1 = self.hamiltonians[idx], self.hamiltonians[idx + 1]

        interp_lattice = (1.0 - t) * m0.lattice + t * m1.lattice
        interp_sites = []
        for s0, s1 in zip(m0.sites, m1.sites):
            from nickelsim.structure.crystal import Site

            fc = (1.0 - t) * s0.frac_coords + t * s1.frac_coords
            interp_sites.append(
                Site(
                    species=s0.species,
                    frac_coords=fc,
                    spin=s0.spin,
                    g_factor=s0.g_factor,
                    magnetic=s0.magnetic,
                    label=s0.label,
                    ion_type=s0.ion_type,
                )
            )
        interp_mat = Material(
            lattice=interp_lattice,
            sites=interp_sites,
            name=m0.name,
            metadata={
                "data_category": "dft_computed",
                "parameter_source": "ab_initio",
                self.parameter_name: float(x),
                "reference": self.reference,
            },
        )
        interp_bonds = [
            ExchangeBond(
                sub_a=b0.sub_a,
                sub_b=b0.sub_b,
                dR=b0.dR,
                matrix=(1.0 - t) * b0.matrix + t * b1.matrix,
                label=b0.label,
            )
            for b0, b1 in zip(h0.bonds, h1.bonds)
        ]
        interp_ani = (1.0 - t) * h0.anisotropy + t * h1.anisotropy
        interp_field = (1.0 - t) * h0.magnetic_field + t * h1.magnetic_field
        out = SpinHamiltonian(
            material=interp_mat,
            bonds=interp_bonds,
            anisotropy=interp_ani,
            magnetic_field=interp_field,
            data_category="dft_computed",
            reference=self.reference,
            model_notes=(
                f"Piecewise linear interpolation over ab-initio `{self.parameter_name}` table "
                f"within [{xs[0]}, {xs[-1]}]."
            ),
        )
        out.metadata["parameter_source"] = "ab_initio"
        return out


@dataclass
class HarrisonSuperexchangeModel:
    """Explicitly parameterized Harrison / Goodenough-Kanamori bond scaling model.

    J(d, theta) = J_ref * (d_ref / d)^n * (cos(theta) / cos(theta_ref))^2  (if `use_angle_cos2`).
    Marked `unverified_prediction` by default unless calibrated directly from ab-initio points.
    """

    material_ref: Material
    base_hamiltonian: SpinHamiltonian
    exponent_n: float | dict[str, float] = 10.0
    use_angle_cos2: bool = True
    bridging_species: str = "O"
    max_mo_dist: float = 2.6
    data_category: str = "unverified_prediction"
    reference: str = "Harrison / Goodenough-Kanamori bond scaling"
    _ref_geom: list[dict[str, Any]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        validate_data_category(self.data_category)
        self._ref_geom = [
            bond_geometry_with_bridging_oxygen(
                self.material_ref,
                bond,
                bridging_species=self.bridging_species,
                max_mo_dist=self.max_mo_dist,
            )
            for bond in self.base_hamiltonian.bonds
        ]

    def _exponent_for_label(self, label: str) -> float:
        if isinstance(self.exponent_n, dict):
            return float(self.exponent_n.get(label, self.exponent_n.get("default", 10.0)))
        return float(self.exponent_n)

    def build_hamiltonian(self, deformed_material: Material) -> SpinHamiltonian:
        """Scale bond exchange matrices onto `deformed_material` with explicit provenance."""
        scaled_bonds: list[ExchangeBond] = []
        for bond, g_ref in zip(self.base_hamiltonian.bonds, self._ref_geom):
            g_cur = bond_geometry_with_bridging_oxygen(
                deformed_material,
                bond,
                bridging_species=self.bridging_species,
                max_mo_dist=self.max_mo_dist,
            )
            # Use M-O path length if available, else M-M separation
            if g_ref["d_mo_a_ang"] is not None and g_cur["d_mo_a_ang"] is not None:
                d_ref = 0.5 * (g_ref["d_mo_a_ang"] + g_ref["d_mo_b_ang"])
                d_cur = 0.5 * (g_cur["d_mo_a_ang"] + g_cur["d_mo_b_ang"])
            else:
                d_ref = g_ref["d_mm_ang"]
                d_cur = g_cur["d_mm_ang"]

            n_exp = self._exponent_for_label(bond.label)
            factor = (d_ref / d_cur) ** n_exp
            if self.use_angle_cos2:
                c_ref = max(abs(np.cos(np.deg2rad(g_ref["angle_deg"]))), 0.1)
                c_cur = max(abs(np.cos(np.deg2rad(g_cur["angle_deg"]))), 0.1)
                factor *= (c_cur / c_ref) ** 2

            scaled_bonds.append(
                ExchangeBond(
                    sub_a=bond.sub_a,
                    sub_b=bond.sub_b,
                    dR=bond.dR,
                    matrix=factor * bond.matrix,
                    label=bond.label,
                )
            )

        return SpinHamiltonian(
            material=deformed_material,
            bonds=scaled_bonds,
            anisotropy=self.base_hamiltonian.anisotropy,
            magnetic_field=self.base_hamiltonian.magnetic_field,
            data_category=self.data_category,
            reference=self.reference,
            model_notes=(
                f"Harrison bond scaling (exponent_n={self.exponent_n}, "
                f"use_angle_cos2={self.use_angle_cos2})."
            ),
        )

    @classmethod
    def calibrate_from_ab_initio_table(
        cls,
        table: AbInitioCouplingTable,
        use_angle_cos2: bool = True,
        bridging_species: str = "O",
        max_mo_dist: float = 2.6,
    ) -> HarrisonSuperexchangeModel:
        """Fit per-label or global distance scaling exponent `exponent_n` from an ab-initio table."""
        mat_ref = table.materials[0]
        ham_ref = table.hamiltonians[0]
        geoms_ref = [
            bond_geometry_with_bridging_oxygen(
                mat_ref, b, bridging_species=bridging_species, max_mo_dist=max_mo_dist
            )
            for b in ham_ref.bonds
        ]

        exponents_by_label: dict[str, list[tuple[float, float]]] = {}
        for m_i, h_i in zip(table.materials[1:], table.hamiltonians[1:]):
            for idx, (b_ref, b_i, g_ref) in enumerate(zip(ham_ref.bonds, h_i.bonds, geoms_ref)):
                g_i = bond_geometry_with_bridging_oxygen(
                    m_i, b_i, bridging_species=bridging_species, max_mo_dist=max_mo_dist
                )
                if g_ref["d_mo_a_ang"] is not None and g_i["d_mo_a_ang"] is not None:
                    d_ref = 0.5 * (g_ref["d_mo_a_ang"] + g_ref["d_mo_b_ang"])
                    d_cur = 0.5 * (g_i["d_mo_a_ang"] + g_i["d_mo_b_ang"])
                else:
                    d_ref = g_ref["d_mm_ang"]
                    d_cur = g_i["d_mm_ang"]

                if abs(d_ref - d_cur) < 1e-10:
                    continue
                j_ref_norm = float(np.linalg.norm(b_ref.matrix))
                j_cur_norm = float(np.linalg.norm(b_i.matrix))
                if j_ref_norm < 1e-12 or j_cur_norm < 1e-12:
                    continue

                ang_ratio = 1.0
                if use_angle_cos2:
                    c_ref = max(abs(np.cos(np.deg2rad(g_ref["angle_deg"]))), 0.1)
                    c_cur = max(abs(np.cos(np.deg2rad(g_i["angle_deg"]))), 0.1)
                    ang_ratio = (c_cur / c_ref) ** 2

                x_val = float(np.log(d_ref / d_cur))
                y_val = float(np.log((j_cur_norm / j_ref_norm) / ang_ratio))
                exponents_by_label.setdefault(b_ref.label or f"bond_{idx}", []).append((x_val, y_val))

        fitted: dict[str, float] = {}
        all_xy: list[tuple[float, float]] = []
        for lbl, pairs in exponents_by_label.items():
            all_xy.extend(pairs)
            xs = np.array([p[0] for p in pairs], dtype=np.float64)
            ys = np.array([p[1] for p in pairs], dtype=np.float64)
            denom = float(np.dot(xs, xs))
            if denom > 1e-16:
                fitted[lbl] = float(np.dot(xs, ys) / denom)

        if all_xy:
            xs = np.array([p[0] for p in all_xy], dtype=np.float64)
            ys = np.array([p[1] for p in all_xy], dtype=np.float64)
            fitted["default"] = float(np.dot(xs, ys) / max(float(np.dot(xs, xs)), 1e-16))
        else:
            fitted["default"] = 10.0

        exp_out: float | dict[str, float] = (
            fitted["default"] if len(fitted) <= 2 else fitted
        )
        return cls(
            material_ref=mat_ref,
            base_hamiltonian=ham_ref,
            exponent_n=exp_out,
            use_angle_cos2=use_angle_cos2,
            bridging_species=bridging_species,
            max_mo_dist=max_mo_dist,
            data_category="dft_computed",
            reference=f"Calibrated from {table.reference}",
        )


@dataclass
class PressureStrainWorkflow:
    """Combine EOS/epitaxial mechanics and calibrated/ab-initio exchange into a PhaseDiagram builder."""

    mode: str
    eos: BirchMurnaghanEOS | None = None
    anisotropy_ratios: tuple[float, float, float] = (1.0, 1.0, 1.0)
    poisson_ratio: float = 0.25
    harrison_model: HarrisonSuperexchangeModel | None = None
    ab_initio_table: AbInitioCouplingTable | None = None
    allow_extrapolation: bool = False

    def hamiltonian_builder(self) -> Callable[[float], SpinHamiltonian]:
        """Return `builder(control_value) -> SpinHamiltonian` for `PhaseDiagramEngine`."""
        if self.ab_initio_table is not None:
            table = self.ab_initio_table
            allow_ex = self.allow_extrapolation
            return lambda val: table.hamiltonian_at(val, allow_extrapolation=allow_ex)

        if self.harrison_model is None:
            raise ValueError("Must supply either `ab_initio_table` or `harrison_model`.")
        model = self.harrison_model

        if self.mode == "pressure":
            if self.eos is None:
                raise ValueError("Pressure mode requires `BirchMurnaghanEOS`.")
            eos = self.eos
            ratios = self.anisotropy_ratios

            def _build_p(p_gpa: float) -> SpinHamiltonian:
                mat = eos.deform_material_hydrostatic(
                    model.material_ref, pressure_gpa=float(p_gpa), anisotropy_ratios=ratios
                )
                return model.build_hamiltonian(mat)

            return _build_p

        if self.mode == "strain":
            nu = self.poisson_ratio

            def _build_eps(eps: float) -> SpinHamiltonian:
                mat = apply_epitaxial_biaxial_strain(
                    model.material_ref, inplane_strain=float(eps), poisson_ratio=nu
                )
                return model.build_hamiltonian(mat)

            return _build_eps

        raise ValueError(f"Unknown PressureStrainWorkflow mode '{self.mode}'. Expected 'pressure' or 'strain'.")
