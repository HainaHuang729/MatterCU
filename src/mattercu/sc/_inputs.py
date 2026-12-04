"""Pinned FP1 inputs and the physical scope of each archived parameter."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache
import json
from pathlib import Path

import numpy as np

from mattercu.contracts.hashing import file_hash
from mattercu.sc.dataset import _ARCHIVES, _CIFS, _bundled_path, pilot_condition_dataset

RESULTS = "benchmarks/results/"
S2 = RESULTS + "abinitio_s2_closure_summary.json"
SR = RESULTS + "abinitio_srcuo2_phy_summary.json"
ND = RESULTS + "abinitio_ndnio2_chpc_summary.json"
LA = RESULTS + "abinitio_la3ni2o7_phy_summary.json"
NI2O11 = RESULTS + "issue6_m1_ni2o11_edrixs_reproduction.json"
HR = "data/electronic/ndnio2_wannier90_hr.dat"
TB2J = "data/electronic/ndnio2_tb2j_exchange.out"
NO_WANNIER = "no bundled QE/Wannier90 Hamiltonian for this condition in FP1 pilot (deferred to FP2 live HPC)"
S4 = "benchmarks/run_s4_microscopic_benchmark.py (s4_microscopic_rixs_benchmark.json)"
S8 = "mattercu/discovery/cross_material.py and mattercu/discovery/_native.py"

# Only these condition coordinates have a declared archive or model transfer.
_MODEL_BY_CONDITION = {
    "la2cuo4_parent_0gpa": "lco",
    "lsco_opt_x015_0gpa": "lco",
    "srcuo2_parent_0gpa": "sr",
    "srcuo2_virtual_strain_m1pct": "strain",
    "slco_x010_0gpa": "slco",
    "ndnio2_parent_0gpa": "nd",
    "nd08sr02nio2_film_0gpa": "nd",
    "la3ni2o7_amam_0gpa": "bilayer",
    "la3ni2o7_fmmm_i4mmm_20gpa": "bilayer",
    "alpha_fe2o3_control_0gpa": "fe",
}
_PROXY = {
    "lsco_opt_x015_0gpa": "Undoped La2CuO4 parent model proxy for nominal x=0.15.",
    "slco_x010_0gpa": "Ordered Sr3LaCu4O8 x=0.25 proxy for nominal x=0.10.",
    "nd08sr02nio2_film_0gpa": "Undoped NdNiO2 parent-cell proxy for x=0.20 film on STO.",
    "la3ni2o7_amam_0gpa": "Unrelaxed I4/mmm reference-cell proxy for ambient Amam.",
    "la3ni2o7_fmmm_i4mmm_20gpa": "Unrelaxed I4/mmm reference cell, without a 20 GPa relaxation.",
    "srcuo2_virtual_strain_m1pct": "Parent SrCuO2 with imposed biaxial strain and fixed c.",
}


@lru_cache(maxsize=1)
def _pilot():
    return {r.condition_id: r for r in pilot_condition_dataset()}


_CIF_REFS = {f"cif_{stem.lower()}": f"data/structures/{stem}.cif" for stem in _CIFS}


def cif_path(ref):
    return _CIF_REFS.get(ref, ref)


def model_key(row):
    reference = _pilot().get(row.condition_id)
    fields = (
        "parent_compound",
        "formula",
        "actual_phase",
        "n_layers",
        "material_family",
        "pressure_gpa",
        "epitaxial_strain_pct",
        "doping_level",
        "doping_type",
        "oxygen_content",
        "sample_form",
        "sample_treatment",
        "magnetic_or_structural_phase",
    )
    if (
        reference
        and cif_path(row.structure_ref) == reference.structure_ref
        and all(getattr(reference, f) == getattr(row, f) for f in fields)
    ):
        return _MODEL_BY_CONDITION.get(row.condition_id)
    return None


def proxy_note(row):
    return _PROXY.get(row.condition_id, "") if model_key(row) else ""


@dataclass(frozen=True)
class Estimate:
    value: float | None
    method: str
    model: str
    source: str
    numerical: str | None = None
    parameter: str | None = None
    physical: str | None = None
    origin: str = "computed_live"
    status: str = "applicable"
    reason: str | None = None


def missing(reason, status="missing_upstream", source="FP1 pilot input inventory"):
    return Estimate(
        None, "Applicability and input audit", "FP1 catalog", source, status=status, reason=reason
    )


def group(values, method, model, source, **metadata):
    result = {}
    for uid, value in values.items():
        if value is None or not np.isfinite(value):
            result[uid] = missing(f"no finite {uid} from {method}", source=source)
        else:
            result[uid] = Estimate(float(value), method, model, source, **metadata)
    return result


class Inputs:
    """Resolve, verify and parse each bundled source on first use, independently per factory."""

    def __init__(self, root: Path | None):
        self.root = root
        self._paths = {}
        self._reports = {}
        self._cells = {}

    def path(self, relative):
        if relative not in self._paths:
            path = _bundled_path(relative, self.root)
            digest = file_hash(path)
            expected = _ARCHIVES.get(relative)
            if relative == NI2O11:
                expected = "2eb8571e586059fc3152f546fb880a0672d14b328e2fb85040794e24daf1cadc"
            if relative.startswith("data/structures/"):
                expected = _CIFS.get(Path(relative).stem)
            if expected is not None and digest != expected:
                raise ValueError(f"SHA-256 mismatch for {relative}")
            self._paths[relative] = path, digest
        return self._paths[relative][0]

    def source(self, *names):
        return ", ".join(f"{name} [sha256={self.digest(name)}]" for name in names)

    def digest(self, name):
        self.path(name)
        return self._paths[name][1]

    def report(self, name):
        if name not in self._reports:
            self._reports[name] = json.loads(self.path(name).read_text(encoding="utf-8"))
        return self._reports[name]

    def cif(self, ref):
        from copy import deepcopy
        from mattercu.structure.crystal import Material

        name = cif_path(ref)
        if name not in self._cells:
            self._cells[name] = Material.from_cif(self.path(name))
        return deepcopy(self._cells[name])

    @cached_property
    def wannier(self):
        from mattercu.electronic.wannier90 import parse_wannier90_hr

        ham = parse_wannier90_hr(self.path(HR))
        if ham.check_hermiticity() > 1e-6:
            raise ValueError("NdNiO2 H(R) violates the 1e-6 eV Hermiticity tolerance")
        return ham

    @cached_property
    def tb2j(self):
        from mattercu.electronic.tb2j import parse_tb2j_exchange

        return parse_tb2j_exchange(self.path(TB2J))


def wannier_diagonal(ham):
    labels = ham.orbital_labels
    i = labels.index("dx2-y2")
    onsite = ham.onsite_matrix().diagonal().real
    t1 = np.mean([ham.hopping(r)[i, i].real for r in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))])
    return float(t1), dict(zip(labels, onsite[i] - onsite))


def electronic(row, inputs):
    key = model_key(row)
    method = "Archived Wannier electron hoppings and onsite splittings"
    model = "Wannier90 d manifold"
    archived = dict(origin="reused_archived", parameter="Wannier gauge and downfolding window.")
    if key == "nd":
        ham = inputs.wannier
        t1, cf = wannier_diagonal(ham)
        i = ham.orbital_labels.index("dx2-y2")
        t2 = np.mean([ham.hopping((x, y, 0))[i, i].real for x in (-1, 1) for y in (-1, 1)])
        result = group(
            dict(elec_t1_ev=t1, elec_t2_ev=t2, elec_delta_eg_ev=cf["dz2"]),
            method,
            model,
            inputs.source(HR) + ". Independent Botana–Norman five-band benchmark.",
            **archived,
        )
        # All nine R vectors have Rz=0. This grid includes Gamma, X and M.
        k = np.indices((32, 32, 1)).reshape(3, -1).T / [32, 32, 1]
        result.update(
            group(
                {"elec_d_bandwidth_ev": np.ptp(ham.band_energies(k))},
                "Bloch eigenspectrum on 32x32x1 full-zone mesh",
                model,
                inputs.source(HR),
                numerical="Two-dimensional five-band model with no Rz hoppings.",
            )
        )
        result["elec_u_lr_hp_ev"] = missing(
            "CHPC U=5 eV was an assumed magnetic input. No Nd hp.x result.", source=ND
        )
        return result
    if key not in ("sr", "strain", "slco", "bilayer"):
        return {}
    if key == "slco":
        archive = inputs.report(S2)["slco_x025"]
        bands = archive["wannier_20wf"]
        values = dict(elec_delta_eg_ev=bands["cf_hole_diag_ev"][0], elec_t1_ev=bands["t_dd_nn_diag_ev"][3])
        u, source = archive["hp_x"]["u_cu3d_ev"], S2
    elif key == "bilayer":
        archive = inputs.report(LA)
        bands = archive["wannier_10wf"]
        # The catalog follows the active dx2-y2 orbital here. The dz2 hopping used for J_perp is distinct.
        values = dict(
            elec_delta_eg_ev=bands["cf_hole_diag_ev"][0],
            elec_t1_ev=bands["t_parallel_dx2y2_ev"],
            elec_t_perp_ev=bands["t_perp_diag_ev"][3],
        )
        u, source = archive["hp_x"]["u_ev"], LA
    else:
        archive = inputs.report(SR)
        stretch = 1 + row.epitaxial_strain_pct / 100
        values = {"elec_delta_eg_ev": archive["wannier_5wf"]["cf_hole_diag_ev"][0] / stretch**5}
        u, source = archive["hp_x"]["u_ev"], SR
        if key == "strain":
            method += ", ionic CF scaled as r^-5 (S8)"
            archived["origin"] = "computed_live"
    source = inputs.source(source)
    result = group(values, method, model, source, **archived)
    result.update(
        group(
            {"elec_u_lr_hp_ev": u},
            "Read hp.x static 3d response",
            "QE DFPT Hubbard U",
            source,
            origin="reused_archived",
            parameter="Reference-cell projector and q mesh.",
        )
    )
    return result


def exchange(row, inputs):
    key = model_key(row)
    params = {"origin": "reused_archived"}
    if key == "nd":
        from mattercu.electronic.tb2j import tb2j_to_mattercu_matrix

        data = inputs.tb2j
        shells = {1: [], 2: []}
        for b in data.bonds:
            x, y, z = b.dR
            if not z and x * x + y * y in shells:
                shells[x * x + y * y].append(
                    tb2j_to_mattercu_matrix(b, 0.5, 0.5, data.spin_convention, data.summation_convention)[
                        0, 0
                    ]
                )
        values = {f"mag_j{n}_mev": np.mean(v) for n, v in shells.items() if v}
        source = inputs.source(TB2J)
        method = "Directed TB2J shell mean, J=-2 J_iso/S², S=1/2"
        params[
            "physical"
        ] = "Independent square-plane benchmark. The separate CHPC C-AFM reference is metastable."
    elif key in ("sr", "strain"):
        sr = inputs.report(S2)["srcuo2"]
        if not (sr["afm_u10p2581"]["converged"] and sr["fm_u10p2581"]["converged"]):
            return {"mag_j1_mev": missing("Unconverged S2 FM or AFM energy mapping.", "unconverged", S2)}
        stretch = 1 + row.epitaxial_strain_pct / 100
        values = {"mag_j1_mev": sr["j1_u10p2581_mev"] / stretch**10}
        source, method = inputs.source(S2), "S2 FM–AFM energy mapping at hp.x U"
        if key == "strain":
            source += ", " + S8
            method += ", Harrison J(r)/J0=(r0/r)^10"
            params["origin"] = "computed_live"
    elif key in ("slco", "bilayer"):
        up = electronic(row, inputs)
        u, t = up["elec_u_lr_hp_ev"].value, up["elec_t1_ev"].value
        if u is None or u <= 0 or t is None:
            return {"mag_j1_mev": missing("4t²/U requires a resolved hopping and positive hp.x U")}
        values = {"mag_j1_mev": 4000 * t * t / u}
        source = up["elec_t1_ev"].source + ", " + S8
        if key == "bilayer":
            tz = inputs.report(LA)["wannier_10wf"]["t_perp_diag_ev"][0]
            values["mag_j_perp_mev"] = 4000 * tz * tz / u
        method = "Single-band 4t²/U estimate, dx2-y2 in plane and dz2 across bilayer"
        params.update(
            origin="computed_live", physical="Strong-coupling model. Magnetic order at hp.x U is unverified."
        )
    elif key == "lco":
        from mattercu.hamiltonian.spin import SpinHamiltonian

        ham = SpinHamiltonian.la2cuo4_coldea2001("295K")
        values = {
            f"mag_j{n}_mev": np.mean([b.matrix[0, 0] for b in ham.bonds if b.label == f"J{n}"])
            for n in (1, 2)
        }
        source = "mattercu/hamiltonian/spin.py la2cuo4_coldea2001(295K), Coldea PRL 86, 5377 (2001)"
        method = "295 K effective bilinear INS parameterization"
    elif key == "fe":
        values = {"mag_j1_mev": 8.0}
        method, source = "Four-Fe corundum screening exchange model", S8
        params["parameter"] = "S8 assumes J1=8 meV and S=5/2."
    else:
        return {}
    return group(values, method, "Heisenberg exchange", source, **params)


def phonon(row, inputs):
    key = model_key(row)
    if key == "sr":
        material, block, translations = "srcuo2", "gamma_dfpt_phonons", 3
    elif key == "bilayer" and row.pressure_gpa == 0:
        material, block, translations = "la3ni2o7", "gamma_c_axis_fd_phonons", 1
    else:
        return {}
    from mattercu.discovery.stability import assess_phonon_stability

    archive = inputs.report(S2)
    audit = assess_phonon_stability(
        archive[material][block], n_acoustic=translations, data_category=archive["data_category"]
    )
    if audit.min_optical_phonon_cm1 is None:
        return {
            "lat_gamma_min_optical_cm1": missing("no assigned optical modes in the S2 subspace", source=S2)
        }
    return group(
        {"lat_gamma_min_optical_cm1": audit.min_optical_phonon_cm1},
        "Verified signed optical minimum in " + block,
        "Gamma phonons",
        inputs.source(S2),
        origin="reused_archived",
        numerical=f"{translations} translational mode(s) removed.",
        physical="Gamma only. Bilayer displacements are projected onto c in the archived reference cell.",
    )
