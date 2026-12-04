"""Compact oxide forward models. Only the undeformed spin topology is cached."""

from functools import lru_cache

import numpy as np

from mattercu.electronic.coupling import HarrisonSuperexchangeModel
from mattercu.hamiltonian.spin import ExchangeBond, SpinHamiltonian
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.spectroscopy.lswt import LSWTSolver, altermagnetic_magnon_chirality
from mattercu.structure import presets
from mattercu.structure.crystal import Material, Site


def hematite_primitive():
    """Complete the CIF's oxygen inversion partners and unfold into the R primitive basis."""
    hex_cell = presets.alpha_fe2o3()
    primitive = np.array([[2, 1, 1], [-1, 1, 1], [-1, -2, 1]]) / 3
    sites = list(hex_cell.sites)
    for site in hex_cell.sites:
        if site.species == "O":
            sites.append(Site("O", -site.frac_coords, magnetic=False, label=site.label + "i"))
    cell = Material(primitive @ hex_cell.lattice, sites, hex_cell.name, hex_cell.metadata)
    inverse = np.linalg.inv(primitive)
    for site in cell.sites:
        site.frac_coords = (site.frac_coords @ inverse) % 1
    return cell


@lru_cache(maxsize=32)
def _reference_exchange(kind, j1, j_perp):
    if kind == "corundum":
        mat = hematite_primitive()
        # Four Fe spins (+--+). Inequivalent same-spin paths give opposite circular branches.
        pairs = [
            (0, 1, (0, 0, 0), j1),
            (2, 3, (1, 1, 1), j1),
            (0, 2, (0, 0, 0), j1 / 2),
            (1, 3, (0, 0, 0), j1 / 2),
        ]
        pairs += [(i, i, (1, -1, 0) if i in (0, 3) else (0, 1, -1), -0.15 * j1) for i in range(4)]
        bonds = [
            ExchangeBond(a, b, dr, val * np.eye(3), "J1" if val == j1 else "secondary")
            for a, b, dr, val in pairs
        ]
        ham = SpinHamiltonian(mat, bonds, anisotropy=np.diag([0, 0, -0.5]))
    else:
        interlayer = ()
        if kind == "bilayer":
            mat = presets.bilayer_square_lattice(magnetic_cell="primitive")
            interlayer = (ExchangeBond(0, 1, (0, 0, 0), j_perp * np.eye(3), "J_perp"),)
        else:
            mat = presets.square_lattice_2d(magnetic_cell="primitive")
        ham = SpinHamiltonian.from_square_planes(mat, j1, interlayer_bonds=interlayer)
    return HarrisonSuperexchangeModel(ham.material, ham, exponent_n=10, use_angle_cos2=False)


def local_cluster(model, basal_stretch, ligand_scale):
    # Ionic CF scales as r^-5 and pd hopping as r^-3.5. The CT offset and
    # Slater multipoles are declared model assumptions for this local cluster.
    cf = (np.asarray(model["cf_ev"]) + 1j * np.asarray(model.get("cf_imag_ev", 0.0))) / basal_stretch**5
    return NiOClusterRIXSModel(
        model_type="nio6_3d8_ct" if model["kind"] == "bilayer" else "nio6_3d9_ct",
        crystal_field_ev=cf,
        v_pd_ev=np.asarray(model["v_pd_ev"]) * ligand_scale / basal_stretch**3.5,
        delta_ct_ev=model["delta_ct_ev"],
        F0_dd_ev=model["u_ev"],
        F0_dp_ev=1.15 * model["u_ev"],
        # Same element-specific L3 conventions as AtomicRIXSModel.cu_l3_d9/ni_l3_d9.
        edge_energy_ev=931.0 if model["element"] == "Cu" else 853.0,
        zeta_2p_ev=13.0 if model["element"] == "Cu" else 11.51,
        zeta_3d_ev=0.10 if model["element"] == "Cu" else 0.083,
        data_category="unverified_prediction",
        parameter_source="S8 microscopic reference and scaling",
    )


def _local_excitations(model, basal_stretch, ligand_scale):
    cluster = local_cluster(model, basal_stretch, ligand_scale)
    energies = cluster.evals_init_ev
    n_ligand = np.array([(mask >> 10).bit_count() for mask in cluster._init_basis])
    occupations = n_ligand @ abs(cluster.evecs_init) ** 2
    dd = np.flatnonzero((energies > 0.15) & (occupations < 0.5))
    ct = energies[(energies > 0.15) & (occupations >= 0.5)]
    if not len(dd) or not len(ct):
        raise ValueError("Local cluster has no resolved dd or ligand-hole sector")
    weights = np.zeros(len(energies))
    for outgoing in ((0, 1, 0), (0, 0, 1)):
        amplitude = cluster.kramers_heisenberg_operator(cluster.edge_energy_ev, (1, 0, 0), outgoing)
        weights += abs(amplitude[:, 0]) ** 2
    return {"dd_peak_ev": float(energies[dd[np.argmax(weights[dd])]]), "ct_gap_ev": float(ct.min())}


def native_observables(material):
    """Rebuild the exchange Hamiltonian, diagonalize LSWT and the applicable local cluster."""
    model = material.metadata["native_model"]
    transform = np.linalg.solve(model["reference_lattice"], material.lattice)
    if not np.allclose(transform, np.diag(np.diag(transform)), atol=1e-8) or min(np.diag(transform)) <= 0:
        raise ValueError("Native model requires a hydrostatic or diagonal epitaxial trial")
    scale = np.diag(transform)
    if not np.isclose(scale[0], scale[1]):
        raise ValueError("Native model requires equal basal stretches")
    exchange = _reference_exchange(model["kind"], model["j1_ref_mev"], model.get("j_perp_ref_mev", 0.0))
    ham = exchange.build_hamiltonian(exchange.material_ref.apply_strain(scale - 1.0))
    j1 = np.mean([b.matrix[0, 0] for b in ham.bonds if b.label == "J1"])
    values = {
        "J1_eff_mev": float(j1),
        "unit_cell_volume_ang3": material.volume,
        "strain": material.metadata["inplane_strain"],
        "pressure_gpa": material.metadata["pressure_gpa"],
    }
    if model["kind"] == "corundum":
        spins = np.outer([1, -1, -1, 1], [0, 0, 2.5])
        solver = LSWTSolver(ham, ground_state_sublattices=spins)
        result = solver.solve(np.array([[0.5, 0, 0], [0, 0, 0.5]]))
        values["magnon_chiral_splitting_mev"] = altermagnetic_magnon_chirality(result)[
            "max_abs_splitting_mev"
        ]
        boundary = result.energies_mev[0]
    else:
        q = np.array([0.5, 0, 0]) @ np.asarray(ham.material.metadata["supercell_matrix"]).T
        boundary = LSWTSolver(ham).bogoliubov_modes(q).energies_mev
        values.update(_local_excitations(model, scale[0], material.metadata.get("ligand_scale", 1.0)))
    values["magnon_zone_boundary_mev"] = float(max(boundary))
    return values
