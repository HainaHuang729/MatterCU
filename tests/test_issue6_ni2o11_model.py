"""Unit tests for Issue #2 real QE 7.6 hp.x / I4/mmm structure & Issue #6 Ni2O11 cluster model."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from mattercu.electronic.abinitio_params import parse_qe_hp_output
from mattercu.quantum.ni2o11_cluster import (
    Ni2O11ClusterConfig,
    Ni2O11ClusterModel,
    _enumerate_ligand_capped_masks,
)
from mattercu.structure import la3ni2o7_i4mmm_primitive


def test_la3ni2o7_i4mmm_primitive_stoichiometry_and_geometry() -> None:
    mat = la3ni2o7_i4mmm_primitive()
    assert len(mat.sites) == 12
    counts = {sp: sum(1 for s in mat.sites if s.species == sp) for sp in ("La", "Ni", "O")}
    assert counts == {"La": 3, "Ni": 2, "O": 7}
    assert np.isclose(mat.volume, 150.6653, atol=1e-2)
    assert mat.n_magnetic == 2
    # Equal primitive bct cell vector lengths preserve QE FFT C4 symmetry (nr1 == nr2 == nr3)
    norms = [float(np.linalg.norm(mat.lattice[i])) for i in range(3)]
    assert np.allclose(norms, norms[0], rtol=1e-6)
    # Verify exact 6-fold octahedral O coordination around both Ni1 and Ni2
    o_sites = [s for s in mat.sites if s.species == "O"]
    for s in (s for s in mat.sites if s.species == "Ni"):
        dists = []
        for oj in o_sites:
            for nx in (-1, 0, 1):
                for ny in (-1, 0, 1):
                    for nz in (-1, 0, 1):
                        df = (oj.frac_coords + np.array([nx, ny, nz])) - s.frac_coords
                        d = float(np.linalg.norm(df @ mat.lattice))
                        if d < 3.0:
                            dists.append(d)
        dists.sort()
        assert len(dists) == 6
        assert np.allclose(dists, [1.9166, 1.9166, 1.9166, 1.9166, 1.9792, 2.1946], atol=1e-3)


def test_parse_qe7_8column_hubbard_parameters_dat(tmp_path: Path) -> None:
    # Verbatim table structure emitted by QE 7.6 hp.x in *.Hubbard_parameters.dat
    sample = """
  =-------------------------------------------------------------------------------=
                                 Hubbard U parameters:
       site n.  type  label  spin  new_type  new_label  manifold  Hubbard U (eV)
         1        1   Cu       1      1         Cu         3d      10.2581
  =-------------------------------------------------------------------------------=
"""
    p = tmp_path / "srcuo2.Hubbard_parameters.dat"
    p.write_text(sample, encoding="utf-8")
    parsed = parse_qe_hp_output(p)
    assert np.isclose(parsed["u_ev"], 10.2581, atol=1e-4)
    assert parsed["sites"][0]["species"] == "Cu"
    assert parsed["sites"][0]["manifold"] == "3d"
    assert parsed["data_category"] == "dft_computed"
    assert parsed["origin"] == "ab_initio_lr"


def test_ni2o11_table_si_config_and_one_body_invariants() -> None:
    cfg = Ni2O11ClusterConfig()
    # Exact Table SI monopole formulas: F0_dd = U_dd + 2/63*(F2+F4), F0_dp = U_pd + G1/15 + 3/70*G3
    assert np.isclose(cfg.F0_dd_ev, 6.00 + (2.0 / 63.0) * (9.79 + 6.08), atol=1e-12)
    assert np.isclose(cfg.F0_dp_ev, 7.50 + (1.0 / 15.0) * 4.63 + (3.0 / 70.0) * 2.63, atol=1e-12)
    # Exact Eq. (S2): Delta = E(d8 d8 L) - E(d7 d8) = (eps_d_bar - eps_L_bar) + 7 * U_dd
    assert np.isclose(cfg.mean_ed_minus_el_ev, 0.50 - 7.0 * 6.00, atol=1e-12)
    assert cfg.evaluation_class == "reproduction_or_calibration"
    assert cfg.data_category == "published_experiment"

    model = Ni2O11ClusterModel(cfg)
    h40 = model.build_valence_one_body_real()
    assert h40.shape == (40, 40)
    assert np.allclose(h40, h40.conj().T, atol=1e-12)
    # Top/bottom cluster inversion symmetry between Ni_t (0..9), Ni_b (10..19) and L_t (20..29), L_b (30..39)
    assert np.allclose(h40[0:10, 0:10], h40[10:20, 10:20], atol=1e-12)
    assert np.allclose(h40[20:30, 20:30], h40[30:40, 30:40], atol=1e-12)
    assert np.allclose(h40[0:10, 20:30], h40[10:20, 30:40], atol=1e-12)
    assert np.allclose(h40[0:10, 30:40], h40[10:20, 20:30], atol=1e-12)


def test_ni2o11_ligand_hole_fock_enumeration_counts() -> None:
    # Combinatorial identity check for 40 valence spin-orbitals, 35 electrons (5 holes):
    # cap=0: C(20,5)=15504; cap=1: 15504 + 20*C(20,4)=112404; cap=2: 112404 + C(20,2)*C(20,3)=329004
    assert len(_enumerate_ligand_capped_masks(20, 20, 35, 0)) == 15504
    assert len(_enumerate_ligand_capped_masks(20, 20, 35, 1)) == 112404
    assert len(_enumerate_ligand_capped_masks(20, 20, 35, 2)) == 329004


def test_ni2o11_fortran_eigvec_reader_and_abinitio_provenance(tmp_path: Path) -> None:
    import struct

    dim = 8
    rng = np.random.default_rng(7)
    vec = (rng.normal(size=dim) + 1j * rng.normal(size=dim)).astype(np.complex128)
    vec /= np.linalg.norm(vec)
    # Match ed_fsolver sequential unformatted record: 8-byte header record (4 + 8 + 4) + 4 + vec + 4 = 24 + 16*dim
    header = struct.pack("<IQI", 8, dim, 8)
    payload = header + struct.pack("<I", 16 * dim) + vec.tobytes() + struct.pack("<I", 16 * dim)
    p = tmp_path / "eigvec.1"
    p.write_bytes(payload)
    recovered = Ni2O11ClusterModel._read_fortran_eigvec(p, dim)
    assert recovered is not None
    assert recovered.shape == (dim,)
    assert np.allclose(recovered, vec, atol=1e-13)

    ab_cfg = Ni2O11ClusterConfig(
        data_category="dft_computed",
        parameter_source="ab_initio",
        evaluation_class="blind_prediction",
    )
    assert ab_cfg.evaluation_class == "blind_prediction"
    assert ab_cfg.parameter_source == "ab_initio"


def test_archived_issue2_and_issue6_phy_gpus_summaries_invariants() -> None:
    import json

    rdir = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
    cu = json.loads((rdir / "abinitio_srcuo2_phy_summary.json").read_text(encoding="utf-8"))
    ni = json.loads((rdir / "abinitio_la3ni2o7_phy_summary.json").read_text(encoding="utf-8"))
    m1 = json.loads((rdir / "issue6_m1_ni2o11_edrixs_reproduction.json").read_text(encoding="utf-8"))

    assert cu["data_category"] == "dft_computed"
    assert ni["data_category"] == "dft_computed"
    assert cu["mode_a_predictor"]["evaluation_class"] == "blind_prediction"
    for pol in ("pi", "sigma"):
        assert ni["mode_a_predictor"][pol]["evaluation_class"] == "blind_prediction"
        assert ni["mode_a_predictor"][pol]["is_valid_blind_evaluation"] is True
    assert np.isclose(cu["hp_x"]["u_ev"], 10.2581, atol=1e-3)
    assert np.isclose(ni["hp_x"]["u_ev"], 9.4721, atol=1e-3)

    assert m1["provenance"]["levels_1_to_3"]["is_valid_blind_evaluation"] is False
    assert m1["provenance"]["level_4_abinitio_mode_a"]["is_valid_blind_evaluation"] is True
    assert m1["xas_validation"]["l3_vs_published_quanty_l3_cosine"] > 0.99

    conv = m1["convergence_series"]
    nds = [conv[k]["ground_state_character"]["n_d_top"] for k in ("cap1", "cap2", "cap3", "full")]
    assert nds == sorted(nds) and np.isclose(nds[-1], 7.9818, atol=1e-3)

    ds = m1["delta_crossover_series"]
    assert ds["0.5"]["ground_state_character"]["global_weights"]["d8d8L"] > ds["0.5"]["ground_state_character"]["global_weights"]["d7d8"]
    assert ds["1.5"]["ground_state_character"]["global_weights"]["d7d8"] > ds["1.5"]["ground_state_character"]["global_weights"]["d8d8L"]
