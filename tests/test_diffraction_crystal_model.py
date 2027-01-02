"""Unit tests for AsymmetricSite and AsymmetricCrystal (Wyckoff-projected crystal model)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mattercu.diffraction._guards import (
    _check_structure,
    _model_geometry_fingerprint,
)
from mattercu.diffraction.structure import PowderStructure


def _write_cif(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text.lstrip(), encoding="utf-8")
    return path


def _make_cif(
    *,
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
    hm: str | None,
    atoms: list[tuple[str, str, float, float, float, float, float]],
    it_number: int | None = None,
    adp_tag: str = "U_iso_or_equiv",
    data_category: str = "synthetic",
    extra: str = "",
) -> str:
    lines = [
        f"# data_category: {data_category}",
        "data_test",
        f"_cell_length_a {a:.10f}",
        f"_cell_length_b {b:.10f}",
        f"_cell_length_c {c:.10f}",
        f"_cell_angle_alpha {alpha:.8f}",
        f"_cell_angle_beta {beta:.8f}",
        f"_cell_angle_gamma {gamma:.8f}",
    ]
    if hm is not None:
        lines.append(f"_space_group_name_H-M_alt '{hm}'")
    if it_number is not None:
        lines.append(f"_space_group_IT_number {it_number}")
    if extra:
        lines.append(extra)
    lines.extend(
        [
            "loop_",
            "_atom_site_label",
            "_atom_site_type_symbol",
            "_atom_site_fract_x",
            "_atom_site_fract_y",
            "_atom_site_fract_z",
            "_atom_site_occupancy",
            f"_atom_site_{adp_tag}",
        ]
    )
    for label, elem, x, y, z, occ, adp in atoms:
        lines.append(f"{label} {elem} {x:.12f} {y:.12f} {z:.12f} {occ:.8f} {adp:.12f}")
    return "\n".join(lines) + "\n"


def _system_cifs(tmp_path: Path) -> dict[str, tuple[Path, tuple[str, ...]]]:
    specs = {
        "cubic": (
            _make_cif(
                a=5.431,
                b=5.431,
                c=5.431,
                alpha=90.0,
                beta=90.0,
                gamma=90.0,
                hm="Fd-3m:2",
                it_number=227,
                atoms=[("Si1", "Si", 0.125, 0.125, 0.125, 1.0, 0.006)],
            ),
            ("a",),
        ),
        "tetragonal": (
            _make_cif(
                a=3.99,
                b=3.99,
                c=4.04,
                alpha=90.0,
                beta=90.0,
                gamma=90.0,
                hm="P 4/m m m",
                it_number=123,
                atoms=[
                    ("Ba1", "Ba", 0.0, 0.0, 0.0, 1.0, 0.005),
                    ("Ti1", "Ti", 0.5, 0.5, 0.5, 1.0, 0.007),
                    ("O1", "O", 0.5, 0.0, 0.5, 1.0, 0.009),
                ],
            ),
            ("a", "c"),
        ),
        "hexagonal": (
            _make_cif(
                a=6.12,
                b=6.12,
                c=5.45,
                alpha=90.0,
                beta=90.0,
                gamma=120.0,
                hm="P 63/m",
                it_number=176,
                atoms=[
                    ("M1", "Ca", 1.0 / 3.0, 2.0 / 3.0, 0.08, 1.0, 0.006),
                    ("X1", "O", 0.21, 0.37, 0.25, 1.0, 0.008),
                    ("A1", "F", 0.0, 0.0, 0.25, 1.0, 0.010),
                ],
            ),
            ("a", "c"),
        ),
        "trigonal_H": (
            _make_cif(
                a=4.76,
                b=4.76,
                c=12.99,
                alpha=90.0,
                beta=90.0,
                gamma=120.0,
                hm="R -3 c :H",
                it_number=167,
                atoms=[
                    ("Al1", "Al", 0.0, 0.0, 0.352, 1.0, 0.004),
                    ("O1", "O", 0.306, 0.0, 0.25, 1.0, 0.006),
                ],
            ),
            ("a", "c"),
        ),
        "trigonal_R": (
            _make_cif(
                a=5.128,
                b=5.128,
                c=5.128,
                alpha=55.28,
                beta=55.28,
                gamma=55.28,
                hm="R -3 c :R",
                it_number=167,
                atoms=[
                    ("Al1", "Al", 0.352, 0.352, 0.352, 1.0, 0.004),
                    ("O1", "O", 0.556, -0.056, 0.25, 1.0, 0.006),
                ],
            ),
            ("a", "alpha"),
        ),
        "orthorhombic": (
            _make_cif(
                a=8.48,
                b=5.40,
                c=6.96,
                alpha=90.0,
                beta=90.0,
                gamma=90.0,
                hm="P n m a",
                it_number=62,
                atoms=[
                    ("Pb1", "Pb", 0.188, 0.25, 0.167, 1.0, 0.014),
                    ("S1", "S", 0.064, 0.25, 0.684, 1.0, 0.009),
                    ("O1", "O", 0.908, 0.25, 0.596, 1.0, 0.015),
                ],
            ),
            ("a", "b", "c"),
        ),
        "monoclinic_b": (
            _make_cif(
                a=5.15,
                b=5.21,
                c=5.31,
                alpha=90.0,
                beta=99.23,
                gamma=90.0,
                hm="P 2_1/c",
                it_number=None,
                atoms=[
                    ("Zr1", "Zr", 0.275, 0.040, 0.208, 1.0, 0.004),
                    ("O1", "O", 0.070, 0.332, 0.344, 1.0, 0.007),
                ],
            ),
            ("a", "b", "c", "beta"),
        ),
        "monoclinic_c": (
            _make_cif(
                a=5.10,
                b=5.40,
                c=6.20,
                alpha=90.0,
                beta=90.0,
                gamma=98.5,
                hm="P 1 1 2_1",
                it_number=None,
                atoms=[("Si1", "Si", 0.15, 0.28, 0.33, 1.0, 0.005)],
            ),
            ("a", "b", "c", "gamma"),
        ),
        "monoclinic_a": (
            _make_cif(
                a=5.10,
                b=5.40,
                c=6.20,
                alpha=97.5,
                beta=90.0,
                gamma=90.0,
                hm="P 2_1 1 1",
                it_number=None,
                atoms=[("Si1", "Si", 0.15, 0.28, 0.33, 1.0, 0.005)],
            ),
            ("a", "b", "c", "alpha"),
        ),
        "triclinic": (
            _make_cif(
                a=5.1,
                b=6.2,
                c=7.3,
                alpha=83.0,
                beta=97.0,
                gamma=112.0,
                hm="P 1",
                it_number=1,
                atoms=[
                    ("Cu1", "Cu", 0.12, 0.23, 0.34, 1.0, 0.005),
                    ("O1", "O", 0.61, 0.52, 0.43, 1.0, 0.008),
                ],
            ),
            ("a", "b", "c", "alpha", "beta", "gamma"),
        ),
    }
    return {
        key: (_write_cif(tmp_path, f"{key}.cif", text), expected_free)
        for key, (text, expected_free) in specs.items()
    }


def _sorted_expanded_rows(ps: PowderStructure) -> list[tuple[str, tuple[float, ...], float, float]]:
    rows = []
    for sp, xyz, occ, b in zip(ps.species, ps.frac_coords, ps.occupancies, ps.b_iso):
        wrapped = tuple(0.0 if abs(x) < 1e-9 or abs(x - 1.0) < 1e-9 else float(x) for x in xyz)
        rows.append((sp, wrapped, float(occ), float(b)))
    rows.sort(key=lambda r: (r[0], tuple(round(c, 6) for c in r[1]), r[2], r[3]))
    return rows


def test_all_seven_crystal_systems_and_free_cell_parameters(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    for key, (cif_path, expected_free) in _system_cifs(tmp_path).items():
        cryst = AsymmetricCrystal.from_cif(cif_path)
        assert cryst.free_cell_names() == expected_free, key
        vals = cryst.free_cell_values()
        assert vals.shape == (len(expected_free),), key
        assert np.all(np.isfinite(vals))

        # Round-trip with_cell_params preserves full cell to machine precision.
        rebuilt = cryst.with_cell_params(vals)
        np.testing.assert_allclose(rebuilt.cell, cryst.cell, rtol=0.0, atol=1e-12)

        # Analytic Jacobian matches central finite differences to < 1e-10.
        jac = cryst.cell_jacobian(vals)
        assert jac.shape == (6, len(expected_free)), key
        eps = 1e-4
        fd = np.zeros_like(jac)
        for j in range(len(expected_free)):
            step = np.zeros_like(vals)
            step[j] = eps
            plus = cryst.with_cell_params(vals + step).cell
            minus = cryst.with_cell_params(vals - step).cell
            fd[:, j] = (plus - minus) / (2.0 * eps)
        np.testing.assert_allclose(jac, fd, rtol=1e-10, atol=1e-10)

        # Expand parity with PowderStructure.from_cif.
        ps_native = cryst.expand_to_powder_structure()
        ps_ref = PowderStructure.from_cif(cif_path)
        np.testing.assert_allclose(ps_native.lattice, ps_ref.lattice, rtol=0.0, atol=1e-11)
        rows_native = _sorted_expanded_rows(ps_native)
        rows_ref = _sorted_expanded_rows(ps_ref)
        assert len(rows_native) == len(rows_ref), key
        for rn, rr in zip(rows_native, rows_ref):
            assert rn[0] == rr[0], key
            np.testing.assert_allclose(rn[1], rr[1], atol=1e-9)
            np.testing.assert_allclose(rn[2], rr[2], atol=1e-12)
            np.testing.assert_allclose(rn[3], rr[3], atol=1e-11)


def test_b_iso_conversion_and_implicit_p1(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    b_val = 0.789568352
    cif_path = _write_cif(
        tmp_path,
        "biso_p1.cif",
        _make_cif(
            a=5.0,
            b=5.5,
            c=6.0,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm=None,
            adp_tag="B_iso_or_equiv",
            atoms=[("Fe1", "Fe", 0.1, 0.2, 0.3, 0.85, b_val)],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(cif_path)
    assert cryst.free_cell_names() == ("a", "b", "c", "alpha", "beta", "gamma")
    np.testing.assert_allclose(cryst.sites[0].u_iso, b_val / (8.0 * np.pi**2), rtol=1e-12)
    ps = cryst.expand_to_powder_structure()
    ps_ref = PowderStructure.from_cif(cif_path)
    np.testing.assert_allclose(ps.b_iso, ps_ref.b_iso, rtol=1e-12)
    np.testing.assert_allclose(ps.b_iso, [b_val], rtol=1e-12)


def test_wyckoff_stabilizer_projection_and_multiplicity_invariance(tmp_path: Path) -> None:
    import gemmi

    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    # Hexagonal P 63/m m c tests non-orthogonal 3-fold and diagonal (x, 2x, 1/4) mirror intersection (d=1).
    hex_path = _write_cif(
        tmp_path,
        "hex_diag.cif",
        _make_cif(
            a=6.12,
            b=6.12,
            c=5.45,
            alpha=90.0,
            beta=90.0,
            gamma=120.0,
            hm="P 63/m m c",
            it_number=194,
            atoms=[
                ("O0", "O", 0.0, 0.0, 0.0, 1.0, 0.005),              # 2a fixed (d=0)
                ("D1", "Ca", 0.20, 0.40, 0.25, 1.0, 0.006),          # 6h diagonal (x, 2x, 1/4) (d=1)
                ("A1", "Ti", 1.0 / 3.0, 2.0 / 3.0, 0.08, 1.0, 0.005),# 4f (1/3, 2/3, z) (d=1)
                ("M2", "F", 0.14, 0.37, 0.25, 1.0, 0.008),           # 12j mirror (x, y, 1/4) (d=2)
                ("G3", "C", 0.11, 0.29, 0.07, 1.0, 0.010),           # 24l general (d=3)
            ],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(hex_path)
    expected_dims = {"O0": 0, "D1": 1, "A1": 1, "M2": 2, "G3": 3}
    sg = gemmi.find_spacegroup_by_name("P 63/m m c")
    ops = list(sg.operations())

    for site in cryst.sites:
        d = expected_dims[site.label]
        basis = site.coord_basis
        assert basis.shape == (3, d), site.label
        assert not basis.flags.writeable
        if d > 0:
            np.testing.assert_allclose(basis.T @ basis, np.eye(d), atol=1e-12)
        # Verify R_k @ basis == basis to machine precision for every stabilizer op (non-orthogonal R_k!).
        stab_count = 0
        for op in ops:
            rot = np.asarray(op.rot, dtype=float) / op.DEN
            tran = np.asarray(op.tran, dtype=float) / op.DEN
            diff = (rot @ site.fract_xyz + tran) - site.fract_xyz
            if np.all(np.abs(diff - np.rint(diff)) < 1e-4):
                stab_count += 1
                if d > 0:
                    np.testing.assert_allclose(rot @ basis, basis, atol=1e-12)
        assert stab_count * site.multiplicity == len(ops), site.label

    # Specifically verify hexagonal diagonal direction is proportional to (1, 2, 0).
    d1 = next(s for s in cryst.sites if s.label == "D1")
    expected_dir = np.array([1.0, 2.0, 0.0]) / math.sqrt(5.0)
    assert abs(float(np.dot(d1.coord_basis[:, 0], expected_dir))) == pytest.approx(1.0, abs=1e-12)

    # Verify total free coord count and multi-step arbitrary perturbation multiplicity invariance.
    assert cryst.free_coord_count() == sum(expected_dims.values())
    rng = np.random.default_rng(42)
    cur = cryst
    for _ in range(5):
        dx = rng.uniform(-0.04, 0.04, size=cur.free_coord_count())
        cur = cur.with_site_updates(dx_free=dx)
        for s_new, s_old in zip(cur.sites, cryst.sites):
            assert s_new.multiplicity == s_old.multiplicity
            assert s_new.symmetry_code == s_old.symmetry_code
        # Independently verify orbit size via Gemmi matches recorded multiplicity.
        for s_new in cur.sites:
            seen: list[np.ndarray] = []
            for op in ops:
                pos = np.asarray(op.apply_to_xyz(s_new.fract_xyz.tolist()), dtype=float) % 1.0
                if not any(np.all(np.abs((pos - p) - np.rint(pos - p)) < 1e-4) for p in seen):
                    seen.append(pos)
            assert len(seen) == s_new.multiplicity

    # Verify diagonal D1 stayed strictly on (x, 2x, 1/4).
    d1_new = next(s for s in cur.sites if s.label == "D1")
    diff_diag = d1_new.fract_xyz[1] - 2.0 * d1_new.fract_xyz[0]
    assert abs(diff_diag - round(diff_diag)) < 1e-12
    assert d1_new.fract_xyz[2] == pytest.approx(0.25, abs=1e-12)

    # Cubic (x, x, x) 1D axis in Fd-3m:2.
    cub_path = _write_cif(
        tmp_path,
        "cub_xxx.cif",
        _make_cif(
            a=8.08,
            b=8.08,
            c=8.08,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="Fd-3m:2",
            it_number=227,
            atoms=[
                ("Mg1", "Mg", 0.125, 0.125, 0.125, 1.0, 0.004),  # 8a fixed (d=0)
                ("Al1", "Al", 0.5, 0.5, 0.5, 1.0, 0.004),        # 16d fixed (d=0)
                ("O1", "O", 0.262, 0.262, 0.262, 1.0, 0.006),    # 32e (x, x, x) (d=1)
            ],
        ),
    )
    cub = AsymmetricCrystal.from_cif(cub_path)
    assert [s.coord_basis.shape for s in cub.sites] == [(3, 0), (3, 0), (3, 1)]
    o_dir = cub.sites[2].coord_basis[:, 0]
    assert abs(float(np.dot(o_dir, np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)))) == pytest.approx(
        1.0, abs=1e-12
    )
    cub_moved = cub.with_site_updates(dx_free=[0.015])
    assert cub_moved.sites[2].multiplicity == 32
    np.testing.assert_allclose(
        cub_moved.sites[2].fract_xyz,
        np.full(3, cub_moved.sites[2].fract_xyz[0]),
        atol=1e-12,
    )

    # Perturbation that collapses (x, x, x) 32e onto high-symmetry (0.125, 0.125, 0.125) 8a raises ValueError.
    with pytest.raises(ValueError, match="multiplicity"):
        cub.with_site_updates(dx_free=[float(np.dot(np.full(3, 0.125 - 0.262), o_dir))])


def test_mass_density_and_cif_round_trip(tmp_path: Path) -> None:
    import gemmi

    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    # Silicon: Z = 8, a = 5.431 Å -> density ~ 2.329 g/cm^3
    si_path = _write_cif(
        tmp_path,
        "si.cif",
        _make_cif(
            a=5.431,
            b=5.431,
            c=5.431,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="Fd-3m:2",
            it_number=227,
            data_category="published_experiment",
            atoms=[("Si1", "Si", 0.125, 0.125, 0.125, 1.0, 0.0055)],
        ),
    )
    si = AsymmetricCrystal.from_cif(si_path)
    expected_mass = 8.0 * gemmi.Element("Si").weight
    expected_density = expected_mass / ((5.431**3) * 6.02214076e23 * 1e-24)
    assert si.cell_mass_amu() == pytest.approx(expected_mass, rel=1e-12)
    assert si.density_g_cm3() == pytest.approx(expected_density, rel=1e-12)
    assert 2.32 < si.density_g_cm3() < 2.34

    # Round-trip to_cif_string across tricky settings (:2, :H, :R, monoclinic a/b/c).
    for key in ("cubic", "hexagonal", "trigonal_H", "trigonal_R", "monoclinic_a", "monoclinic_b", "monoclinic_c", "triclinic"):
        cif_path, expected_free = _system_cifs(tmp_path)[key]
        orig = AsymmetricCrystal.from_cif(cif_path)
        rt_path = _write_cif(tmp_path, f"{key}_rt.cif", orig.to_cif_string())
        reloaded = AsymmetricCrystal.from_cif(rt_path)
        assert reloaded.free_cell_names() == expected_free, key
        assert reloaded.data_category == orig.data_category, key
        np.testing.assert_allclose(reloaded.cell, orig.cell, atol=1e-7)
        assert len(reloaded.sites) == len(orig.sites), key
        for s_r, s_o in zip(reloaded.sites, orig.sites):
            assert s_r.label == s_o.label
            assert s_r.element == s_o.element
            assert s_r.multiplicity == s_o.multiplicity
            assert s_r.coord_basis.shape == s_o.coord_basis.shape
            diff = s_r.fract_xyz - s_o.fract_xyz
            np.testing.assert_allclose(diff - np.rint(diff), 0.0, atol=1e-9)
            np.testing.assert_allclose(s_r.occupancy, s_o.occupancy, atol=1e-7)
            np.testing.assert_allclose(s_r.u_iso, s_o.u_iso, atol=1e-7)


def test_fd3m2_mixed_site_snapshot_and_check_structure(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    cif_path = _write_cif(
        tmp_path,
        "mixed_fd3m2.cif",
        _make_cif(
            a=8.10,
            b=8.10,
            c=8.10,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="Fd-3m:2",
            it_number=227,
            atoms=[
                ("W1", "W", 0.5, 0.5, 0.5, 0.5, 0.005),
                ("Ta1", "Ta", 0.5, 0.5, 0.5, 0.5, 0.005),
            ],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(cif_path)
    assert [s.multiplicity for s in cryst.sites] == [16, 16]
    ps = cryst.expand_to_powder_structure()
    assert len(ps.species) == 32
    assert ps.species.count("W") == 16
    assert ps.species.count("Ta") == 16

    snap = cryst.snapshot_dict()
    assert tuple(snap["cell"].keys()) == (
        "length_a",
        "length_b",
        "length_c",
        "angle_alpha",
        "angle_beta",
        "angle_gamma",
        "volume",
    )
    for site in snap["sites"]:
        assert tuple(site.keys()) == (
            "label",
            "element",
            "xyz",
            "symmetry",
            "multiplicity",
            "occupancy",
            "u_iso",
        )
    assert snap["max_site_occupancy"] == pytest.approx(1.0, abs=1e-12)
    assert snap["geometry_fingerprint"] == _model_geometry_fingerprint(snap)
    assert snap["min_non_h_distance_angstrom"] == pytest.approx(8.10 * math.sqrt(2.0) / 4.0, abs=1e-6)
    assert snap["min_h_distance_angstrom"] is None
    # Must pass _check_structure directly with snapshot self-check and after small valid perturbation.
    _check_structure(snap, snap)
    cryst_scaled = cryst.with_cell_params([8.18])
    _check_structure(cryst_scaled.snapshot_dict(), snap)


def test_validation_rejects_aniso_and_invalid_inputs(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    aniso_path = _write_cif(
        tmp_path,
        "aniso.cif",
        _make_cif(
            a=5.0,
            b=5.0,
            c=5.0,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="P 1",
            atoms=[("Si1", "Si", 0.0, 0.0, 0.0, 1.0, 0.005)],
            extra=(
                "loop_\n"
                "_atom_site_aniso_label\n"
                "_atom_site_aniso_U_11\n"
                "Si1 0.005\n"
            ),
        ),
    )
    with pytest.raises(NotImplementedError, match="[Aa]nisotropic"):
        AsymmetricCrystal.from_cif(aniso_path)

    both_adp = _write_cif(
        tmp_path,
        "both_adp.cif",
        _make_cif(
            a=5.0,
            b=5.0,
            c=5.0,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="P 1",
            atoms=[("Si1", "Si", 0.0, 0.0, 0.0, 1.0, 0.005)],
            extra="loop_\n_atom_site_B_iso_or_equiv\n0.4\n",
        ),
    )
    with pytest.raises(ValueError, match="U_iso_or_equiv"):
        AsymmetricCrystal.from_cif(both_adp)

    over_occ = _write_cif(
        tmp_path,
        "over_occ.cif",
        _make_cif(
            a=8.10,
            b=8.10,
            c=8.10,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="Fd-3m:2",
            it_number=227,
            atoms=[
                ("W1", "W", 0.5, 0.5, 0.5, 0.6, 0.005),
                ("Ta1", "Ta", 0.5, 0.5, 0.5, 0.6, 0.005),
            ],
        ),
    )
    with pytest.raises(ValueError, match="occupancy"):
        AsymmetricCrystal.from_cif(over_occ)

    bad_rhomb = _write_cif(
        tmp_path,
        "rhomb.cif",
        _make_cif(
            a=5.128,
            b=5.128,
            c=5.128,
            alpha=55.28,
            beta=55.28,
            gamma=55.28,
            hm="R -3 c :R",
            it_number=167,
            atoms=[("Al1", "Al", 0.352, 0.352, 0.352, 1.0, 0.004)],
        ),
    )
    rhomb = AsymmetricCrystal.from_cif(bad_rhomb)
    with pytest.raises(ValueError):
        rhomb.with_cell_params([5.128, 120.0])
    with pytest.raises(ValueError):
        rhomb.with_cell_params([5.128])
    with pytest.raises(ValueError):
        rhomb.with_site_updates(u_isos=[-0.001])
    with pytest.raises(ValueError):
        rhomb.with_site_updates(occupancies=[1.2])


def test_monoclinic_unique_axis_fallback_2fold_and_mirror() -> None:
    import gemmi

    from mattercu.diffraction.crystal_model import (
        _detect_monoclinic_unique_axis,
        _extract_ops,
    )

    class _BlankAxisSpaceGroup:
        def __init__(self, sg: gemmi.SpaceGroup) -> None:
            self._sg = sg

        def monoclinic_unique_axis(self) -> str:
            return ""

        def xhm(self) -> str:
            return self._sg.xhm()

    cases = [
        ("P 21 1 1", "a"),
        ("P 1 21 1", "b"),
        ("P 1 1 21", "c"),
        ("P m 1 1", "a"),
        ("P 1 m 1", "b"),
        ("P 1 1 m", "c"),
        ("P 2/m 1 1", "a"),
        ("P 1 2/m 1", "b"),
        ("P 1 1 2/m", "c"),
    ]
    for name, expected_axis in cases:
        sg = gemmi.find_spacegroup_by_name(name)
        assert sg is not None, name
        ops = _extract_ops(sg)
        assert _detect_monoclinic_unique_axis(_BlankAxisSpaceGroup(sg), ops) == expected_axis, name


def test_near_special_position_snapping_and_powder_structure_alignment(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    # Inside 1e-4 frac AND inside 1e-3 Å in Gemmi (a=5 Å): snaps to exact (0, 0, 0).
    for name, a_len, x_val in (
        ("p1bar_00004.cif", 5.0, 0.00004),
        ("p1bar_wrap.cif", 5.0, 0.99996),
        ("p1bar_00006_a5.cif", 5.0, 0.00006),
    ):
        cif_path = _write_cif(
            tmp_path,
            name,
            _make_cif(
                a=a_len,
                b=a_len,
                c=a_len,
                alpha=90.0,
                beta=90.0,
                gamma=90.0,
                hm="P -1",
                it_number=2,
                atoms=[("Si1", "Si", x_val, 0.0, 0.0, 1.0, 0.005)],
            ),
        )
        ps_ref = PowderStructure.from_cif(cif_path)
        cryst = AsymmetricCrystal.from_cif(cif_path)
        assert len(ps_ref.species) == 1, name
        assert cryst.sites[0].multiplicity == len(ps_ref.species), name
        assert cryst.sites[0].symmetry_code == "m1_g2_d0", name
        assert cryst.sites[0].coord_basis.shape == (3, 0), name
        np.testing.assert_allclose(cryst.sites[0].fract_xyz, [0.0, 0.0, 0.0], atol=1e-12)

    # Ambiguous positions where Gemmi merges (<0.4 Å) but is_special_position(1e-3 Å) disagrees.
    for name, a_len, x_val in (
        ("p1bar_00006_a10.cif", 10.0, 0.00006),
        ("p1bar_00010_a5.cif", 5.0, 0.00010),
        ("p1bar_00004_a20.cif", 20.0, 0.00004),
    ):
        cif_path = _write_cif(
            tmp_path,
            name,
            _make_cif(
                a=a_len,
                b=a_len,
                c=a_len,
                alpha=90.0,
                beta=90.0,
                gamma=90.0,
                hm="P -1",
                it_number=2,
                atoms=[("Si1", "Si", x_val, 0.0, 0.0, 1.0, 0.005)],
            ),
        )
        with pytest.raises(ValueError, match="Ambiguous symmetry expansion"):
            PowderStructure.from_cif(cif_path)
        with pytest.raises(ValueError, match="Ambiguous symmetry expansion"):
            AsymmetricCrystal.from_cif(cif_path)


def test_hexagonal_near_diagonal_snapping(tmp_path: Path) -> None:
    import gemmi

    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    cif_path = _write_cif(
        tmp_path,
        "hex_near_diag.cif",
        _make_cif(
            a=6.12,
            b=6.12,
            c=5.45,
            alpha=90.0,
            beta=90.0,
            gamma=120.0,
            hm="P 63/m m c",
            it_number=194,
            atoms=[("D1", "Ca", 0.2, 0.40003, 0.25, 1.0, 0.006)],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(cif_path)
    ps_ref = PowderStructure.from_cif(cif_path)
    site = cryst.sites[0]
    assert site.multiplicity == len(ps_ref.species) == 6
    assert site.coord_basis.shape == (3, 1)
    np.testing.assert_allclose(site.fract_xyz, [0.200015, 0.40003, 0.25], atol=1e-12)
    diff_diag = float(site.fract_xyz[1] - 2.0 * site.fract_xyz[0])
    assert abs(diff_diag - round(diff_diag)) < 1e-12

    sg = gemmi.find_spacegroup_by_name("P 63/m m c")
    stab_residuals: list[float] = []
    for op in sg.operations():
        rot = np.asarray(op.rot, dtype=float) / op.DEN
        tran = np.asarray(op.tran, dtype=float) / op.DEN
        delta = (rot @ site.fract_xyz + tran) - site.fract_xyz
        wrapped = delta - np.rint(delta)
        if np.all(np.abs(wrapped) < 1e-4):
            stab_residuals.append(float(np.max(np.abs(wrapped))))
    assert len(stab_residuals) == 4
    assert max(stab_residuals) < 1e-12


def test_floating_origin_basis(tmp_path: Path) -> None:
    import gemmi

    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    cases = [
        ("p1.cif", 5.0, 6.0, 7.0, 83.0, 97.0, 112.0, "P 1", (0.13, 0.41, 0.31), 3),
        ("p63mc.cif", 4.0, 4.0, 6.5, 90.0, 90.0, 120.0, "P 6_3 m c", (0.13, 0.41, 0.31), 1),
        ("p4mm.cif", 4.0, 4.0, 4.2, 90.0, 90.0, 90.0, "P 4 m m", (0.13, 0.41, 0.31), 1),
        ("r3ch.cif", 5.5, 5.5, 13.8, 90.0, 90.0, 120.0, "R 3 c :H", (0.13, 0.41, 0.31), 1),
        ("pc.cif", 5.1, 5.2, 5.4, 90.0, 98.0, 90.0, "P c", (0.13, 0.41, 0.31), 2),
        ("pnma.cif", 8.48, 5.40, 6.96, 90.0, 90.0, 90.0, "P n m a", (0.13, 0.41, 0.31), 0),
        ("fd3m2.cif", 5.431, 5.431, 5.431, 90.0, 90.0, 90.0, "Fd-3m:2", (0.125, 0.125, 0.125), 0),
        ("p1bar.cif", 5.0, 5.5, 6.0, 85.0, 92.0, 105.0, "P -1", (0.13, 0.41, 0.31), 0),
    ]
    for name, a, b, c, al, be, ga, hm, xyz, exp_dim in cases:
        cif_path = _write_cif(
            tmp_path,
            name,
            _make_cif(
                a=a,
                b=b,
                c=c,
                alpha=al,
                beta=be,
                gamma=ga,
                hm=hm,
                atoms=[("Si1", "Si", *xyz, 1.0, 0.005)],
            ),
        )
        cryst = AsymmetricCrystal.from_cif(cif_path)
        basis = cryst.floating_origin_basis()
        assert basis.shape == (3, exp_dim), hm
        assert not basis.flags.writeable, hm
        if exp_dim > 0:
            np.testing.assert_allclose(basis.T @ basis, np.eye(exp_dim), atol=1e-12)
            sg = gemmi.find_spacegroup_by_name(cryst.space_group_hm)
            for op in sg.operations():
                rot = np.asarray(op.rot, dtype=float) / op.DEN
                np.testing.assert_allclose(rot @ basis, basis, atol=1e-12)
        if hm == "P 1":
            np.testing.assert_allclose(basis, np.eye(3), atol=1e-12)
        elif hm in {"P 6_3 m c", "P 4 m m", "R 3 c :H"}:
            np.testing.assert_allclose(basis, [[0.0], [0.0], [1.0]], atol=1e-12)
        elif hm == "P c":
            np.testing.assert_allclose(basis[1, :], [0.0, 0.0], atol=1e-12)


def test_to_cif_string_data_category_override(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    cif_path = _write_cif(
        tmp_path,
        "pub.cif",
        _make_cif(
            a=5.431,
            b=5.431,
            c=5.431,
            alpha=90.0,
            beta=90.0,
            gamma=90.0,
            hm="Fd-3m:2",
            it_number=227,
            data_category="published_experiment",
            atoms=[("Si1", "Si", 0.125, 0.125, 0.125, 1.0, 0.0055)],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(cif_path)
    default_text = cryst.to_cif_string()
    assert default_text.startswith("# data_category: published_experiment\n")

    override_text = cryst.to_cif_string(data_category="unverified_prediction")
    assert override_text.startswith("# data_category: unverified_prediction\n")
    reloaded = AsymmetricCrystal.from_cif(_write_cif(tmp_path, "override.cif", override_text))
    assert reloaded.data_category == "unverified_prediction"
    assert cryst.data_category == "published_experiment"

    with pytest.raises(ValueError):
        cryst.to_cif_string(data_category="not_a_valid_category")


def test_rhombohedral_alpha_119_5_lifecycle(tmp_path: Path) -> None:
    from mattercu.diffraction.crystal_model import AsymmetricCrystal

    cif_path = _write_cif(
        tmp_path,
        "rhomb_119_5.cif",
        _make_cif(
            a=8.0,
            b=8.0,
            c=8.0,
            alpha=119.5,
            beta=119.5,
            gamma=119.5,
            hm="R -3 :R",
            it_number=148,
            atoms=[("Si1", "Si", 0.0, 0.0, 0.0, 1.0, 0.004)],
        ),
    )
    cryst = AsymmetricCrystal.from_cif(cif_path)
    assert cryst.free_cell_names() == ("a", "alpha")
    np.testing.assert_allclose(cryst.cell, [8.0, 8.0, 8.0, 119.5, 119.5, 119.5], atol=1e-12)

    ps_native = cryst.expand_to_powder_structure()
    ps_ref = PowderStructure.from_cif(cif_path)
    np.testing.assert_allclose(ps_native.lattice, ps_ref.lattice, rtol=0.0, atol=1e-11)
    assert len(ps_native.species) == len(ps_ref.species) == 1
    assert math.isfinite(cryst.density_g_cm3()) and cryst.density_g_cm3() > 0.0

    snap = cryst.snapshot_dict()
    _check_structure(snap, snap)
    rebuilt = cryst.with_cell_params([8.05, 119.5])
    np.testing.assert_allclose(rebuilt.cell, [8.05, 8.05, 8.05, 119.5, 119.5, 119.5], atol=1e-12)

    rt_path = _write_cif(tmp_path, "rhomb_119_5_rt.cif", cryst.to_cif_string())
    reloaded = AsymmetricCrystal.from_cif(rt_path)
    np.testing.assert_allclose(reloaded.cell, cryst.cell, atol=1e-7)
    for s_r, s_o in zip(reloaded.sites, cryst.sites):
        assert s_r.multiplicity == s_o.multiplicity
        diff = s_r.fract_xyz - s_o.fract_xyz
        np.testing.assert_allclose(diff - np.rint(diff), 0.0, atol=1e-9)

    # Also verify R -3 c :R (with free O1 coordinate) loads, expands, and round-trips,
    # while a site whose glide image collapses within Gemmi's 0.4 Å merge
    # (short [1,1,1] diagonal ~1.71 Å at alpha=119.5°) is rejected identically by both loaders.
    r3c_path = _write_cif(
        tmp_path,
        "rhomb_119_5_r3c.cif",
        _make_cif(
            a=8.0,
            b=8.0,
            c=8.0,
            alpha=119.5,
            beta=119.5,
            gamma=119.5,
            hm="R -3 c :R",
            it_number=167,
            atoms=[
                ("Al1", "Al", 0.0, 0.0, 0.0, 1.0, 0.004),
                ("O1", "O", 0.556, -0.056, 0.25, 1.0, 0.006),
            ],
        ),
    )
    r3c = AsymmetricCrystal.from_cif(r3c_path)
    r3c_ref = PowderStructure.from_cif(r3c_path)
    assert len(r3c.expand_to_powder_structure().species) == len(r3c_ref.species) == 8
    r3c_rt = AsymmetricCrystal.from_cif(_write_cif(tmp_path, "rhomb_119_5_r3c_rt.cif", r3c.to_cif_string()))
    np.testing.assert_allclose(r3c_rt.cell, r3c.cell, atol=1e-7)
    assert [s.multiplicity for s in r3c_rt.sites] == [2, 6]

    ambig_path = _write_cif(
        tmp_path,
        "rhomb_119_5_ambig.cif",
        _make_cif(
            a=8.0,
            b=8.0,
            c=8.0,
            alpha=119.5,
            beta=119.5,
            gamma=119.5,
            hm="R -3 c :R",
            it_number=167,
            atoms=[("Al1", "Al", 0.352, 0.352, 0.352, 1.0, 0.004)],
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous symmetry expansion"):
        PowderStructure.from_cif(ambig_path)
    with pytest.raises(ValueError, match="Ambiguous symmetry expansion"):
        AsymmetricCrystal.from_cif(ambig_path)

