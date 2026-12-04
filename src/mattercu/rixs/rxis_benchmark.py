"""Cu L3-edge RIXS q-scan benchmark adapter, Mode A/B forward engine, and virtual-spectrometer inversion (Issue #8)."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Literal, Sequence
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from scipy.optimize import least_squares

from mattercu.constants import KB_MEV_PER_K
from mattercu.hamiltonian.spin import ExchangeBond, RingExchange, SpinHamiltonian
from mattercu.quantum.cluster_multiplet import NiOClusterRIXSModel
from mattercu.quantum.cuprate_bath import CuO4BathConfig, CuO4BathRIXSModel
from mattercu.quantum.magnetic_rixs import endpoint_exchange_operator
from mattercu.contracts.rixs_channels import ScanCondition, bin_edges_from_centers
from mattercu.rixs.evaluation import FrozenExperimentalBenchmark, score_energy_windows
from mattercu.rixs.forward import ForwardInputs, evaluate_scan
from mattercu.contracts.prediction_config import PredictionConfig, ProvenanceViolationError
from mattercu.rixs.spectrometer import geometry_for_inplane_q
from mattercu.spectroscopy.kpath import KPath
from mattercu.spectroscopy.lswt import LSWTSolver
from mattercu.spectroscopy.scattering import convolve_resolution
from mattercu.spectroscopy.two_magnon import pair_response
from mattercu.structure.presets import slco, srcuo2

_XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


@dataclass(frozen=True)
class RXISScanMetadata:
    """Metadata for one momentum scan in an `rxis` Cu L3 q-scan dataset."""

    no: int
    scan_id: str
    T_K: float
    theta_deg: float
    set_theta_deg: float
    Ei_ev: float
    H: float
    K: float
    energy_shift_ev: float = 0.0


@dataclass
class RXISQScanDataset:
    """Parsed multi-q Cu L3 experimental RIXS q-scan collection."""

    dataset_name: str
    polarization: str
    resolution_fwhm_mev: float
    dd_marks_ev: list[float]
    normalization_range_mev: list[float]
    scans: list[RXISScanMetadata]
    benchmarks: list[FrozenExperimentalBenchmark]
    provenance_note: str = "reproduction_or_calibration_private_or_synthetic_fixture"


def _col_letters_to_index(ref: str) -> int:
    col = 0
    for ch in ref:
        if "A" <= ch <= "Z":
            col = col * 26 + (ord(ch) - ord("A") + 1)
        elif "a" <= ch <= "z":
            col = col * 26 + (ord(ch) - ord("a") + 1)
        else:
            break
    return max(col - 1, 0)


def _col_index_to_letters(idx: int) -> str:
    n = idx + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


def _read_xlsx_sheet_xml(xlsx_path: Path, sheet_name: str) -> list[list[Any]]:
    """Pure-stdlib `.xlsx` OOXML reader returning dense rows without `openpyxl`."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            root_ss = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root_ss.findall("main:si", _XLSX_NS):
                parts = [t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map: dict[str, str] = {}
        for rel in rels_root:
            rid = rel.attrib.get("Id", "")
            target = rel.attrib.get("Target", "").lstrip("/")
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            rel_map[rid] = target

        sheet_target: str | None = None
        for sh in wb_root.findall(".//main:sheet", _XLSX_NS):
            if sh.attrib.get("name") == sheet_name:
                for k, v in sh.attrib.items():
                    if k.endswith("id") and v in rel_map:
                        sheet_target = rel_map[v]
                        break
        if sheet_target is None or sheet_target not in zf.namelist():
            raise KeyError(f"Worksheet '{sheet_name}' not found in '{xlsx_path}'.")

        sh_root = ET.fromstring(zf.read(sheet_target))
        rows_out: list[list[Any]] = []
        for row_el in sh_root.findall(".//main:sheetData/main:row", _XLSX_NS):
            row_dict: dict[int, Any] = {}
            max_c = -1
            for c_el in row_el.findall("main:c", _XLSX_NS):
                r_attr = c_el.attrib.get("r", "A1")
                c_idx = _col_letters_to_index(r_attr)
                max_c = max(max_c, c_idx)
                ctype = c_el.attrib.get("t", "")
                if ctype == "inlineStr":
                    val: Any = "".join(
                        t.text or ""
                        for t in c_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                else:
                    v_el = c_el.find("main:v", _XLSX_NS)
                    if v_el is None or v_el.text is None:
                        val = None
                    elif ctype == "s":
                        val = shared_strings[int(v_el.text)]
                    else:
                        txt = v_el.text
                        try:
                            val = float(txt)
                        except ValueError:
                            val = txt
                row_dict[c_idx] = val
            if max_c >= 0:
                rows_out.append([row_dict.get(i) for i in range(max_c + 1)])
            else:
                rows_out.append([])
        return rows_out


def _read_xlsx_sheet_rows(
    xlsx_path: Path,
    sheet_name: str,
    use_stdlib_xml: bool = False,
) -> list[list[Any]]:
    if not use_stdlib_xml:
        try:
            import openpyxl

            wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
            if sheet_name not in wb.sheetnames:
                raise KeyError(f"Worksheet '{sheet_name}' not found in '{xlsx_path}'. Available: {wb.sheetnames}")
            ws = wb[sheet_name]
            rows = [list(r) for r in ws.iter_rows(values_only=True)]
            wb.close()
            return rows
        except ImportError:
            pass
    return _read_xlsx_sheet_xml(xlsx_path, sheet_name)


def load_rxis_qscan_dataset(
    config_path: str | Path,
    workbook_path: str | Path | None = None,
    mode_guard: str = "reproduction_or_calibration",
    exclude_h_values: Sequence[float] = (),
    eloss_window_ev: tuple[float, float] | None = (-0.25, 3.10),
    use_stdlib_xml: bool = False,
) -> RXISQScanDataset:
    """Load an `rxis` Cu L3 q-scan config JSON + `.xlsx` workbook with strict anti-leakage guard.

    Raises `ProvenanceViolationError` if `mode_guard == 'ab_initio'` so blind Mode A predictions
    cannot inspect target experimental spectra or calibration shifts.
    """
    if mode_guard == "ab_initio":
        raise ProvenanceViolationError(
            "Anti-leakage guard: Mode A (ab_initio) blind prediction cannot read experimental "
            "`.xlsx` target RIXS spectra or empirical `energy_shift_eV_by_H`."
        )

    cfg_p = Path(config_path)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    dataset_name = str(cfg.get("dataset_name", cfg_p.stem))

    if workbook_path is not None:
        wb_p = Path(workbook_path)
    else:
        cand1 = cfg_p.parent.parent / f"{dataset_name}.xlsx"
        cand2 = cfg_p.parent / f"{dataset_name}.xlsx"
        cand3 = Path(str(cfg.get("workbook_path", "")))
        wb_p = cand1 if cand1.exists() else (cand2 if cand2.exists() else cand3)
    if not wb_p.exists():
        raise FileNotFoundError(f"rxis workbook not found at '{wb_p}'. Supply `workbook_path` explicitly.")

    res_mev = float(
        cfg.get("global_v3", {}).get("resolution_fwhm_eV", cfg.get("fit", {}).get("resolution_eV", 0.104))
    ) * 1000.0
    norm_range = [float(x) for x in cfg.get("normalization", {}).get("range_meV", [1000.0, 6000.0])]
    dd_marks = [float(x) for x in cfg.get("plot", {}).get("dd_mark_eV", [1.34, 1.45])]
    pol_in = cfg.get("polarization", "pi" if "_LH_" in dataset_name else "sigma")
    shifts_map = {float(k): float(v) for k, v in dict(cfg.get("energy_shift_eV_by_H", {})).items()}

    rows = _read_xlsx_sheet_rows(wb_p, "Normalized", use_stdlib_xml=use_stdlib_xml)
    if len(rows) < 3:
        raise ValueError(f"'Normalized' sheet in '{wb_p}' is empty or missing 2-row header.")

    row0 = [str(c).strip() if c is not None else "" for c in rows[0]]
    row1 = [str(c).strip() if c is not None else "" for c in rows[1]]

    scan_cols: dict[str, tuple[int, int]] = {}
    for c_idx in range(len(row0) - 1):
        sid = row0[c_idx]
        if not sid:
            continue
        if row1[c_idx] in ("energy_meV", "energy_eV") and row1[c_idx + 1].startswith("spc"):
            scan_cols[sid] = (c_idx, c_idx + 1)

    scans_out: list[RXISScanMetadata] = []
    benchmarks: list[FrozenExperimentalBenchmark] = []
    material_name = "SLCO" if "SLCO" in dataset_name else "SrCuO2"

    for sraw in cfg.get("scans", []):
        h_val = float(sraw["H"])
        if any(abs(h_val - float(ex)) < 1e-6 for ex in exclude_h_values):
            continue
        sid = str(sraw["scan_id"])
        if sid not in scan_cols:
            raise KeyError(f"Scan '{sid}' not found in 'Normalized' sheet of '{wb_p}'.")

        shift_ev = 0.0
        for sk, sv in shifts_map.items():
            if abs(sk - h_val) < 1e-6:
                shift_ev = sv
                break

        meta = RXISScanMetadata(
            no=int(sraw["no"]),
            scan_id=sid,
            T_K=float(sraw.get("T_K", 32.0)),
            theta_deg=float(sraw.get("theta", 90.0)),
            set_theta_deg=float(sraw.get("set_theta", 90.0)),
            Ei_ev=float(sraw.get("Ei", 930.8)),
            H=h_val,
            K=float(sraw.get("K", h_val)),
            energy_shift_ev=shift_ev,
        )
        ce, ci = scan_cols[sid]
        e_vals: list[float] = []
        i_vals: list[float] = []
        scale_e = 1.0 if row1[ce] == "energy_eV" else 1000.0
        for r in rows[2:]:
            if ci >= len(r):
                continue
            ev_raw, iv_raw = r[ce], r[ci]
            if ev_raw is None or iv_raw is None:
                continue
            try:
                e_ev = float(ev_raw) / scale_e + shift_ev
                i_f = float(iv_raw)
            except (TypeError, ValueError):
                continue
            e_vals.append(e_ev)
            i_vals.append(i_f)

        e_arr = np.asarray(e_vals, dtype=np.float64)
        i_arr = np.asarray(i_vals, dtype=np.float64)
        order = np.argsort(e_arr)
        e_arr = e_arr[order]
        i_arr = i_arr[order]
        if eloss_window_ev is not None:
            mask = (e_arr >= float(eloss_window_ev[0])) & (e_arr <= float(eloss_window_ev[1]))
            e_arr = e_arr[mask]
            i_arr = i_arr[mask]

        scans_out.append(meta)
        benchmarks.append(
            FrozenExperimentalBenchmark(
                dataset_id=f"{dataset_name}:{sid}",
                material=material_name,
                edge="Cu_L3",
                doi="" if cfg.get("data_category") == "synthetic" else "unpublished_private_tps202606",
                benchmark_category=cfg.get("data_category", "private_experiment"),
                private=cfg.get("data_category") != "synthetic",
                exp_resolution_fwhm_mev=res_mev,
                peak_positions_ev=list(dd_marks),
                resonance_energy_ev=meta.Ei_ev,
                eloss_ev=e_arr,
                intensity=i_arr,
                already_instrument_broadened=True,
                q_rlu=[meta.H, meta.K, float(sraw["L"])] if sraw.get("L") is not None else None,
                pol_in=pol_in,
                temperature_k=meta.T_K,
                notes=f"Normalized scan {sid} at H=K={meta.H:.3f}, T={meta.T_K:.1f} K",
                metadata={"scan_id": sid, "theta_deg": meta.theta_deg, "q_inplane_rlu": [meta.H, meta.K],
                          "polarization_source": "config" if "polarization" in cfg else "filename_inference",
                          "energy_shift_ev": shift_ev},
            )
        )

    return RXISQScanDataset(
        dataset_name=dataset_name,
        polarization=pol_in,
        resolution_fwhm_mev=res_mev,
        dd_marks_ev=dd_marks,
        normalization_range_mev=norm_range,
        scans=scans_out,
        benchmarks=benchmarks,
    )


def load_rxis_v5_baseline_csv(csv_path: str | Path) -> list[dict[str, Any]]:
    """Parse `rxis` v5/v6c/v7 CSV multi-component fit table into structured dictionaries."""
    rows: list[dict[str, Any]] = []
    with Path(csv_path).open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for rec in reader:
            parsed: dict[str, Any] = {}
            for k, v in rec.items():
                if v is None or v == "":
                    parsed[k] = None
                    continue
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _write_minimal_xlsx(xlsx_path: Path, sheets: dict[str, list[list[Any]]]) -> None:
    """Write a minimal compliant OOXML `.xlsx` archive using stdlib `zipfile` + XML."""
    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    content_types = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    wb_xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">',
        "<sheets>",
    ]
    rels_xml = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">',
    ]

    sheet_xml_blobs: dict[str, str] = {}
    for idx, (sh_name, rows) in enumerate(sheets.items(), start=1):
        rid = f"rId{idx}"
        part = f"worksheets/sheet{idx}.xml"
        content_types.append(
            f'<Override PartName="/xl/{part}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        wb_xml.append(f'<sheet name="{sh_name}" sheetId="{idx}" r:id="{rid}"/>')
        rels_xml.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="{part}"/>'
        )
        s_lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>',
        ]
        for r_idx, row in enumerate(rows, start=1):
            s_lines.append(f'<row r="{r_idx}">')
            for c_idx, val in enumerate(row):
                if val is None:
                    continue
                coord = f"{_col_index_to_letters(c_idx)}{r_idx}"
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    s_lines.append(f'<c r="{coord}"><v>{val}</v></c>')
                else:
                    esc = (
                        str(val)
                        .replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                    )
                    s_lines.append(f'<c r="{coord}" t="inlineStr"><is><t>{esc}</t></is></c>')
            s_lines.append("</row>")
        s_lines.append("</sheetData></worksheet>")
        sheet_xml_blobs[f"xl/{part}"] = "".join(s_lines)

    content_types.append("</Types>")
    wb_xml.append("</sheets></workbook>")
    rels_xml.append("</Relationships>")
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/></Relationships>'
    )

    with zipfile.ZipFile(xlsx_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "".join(content_types))
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("xl/workbook.xml", "".join(wb_xml))
        zf.writestr("xl/_rels/workbook.xml.rels", "".join(rels_xml))
        for p, blob in sheet_xml_blobs.items():
            zf.writestr(p, blob)


def _convolve_gaussian_mev(x_ev: np.ndarray, y: np.ndarray, fwhm_mev: float) -> np.ndarray:
    return convolve_resolution(x_ev * 1000, y, fwhm_mev)


def _dho_susceptibility_ev(omega_ev: np.ndarray, w0_ev: float, gamma_ev: float, temp_k: float) -> np.ndarray:
    """Thermal Bose-weighted antisymmetrized Damped Harmonic Oscillator response."""
    w0 = max(float(w0_ev), 1e-4)
    gam = max(float(gamma_ev), 1e-4)
    w = np.asarray(omega_ev, dtype=np.float64)
    denom = (w ** 2 - w0 ** 2) ** 2 + (w * gam) ** 2
    chi_pp = (2.0 * w0 * gam * w) / np.maximum(np.pi * denom, 1e-18)
    kt_ev = max(KB_MEV_PER_K * float(temp_k) / 1000.0, 1e-5)
    x = np.clip(w / kt_ev, -100.0, 100.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w_safe = np.where(np.abs(w) < 1e-8, 1e-8, w)
        bose_small = kt_ev / w_safe
        bose_exp = np.where(np.abs(x) >= 1e-4, 1.0 / np.where(np.abs(x) < 1e-4, 1.0, 1.0 - np.exp(-x)), bose_small)
    bose_factor = np.where(np.abs(x) < 1e-4, bose_small, bose_exp)
    val = chi_pp * bose_factor
    return np.maximum(val, 0.0)


def create_synthetic_rxis_qscan_fixture(
    out_dir: str | Path,
    dataset_name: str = "SCO_LV_HH_qscan_synthetic",
    j1_true_mev: float = 148.0,
    j2_true_mev: float = -6.0,
    pol_in: str = "sigma",
    include_continuum: bool = True,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Create public synthetic `.xlsx` + `config_*_qscan.json` fixture matching `rxis` schema."""
    rng = np.random.default_rng(seed)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / f"config_{dataset_name}.json"
    xlsx_path = root / f"{dataset_name}.xlsx"

    h_grid = [0.035, 0.07, 0.105, 0.14, 0.175, 0.21, 0.245, 0.28, 0.315]
    scans_cfg: list[dict[str, Any]] = []
    shifts = {"0.245": 0.015, "0.315": 0.015}

    e_grid_ev = np.linspace(-0.20, 2.20, 301)
    # Build LSWT true dispersion along (H, H)
    ham = SpinHamiltonian.heisenberg_square(J1=j1_true_mev, J2=j2_true_mev, spin=0.5, magnetic_cell="sqrt2")
    sc_mat = np.asarray(ham.material.metadata["supercell_matrix"], dtype=np.float64)
    q_struct = np.array([[h, h, 0.0] for h in h_grid], dtype=np.float64)
    q_mag = q_struct @ sc_mat.T
    kp = KPath(q_rlu=q_mag, distance=np.arange(len(h_grid), dtype=float), tick_positions=[0.0], tick_labels=["HH"], points_rlu=q_mag[:1])
    lswt_res = LSWTSolver(ham).solve(kp)
    w_true_ev = np.mean(lswt_res.energies_mev, axis=1) / 1000.0

    # Prepare Metadata and Normalized sheets
    meta_rows: list[list[Any]] = [["scan", "T (K)", "theta", "Setted theta", "Ei", "H", "K", "Q"]]
    norm_row0: list[Any] = []
    norm_row1: list[Any] = []
    spec_columns_e: list[np.ndarray] = []
    spec_columns_i: list[np.ndarray] = []

    sig_inst_ev = 0.104 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    for idx, h_val in enumerate(h_grid):
        sid = f"syn_scan_{idx + 1}"
        theta_val = 80.0 + 5.8 * idx
        scans_cfg.append(
            {
                "no": idx + 1,
                "scan_id": sid,
                "T_K": 32.0,
                "theta": theta_val,
                "set_theta": theta_val + 13.0,
                "Ei": 930.8,
                "H": h_val,
                "L": 0.0,
                "K": h_val,
            }
        )
        meta_rows.append([sid, 32.0, theta_val, theta_val + 13.0, 930.8, h_val, h_val, h_val])

        w0 = max(float(w_true_ev[idx]), 0.04)
        shift = shifts.get(f"{h_val}", 0.0)
        # Elastic + phonon (68 meV) + DHO magnon + optional phenomenological continuum (0.48 eV) + dd (1.40 eV) + bg
        el_gauss = (0.015 if h_val > 0.05 else 0.045) * np.exp(-0.5 * ((e_grid_ev - 0.002) / sig_inst_ev) ** 2)
        ph_gauss = 0.012 * np.exp(-0.5 * ((e_grid_ev - 0.068) / sig_inst_ev) ** 2)
        mag_raw = 0.025 * _dho_susceptibility_ev(e_grid_ev, w0, 0.075 + 0.12 * h_val, 32.0)
        mag_conv = _convolve_gaussian_mev(e_grid_ev, mag_raw, 104.0)
        cont_conv = (
            _convolve_gaussian_mev(e_grid_ev, 0.018 * _dho_susceptibility_ev(e_grid_ev, 0.48, 0.28, 32.0), 104.0)
            if include_continuum
            else 0.0
        )
        dd_gauss = 0.090 * np.exp(-0.5 * ((e_grid_ev - 1.40) / 0.12) ** 2)
        bg = 0.004
        y_tot = el_gauss + ph_gauss + mag_conv + cont_conv + dd_gauss + bg
        y_tot = np.maximum(y_tot + rng.normal(0.0, 0.0008, size=len(e_grid_ev)), 0.0)

        norm_row0.extend([sid, sid])
        norm_row1.extend(["energy_meV", "spc_normal"])
        # Store unshifted workbook energy_meV in descending order to mirror real TPS workbooks
        spec_columns_e.append(((e_grid_ev - shift) * 1000.0)[::-1])
        spec_columns_i.append(y_tot[::-1])

    norm_rows: list[list[Any]] = [norm_row0, norm_row1]
    for ri in range(len(e_grid_ev)):
        row_vals: list[Any] = []
        for ci in range(len(h_grid)):
            row_vals.append(round(float(spec_columns_e[ci][ri]), 5))
            row_vals.append(round(float(spec_columns_i[ci][ri]), 8))
        norm_rows.append(row_vals)

    _write_minimal_xlsx(xlsx_path, {"Metadata": meta_rows, "Normalized": norm_rows})
    cfg_payload = {
        "dataset_name": dataset_name,
        "data_category": "synthetic",
        "polarization": pol_in,
        "workbook_path": str(xlsx_path),
        "energy_shift_eV_by_H": shifts,
        "normalization": {"range_meV": [1000.0, 6000.0]},
        "plot": {"dd_mark_eV": [1.34, 1.45]},
        "fit": {"range_eV": [-0.20, 0.80], "resolution_eV": 0.104},
        "global_v3": {"resolution_fwhm_eV": 0.104, "temp_k": 32.0, "grid_step_eV": 0.005},
        "scans": scans_cfg,
    }
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    return cfg_path, xlsx_path


@dataclass(frozen=True)
class CuL3QScanPrediction:
    """Combined Cu L3-edge local dd/CT + collective LSWT q-scan prediction."""

    material: str
    h_values: np.ndarray
    magnon_dispersion_mev: np.ndarray
    w_loss_mev: np.ndarray
    magnon_q_map: np.ndarray
    dd_eloss_ev: np.ndarray
    dd_spectrum: np.ndarray
    dd_peaks_ev: list[float]
    evaluation_class: str
    provenance: str
    wall_time_s: float
    dd_condition: ScanCondition | None = None
    two_magnon_q_map: np.ndarray | None = None
    dd_q_map: np.ndarray | None = None


class CuL3QScanModel:
    """Cu L3-edge microscopic q-map and local dd/CT + optional 1/S two-magnon engine."""

    def __init__(
        self,
        material_preset: Literal["srcuo2", "slco"] = "srcuo2",
        j1_mev: float = 145.0,
        j2_mev: float = -6.0,
        crystal_field_ev: Sequence[float] | np.ndarray = (1.34, 1.65, 1.65, 0.0, 1.45),
        delta_ct_ev: float = 2.6,
        v_pd_ev: float = 1.45,
        resolution_fwhm_mev: float = 104.0,
        temperature_k: float = 32.0,
        two_theta_deg: float = 130.0,
        evaluation_class: str = "blind_prediction",
        *,
        ring_exchange_mev: float = 0.0,
        include_two_magnon: bool = False,
        pair_mesh: tuple[int, int] = (16, 16),
        dd_model: Literal["nio6_3d9_ct", "cuo4_bath"] = "nio6_3d9_ct",
        bath_config: CuO4BathConfig | None = None,
    ) -> None:
        self.material_preset = material_preset
        self.material = slco() if material_preset == "slco" else srcuo2()
        self.j1_mev = float(j1_mev)
        self.j2_mev = float(j2_mev)
        self.crystal_field_ev = np.asarray(crystal_field_ev, dtype=np.float64)
        self.delta_ct_ev = float(delta_ct_ev)
        self.v_pd_ev = float(v_pd_ev)
        self.resolution_fwhm_mev = float(resolution_fwhm_mev)
        self.temperature_k = float(temperature_k)
        self.two_theta_deg = float(two_theta_deg)
        self.evaluation_class = evaluation_class
        self.ring_exchange_mev = float(ring_exchange_mev)
        self.include_two_magnon = bool(include_two_magnon)
        self.pair_mesh = tuple(int(m) for m in pair_mesh)
        if dd_model not in ("nio6_3d9_ct", "cuo4_bath"):
            raise ValueError(f"Unsupported dd_model '{dd_model}'; expected 'nio6_3d9_ct' or 'cuo4_bath'.")
        self.dd_model = dd_model
        self.bath_config = bath_config

    def _build_spin_hamiltonian(self) -> SpinHamiltonian:
        if self.ring_exchange_mev == 0.0:
            return SpinHamiltonian.from_square_planes(self.material, self.j1_mev, self.j2_mev)
        bonds = []
        for label, strength, offsets in (
            ("J1", self.j1_mev, ((1, 0, 0), (0, 1, 0))),
            ("J2", self.j2_mev, ((1, 1, 0), (1, -1, 0))),
        ):
            if strength:
                bonds.extend(
                    ExchangeBond(i, i, dr, strength * np.eye(3), label)
                    for i in range(self.material.n_magnetic)
                    for dr in offsets
                )
        rings = [
            RingExchange(
                ((i, (0, 0, 0)), (i, (1, 0, 0)), (i, (1, 1, 0)), (i, (0, 1, 0))),
                self.ring_exchange_mev,
            )
            for i in range(self.material.n_magnetic)
        ]
        return SpinHamiltonian(self.material, bonds, ring_exchanges=rings).to_magnetic_supercell(
            [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        )

    def _build_dd_solver(self, ref: Any) -> NiOClusterRIXSModel | CuO4BathRIXSModel:
        if self.dd_model == "cuo4_bath":
            cfg_b = self.bath_config or CuO4BathConfig(
                bare_cf_hole_ev=self.crystal_field_ev,
                v_pd_ev=self.v_pd_ev,
                delta_ct_ev=self.delta_ct_ev,
                edge_energy_ev=930.8,
                zeta_3d_ev=ref.zeta_3d_ev,
                zeta_2p_ev=ref.zeta_2p_ev,
                gamma_ev=ref.core_hole_gamma_ev,
            )
            return CuO4BathRIXSModel(config=cfg_b)
        return NiOClusterRIXSModel(
            model_type="nio6_3d9_ct",
            crystal_field_ev=self.crystal_field_ev,
            zeta_3d_ev=ref.zeta_3d_ev,
            zeta_2p_ev=ref.zeta_2p_ev,
            edge_energy_ev=930.8,
            gamma_ev=ref.core_hole_gamma_ev,
            F0_dd_ev=7.5,
            F2_dd_ev=0.75 * ref.F2_dd_hf_ev,
            F4_dd_ev=0.75 * ref.F4_dd_hf_ev,
            F0_dp_ev=8.2,
            F2_dp_ev=0.75 * ref.F2_dp_hf_ev,
            G1_dp_ev=0.75 * ref.G1_dp_hf_ev,
            G3_dp_ev=0.75 * ref.G3_dp_hf_ev,
            delta_ct_ev=self.delta_ct_ev,
            v_pd_ev=self.v_pd_ev,
        )

    def predict(
        self,
        h_values: Sequence[float] = (0.035, 0.07, 0.105, 0.14, 0.175, 0.21, 0.245, 0.28, 0.315),
        pol_in: str = "sigma",
        w_loss_mev: np.ndarray | None = None,
        dd_eloss_ev: np.ndarray | None = None,
    ) -> CuL3QScanPrediction:
        from mattercu.electronic.abinitio_params import get_atomic_edge_reference

        t0 = time.perf_counter()
        ref = get_atomic_edge_reference("Cu_L3")
        w_mag = np.linspace(0.0, 420.0, 106) if w_loss_mev is None else np.asarray(w_loss_mev, dtype=np.float64)
        e_dd = np.linspace(0.80, 3.10, 116) if dd_eloss_ev is None else np.asarray(dd_eloss_ev, dtype=np.float64)

        local_solver = self._build_dd_solver(ref)
        from scipy.signal import find_peaks

        h_arr = np.asarray(h_values, dtype=float)
        if h_arr.ndim != 1 or not len(h_arr):
            raise ValueError("Supply at least one in-plane scan coordinate")
        q_struct = np.column_stack([h_arr, h_arr, np.zeros_like(h_arr)])
        scans = []
        for q in q_struct:
            geom, l_actual = geometry_for_inplane_q(q, self.material, local_solver.edge_energy_ev, self.two_theta_deg)
            scans.append(ScanCondition(local_solver.edge_energy_ev, [q[0], q[1], l_actual], geom,
                                       pol_in=pol_in, pol_out="unpolarized", temperature_k=self.temperature_k))
        ham = self._build_spin_hamiltonian()
        cfg = PredictionConfig(material=self.material.name, edge="Cu_L3")
        cfg.instrument.normalization = "none"
        cfg.instrument.resolution_fwhm_mev = self.resolution_fwhm_mev
        cfg.channels.local_model_type = self.dd_model
        cfg.channels.include_local_multiplet = False
        cfg.channels.intrinsic_final_fwhm_ev = 0.
        magnetic = evaluate_scan(cfg, ForwardInputs(cluster=local_solver, spin_hamiltonian=ham,
                                                     loss_centers_ev=w_mag/1000),
                                 scans, bin_edges_from_centers(w_mag/1000))
        q_mag = np.array([s.q_rlu for s in scans]) @ np.asarray(ham.material.metadata["supercell_matrix"]).T
        disp_mev = LSWTSolver(ham).solve(q_mag, temperature_K=self.temperature_k).energies_mev.mean(axis=1)

        two_magnon_map: np.ndarray | None = None
        if self.include_two_magnon:
            edges_mag_ev = bin_edges_from_centers(w_mag / 1000.0)
            widths_mev = np.diff(edges_mag_ev) * 1000.0
            two_magnon_rows = []
            for q_m in q_mag:
                op_o2 = endpoint_exchange_operator(ham, q_m)
                blk = pair_response(
                    ham,
                    {"O2": op_o2},
                    q_m,
                    edges_mag_ev,
                    mesh=self.pair_mesh,
                    temperature_k=self.temperature_k,
                    interaction=True,
                )
                raw_density = np.real(blk.contract([1.0])) / widths_mev
                conv_row = _convolve_gaussian_mev(w_mag / 1000.0, raw_density, self.resolution_fwhm_mev)
                two_magnon_rows.append(np.maximum(conv_row, 0.0))
            two_magnon_map = np.asarray(two_magnon_rows, dtype=np.float64)

        cfg.channels.include_local_multiplet = True
        cfg.channels.include_collective_magnon = False
        cfg.channels.intrinsic_final_fwhm_ev = .05
        cfg.channels.exclude_local_gs_manifold_dim = 2
        dd_q_map: np.ndarray | None = None
        if self.dd_model == "cuo4_bath":
            local_all = evaluate_scan(cfg, ForwardInputs(local_solver=local_solver, loss_centers_ev=e_dd),
                                      scans, bin_edges_from_centers(e_dd))
            dd_q_map = np.asarray(local_all.instrument_spectrum, dtype=np.float64)
            dd_scan = scans[len(scans) // 2]
            dd_conv = dd_q_map[len(scans) // 2]
        else:
            dd_scan = scans[len(scans) // 2]
            local = evaluate_scan(cfg, ForwardInputs(local_solver=local_solver, loss_centers_ev=e_dd),
                                  dd_scan, bin_edges_from_centers(e_dd))
            dd_conv = local.instrument_spectrum[0]
        pk_idx, _ = find_peaks(dd_conv, prominence=.05*dd_conv.max())
        dd_peaks = [float(e_dd[i]) for i in pk_idx] or [float(e_dd[int(np.argmax(dd_conv))])]
        return CuL3QScanPrediction(
            material=self.material.name,
            h_values=h_arr,
            magnon_dispersion_mev=disp_mev,
            w_loss_mev=w_mag,
            magnon_q_map=magnetic.instrument_spectrum / 1000,
            dd_eloss_ev=e_dd,
            dd_spectrum=dd_conv, dd_condition=dd_scan,
            dd_peaks_ev=dd_peaks,
            evaluation_class=self.evaluation_class,
            provenance=f"mode_a_{self.dd_model}_plus_lswt" if self.evaluation_class == "blind_prediction" else "reproduction_or_calibration",
            wall_time_s=round(time.perf_counter() - t0, 4),
            two_magnon_q_map=two_magnon_map,
            dd_q_map=dd_q_map,
        )


@dataclass(frozen=True)
class QScanInversionSummary:
    """Multi-component decomposition + LSWT exchange fit + negative-result residual summary."""

    dataset_name: str
    evaluation_class: str
    provenance_components: dict[str, str]
    h_values: list[float]
    fitted_magnon_w0_mev: list[float]
    fitted_magnon_gamma_mev: list[float]
    fitted_continuum_center_mev: list[float]
    lswt_fit_j1_mev: float
    lswt_fit_j2_mev: float
    lswt_dispersion_mev: list[float]
    full_model_rmse: float
    single_magnon_only_high_window_rmse: float
    continuum_full_model_high_window_rmse: float
    per_q_details: list[dict[str, Any]]
    wall_time_s: float

    model: str = "phenomenological_continuum_approximation"
    split: str = "in_sample"
    private: bool = False

    def to_dict(self) -> dict[str, Any]:
        if self.private:
            return dict(model=self.model, evaluation_class=self.evaluation_class, split=self.split,
                        n_scans=len(self.h_values), full_model_rmse=self.full_model_rmse,
                        single_magnon_only_high_window_rmse=self.single_magnon_only_high_window_rmse,
                        continuum_full_model_high_window_rmse=self.continuum_full_model_high_window_rmse)
        return {
            "model": self.model, "split": self.split,
            "dataset_name": self.dataset_name,
            "evaluation_class": self.evaluation_class,
            "provenance_components": self.provenance_components,
            "h_values": self.h_values,
            "fitted_magnon_w0_mev": self.fitted_magnon_w0_mev,
            "fitted_magnon_gamma_mev": self.fitted_magnon_gamma_mev,
            "fitted_continuum_center_mev": self.fitted_continuum_center_mev,
            "lswt_fit_j1_mev": self.lswt_fit_j1_mev,
            "lswt_fit_j2_mev": self.lswt_fit_j2_mev,
            "lswt_dispersion_mev": self.lswt_dispersion_mev,
            "full_model_rmse": self.full_model_rmse,
            "single_magnon_only_high_window_rmse": self.single_magnon_only_high_window_rmse,
            "continuum_full_model_high_window_rmse": self.continuum_full_model_high_window_rmse,
            "per_q_details": self.per_q_details,
            "wall_time_s": self.wall_time_s,
        }


class CuL3VirtualSpectrometerInverter:
    """Issue #8 M5 full-spectrum decomposition and LSWT dispersion inverter."""

    model = "phenomenological_continuum_approximation"
    evaluation_class = "reproduction_or_calibration"

    def __init__(
        self,
        resolution_fwhm_mev: float = 104.0,
        temperature_k: float = 32.0,
        *,
        include_phonon: bool = False,
        wide_zero_loss_bounds_ev: tuple[float, float] = (-0.14, 0.04),
    ) -> None:
        self.resolution_fwhm_mev = float(resolution_fwhm_mev)
        self.temperature_k = float(temperature_k)
        self.include_phonon = bool(include_phonon)
        self.wide_zero_loss_bounds_ev = (float(wide_zero_loss_bounds_ev[0]), float(wide_zero_loss_bounds_ev[1]))

    def _forward_components(self, e_ev: np.ndarray, p: np.ndarray, include_continuum: bool = True) -> dict[str, np.ndarray]:
        """Params: [a_el, x0_el, a_ph, e_ph, a_mag, w0_mag, gam_mag, a_cont, w0_cont, gam_cont, bg0]."""
        sig_inst = (self.resolution_fwhm_mev / 1000.0) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        elastic = p[0] * np.exp(-0.5 * ((e_ev - p[1]) / sig_inst) ** 2)
        phonon = p[2] * np.exp(-0.5 * ((e_ev - p[3]) / sig_inst) ** 2)
        mag_raw = p[4] * _dho_susceptibility_ev(e_ev, p[5], p[6], self.temperature_k)
        magnon = _convolve_gaussian_mev(e_ev, mag_raw, self.resolution_fwhm_mev)
        if include_continuum:
            cont_raw = p[7] * _dho_susceptibility_ev(e_ev, p[8], p[9], self.temperature_k)
            continuum = _convolve_gaussian_mev(e_ev, cont_raw, self.resolution_fwhm_mev)
        else:
            continuum = np.zeros_like(e_ev)
        bg = np.full_like(e_ev, p[10])
        total = elastic + phonon + magnon + continuum + bg
        return {
            "total": total,
            "elastic": elastic,
            "phonon": phonon,
            "magnon": magnon,
            "continuum": continuum,
            "background": bg,
        }

    def score_frozen(self, benchmark: FrozenExperimentalBenchmark, parameters, *, condition: ScanCondition,
                     calibration_ids: Sequence[str], sample_id: str, composition: str):
        """Score independently frozen DHO parameters without a target fit or amplitude profiling."""
        params = np.asarray(parameters, float)
        if not calibration_ids or params.shape != (11,) or not np.isfinite(params).all():
            raise ValueError("Frozen DHO scoring requires eleven parameters and calibration dataset IDs")
        if not benchmark.data_sha256 or benchmark.data_sha256 != benchmark.compute_data_sha256():
            raise ProvenanceViolationError("Frozen comparator benchmark hash mismatch")
        frozen = dict(parameters=params.tolist(), condition=condition.to_dict(), calibration_ids=list(calibration_ids),
                      resolution_fwhm_mev=self.resolution_fwhm_mev, composition=composition, sample_id=sample_id)
        digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        if digest != benchmark.expected_config_sha256:
            raise ProvenanceViolationError("Frozen DHO calibration hash mismatch")
        if (benchmark.scan_condition is None or condition.to_dict() != benchmark.scan_condition.to_dict()
                or condition.temperature_k != self.temperature_k or self.resolution_fwhm_mev != benchmark.exp_resolution_fwhm_mev
                or not sample_id or sample_id != benchmark.sample_id or not composition or composition != benchmark.composition):
            raise ProvenanceViolationError("Frozen DHO sample or scan coordinates mismatch")
        split = "in_sample" if benchmark.dataset_id in calibration_ids else "held_out"
        if split == "held_out" and any(benchmark.metadata.get(k) for k in
                                       ("energy_shift_ev", "target_derived_shift", "target_exchange_fit")):
            raise ProvenanceViolationError("Target calibration in held-out DHO comparison")
        if not np.isfinite(benchmark.intensity_scale) or benchmark.intensity_scale <= 0:
            raise ValueError("Frozen DHO intensity scale must be positive")
        label = dict(model=self.model, evaluation_class=self.evaluation_class, split=split)
        if benchmark.eloss_ev is None or benchmark.intensity is None:
            return dict(**label, status="not_evaluated", reason="Missing measured spectrum")
        pred = self._forward_components(benchmark.eloss_ev, params)["total"] * benchmark.intensity_scale
        windows = score_energy_windows(benchmark.eloss_ev, pred, benchmark.intensity, errors=benchmark.intensity_err,
                                       covariance=benchmark.covariance, mask=benchmark.mask, private=benchmark.private,
                                       reference_peaks=benchmark.peak_positions_ev or None)
        return dict(**label, status="evaluated", windows=windows)

    def fit_dataset(self, dataset: RXISQScanDataset, e_fit_window: tuple[float, float] = (-0.20, 0.80)) -> QScanInversionSummary:
        t0 = time.perf_counter()
        if self.include_phonon:
            return self._fit_dataset_joint_phonon(dataset, e_fit_window=e_fit_window, t0=t0)

        grid_ev = np.linspace(float(e_fit_window[0]), float(e_fit_window[1]), 201)

        h_list: list[float] = []
        w0_list: list[float] = []
        gam_list: list[float] = []
        cont_list: list[float] = []
        details: list[dict[str, Any]] = []
        rmses: list[float] = []
        high_only_rmses: list[float] = []
        high_full_rmses: list[float] = []

        lb = np.array([0.0, -0.02, 0.0, 0.04, 0.0, 0.05, 0.02, 0.0, 0.32, 0.15, 0.0], dtype=float)
        ub = np.array([1.0, 0.02, 1.0, 0.095, 1.0, 0.42, 0.28, 1.0, 0.68, 0.55, 0.2], dtype=float)

        for scan_meta, bench in zip(dataset.scans, dataset.benchmarks):
            assert bench.eloss_ev is not None and bench.intensity is not None
            y_obs = np.interp(grid_ev, bench.eloss_ev, bench.intensity)
            y_scale = max(float(np.max(y_obs)), 1e-12)
            y_norm = y_obs / y_scale

            p0 = np.array(
                [0.25, 0.0, 0.10, 0.068, 0.04, min(0.08 + 0.8 * scan_meta.H, 0.35), 0.10, 0.03, 0.48, 0.30, float(np.min(y_norm))],
                dtype=float,
            )
            p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)
            fit_full = least_squares(
                lambda x: self._forward_components(grid_ev, x, include_continuum=True)["total"] - y_norm,
                p0,
                bounds=(lb, ub),
                max_nfev=220,
            )
            comps = self._forward_components(grid_ev, fit_full.x, include_continuum=True)
            comps_nocont = self._forward_components(grid_ev, fit_full.x, include_continuum=False)

            overlap = (grid_ev >= bench.eloss_ev[0]) & (grid_ev <= bench.eloss_ev[-1])
            scores = score_energy_windows(grid_ev, comps["total"], y_norm, mask=overlap, private=bench.private)
            ablated = score_energy_windows(grid_ev, comps_nocont["total"], y_norm, mask=overlap, private=bench.private)
            rmse_full = scores["full"]["rmse"]
            rmse_hi_full = scores["continuum"]["rmse"]
            rmse_hi_nocont = ablated["continuum"]["rmse"]

            h_val = float(scan_meta.H)
            w0_mev = float(fit_full.x[5] * 1000.0)
            gam_mev = float(fit_full.x[6] * 1000.0)
            cont_mev = float(fit_full.x[8] * 1000.0)

            h_list.append(h_val)
            w0_list.append(w0_mev)
            gam_list.append(gam_mev)
            cont_list.append(cont_mev)
            rmses.append(rmse_full)
            high_full_rmses.append(rmse_hi_full)
            high_only_rmses.append(rmse_hi_nocont)
            details.append(
                {
                    "scan_id": scan_meta.scan_id,
                    "H": h_val,
                    "magnon_w0_mev": w0_mev,
                    "magnon_gamma_mev": gam_mev,
                    "continuum_center_mev": cont_mev,
                    "elastic_x0_mev": float(fit_full.x[1] * 1000.0),
                    "rmse": rmse_full,
                    "high_window_rmse_full": rmse_hi_full,
                    "high_window_rmse_single_magnon_only": rmse_hi_nocont,
                    "grid_ev": grid_ev.tolist(),
                    "observed_norm": y_norm.tolist(),
                    "fitted_total_norm": comps["total"].tolist(),
                    "fitted_magnon_norm": comps["magnon"].tolist(),
                    "fitted_continuum_norm": comps["continuum"].tolist(),
                }
            )

        # Fit effective 2D square-lattice (J1, J2) LSWT dispersion to extracted magnon peaks
        h_arr = np.asarray(h_list, dtype=np.float64)
        w_arr = np.asarray(w0_list, dtype=np.float64)

        def _lswt_disp(j1_val: float, j2_val: float) -> np.ndarray:
            ham = SpinHamiltonian.heisenberg_square(J1=float(j1_val), J2=float(j2_val), spin=0.5, magnetic_cell="sqrt2")
            sc_m = np.asarray(ham.material.metadata["supercell_matrix"], dtype=np.float64)
            qm = np.column_stack([h_arr, h_arr, np.zeros_like(h_arr)]) @ sc_m.T
            kp = KPath(q_rlu=qm, distance=h_arr, tick_positions=[float(h_arr[0])], tick_labels=["HH"], points_rlu=qm[:1])
            res = LSWTSolver(ham).solve(kp, temperature_K=self.temperature_k)
            return np.mean(res.energies_mev, axis=1)

        fit_j = least_squares(
            lambda jj: _lswt_disp(jj[0], jj[1]) - w_arr,
            np.array([145.0, -5.0], dtype=float),
            bounds=(np.array([60.0, -40.0]), np.array([260.0, 20.0])),
            max_nfev=60,
        )
        j1_fit = float(fit_j.x[0])
        j2_fit = float(fit_j.x[1])
        disp_fit = _lswt_disp(j1_fit, j2_fit)

        return QScanInversionSummary(
            dataset_name=dataset.dataset_name,
            evaluation_class="reproduction_or_calibration",
            provenance_components={
                "single_magnon": "physical_dho_and_lswt_spin_hamiltonian",
                "elastic_phonon_background": "nuisance_instrument_and_lattice_calibration",
                "high_energy_continuum": "phenomenological_continuum_approximation",
            },
            h_values=h_list,
            fitted_magnon_w0_mev=w0_list,
            fitted_magnon_gamma_mev=gam_list,
            fitted_continuum_center_mev=cont_list,
            lswt_fit_j1_mev=j1_fit,
            lswt_fit_j2_mev=j2_fit,
            lswt_dispersion_mev=[float(x) for x in disp_fit],
            full_model_rmse=float(np.mean(rmses)),
            single_magnon_only_high_window_rmse=float(np.mean(high_only_rmses)),
            continuum_full_model_high_window_rmse=float(np.mean(high_full_rmses)),
            per_q_details=[] if any(b.private for b in dataset.benchmarks) else details,
            private=any(b.private for b in dataset.benchmarks),
            wall_time_s=round(time.perf_counter() - t0, 4),
        )

    def _fit_dataset_joint_phonon(
        self,
        dataset: RXISQScanDataset,
        *,
        e_fit_window: tuple[float, float],
        t0: float,
    ) -> QScanInversionSummary:
        """Joint global optical-phonon + wide elastic zero-loss calibration across all q."""
        lo_ev, hi_ev = float(e_fit_window[0]), float(e_fit_window[1])
        grid_ev = np.linspace(lo_ev, hi_ev, 201)
        sig_inst = (self.resolution_fwhm_mev / 1000.0) / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        obs_norm: list[np.ndarray] = []
        for bench in dataset.benchmarks:
            assert bench.eloss_ev is not None and bench.intensity is not None
            y_obs = np.interp(grid_ev, bench.eloss_ev, bench.intensity)
            y_norm = y_obs / max(float(np.max(y_obs)), 1e-12)
            obs_norm.append(y_norm)

        # Shared globals: [w_ph_ev, w_cont_ev, gam_cont_ev]
        # Per-scan (8 params): [x0_el, a_el, a_ph, a_mag, w0_mag, gam_mag, a_cont, bg0]
        x0_lo, x0_hi = self.wide_zero_loss_bounds_ev
        p0_list = [0.075, 0.48, 0.35]
        lb_list = [0.045, 0.32, 0.15]
        ub_list = [0.115, 0.68, 0.58]
        for s_meta, yn in zip(dataset.scans, obs_norm):
            p0_list += [0.0, 0.30, 0.15, 0.15, min(0.10 + 0.7 * s_meta.H, 0.34), 0.12, 0.08, float(np.min(yn))]
            lb_list += [x0_lo, 0.0, 0.0, 0.0, 0.05, 0.02, 0.0, 0.0]
            ub_list += [x0_hi, 1.2, 1.2, 1.2, 0.42, 0.28, 1.2, 0.25]

        p0 = np.clip(np.asarray(p0_list, dtype=float), np.asarray(lb_list) + 1e-6, np.asarray(ub_list) - 1e-6)
        lb = np.asarray(lb_list, dtype=float)
        ub = np.asarray(ub_list, dtype=float)

        def _scan_comps(pars: np.ndarray, idx: int, *, include_cont: bool) -> dict[str, np.ndarray]:
            w_ph, w_c, g_c = float(pars[0]), float(pars[1]), float(pars[2])
            x0, a_el, a_ph, a_m, w0, gam, a_c, bg0 = [float(v) for v in pars[3 + 8 * idx : 3 + 8 * (idx + 1)]]
            e_cal = grid_ev - x0
            elastic = a_el * np.exp(-0.5 * (e_cal / sig_inst) ** 2)
            phonon = a_ph * np.exp(-0.5 * ((e_cal - w_ph) / sig_inst) ** 2)
            magnon = _convolve_gaussian_mev(grid_ev, a_m * _dho_susceptibility_ev(e_cal, w0, gam, self.temperature_k), self.resolution_fwhm_mev)
            if include_cont:
                continuum = _convolve_gaussian_mev(grid_ev, a_c * _dho_susceptibility_ev(e_cal, w_c, g_c, self.temperature_k), self.resolution_fwhm_mev)
            else:
                continuum = np.zeros_like(grid_ev)
            bg = np.full_like(grid_ev, bg0)
            return {
                "total": elastic + phonon + magnon + continuum + bg,
                "elastic": elastic,
                "phonon": phonon,
                "magnon": magnon,
                "continuum": continuum,
                "background": bg,
            }

        def _resid(pars: np.ndarray) -> np.ndarray:
            return np.concatenate([_scan_comps(pars, i, include_cont=True)["total"] - obs_norm[i] for i in range(len(obs_norm))])

        sol = least_squares(_resid, p0, bounds=(lb, ub), max_nfev=450)
        w_ph_fit = float(sol.x[0])
        w_cont_fit = float(sol.x[1])

        h_list, w0_list, gam_list, cont_list = [], [], [], []
        details: list[dict[str, Any]] = []
        rmses, high_only_rmses, high_full_rmses = [], [], []
        for i, (scan_meta, bench, yn) in enumerate(zip(dataset.scans, dataset.benchmarks, obs_norm)):
            assert bench.eloss_ev is not None
            comps = _scan_comps(sol.x, i, include_cont=True)
            comps_noc = _scan_comps(sol.x, i, include_cont=False)
            overlap = (grid_ev >= bench.eloss_ev[0]) & (grid_ev <= bench.eloss_ev[-1])
            scores = score_energy_windows(grid_ev, comps["total"], yn, mask=overlap, private=bench.private)
            ablated = score_energy_windows(grid_ev, comps_noc["total"], yn, mask=overlap, private=bench.private)

            x0_i = float(sol.x[3 + 8 * i])
            w0_mev = float(sol.x[3 + 8 * i + 4] * 1000.0)
            gam_mev = float(sol.x[3 + 8 * i + 5] * 1000.0)
            h_list.append(float(scan_meta.H))
            w0_list.append(w0_mev)
            gam_list.append(gam_mev)
            cont_list.append(float(w_cont_fit * 1000.0))
            rmses.append(scores["full"]["rmse"])
            high_full_rmses.append(scores["continuum"]["rmse"])
            high_only_rmses.append(ablated["continuum"]["rmse"])
            details.append(
                {
                    "scan_id": scan_meta.scan_id,
                    "H": float(scan_meta.H),
                    "magnon_w0_mev": w0_mev,
                    "magnon_gamma_mev": gam_mev,
                    "continuum_center_mev": float(w_cont_fit * 1000.0),
                    "elastic_x0_mev": x0_i * 1000.0,
                    "fitted_phonon_center_mev": w_ph_fit * 1000.0,
                    "rmse": scores["full"]["rmse"],
                    "high_window_rmse_full": scores["continuum"]["rmse"],
                    "high_window_rmse_single_magnon_only": ablated["continuum"]["rmse"],
                    "grid_ev": grid_ev.tolist(),
                    "observed_norm": yn.tolist(),
                    "fitted_total_norm": comps["total"].tolist(),
                    "fitted_magnon_norm": comps["magnon"].tolist(),
                    "fitted_continuum_norm": comps["continuum"].tolist(),
                }
            )

        h_arr = np.asarray(h_list, dtype=np.float64)
        w_arr = np.asarray(w0_list, dtype=np.float64)

        def _lswt_disp(j1_val: float, j2_val: float) -> np.ndarray:
            ham = SpinHamiltonian.heisenberg_square(J1=float(j1_val), J2=float(j2_val), spin=0.5, magnetic_cell="sqrt2")
            sc_m = np.asarray(ham.material.metadata["supercell_matrix"], dtype=np.float64)
            qm = np.column_stack([h_arr, h_arr, np.zeros_like(h_arr)]) @ sc_m.T
            kp = KPath(q_rlu=qm, distance=h_arr, tick_positions=[float(h_arr[0])], tick_labels=["HH"], points_rlu=qm[:1])
            return np.mean(LSWTSolver(ham).solve(kp, temperature_K=self.temperature_k).energies_mev, axis=1)

        fit_j = least_squares(
            lambda jj: _lswt_disp(jj[0], jj[1]) - w_arr,
            np.array([145.0, -5.0], dtype=float),
            bounds=(np.array([60.0, -40.0]), np.array([260.0, 20.0])),
            max_nfev=60,
        )
        j1_fit, j2_fit = float(fit_j.x[0]), float(fit_j.x[1])
        disp_fit = _lswt_disp(j1_fit, j2_fit)

        return QScanInversionSummary(
            dataset_name=dataset.dataset_name,
            evaluation_class="reproduction_or_calibration",
            provenance_components={
                "single_magnon": "physical_dho_and_lswt_spin_hamiltonian",
                "elastic_phonon_background": "joint_global_phonon_and_wide_zero_loss_calibration",
                "high_energy_continuum": "phenomenological_continuum_approximation",
            },
            h_values=h_list,
            fitted_magnon_w0_mev=w0_list,
            fitted_magnon_gamma_mev=gam_list,
            fitted_continuum_center_mev=cont_list,
            lswt_fit_j1_mev=j1_fit,
            lswt_fit_j2_mev=j2_fit,
            lswt_dispersion_mev=[float(x) for x in disp_fit],
            full_model_rmse=float(np.mean(rmses)),
            single_magnon_only_high_window_rmse=float(np.mean(high_only_rmses)),
            continuum_full_model_high_window_rmse=float(np.mean(high_full_rmses)),
            per_q_details=[] if any(b.private for b in dataset.benchmarks) else details,
            private=any(b.private for b in dataset.benchmarks),
            wall_time_s=round(time.perf_counter() - t0, 4),
        )
