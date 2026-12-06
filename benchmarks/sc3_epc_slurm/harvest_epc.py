import hashlib, json, math
from pathlib import Path
import re

BASE = Path.home() / "mattercu_work/runs/issue31_sc3_epc"
RY_TO_MEV = 13605.693122994


def fhash(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def parse_a2f(p: Path):
    omegas, vals = [], []
    for line in p.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                w_val = float(parts[0]) * RY_TO_MEV
                a_val = float(parts[1])
                if not (math.isfinite(w_val) and math.isfinite(a_val)):
                    continue
                omegas.append(w_val)
                vals.append(max(a_val, 0.0))
            except ValueError:
                pass
    return omegas, vals


def parse_lambda_file(p: Path):
    rows = []
    for line in p.read_text(errors="ignore").splitlines():
        m = re.search(
            r"Broadening\s+([0-9.]+)\s+lambda\s+([0-9.+-eEdD]+)\s+dos\(Ef\)\s+([0-9.+-eEdD]+)\s+omega_ln\s+\[K\]\s+([0-9.+-eEdD]+)",
            line,
        )
        if m:
            try:
                lam = float(m.group(2))
                dos = float(m.group(3))
                wln = float(m.group(4))
                if not (math.isfinite(lam) and math.isfinite(dos) and math.isfinite(wln)):
                    continue
                rows.append({
                    "broadening_ry": float(m.group(1)),
                    "lambda_ep": lam,
                    "dos_ef_states_ry": dos,
                    "omega_log_k": wln,
                })
            except ValueError:
                pass
    return rows


def parse_freq_stats(p: Path):
    lines = p.read_text(errors="ignore").splitlines()[1:]
    vals = []
    for l in lines:
        parts = l.split()
        if len(parts) == 4:
            continue
        for x in parts:
            try:
                vals.append(float(x))
            except ValueError:
                pass
    return {
        "n_vals": len(vals),
        "min_cm1": float(min(vals)) if vals else None,
        "max_cm1": float(max(vals)) if vals else None,
        "n_imaginary_lt_m5_cm1": int(sum(1 for v in vals if v < -5.0)),
    }


def parse_pressure_kbar(p: Path | None):
    if p is None or not p.exists():
        return None
    m = re.findall(r"P=\s*([0-9.+\-]+)", p.read_text(errors="ignore"))
    return float(m[-1]) * 0.1 if m else None


def parse_epw_aniso(p: Path):
    if not p.exists():
        return {"epw_present": True, "epw_converged": False}
    txt = p.read_text(errors="ignore")
    lam = re.findall(r"Electron-phonon coupling strength\s*=\s*([0-9.+-eEdD]+)", txt)
    wlog = re.findall(r"Logarithmic average frequency\s*=\s*([0-9.+-eEdD]+)\s*K", txt)
    tc_ad = re.findall(r"Estimated Tc\s*=\s*([0-9.+-eEdD]+)\s*K", txt)
    aniso_gaps = re.findall(r"temp\(K\)\s*=\s*([0-9.+-]+).*?gap.*?=\s*([0-9.+-eEdD]+)", txt, flags=re.IGNORECASE)
    done = "EPW          :" in txt or "JOB DONE." in txt
    return {
        "epw_present": True,
        "epw_converged": bool(done and lam),
        "lambda_epw": float(lam[-1].replace("D", "E")) if lam else None,
        "omega_log_epw_k": float(wlog[-1].replace("D", "E")) if wlog else None,
        "tc_ad_epw_k": float(tc_ad[-1].replace("D", "E")) if tc_ad else None,
        "aniso_gap_samples": len(aniso_gaps),
    }


def resolve_scf_pair(cdir: Path):
    scf_in_opts = [p for p in (cdir / "scf.in", cdir / "scf_dense.in", cdir.parent / "scf_dense.in") if p.exists()]
    scf_out_opts = [p for p in (cdir / "scf.out", cdir / "scf_dense.out", cdir.parent / "scf_dense.out") if p.exists()]
    return scf_in_opts[0], (scf_out_opts[0] if scf_out_opts else None)


upf_hashes = {
    p.name: fhash(p)
    for p in sorted((BASE / "pseudo_nc").glob("*.upf"))
    if p.stem in {"Al", "Cu", "Pb", "Nb", "Mg", "B", "H", "S", "La"}
}

spectra = {}
materials = {}

cases = [
    ("al_fcc_0gpa", BASE / "01b_al_ec80_q6", "al80", ["Al.upf"], "a2F.dos5"),
    ("cu_fcc_0gpa", BASE / "02_cu_ctrl", "cu", ["Cu.upf"], "a2F.dos5"),
    ("pb_fcc_0gpa", BASE / "03_pb_holdout", "pb", ["Pb.upf"], "a2F.dos5"),
    ("nb_bcc_0gpa", BASE / "04_nb_holdout", "nb", ["Nb.upf"], "a2F.dos4"),
    ("mgb2_p6mmm_0gpa", BASE / "05_mgb2_holdout", "mgb2", ["Mg.upf", "B.upf"], "a2F.dos4"),
    ("h3s_im3m_200gpa", BASE / "06_h3s_d3s_200gpa", "h3s", ["H.upf", "S.upf"], "a2F.dos5"),
    ("d3s_im3m_200gpa", BASE / "06_h3s_d3s_200gpa/d3s", "d3s", ["H.upf", "S.upf"], "a2F.dos5"),
    ("lah10_fm3m_170gpa", BASE / "07_lah10_170gpa", "lah10", ["La.upf", "H.upf"], None),
]

for mid, cdir, prefix, upfs, a2f_name in cases:
    scf_p, scf_out = resolve_scf_pair(cdir)
    ph_file = cdir / (f"ph_{prefix}.in" if (cdir / f"ph_{prefix}.in").exists() else "ph.in")
    freq_file = cdir / f"{prefix}.freq"
    lam_file = cdir / "lambda"
    a2f_file = (cdir / a2f_name) if a2f_name else None

    freq_stats = parse_freq_stats(freq_file) if freq_file.exists() else {}
    lam_rows = parse_lambda_file(lam_file) if lam_file.exists() else []
    p_gpa = parse_pressure_kbar(scf_out)
    epw_info = parse_epw_aniso(cdir / "epw_run/epw.out") if (cdir / "epw_run/epw.out").exists() else {}

    chosen_idx = 4 if (a2f_name == "a2F.dos5" and len(lam_rows) >= 5) else (3 if len(lam_rows) >= 4 else -1)
    lam_sel = lam_rows[chosen_idx] if lam_rows else {}

    in_cat = (scf_p.read_text() + ph_file.read_text()).encode("utf-8")
    in_sha = hashlib.sha256(in_cat).hexdigest()

    w, f = parse_a2f(a2f_file) if (a2f_file is not None and a2f_file.exists()) else ([], [])
    has_real = bool(len(w) >= 20 and lam_rows)
    blocker = None
    if mid == "lah10_fm3m_170gpa" or (freq_stats.get("n_imaginary_lt_m5_cm1", 0) > 40 and not has_real):
        has_real = False
        blocker = (
            f"harmonic_dfpt_imaginary_modes ({freq_stats.get('n_imaginary_lt_m5_cm1', 0)} modes, "
            f"min={freq_stats.get('min_cm1', 0.0):.1f} cm-1); requires anharmonic SSCHA"
        )
    elif freq_stats.get("n_imaginary_lt_m5_cm1", 0) > 0:
        blocker = (
            f"soft_harmonic_boundary_mode (min={freq_stats.get('min_cm1'):.1f} cm-1; "
            "anharmonic SSCHA shifts lambda down)"
        )

    materials[mid] = {
        "has_real_dfpt_epw_data": has_real,
        "code_version": "QE-7.6 (conda mattercu_abinitio, phy-gpus)",
        "upf_sha256s": {u: upf_hashes[u] for u in upfs if u in upf_hashes},
        "input_sha256": in_sha,
        "dft_pressure_gpa": p_gpa,
        "phonon_stats": freq_stats,
        "lambda_broadening_table": lam_rows,
        "lambda_ep": lam_sel.get("lambda_ep"),
        "omega_log_k": lam_sel.get("omega_log_k"),
        "epw_summary": epw_info,
        "blocker_reason": blocker,
    }
    if has_real:
        spectra[mid] = {
            "source_file": f"{cdir.name}/{a2f_file.name}",
            "source_sha256": fhash(a2f_file),
            "lambda_qe": lam_sel.get("lambda_ep"),
            "omega_log_qe_k": lam_sel.get("omega_log_k"),
            "omega_mev": [round(float(x), 5) for x in w],
            "a2f": [round(float(y), 8) for y in f],
        }

for extra_key, cdir, prefix, fname in (
    ("al_ec60_q4", BASE / "01a_al_ec60_q4", "al60", "a2F.dos5"),
    ("al_ec80_q6", BASE / "01b_al_ec80_q6", "al80", "a2F.dos5"),
    ("h3s_stable_260gpa", BASE / "06b_h3s_d3s_stable", "h3s", "a2F.dos5"),
    ("d3s_stable_260gpa", BASE / "06b_h3s_d3s_stable/d3s", "d3s", "a2F.dos5"),
):
    a2p = cdir / fname
    lp = cdir / "lambda"
    fp = cdir / f"{prefix}.freq"
    _, scf_out = resolve_scf_pair(cdir)
    if a2p.exists() and lp.exists():
        lr = parse_lambda_file(lp)
        w, f = parse_a2f(a2p)
        if lr and len(w) >= 20:
            sel = lr[4] if len(lr) >= 5 else lr[-1]
            spectra[extra_key] = {
                "source_file": f"{cdir.name}/{a2p.name}",
                "source_sha256": fhash(a2p),
                "lambda_qe": sel["lambda_ep"],
                "omega_log_qe_k": sel["omega_log_k"],
                "dft_pressure_gpa": parse_pressure_kbar(scf_out),
                "phonon_stats": parse_freq_stats(fp) if fp.exists() else {},
                "omega_mev": [round(float(x), 5) for x in w],
                "a2f": [round(float(y), 8) for y in f],
            }

out_dir = BASE / "harvested"
out_dir.mkdir(exist_ok=True)
(out_dir / "sc3_epc_manifest.json").write_text(
    json.dumps(
        {
            "schema": "mattercu.sc3_epc_manifest.v1",
            "qe_version": "QE-7.6",
            "cluster": "phy-gpus",
            "upf_source": "PseudoDojo NC-SR-04 PBE standard",
            "convergence_audits": {
                "al_ec60_q4_lambda": spectra.get("al_ec60_q4", {}).get("lambda_qe"),
                "al_ec80_q6_lambda": spectra.get("al_ec80_q6", {}).get("lambda_qe"),
                "stable_h3s_archived": "h3s_stable_260gpa" in spectra,
                "stable_d3s_archived": "d3s_stable_260gpa" in spectra,
            },
            "materials": materials,
        },
        indent=2,
    )
    + "\n"
)
(out_dir / "a2f_spectra.json").write_text(json.dumps(spectra, indent=2) + "\n")
print(
    "Harvested materials:",
    {k: (v["has_real_dfpt_epw_data"], v["lambda_ep"], v["omega_log_k"], v["blocker_reason"]) for k, v in materials.items()},
)
print("Extra spectra:", [k for k in spectra if k not in materials])
