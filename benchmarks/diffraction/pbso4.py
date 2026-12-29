"""Replay the IUCr PbSO4 X-ray round robin, including single-site stress tests."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from mattercu.diffraction import CellEstimate, refine_rietveld

REVISION = "dba7ffb13acc41c1d2d8d054c3c0351710fb7b93"
FILES = {
    "PbSO4-Wyckoff.cif": "9bc19d0995561afd78a5f0563599c032751621da994e36c7570b4f515d9f0e2f",
    "PBSO4.XRA": "ca2da02fc7e17d2fc912de22a979f8101ba6140f2e8104f9d3aa64f030ca58bb",
    "INST_XRY.PRM": "e59413059bc3b12a51f1c6eebc5d581470320d05a31f11a41dbb32e16d1d16b9",
}


def benchmark(data, out):
    paths = [data / f for f in FILES]
    for path in paths:
        if sha256(path.read_bytes()).hexdigest() != FILES[path.name]:
            raise ValueError(f"Expected unmodified GSAS-II test input {path.name}")
    out.mkdir(parents=True, exist_ok=False)
    runs = {}
    for site in (None, "Pb", "S", "O1", "O2", "O3"):
        name = f"vary_{site}" if site else "fixed"
        result = refine_rietveld(
            *paths,
            out_dir=out / name,
            data_category="published_experiment",
            two_theta_range=(16.0, 110.0),
            refine_shift=True,
            occupancy_site=site,
        )
        last = result["stages"][-1] if result["stages"] else {}
        atoms = last.get("structure", {}).get("sites", [])
        runs[name] = {
            "status": result["status"],
            "last_accepted": result.get("last_accepted"),
            "error": result.get("error"),
            "attempt_rwp_percent": last.get("rwp_percent"),
            "attempt_occupancy": next(
                (a["occupancy"] for a in atoms if a["label"] == site), None
            ),
            "warnings": result.get("warnings"),
        }
        if not site:
            primary = result

    # Hill (1992), Table 7. The reference describes other analyses of this same scan.
    mean = np.array([8.4804, 5.3989, 6.9605])
    summary = {
        "source": f"https://github.com/AdvancedPhotonSource/GSAS-II/tree/{REVISION}/tests/testinp",
        "sha256": FILES,
        "observation_category": "published_experiment",
        "data_category": "unverified_prediction",
        "gsas_version": primary.get("gsas_version"),
        "reference": "https://journals.iucr.org/j/issues/1992/05/00/gl0234/gl0234.pdf#page=13",
        "xray_mean_angstrom": mean.tolist(),
        "xray_mean_esd_angstrom": [0.0004, 0.0003, 0.0004],
        "runs": runs,
    }
    if primary["status"] == "completed":
        cell = CellEstimate(**primary["cell_estimates"]["PbSO4-Wyckoff"]).subset(
            "a", "b", "c"
        )
        summary.update(
            lengths_angstrom=cell.values.tolist(),
            fit_sd_angstrom=np.sqrt(np.diag(cell.covariance)).tolist(),
            delta_angstrom=(cell.values - mean).tolist(),
            points=primary["points"],
            radiation=primary["radiation"],
            residual_lag1=primary["stages"][-1]["weighted_residual_lag1"],
            residual_groups=len(primary["stages"][-1]["residual_peaks_deg"]),
        )
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="GSAS-II tests/testinp directory")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    report = benchmark(args.data, args.out_dir)
    print(json.dumps(report, indent=2))
    if report["runs"]["fixed"]["status"] != "completed" or any(
        r["status"] == "failed" for r in report["runs"].values()
    ):
        raise SystemExit(1)
