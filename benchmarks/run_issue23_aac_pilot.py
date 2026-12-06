"""Replay the Issue #23 Adaptive Ab-initio Convergence (AAC) pilot on SECNO and holdouts."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.update(
    VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"
)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mattercu.aac import run_secno_aac_pilot
from mattercu.contracts.hashing import file_hash

DEFAULT_ARCHIVE = ROOT / "benchmarks/results/issue23_aac_pilot_summary.json"
DEFAULT_PLOT = ROOT / "benchmarks/results/fig22_issue23_aac_convergence.png"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARCHIVE, help="Output JSON archive path.")
    parser.add_argument("--plot", type=Path, default=None, help="Optional PNG plot path.")
    parser.add_argument(
        "--compare-scientific",
        type=Path,
        default=None,
        help="Compare deterministic scientific payload against an existing archived JSON.",
    )
    args = parser.parse_args()

    plot_target = args.plot
    if plot_target is None and args.output.resolve() == DEFAULT_ARCHIVE.resolve():
        plot_target = DEFAULT_PLOT

    report = run_secno_aac_pilot(ROOT, plot_path=plot_target)
    payload = report.to_dict()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )

    if args.compare_scientific is not None:
        ref = json.loads(args.compare_scientific.read_text(encoding="utf-8"))
        if ref.get("scientific_payload_sha256") != payload["scientific_payload_sha256"]:
            raise SystemExit(
                f"scientific_payload_sha256 mismatch: expected {ref.get('scientific_payload_sha256')}, "
                f"got {payload['scientific_payload_sha256']}"
            )
        print(f"Scientific replay verified: {payload['scientific_payload_sha256']}")
    else:
        print(f"Wrote {args.output} ({args.output.stat().st_size} bytes, sha256={file_hash(args.output)})")
        print(f"scientific_payload_sha256={payload['scientific_payload_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
