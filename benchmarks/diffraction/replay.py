"""Reproduce the 2026 calibration and paired-film experiments in new local directories."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

if __package__:
    from . import (
        cpd_calibration,
        cubic_validation,
        joint_nickelate,
        nist_transfer,
        oxygen_series,
        prnio2,
        strained_films,
    )
else:
    import cpd_calibration
    import cubic_validation
    import joint_nickelate
    import nist_transfer
    import oxygen_series
    import prnio2
    import strained_films


def sources(only):
    files = {}
    if only != "films":
        for label, digest in cpd_calibration.HASHES.items():
            name = f"cpd-{label}.prn"
            files[name] = ([cpd_calibration.SOURCE + name], digest)
        for base, name, digest in cubic_validation.FILES.values():
            files[f"instrument/pinned/{name}"] = ([base + name], digest)
        files["instrument/nist660.zip"] = ([nist_transfer.URL], nist_transfer.DIGEST)
    if only != "powder":
        for name, module in (("lpno", joint_nickelate), ("la214", strained_films)):
            url = module.SOURCE.split("#")[0]
            files[f"joint/{name}.pdf"] = ([url, url.removesuffix("v2")], module.DIGEST)
        files["joint/oxygen.pdf"] = ([oxygen_series.SOURCE], oxygen_series.DIGEST)
        files["joint/pr-diamond.pdf"] = ([prnio2.PDF], prnio2.PDF_DIGEST)
        files["joint/pno.zip"] = (
            [
                "https://ndownloader.figshare.com/files/46947526",
                "https://figshare.com/ndownloader/files/46947526",
            ],
            prnio2.ARCHIVE_DIGEST,
        )
    return files


def verify(path, urls, digest, *, download):
    """Read-only by default. Check before writing, never overwrite a local file."""
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Different content at {path}. Check the version or use a new directory."
            )
        return
    if not download:
        raise FileNotFoundError(f"Missing {path}. Use --download or provide {urls[0]}")
    errors = []
    for url in urls:
        try:
            with urlopen(
                Request(url, headers={"User-Agent": "MatterCU-powder-replay/1"}),
                timeout=60,
            ) as handle:
                payload = handle.read(12 * 1024 * 1024)
        except (TimeoutError, URLError) as exc:
            errors.append(f"{url} {exc}")
            continue
        if hashlib.sha256(payload).hexdigest() != digest:
            errors.append(f"Wrong version at {url}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
        return
    raise ValueError(
        f"Failed to verify {path} with SHA-256 {digest}. " + " | ".join(errors)
    )


def run(root, out, *, only="all", download=False):
    if out is not None and out.exists():
        raise FileExistsError(f"Choose a new output directory, {out} already exists")
    files = sources(only)
    for name, (urls, digest) in files.items():
        verify(root / name, urls, digest, download=download)
        print("verified", name, flush=True)
    if out is None:
        return
    out.mkdir(parents=True)
    manifest = {
        name: {"sources": urls, "sha256": digest}
        for name, (urls, digest) in files.items()
    }
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if only != "films":
        cpd_calibration.run(root, out / "cpd")
        cubic_validation.run(root / "instrument/pinned", out / "cubic")
        nist_transfer.run(root / "instrument/nist660.zip", out / "nist")
    if only != "powder":
        joint = root / "joint"
        joint_nickelate.run(joint / "lpno.pdf", out / "lpno")
        strained_films.run(joint / "la214.pdf", out / "la214")
        prnio2.run(joint / "pno.zip", joint / "pr-diamond.pdf", out / "prno")
        oxygen_series.run(joint / "oxygen.pdf", out / "oxygen")
    print("completed", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, help="Omit to check inputs only")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public inputs and verify them",
    )
    parser.add_argument("--only", choices=("all", "powder", "films"), default="all")
    args = parser.parse_args()
    run(args.data_dir, args.out_dir, only=args.only, download=args.download)
