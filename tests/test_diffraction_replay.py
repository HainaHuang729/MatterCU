"""Offline manifest and optional regression tests on measured powder profiles."""

import os
from pathlib import Path

import pytest

with pytest.MonkeyPatch.context() as paths:
    paths.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.diffraction import (
        cpd_calibration,
        cubic_validation,
        nist_transfer,
        replay,
    )


def test_replay_requires_explicit_download_and_preserves_files(tmp_path):
    sources = replay.sources("all")
    assert len(sources) == 19
    assert not set(replay.sources("powder")) & set(replay.sources("films"))
    with pytest.raises(FileNotFoundError, match="Missing"):
        replay.run(tmp_path, None)
    name = next(iter(sources))
    bad = tmp_path / name
    bad.write_bytes(b"my local scan")
    with pytest.raises(ValueError, match="Different content"):
        replay.verify(bad, *sources[name], download=True)
    assert bad.read_bytes() == b"my local scan"
    with pytest.raises(FileExistsError, match="already exists"):
        replay.run(tmp_path, tmp_path)
    with pytest.raises(ValueError, match="Expected"):
        nist_transfer.run(bad, tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


@pytest.mark.skipif(
    not os.getenv("MATTERCU_POWDER_DATA"),
    reason="set MATTERCU_POWDER_DATA to pinned files",
)
def test_powder_experiments(tmp_path):
    root = Path(os.environ["MATTERCU_POWDER_DATA"])
    cpd = cpd_calibration.run(root, tmp_path / "cpd")
    scores = cpd["scores_1b_to_1h"]
    assert scores["constant"]["conditional"]["mae_pp"] == pytest.approx(
        2.17815, abs=0.001
    )
    assert scores["laboratory"]["conditional"]["mae_pp"] < 0.56
    assert scores["calibrated"]["conditional"]["mae_pp"] < 0.21
    assert scores["calibrated"]["reportable"]["count"] == 18
    assert cpd["missing_phase_controls"]["all_masses_withheld"] == 24
    for sample, run in cpd["runs"].items():
        assert sample not in run["calibration"]["standard_ids"]
        assert "1b" not in run["calibration"]["standard_ids"]
        assert (run["calibrated"]["mass_fractions"] is None) == (sample == "1b")
    cells = cubic_validation.run(root / "instrument/pinned", tmp_path / "cubic")
    grouped = cells["bruker_indexing"]
    assert len(grouped["kept"]) == 8 and grouped["top_cells"][0]["name"] == "cubic"
    assert not cells["runs"]["bruker"]["comparator"][
        "within_quoted_interval_without_temperature_adjustment"
    ]
    assert all(
        abs(entry["test_a_after"] - 4.15691) < 0.00008
        for entry in cells["bruker_internal_check"]
    )
    for name in ("aps_3844", "aps_3095"):
        assert len(cells["runs"][name]["fit"]["lines"]) >= 55
        assert cells["runs"][name]["fit"]["angular_scatter_deg"] > 0
    bottles = nist_transfer.run(root / "instrument/nist660.zip", tmp_path / "nist")
    assert len(bottles["runs"]) == 20 and len(bottles["folds"]) == 10
    for k, row in bottles["folds"].items():
        assert len(row["standard_ids"]) == 9 and k not in row["standard_ids"]
        for side in "ab":
            assert bottles["runs"][k + side]["fit"]["scan_id"] not in row["scan_ids"]
    assert bottles["metrics"]["calibrated_a"]["mae_angstrom"] < 0.000025
