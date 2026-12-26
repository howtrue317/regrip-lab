import json
from pathlib import Path

import numpy as np

from regrip.report import report
from regrip.verify import verify


def test_receipts():
    verify(Path("."))


def test_example_video_trace():
    p = Path("docs/media")
    d = json.loads((p / "replay.json").read_text())
    with np.load(p / "trajectory.npz", allow_pickle=False) as z:
        horizon = d["decide_at"]
        np.testing.assert_array_equal(z["color"][:horizon], z["residual"][:horizon])
        for k in d["results"]:
            assert len(z[k]) == d["results"][k]["steps"]
    assert d["results"]["residual"]["success"] and not d["results"]["color"]["success"]


def test_report_is_local(tmp_path):
    dest = tmp_path / "viewer.html"
    report(Path("results"), dest)
    body = dest.read_text()
    assert "@@DATA@@" not in body
    assert "data:video/mp4;base64" in body
    assert "https://" not in body
