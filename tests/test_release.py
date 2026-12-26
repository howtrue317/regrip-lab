import csv
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

from regrip.report import clips, report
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
    assert body.count("data:video/mp4;base64,") == 3
    assert "https://" not in body


def test_single_reference_clip(tmp_path):
    for name in ("replay.mp4", "result.png"):
        (tmp_path / name).write_bytes(b"example")
    assert list(clips(tmp_path)) == ["510005"]


def audit_rows():
    with Path("results/audit.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_reference_demos_agree_with_audit():
    by_seed = {int(r["seed"]): r for r in audit_rows()}
    media = Path("docs/media")
    page = Path("docs/index.html").read_text(encoding="utf-8")
    for seed, stem in [
        (510005, "replay"),
        (510129, "residual-510129"),
        (410200, "residual-410200"),
    ]:
        record = json.loads((media / f"{stem}.json").read_text())
        row = by_seed[seed]
        assert record["seed"] == seed and record["split"] == row["split"]
        for k, entry in record["results"].items():
            assert entry["success"] == bool(int(row[k + "_ok"]))
            if k in ("plane", "residual"):
                assert entry["distance_mm"] == pytest.approx(float(row[k + "_mm"]), abs=0.001)
        for path in ("README.md", "docs/README.zh-CN.md"):
            assert f"#demo-{seed}" in Path(path).read_text(encoding="utf-8")
    for clip in clips(media).values():
        assert clip["movie"] in page and clip["poster"] in page


def test_residual_plots_match_every_changed_outcome():
    draw = runpy.run_path("scripts/plot_changes.py")["svg"]
    records = audit_rows()
    for lang in ("en", "zh"):
        path = Path(f"docs/media/changes-{lang}.svg")
        assert path.read_text(encoding="utf-8") == draw(records, lang)


def test_shifted_headline_denominators():
    shifted = [r for r in audit_rows() if r["split"] == "audit_shift"]
    carry_misses = [r for r in shifted if not int(r["carry_ok"])]
    unreachable = [r for r in shifted if not int(r["fixed_oracle_ok"])]
    for rows, expected in [
        (shifted, (591, 600)),
        (carry_misses, (491, 500)),
        (unreachable, (46, 46)),
    ]:
        assert (sum(int(r["residual_ok"]) for r in rows), len(rows)) == expected
