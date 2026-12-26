import numpy as np
import pytest
from PIL import Image, ImageDraw

from regrip.board import SIDE, estimate, project
from regrip.data import read_split, validate
from regrip.evaluation import paired_interval
from regrip.geometry import clamp
from regrip.protocol import GROUPS, SPLITS, make_case
from regrip.replay import locate


def test_keys_disjoint_and_strata_balanced():
    cases = [make_case(split, i) for split in (*SPLITS, "jig") for i in range(12)]
    assert len({c.seed for c in cases}) == len(cases)
    assert [c.group for c in cases[:12]] == list(GROUPS) * 2
    for c in cases:
        assert make_case(*locate(c.seed)) == c


@pytest.mark.parametrize("idx", [-1, 100_000])
def test_seeds_do_not_alias(idx):
    with pytest.raises(ValueError):
        make_case("train", idx)


def test_forged_train_split_rejected():
    d = read_split("examples/scenes", "val")
    with pytest.raises(ValueError):
        validate(d, "train")
    d["seed"][0] = d["seed"][1]
    with pytest.raises(ValueError):
        validate(d, "val")


def test_no_evidence_no_calibration():
    with pytest.raises(ValueError):
        estimate(np.zeros((SIDE, SIDE, 3)))


@pytest.mark.parametrize("angles", [(1, -2), (-13, 8), (12, -7)])
def test_angles_from_reprojection(angles):
    pic = Image.new("RGB", (SIDE, SIDE))
    draw = ImageDraw.Draw(pic)
    for u, v in project(*angles)[0]:
        x, y = round(u), round(v)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="white")
    a, b, rms = estimate(np.asarray(pic))
    assert np.max(np.abs(np.array([a, b]) - angles)) < 1.3
    assert rms < 0.8


def test_residual_limited():
    np.testing.assert_allclose(
        clamp(np.array([85.0, 3.0]), np.array([20.0, -50.0])), [0.09, -0.015]
    )


def test_pairing_not_independent_samples():
    a = np.array([1, 0, 0, 1])
    groups = np.array(["a", "a", "b", "b"])
    interval = paired_interval(groups, a, a, repeats=80)
    assert interval["ties"] == 4 and interval["high"] == interval["low"] == 0
    assert paired_interval(groups, a, 1 - a, repeats=100)["losses"] == 2


def test_preference_export_is_strict_and_training_only(tmp_path):
    import sqlite3

    from regrip.curate import curate

    s = curate("examples/scenes", tmp_path)
    assert s["unique_inputs"] == s["n"]
    with sqlite3.connect(tmp_path / "training.sqlite") as db:
        n = db.execute("""SELECT count(*) FROM preferences p
            JOIN attempt w ON p.seed=w.seed AND p.chosen=w.skill
            JOIN attempt l ON p.seed=l.seed AND p.rejected=l.skill
            WHERE w.ok=1 AND l.ok=0 AND p.seed BETWEEN 10000 AND 12399""").fetchone()[0]
    assert n == s["pairs"] > 0
