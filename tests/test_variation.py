import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest

from regrip.geometry import features, project_mask, red_mask
from regrip.learning import configure
from regrip.sim import Cell
from regrip.variation import factors, scenes
from regrip.variation.controller import COMPARISON, action, hold
from regrip.variation.factorial import select, summarize
from regrip.variation.lock import locked
from regrip.variation.policy import RecoveryPolicy
from regrip.vision import Camera


def test_resized_box_preserves_setup_and_changes_inertia():
    case = scenes.case_at("dev", 0)[0]
    with Cell() as ref:
        ref.reset(case)
        nominal = ref.probe()
        for w in (18, 22, 36, 50, 62, 64):
            with scenes.BlockCell(w) as cell:
                cell.reset(case)
                cp = cell.probe()
                np.testing.assert_array_equal(cell.model.eq_data, ref.model.eq_data)
                assert cell.model.body("object0").mass[0] == ref.model.body("object0").mass[0]
                assert cell.model.geom("object0").size[1] * 2000 == pytest.approx(w)
                assert cp.observation[5] > cell.table + 0.07
                gap = cell.history()[-1, :2].sum()
                assert abs(gap - w) < 1
                if w == 50:
                    np.testing.assert_array_equal(cp.state, nominal.state)
                else:
                    assert not np.array_equal(
                        cell.model.body("object0").inertia, ref.model.body("object0").inertia
                    )


def test_mask_refactoring_and_fallback():
    trace = np.zeros((20, 6), np.float32)
    rgb = np.zeros((64, 64, 3), np.uint8)
    rgb[8:23, 42:54, 0] = 255
    first = features(rgb, -7, 6, trace)
    second = project_mask(red_mask(rgb), -7, 6, trace)
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    empty = np.zeros((64, 64), bool)
    trace[:, :2] = 50
    trace[:, 5] = 1
    args = (None, empty, 0, 0, trace)
    np.testing.assert_array_equal(action(*args, COMPARISON["recovery"]), np.zeros(2))
    np.testing.assert_allclose(action(*args, COMPARISON["gap"]), [0, 0.08])
    trace[:, 5] = -1
    np.testing.assert_allclose(action(*args, COMPARISON["recovery"]), [0, 0.08])
    trace[:, :2] = 9
    assert not hold(trace, "legacy") and hold(trace, "relaxed") and hold(trace, "settled")
    trace[-4, 0] = 0
    assert hold(trace, "relaxed") and not hold(trace, "settled")


def test_training_and_test_guard(tmp_path):
    from regrip.variation.masks import fit

    with pytest.raises(ValueError):
        fit(tmp_path, tmp_path, split="dev")
    meta = json.loads(Path("results/variation/frozen.json").read_text())
    meta["variants"]["recovery"]["gate"] = "legacy"
    file = tmp_path / "frozen.json"
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError):
        locked("examples/variation", "examples/weights/residual.npz", file)


def test_factorial_interventions_do_not_change_pose_or_sampling():
    for i in range(0, 600, 7):
        a, b = [factors.trial("factor", i, k) for k in ("close", "open")]
        assert vars(a.case) == vars(b.case)
        assert a.color == b.color and a.marker == b.marker
        assert not a.case.open_loop_fault and b.case.open_loop_fault
        assert a.width == b.width


def test_selection_rejects_a_single_weak_condition():
    # Equal means can conceal one weak condition. The minimum count wins.
    def cell(a, b):
        return {
            "methods": {
                "binary": {"placed": a},
                "semantic": {"placed": b},
                "binary_retry": {"placed": 1},
                "semantic_retry": {"placed": 1},
            }
        }

    assert select({"x": cell(10, 5), "y": cell(1, 5)}) == "semantic"
    assert select({"x": cell(5, 5), "y": cell(5, 5)}) == "binary"
    with Path("results/factor/dev.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with pytest.raises(ValueError):
        summarize(rows[1:])


def test_single_frame_policy_matches_saved_decisions():
    configure(0)
    model = RecoveryPolicy()
    d = factors.load("examples/factor", "dev")
    with Path("results/factor/dev.csv").open(newline="") as f:
        rows = {(int(r["seed"]), r["hand"], r["view"]): r for r in csv.DictReader(f)}
    for i in (0, 11, 50, 87, 194, 251, 329, 399):
        t = factors.trial("dev", int(d["pose"][i]), d["hand"][i])
        for v in factors.VIEWS:
            x = model.decide(d[v][i], t.case.yaw, t.case.pitch, d["trace"][i])
            r = rows[t.case.seed, t.hand, v]
            assert x.visible.sum() == int(r[model.variant.vision + "_area"])
            if x.correction_m is None:
                assert r[model.name + "_dx"] == ""
            else:
                np.testing.assert_allclose(
                    x.correction_m * 1000,
                    [float(r[model.name + s]) for s in ("_dx", "_dy")],
                    atol=0.0001,
                )
    with pytest.raises(ValueError):
        model.decide(d["warm"][0], 0, 0, d["trace"][0, :-1])
    with pytest.raises(ValueError):
        model.decide(d["warm"][0], 0, 0, np.full((20, 6), np.nan))


@pytest.mark.render
@pytest.mark.skipif(os.getenv("REGRIP_RENDER") != "1", reason="Requires an offscreen context")
def test_appearance_changes_leave_physics_and_ids_fixed():
    t = factors.trial("dev", 0, "open")
    with scenes.BlockCell(t.width) as cell, Camera(cell) as camera:
        cell.reset(t.case)
        cp = cell.probe()
        gt = factors.classes(cell, camera)
        images = []
        outcomes = []
        for v in factors.VIEWS:
            cell.restore(cp)
            factors.colors(cell, t, v)
            np.testing.assert_array_equal(gt, factors.classes(cell, camera))
            images.append(camera.observe(cell))
            outcomes.append(cell.execute([0.01, -0.006]))
        assert not np.array_equal(images[0], images[2])
        assert all(o == outcomes[0] for o in outcomes)
