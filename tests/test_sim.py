import os

import numpy as np
import pytest

from regrip.protocol import HISTORY, STEPS_PROBE, make_case
from regrip.sim import Cell
from regrip.vision import Camera


def test_replay_invariant_and_outcomes():
    with Cell() as c:
        c.reset(make_case("train", 2))
        cp = c.probe()
        assert cp.steps == STEPS_PROBE
        trace = c.history()
        assert trace.shape == (HISTORY, 6)
        repeated = []
        for a in (3, 2, 1, 3):
            c.restore(cp)
            np.testing.assert_array_equal(c.history(), trace)
            result = c.finish(a)
            if a == 3:
                repeated.append((result, np.array(c.rows)))
        assert repeated[0][0] == repeated[1][0]
        np.testing.assert_allclose(repeated[0][1], repeated[1][1], atol=1e-12)
        assert result.steps == 106


def test_action_guard_and_wrong_episode():
    with Cell() as c:
        c.reset(make_case("train", 0))
        cp = c.probe()
        with pytest.raises(ValueError):
            c.execute([0.2, 0.0])
        with pytest.raises(ValueError):
            c.execute([np.nan, 0.0])
        with pytest.raises(ValueError):
            c.finish(-1)
        c.reset(make_case("train", 1))
        with pytest.raises(ValueError):
            c.restore(cp)


def test_hover_or_contact_alone_is_not_success():
    with Cell() as c:
        c.reset(make_case("test", 0))
        cp = c.probe()
        c.restore(cp)
        assert c.finish(0).success
        c.rows[-1][6:8] = 0.0
        assert c.score().failure == "not_released"
        c.rows[-1][6:8] = 0.045
        c.rows[-1][3] += 0.005
        assert c.score().failure == "unstable"


def test_simulator_object_pose_not_in_history():
    with Cell() as c:
        c.reset(make_case("test", 7))
        c.probe()
        before = c.history()
        for row in c.rows:
            row[3:6] = np.nan
        np.testing.assert_array_equal(c.history(), before)


def test_matching_fixed_and_continuous_control():
    with Cell() as c:
        c.reset(make_case("test", 1))
        cp = c.probe()
        c.restore(cp)
        a = c.finish(1)
        c.restore(cp)
        b = c.execute([0.0, 0.0])
        assert a == b and a.success


@pytest.mark.render
@pytest.mark.skipif(
    os.getenv("REGRIP_RENDER") != "1", reason="opt into offscreen GL with REGRIP_RENDER=1"
)
def test_live_camera_and_board():
    from regrip.board import SIDE, estimate, render_jig

    with Cell() as c, Camera(c) as eye, Camera(c, width=SIDE, height=SIDE) as board:
        c.reset(make_case("jig", 3))
        pose = estimate(render_jig(board, c))
        assert abs(pose[0] - c.case.yaw) < 1 and abs(pose[1] - c.case.pitch) < 1
        c.probe()
        assert eye.observe(c).shape == (64, 64, 3)


@pytest.mark.render
@pytest.mark.skipif(os.getenv("REGRIP_RENDER") != "1", reason="opt in with REGRIP_RENDER=1")
def test_calibration_changes_decision(tmp_path):
    from regrip.replay import replay

    for mode in ("nominal", "board", "known"):
        report = replay(610003, "examples/weights", tmp_path / mode, mount=mode)
        assert report["results"]["residual"]["success"] == (mode != "nominal")
