import numpy as np
import pytest
import torch

from regrip.data import read_split
from regrip.forecast import Predictor, fit_one, metrics
from regrip.futures import HORIZONS, future_labels, read_targets
from regrip.protocol import ACTIONS, make_case
from regrip.sim import Cell


def test_action_permutation_and_mask():
    torch.manual_seed(100)
    x = torch.randn(5, 90)
    actions = torch.arange(len(ACTIONS))
    with torch.no_grad():
        for mode in ("conditioned", "phase", "blind"):
            head = Predictor(x.shape[1], mode)
            y = head(x, actions)
            assert y.shape == (5, len(ACTIONS), len(HORIZONS), 4)
            torch.testing.assert_close(y.flip(1), head(x, actions.flip(0)))
            if mode == "blind":
                torch.testing.assert_close(y, y[:, :1].expand_as(y))
            else:
                assert not torch.equal(y[:, 0], y[:, 1])
                if mode == "phase":
                    torch.testing.assert_close(y[:, 1:], y[:, 1:2].expand_as(y[:, 1:]))
                else:
                    assert not torch.equal(y[:, 2], y[:, 3])


def test_forecast_test_labels_rejected(tmp_path):
    with pytest.raises(ValueError):
        fit_one({"split": "test"}, {"split": "val"}, tmp_path / "bad.npz", "blind", 0, "abc")


def test_predictions_in_millimetres():
    y = torch.zeros((2, len(ACTIONS), len(HORIZONS), 4))
    error, scene = metrics(y, torch.tensor([3.0, 4.0, 0.0, 2.0]))
    assert error["xyz_mm"] == 5 and error["gap_mae_mm"] == 2
    assert error["by_time"]["5"]["moved_count"] == 0
    assert error["by_time"]["5"]["moved_xyz_mm"] is None
    np.testing.assert_allclose(scene, [5, 5])


def test_recover_future_from_physics():
    d = read_split("examples/scenes", "test")
    goal, labels = read_targets("examples/scenes", "examples/futures", "test", d["seed"])
    with Cell() as c:
        c.reset(make_case("test", 0))
        cp = c.probe()
        y, hits = future_labels(c, cp)
        np.testing.assert_array_equal(hits, d["outcomes"][0])
        np.testing.assert_allclose(y, labels[0], atol=0.01)
        np.testing.assert_allclose(goal[0], (c.goal[:2] - c.pick[:2]) * 1000, atol=0.01)
        c.restore(cp)
        c.finish(1)
        for j, t in enumerate(HORIZONS):
            row = c.rows[cp.steps + t - 1]
            np.testing.assert_allclose(
                y[1, j, :3], (row[3:6] - cp.observation[3:6]) * 1000, atol=0.01
            )
    with pytest.raises(ValueError):
        read_targets("examples/scenes", "examples/futures", "test", d["seed"][::-1])


def test_forecast_decision_uses_observed_grip_and_relative_lifts():
    from regrip.planning import plan

    trace = np.zeros((3, 20, 6), dtype=np.float32)
    trace[0, -1, :2] = 25
    lifts = np.array([[0, 1, 8, 2, 3], [0, 1, 8, 2, 3], [2, 2, 2, 2, 2]])
    np.testing.assert_array_equal(plan(trace, lifts), [0, 3, 1])
    with pytest.raises(ValueError):
        plan(trace, lifts[:, :3])
    with pytest.raises(ValueError):
        plan(trace, np.full((3, 5), np.nan))
