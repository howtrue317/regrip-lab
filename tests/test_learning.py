import numpy as np
import pytest

from regrip.data import read_split
from regrip.learning import Selector, choose, configure, export, load_model, predict, train_one


def test_serialization_and_retry_cost(tmp_path):
    configure(1)
    net = Selector("fusion")
    x = np.zeros((2, 64, 64, 3), np.uint8)
    t = np.zeros((2, 20, 6), np.float32)
    expected = predict(net, x, t)
    export(tmp_path / "test.npz", net)
    np.testing.assert_array_equal(expected, predict(load_model(tmp_path / "test.npz"), x, t))
    assert choose(np.array([[0.8, 0.81, 0.01, 0.1, 0.1, 0.1]]))[0] == 0
    assert choose(np.array([[0.8, 0.97, 0.01, 0.1, 0.1, 0.1]]))[0] == 1
    with pytest.raises(ValueError):
        predict(net, x, t[:, :10])


def test_modalities_are_separate():
    configure(4)
    images = np.zeros((4, 64, 64, 3), np.uint8)
    states = np.zeros((4, 20, 6), np.float32)
    rgb = Selector("rgb")
    prop = Selector("proprio")
    np.testing.assert_array_equal(predict(rgb, images, states), predict(rgb, images, states + 50))
    np.testing.assert_array_equal(
        predict(prop, images, states), predict(prop, images + 100, states)
    )


def test_no_test_data_for_model_selection(tmp_path):
    with pytest.raises(ValueError):
        train_one(
            read_split("examples/scenes", "train"),
            read_split("examples/scenes", "test"),
            "fusion",
            tmp_path,
            epochs=1,
        )


def test_single_epoch_end_to_end(tmp_path):
    def tiny(s):
        d = read_split("examples/scenes", s)
        return {k: (v[:24] if v.ndim else v) for k, v in d.items()}

    info = train_one(tiny("train"), tiny("val"), "single", tmp_path, epochs=1)
    assert info["labels_per_scene"] == 1
    assert info["best_epoch"] == 1
    assert (tmp_path / "single.npz").exists()


def test_pairwise_ignores_ties_and_rewards_order():
    import torch

    from regrip.learning import pairwise

    y = torch.tensor([[1, 0, 1], [0, 0, 0]])
    v = torch.tensor([[3.0, -3.0, 3.0], [1.0, 4.0, 3.0]])
    assert pairwise(v, y) < pairwise(-v, y)
    assert pairwise(v, y) == pairwise(v[:1], y[:1])
    assert pairwise(v[1:], y[1:]) == 0
