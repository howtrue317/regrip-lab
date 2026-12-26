import os

import h5py
import numpy as np
import pytest

from regrip.data import read_split
from regrip.episodes import export
from regrip.futures import HORIZONS, read_targets
from regrip.protocol import ACTIONS


def test_time_aligned_hdf5(tmp_path):
    data = "examples/scenes"
    path = export(data, tmp_path / "demo.h5", 2)
    d = read_split(data, "train")
    _, y = read_targets(data, "examples/futures", "train", d["seed"])
    with h5py.File(path, "r") as f:
        assert f.attrs["split"] == "train"
        assert set(f["scenes"]) == {"10000", "10001"}
        for i, scene in enumerate(f["scenes"].values()):
            np.testing.assert_array_equal(scene["history"][:], d["trace"][i])
            assert set(scene["branches"]) == set(ACTIONS)
            for j, skill in enumerate(ACTIONS):
                g = scene["branches"][skill]
                n = int(d["steps"][i, j]) - f.attrs["decision_step"]
                assert g["action"].shape == (n, 4)
                assert g["observations/state"].shape == (n + 1, 5)
                assert g["labels/object_xyz_m"].shape == (n + 1, 3)
                np.testing.assert_allclose(np.diff(g["time_s"][:]), 0.04)
                xyz = g["labels/object_xyz_m"][:]
                np.testing.assert_allclose(
                    (xyz[list(HORIZONS)] - xyz[0]) * 1000, y[i, j, :, :3], atol=0.01
                )
                assert g.attrs["success"] == d["outcomes"][i, j]
                assert "rgb" not in g["observations"]
    with pytest.raises(FileExistsError):
        export(data, path, 1)
    with pytest.raises(ValueError):
        export(data, tmp_path / "test.h5", 0)


@pytest.mark.render
@pytest.mark.skipif(
    os.getenv("REGRIP_RENDER") != "1", reason="opt into offscreen GL with REGRIP_RENDER=1"
)
def test_sequence_has_pre_action_camera(tmp_path):
    path = export("examples/scenes", tmp_path / "frames.h5", 1, rgb=True)
    with h5py.File(path, "r") as f:
        s = f["scenes/10000"]
        for g in s["branches"].values():
            rgb = g["observations/rgb"]
            assert rgb.shape == (len(g["action"]) + 1, 64, 64, 3)
            np.testing.assert_array_equal(rgb[0], s["decision_rgb"][:])
