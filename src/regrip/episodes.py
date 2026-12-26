"""Train-only HDF5 export, aligned at the decision state and after every action."""

import os
import tempfile
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .data import digest, read_split
from .protocol import ACTIONS, STEPS_PROBE, VERSION, make_case
from .sim import Cell


def state(cell):
    return np.concatenate([cell.obs[:3], cell.obs[9:11]])


def export(data, destination, count=6, rgb=False):
    """Six alternatives per train prefix. Arrays have one more state than action."""
    try:
        import h5py
    except ImportError as e:
        raise RuntimeError("Install the hdf5 extra: pip install -e '.[hdf5]'") from e

    from .vision import Camera

    d = read_split(data, "train")
    if not 1 <= count <= len(d["seed"]):
        raise ValueError("Count must stay inside the training split")
    dest = Path(destination)
    if dest.suffix not in (".h5", ".hdf5"):
        raise ValueError("Use an .h5 or .hdf5 output")
    if dest.exists():
        raise FileExistsError(f"Choose an unused filename: {dest}")
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        tmp = Path(temp) / "examples.h5"
        with (
            h5py.File(tmp, "w") as f,
            Cell() as cell,
            Camera(cell) if rgb else nullcontext() as eye,
        ):
            f.attrs.update(
                version=VERSION,
                split="train",
                source_sha256=digest(Path(data) / "train.npz"),
                state_columns="ee_x_m,ee_y_m,ee_z_m,left_m,right_m",
                action_columns="ctrl_x,ctrl_y,ctrl_z,gripper_command",
                decision_step=STEPS_PROBE,
                control_hz=25,
                scenes=count,
                rgb_sequence=rgb,
                origin="MuJoCo scripted candidate executions",
            )
            for i in range(count):
                case = make_case("train", i)
                cell.reset(case)
                cp = cell.probe()
                if not np.allclose(cell.history(), d["trace"][i], atol=1.0e-4, rtol=0):
                    raise ValueError("Mismatched history. Regenerate source scenes first.")
                group = f.create_group(f"scenes/{case.seed}")
                group.create_dataset("decision_rgb", data=d["rgb"][i], compression="gzip")
                group.create_dataset("history", data=d["trace"][i])
                group.create_dataset("goal_xyz_m", data=cell.goal)
                for index, skill in enumerate(ACTIONS):
                    cell.restore(cp)
                    states = [state(cell)]
                    positions = [cell.obs[3:6].copy()]
                    images = [eye.observe(cell)] if eye else []

                    def record(env, phase):
                        states.append(state(env))
                        positions.append(env.obs[3:6].copy())
                        if eye:
                            images.append(eye.observe(env))

                    cell.hook = record
                    try:
                        outcome = cell.finish(index)
                    finally:
                        cell.hook = None
                    actions = np.asarray(cell.rows[cp.steps :])[:, 8:12]
                    if (
                        outcome.success != d["outcomes"][i, index]
                        or len(states) != len(actions) + 1
                        or len(actions) + cp.steps != d["steps"][i, index]
                        or abs(outcome.distance_mm - d["miss_mm"][i, index]) > 0.005
                    ):
                        raise ValueError(f"Branch mismatch at {case.seed}/{skill}")
                    branch = group.create_group("branches/" + skill)
                    branch.attrs.update(
                        success=outcome.success, failure=outcome.failure, skill_id=index
                    )
                    branch.create_dataset("time_s", data=np.arange(len(states)) / 25)
                    branch.create_dataset("action", data=actions, compression="gzip")
                    branch.create_dataset(
                        "observations/state", data=np.asarray(states), compression="gzip"
                    )
                    branch.create_dataset(
                        "labels/object_xyz_m", data=np.asarray(positions), compression="gzip"
                    )
                    if eye:
                        branch.create_dataset(
                            "observations/rgb",
                            data=np.stack(images),
                            compression="gzip",
                            chunks=(1, *images[0].shape),
                        )
                print(f"Recorded {case.seed} / {len(ACTIONS)} branches", flush=True)
        # Publish a complete file only. link() fails if another writer won the name.
        os.link(tmp, dest)
    return dest
