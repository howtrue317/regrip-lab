"""A causal prefix of the UR10 trace, with terminal failure as a separate target."""

from dataclasses import dataclass

import numpy as np

from .sources import UR10, ensure

# Ordered split, ours. The upstream author supplies only one training partition.
RANGES = {"train": (0, 500), "val": (500, 710), "test": (710, 1393)}
CUT = 24


@dataclass
class Episodes:
    ids: np.ndarray
    signals: np.ndarray
    labels: np.ndarray
    rejected: list
    anchors: np.ndarray

    def masks(self):
        if self.ids.min() < 710:
            return {"all": np.ones(len(self.ids), bool)}
        return {
            "all": np.ones(len(self.ids), bool),
            "recovery": self.ids < 994,
            "tail": self.ids >= 994,
        }


def prefix(state, setpoint, gripper):
    """Anchor at the first close command. Never pass future pose deltas to a policy."""
    close = np.flatnonzero(gripper > 0.5)
    if not len(close):
        return None, "no_close"
    k = int(close[0])
    if len(state) <= k + CUT + 1:
        return None, "short_prefix"
    sl = slice(k, k + CUT + 1)
    values = np.column_stack([state[sl, 7], setpoint[sl], state[sl, :3] - state[k, :3]])
    if not np.isfinite(values).all():
        return None, "invalid_sensor"
    return values.astype(float), k


def read(root, split):
    import pyarrow.parquet as pq

    directory = ensure(root, UR10)
    lo, hi = RANGES[split]
    columns = [
        "episode_index",
        "frame_index",
        "observation.state",
        "observation.gripper_setpoint",
        "action",
        "next.done",
        "next.success",
    ]
    table = pq.read_table(
        [str(directory / f"file-{n:03d}.parquet") for n in range(5)],
        columns=columns,
        filters=[("episode_index", ">=", lo), ("episode_index", "<", hi)],
    )
    table = table.sort_by([("episode_index", "ascending"), ("frame_index", "ascending")])
    ep = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    state = table["observation.state"].combine_chunks().values.to_numpy().reshape(-1, 8)
    mode = table["action"].combine_chunks().values.to_numpy().reshape(-1, 7)[:, -1]
    goal = table["observation.gripper_setpoint"].to_numpy()
    done = table["next.done"].to_numpy()
    success = table["next.success"].to_numpy()
    unique, starts = np.unique(ep, return_index=True)
    if not np.array_equal(unique, np.arange(lo, hi)):
        raise ValueError("Missing or out-of-range episode IDs")
    ids, x, y, rejected, anchors = [], [], [], [], []
    for i, start, end in zip(unique, starts, np.r_[starts[1:], len(ep)]):
        sl = slice(start, end)
        if not np.array_equal(frame[sl], np.arange(end - start)):
            raise ValueError(f"Discontinuous frames in episode {i}")
        if not (
            done[end - 1] == 1
            and np.all(done[start : end - 1] == 0)
            and success[end - 1] in (0, 1)
            and np.all(success[start : end - 1] == 0)
        ):
            raise ValueError(f"Invalid terminal labels in episode {i}")
        item, anchor = prefix(state[sl], goal[sl], mode[sl])
        label = int(1 - success[end - 1])
        if item is None:
            rejected.append(dict(episode=int(i), reason=anchor, label=label))
            continue
        ids.append(i)
        x.append(item)
        y.append(label)
        anchors.append(anchor)
    return Episodes(np.asarray(ids), np.stack(x), np.asarray(y), rejected, np.asarray(anchors))


def features(signals):
    """Pure feature function. Inputs are aligned [episode,25,(finger,command,dx,dy,dz)]."""
    x = np.asarray(signals, float)
    if x.ndim != 3 or x.shape[1:] != (CUT + 1, 5) or not np.isfinite(x).all():
        raise ValueError("Expected finite 25-tick prefixes with 5 measured channels")
    q = x[:, :, 0]
    last = q[:, -1]
    jaw = np.column_stack([last, last**2])
    vel = np.diff(q, axis=1)
    delta = q[:, -1] - q[:, 0]
    # Settling near the end, as opposed to a continuing or reversing closure.
    trend = np.column_stack(
        [
            q[:, 0],
            delta**2,
            q[:, 12] - q[:, 0],
            q[:, -1] - q[:, 18],
            np.max(q, axis=1) - last,
            vel.std(1),
            np.abs(vel[:, -6:]).mean(1),
        ]
    )
    error = x[:, :, 1] - q
    lag = np.column_stack(
        [
            error[:, -1],
            error[:, -6:].mean(1),
            error.max(1),
            error.min(1),
            error.std(1),
            np.abs(error).mean(1),
            error[:, -6:].mean(1) - error[:, :6].mean(1),
        ]
    )
    motion = np.column_stack(
        [
            np.linalg.norm(x[:, -1, 2:4], axis=1),
            x[:, -1, 4],
            np.linalg.norm(np.diff(x[:, :, 2:], axis=1), axis=2).sum(axis=1),
        ]
    )
    # A short travel trace and a dimensionless test of whether the fingers stalled.
    windows = np.diff(q[:, ::4], axis=1)
    speed = np.abs(vel)
    settle = np.column_stack(
        [
            delta,
            np.ptp(q[:, -6:], axis=1),
            speed[:, -6:].sum(1) / (speed.sum(1) + 1e-6),
            np.mean(speed[:, -6:] < 0.001, axis=1),
        ]
    )
    return {
        "jaw": jaw,
        "jaw_motion": np.column_stack([jaw, trend]),
        "jaw_tracking": np.column_stack([jaw, lag]),
        "tracking_only": lag,
        "closure": np.column_stack([jaw, trend, lag]),
        "closure_arm": np.column_stack([jaw, trend, lag, motion]),
        "window": np.column_stack([jaw, windows, windows**2]),
        "settle": np.column_stack([jaw, settle, settle**2]),
    }
