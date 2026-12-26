"""Second-stage calibration study. No audit scene is used for fitting."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .baselines import is_holding
from .data import digest, read_split, save_npz, write_json
from .geometry import features
from .learning import configure
from .protocol import make_case
from .sim import Cell


def network():
    return nn.Sequential(
        nn.Linear(14, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 2)
    )


def targets(folder):
    """Recover privileged training targets from the *training partition only*."""
    d = read_split(folder, "train")
    skip = is_holding(d["trace"])
    x, y = [], []
    with Cell() as cell:
        for i in np.where(~skip)[0]:
            case = make_case("train", int(i))
            raw, obs = features(d["rgb"][i], case.yaw, case.pitch, d["trace"][i])
            if obs[4] == 0:  # No color support: use the shared occlusion fallback.
                continue
            cell.reset(case)
            cp = cell.probe()
            if not np.allclose(cell.history(), d["trace"][i], atol=0.001):
                raise ValueError("The training traces did not reproduce. Regenerate data locally.")
            # The true post-probe position is training supervision only.
            actual = (cp.observation[3:5] - cell.pick[:2]) * 1000
            x.append(obs)
            y.append((actual - raw) / 10)
    if len(x) < 4:
        raise ValueError("Need at least four usable training frames")
    return np.asarray(x), np.asarray(y, dtype=np.float32)


def fit_residual(data, folder):
    configure(5432)
    x, y = map(torch.as_tensor, targets(data))
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.004)
    for _ in range(80):
        for ids in torch.randperm(len(y)).split(96):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.smooth_l1_loss(net(x[ids]), y[ids], beta=0.35)
            loss.backward()
            opt.step()
    folder = Path(folder)
    save_npz(folder / "residual.npz", **{k: v.numpy() for k, v in net.state_dict().items()})
    write_json(
        folder / "residual.json",
        dict(
            seed=5432,
            epochs=80,
            training_frames=len(x),
            inputs=14,
            training_sha256=digest(Path(data) / "train.npz"),
            sha256=digest(folder / "residual.npz"),
        ),
    )
    print(f"Fitted continuous residual on {len(x)} visible training misses")


def load_residual(path):
    net = network()
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
    return net.eval()


@torch.inference_mode()
def correct(net, obs):
    return (net(torch.from_numpy(obs)) * 10.0).numpy()
