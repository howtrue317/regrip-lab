"""Learn a bounded projection residual and localization uncertainty on training layouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ..data import digest, save_npz, write_json
from ..learning import configure
from .features import FEATURES
from .perception import ROTATIONS

SEED = 74513
EPOCHS = 55
LIMIT = 18.0


class Projection(nn.Module):
    """Return a local center correction and a per-axis Laplace scale, in mm."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURES, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 4)
        )

    def forward(self, x):
        out = self.layers(x)
        correction = LIMIT * torch.tanh(out[..., :2])
        scale = 0.4 + torch.exp(out[..., 2:].clamp(-5, 4))
        return correction, scale


def loss(model, x, y):
    mu, scale = model(x)
    return (((mu - y).abs() / scale) + scale.log()).mean()


def fit(root, out):
    from .collect import load
    from .features import load_stats
    from .world import VIEWS

    configure(SEED)
    d = load("train", root)
    s = load_stats(root, "train", d)
    # Rotate the post-probe supervisory labels into each calibrated camera frame.
    mm = (d["xyz"][:, :, :2] - d["pick"][:, None, :2]) * 1000
    local = np.stack([mm @ ROTATIONS[a] for a in VIEWS], axis=2)
    valid = s["counts"] >= 7
    x = torch.from_numpy(s["x"][valid])
    y = torch.from_numpy((local - s["raw"])[valid].astype(np.float32))
    net = Projection()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.0001)
    history = []
    for ep in range(EPOCHS):
        total = 0.0
        for b in torch.randperm(len(x)).split(192):
            opt.zero_grad(set_to_none=True)
            objective = loss(net, x[b], y[b])
            objective.backward()
            opt.step()
            total += float(objective.item()) * len(b)
        history.append(total / len(x))
        sched.step()
        if ep % 10 == 0:
            print("projection", ep + 1, round(history[-1], 5), flush=True)
    path = Path(out) / "projection.npz"
    save_npz(path, **{k: v.numpy() for k, v in net.state_dict().items()})
    write_json(
        path.with_suffix(".json"),
        dict(
            seed=SEED,
            epochs=EPOCHS,
            loss=history,
            grounder=digest("examples/target/grounder.npz"),
            features=digest(Path(root) / "stats/train.npz"),
            parameters=sum(p.numel() for p in net.parameters()),
            sha256=digest(path),
            inputs=len(x),
        ),
    )


def read(root=Path(".")):
    path = Path(root) / "examples/target/projection.npz"
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["sha256"] != digest(path) or meta["grounder"] != digest(path.with_name("grounder.npz")):
        raise ValueError("Incompatible calibration weights")
    model = Projection()
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval()


@torch.inference_mode()
def predict(net, raw, features, counts, angle):
    """Reported uncertainty is a routing score, not a coverage guarantee."""
    delta, scale = net(torch.as_tensor(features, dtype=torch.float32))
    valid = np.asarray(counts) >= 7
    centered = np.where(valid[..., None], raw + delta.numpy(), 0.0) @ ROTATIONS[angle].T
    uncertainty = np.where(valid, np.linalg.norm(scale.numpy(), axis=-1), 100.0)
    return centered, uncertainty


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default="runs/v3")
    p.add_argument("--out", default="examples/target")
    args = p.parse_args()
    fit(args.root, args.out)
