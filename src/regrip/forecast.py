"""Matched forward models for four post-decision horizons, with a frozen encoder."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import digest, read_split, save_npz, write_json
from .evaluation import paired_interval
from .futures import CHANNELS, HORIZONS, PARTITIONS, read_targets
from .learning import BATCH_SIZE, configure, load_model
from .protocol import ACTIONS, VERSION

SEEDS = (2901, 2902, 2903)
MODES = ("blind", "phase", "conditioned")
SCALE = 80.0
EPOCHS = 40


class Predictor(nn.Module):
    """One shared predictor for each candidate. No action-specific output heads."""

    def __init__(self, width, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown forecast control")
        self.mode = mode
        self.layers = nn.Sequential(
            nn.Linear(width + len(ACTIONS), 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, len(HORIZONS) * len(CHANNELS)),
        )

    def forward(self, state, actions):
        # Mask the action code for the matched no-action control.
        # The phase control distinguishes carry from retry, never the offset direction.
        keys = actions.clamp_max(1) if self.mode == "phase" else actions
        code = F.one_hot(keys, num_classes=len(ACTIONS)).to(dtype=state.dtype)
        if self.mode == "blind":
            code = torch.zeros_like(code)
        s = state[:, None, :].expand(-1, len(actions), -1)
        a = code[None, :, :].expand(len(s), -1, -1)
        y = self.layers(torch.cat([s, a], dim=-1))
        return y.reshape(len(s), len(actions), len(HORIZONS), len(CHANNELS)) * SCALE


@torch.no_grad()
def encode(net, rgb, trace, goal_xy_mm):
    """Features available before a branch. Only the commanded goal is added."""
    if net.mode != "fusion" or goal_xy_mm.shape != (len(rgb), 2):
        raise ValueError("Expected fusion encoder and commanded goal XY")
    x, t = torch.from_numpy(rgb), torch.from_numpy(trace)
    z = torch.cat([net.encode(i, j) for i, j in zip(x.split(BATCH_SIZE), t.split(BATCH_SIZE))])
    return torch.cat([z, torch.as_tensor(goal_xy_mm, dtype=z.dtype)], dim=1)


def fit_one(train, val, path, mode, seed, encoder_hash, epochs=EPOCHS):
    if train["split"] != "train" or val["split"] != "val" or epochs < 1:
        raise ValueError("Use training and validation scenes only")
    configure(seed)
    x, y = train["x"], train["y"]
    mu, std = x.mean(dim=0), x.std(dim=0, unbiased=False).clamp(min=0.01)
    x = (x - mu) / std
    xv = (val["x"] - mu) / std
    ids = torch.arange(len(ACTIONS))
    net = Predictor(x.shape[1], mode)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0005)
    best = float("inf")
    gen = torch.Generator().manual_seed(seed + 11)
    for epoch in range(1, epochs + 1):
        for idx in torch.randperm(len(x), generator=gen).split(BATCH_SIZE):
            optim.zero_grad(set_to_none=True)
            pred = net(x[idx], ids)
            loss = F.smooth_l1_loss(pred / SCALE, y[idx] / SCALE, beta=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optim.step()
        with torch.no_grad():
            err = net(xv, ids) - val["y"]
            score = (
                torch.linalg.vector_norm(err[..., :3], dim=-1).mean() + err[..., 3].abs().mean()
            ).item()
            if score < best:
                best = score
                save_npz(
                    path,
                    mode=mode,
                    seed=seed,
                    epoch=epoch,
                    version=VERSION,
                    actions=ACTIONS,
                    horizons=HORIZONS,
                    channels=CHANNELS,
                    encoder=encoder_hash,
                    mean=mu.numpy(),
                    scale=std.numpy(),
                    **{k: v.detach().numpy() for k, v in net.state_dict().items()},
                )


def restore(path, mode, seed, encoder_hash):
    with np.load(path, allow_pickle=False) as z:
        if (
            str(z["mode"]) != mode
            or int(z["seed"]) != seed
            or int(z["version"]) != VERSION
            or tuple(z["actions"]) != ACTIONS
            or tuple(z["horizons"]) != HORIZONS
            or tuple(z["channels"]) != CHANNELS
            or str(z["encoder"]) != encoder_hash
        ):
            raise ValueError("Forecast checkpoint mismatch")
        mu, std = torch.from_numpy(z["mean"]), torch.from_numpy(z["scale"])
        net = Predictor(len(mu), mode)
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
        if not (
            torch.isfinite(mu).all()
            and torch.isfinite(std).all()
            and (std > 0).all()
            and all(torch.isfinite(p).all() for p in net.parameters())
        ):
            raise ValueError("Invalid forecast weights")
        return net.eval(), mu, std, int(z["epoch"])


def metrics(y, prediction):
    diff = prediction - y
    dist = torch.linalg.vector_norm(diff[..., :3], dim=-1)
    gap = diff[..., 3].abs()
    moved = torch.linalg.vector_norm(y[..., :3], dim=-1) >= 25
    by_time = {}
    for h, step in enumerate(HORIZONS):
        subset = dist[..., h][moved[..., h]]
        by_time[str(step)] = dict(
            xyz_mm=dist[..., h].mean().item(),
            gap_mae_mm=gap[..., h].mean().item(),
            moved_count=len(subset),
            moved_xyz_mm=subset.mean().item() if len(subset) else None,
        )
    return dict(
        by_time=by_time,
        xyz_mm=dist.mean().item(),
        gap_mae_mm=gap.mean().item(),
        per_action_xyz_mm={k: dist[:, i].mean().item() for i, k in enumerate(ACTIONS)},
    ), dist.mean(dim=(1, 2)).numpy()


def study(data, targets, out, encoder, models, fit):
    configure(0)
    labels = {s: digest(Path(targets) / f"{s}.npz") for s in PARTITIONS}
    frozen = load_model(encoder)
    sha = digest(encoder)
    folder = Path(out) / "models" if fit else Path(models)

    def load(split):
        d = read_split(data, split)
        goal, y = read_targets(data, targets, split, d["seed"])
        return dict(
            split=split,
            x=encode(frozen, d["rgb"], d["trace"], goal),
            y=torch.from_numpy(y),
            gap=torch.from_numpy(d["trace"][:, -1, :2]).sum(1),
            group=d["group"],
        )

    train = load("train")
    if fit:
        val = load("val")
        for seed in SEEDS:
            for mode in MODES:
                path = folder / f"{mode}_{seed}.npz"
                fit_one(train, val, path, mode, seed, sha)
                print(f"Trained {mode} / {seed}", flush=True)
    result = dict(
        encoder=sha,
        horizons=HORIZONS,
        channels=CHANNELS,
        labels=labels,
        weights={},
        splits={},
    )
    ids = torch.arange(len(ACTIONS))
    for s in ("test", "shift"):
        d = load(s)
        y = d["y"]
        stay = torch.zeros_like(y)
        stay[..., 3] = d["gap"][:, None, None]
        base = {
            "persistence": stay,
            "train_mean": train["y"].mean((0, 1)),
            "action_mean": train["y"].mean(0),
        }
        table = dict(
            scenes=len(y), controls={k: metrics(y, v)[0] for k, v in base.items()}, runs=[]
        )
        for seed in SEEDS:
            entry = {"seed": seed}
            errors = {}
            for mode in MODES:
                path = folder / f"{mode}_{seed}.npz"
                net, mu, std, epoch = restore(path, mode, seed, sha)
                with torch.no_grad():
                    pred = net((d["x"] - mu) / std, ids)
                entry[mode], errors[mode] = metrics(y, pred)
                entry[mode]["epoch"] = epoch
                result["weights"][path.stem] = digest(path)
            entry["reduction_mm"] = paired_interval(
                d["group"], errors["blind"], errors["conditioned"]
            )
            entry["offset_reduction_mm"] = paired_interval(
                d["group"], errors["phase"], errors["conditioned"]
            )
            table["runs"].append(entry)
        for mode in MODES:
            table[mode] = {
                k: float(np.mean([r[mode][k] for r in table["runs"]]))
                for k in ("xyz_mm", "gap_mae_mm")
            }
        result["splits"][s] = table
        print(s, " | ".join(f"{k}={table[k]['xyz_mm']:.2f} mm" for k in MODES))
    write_json(Path(out) / "forecast.json", result)
