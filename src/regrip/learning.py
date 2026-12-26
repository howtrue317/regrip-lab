"""Learn a per-skill success model, using only pre-branch observations."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import digest, read_split, save_npz, write_json
from .protocol import ACTIONS, HISTORY, OBS_CHANNELS, PIXELS, VERSION

MODES = ("proprio", "rgb", "single", "budget", "fusion")
DEFAULT_SEED = 1701
RETRY_PENALTY = 0.035
BATCH_SIZE = 96
EPOCHS = 15


class Selector(nn.Module):
    """Small spatial and temporal encoders, six Bernoulli heads with shared trunk."""

    def __init__(self, mode="fusion"):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        width = 0
        if mode != "proprio":
            self.visual = nn.Sequential(
                nn.Conv2d(3, 12, 5, 3, 2),
                nn.ReLU(),  # 22 x 22
                nn.Conv2d(12, 16, 3, 2, 1),
                nn.ReLU(),  # 11 x 11
                nn.Conv2d(16, 20, 3, 2, 1),
                nn.ReLU(),  # 6 x 6
                nn.Flatten(),
                nn.Linear(20 * 6 * 6, 64),
                nn.ReLU(),
            )
            width += 64
        if mode != "rgb":
            self.temporal = nn.Sequential(
                nn.Conv1d(len(OBS_CHANNELS), 16, 3, 2, 1),
                nn.ReLU(),
                nn.Conv1d(16, 16, 3, 2, 1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(16 * (HISTORY // 4), 24),
                nn.ReLU(),
            )
            width += 24
        self.head = nn.Sequential(nn.Linear(width, 48), nn.ReLU(), nn.Linear(48, len(ACTIONS)))

    def encode(self, images, history):
        parts = []
        if self.mode != "proprio":
            # Scale on device, leaving the stored training images as uint8.
            parts.append(self.visual((images.permute(0, 3, 1, 2).float() - 90.0) / 100.0))
        if self.mode != "rgb":
            scale = history.new_tensor([45.0, 45.0, 5.0, 5.0, 90.0, 1.0])
            parts.append(self.temporal((history / scale).transpose(1, 2)))
        return torch.cat(parts, dim=1)

    def forward(self, images, history):
        return self.head(self.encode(images, history))


def configure(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def choose(probs):
    """Reserve a small utility margin for the cheaper zero-regrasp continuation."""
    return (probs - RETRY_PENALTY * (np.arange(len(ACTIONS)) != 0)).argmax(axis=1)


@torch.inference_mode()
def predict(net, rgb, trace):
    if (
        rgb.shape[1:] != (PIXELS, PIXELS, 3)
        or trace.shape[1:] != (HISTORY, len(OBS_CHANNELS))
        or len(trace) != len(rgb)
        or not len(trace)
    ):
        raise ValueError("Expected Bx64x64x3 camera and Bx20x6 history")
    if rgb.dtype != np.uint8 or not np.isfinite(trace).all():
        raise ValueError("Bad observation")
    net.eval()
    return torch.cat(
        [
            net(
                torch.as_tensor(rgb[i : i + BATCH_SIZE]),
                torch.as_tensor(trace[i : i + BATCH_SIZE], dtype=torch.float32),
            ).sigmoid()
            for i in range(0, len(trace), BATCH_SIZE)
        ]
    ).numpy()


def export(path, net):
    # Numerical arrays, no pickled modules or arbitrary code execution.
    save_npz(
        path,
        version=VERSION,
        actions=ACTIONS,
        mode=net.mode,
        **{k: t.detach().cpu().numpy() for k, t in net.state_dict().items()},
    )


def load_model(path):
    with np.load(path, allow_pickle=False) as z:
        if int(z["version"]) != VERSION or tuple(z["actions"]) != ACTIONS:
            raise ValueError("Unsupported checkpoint protocol")
        net = Selector(str(z["mode"]))
        tensors = {k: torch.from_numpy(z[k]) for k in net.state_dict()}
        if any(not torch.isfinite(t).all() for t in tensors.values()):
            raise ValueError("Non-finite weights")
        net.load_state_dict(tensors, strict=True)
    return net.eval()


def pairwise(logits, labels):
    """Equal weight per informative *state*, irrespective of number of pairs."""
    valid = labels[:, :, None] > labels[:, None, :]
    loss = F.softplus(logits[:, None, :] - logits[:, :, None]) * valid
    count = valid.sum(dim=(1, 2))
    per_scene = loss.sum(dim=(1, 2)) / count.clamp_min(1)
    return per_scene.sum() / (count > 0).sum().clamp_min(1)


def train_one(train, val, mode, folder, *, epochs=EPOCHS, seed=DEFAULT_SEED, rank_weight=0.0):
    if str(train["split"]) != "train" or str(val["split"]) != "val":
        raise ValueError("Use training and validation scenes only")
    if np.intersect1d(train["seed"], val["seed"]).size or epochs < 1:
        raise ValueError("Overlapping keys or invalid epoch count")
    configure(seed)
    folder = Path(folder)
    net = Selector(mode)
    optim = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.0005)
    x = torch.from_numpy(train["rgb"])
    t = torch.from_numpy(train["trace"])
    y = torch.from_numpy(train["outcomes"]).float()
    gen = torch.Generator().manual_seed(seed + 101)
    # This control sees a *fixed* single, uniformly sampled action per state.
    # Resampling every epoch would gradually leak all counterfactual labels.
    logged = torch.randint(
        0, len(ACTIONS), (len(y), 1), generator=torch.Generator().manual_seed(seed + 7)
    )
    # Equal label budget: six labels on one sixth as many distinct scenes.
    # Cycle those scenes to keep the number of optimizer steps comparable.
    distinct = max(1, len(y) // len(ACTIONS)) if mode == "budget" else len(y)
    best = (float("-inf"), float("-inf"))
    log = []
    for epoch in range(1, epochs + 1):
        net.train()
        summed = 0.0
        for idx in torch.randperm(len(y), generator=gen).split(BATCH_SIZE):
            idx = idx % distinct
            optim.zero_grad(set_to_none=True)
            logits = net(x[idx], t[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y[idx], reduction="none")
            if mode == "single":
                loss = loss.gather(1, logged[idx])
            scalar = loss.mean()
            if rank_weight:
                if mode != "fusion":
                    raise ValueError("Ranking requires full supervision")
                scalar = scalar + rank_weight * pairwise(logits, y[idx])
            scalar.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optim.step()
            summed += scalar.item() * len(idx)
        prob = predict(net, val["rgb"], val["trace"])
        selected = choose(prob)
        rate = float(val["outcomes"][np.arange(len(selected)), selected].mean())
        utility = rate - RETRY_PENALTY * float((selected != 0).mean())
        brier = float(np.mean((prob - val["outcomes"]) ** 2))
        log.append(
            dict(
                epoch=epoch,
                loss=summed / len(y),
                val_success=rate,
                val_utility=utility,
                val_brier=brier,
            )
        )
        if (utility, -brier) > best:
            best = (utility, -brier)
            best_epoch = epoch
            export(folder / f"{mode}.npz", net)
    return dict(
        mode=mode,
        seed=seed,
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=epochs,
        batch=BATCH_SIZE,
        best_epoch=best_epoch,
        scenes=distinct,
        labels_per_scene=1 if mode == "single" else len(ACTIONS),
        sha256=digest(folder / f"{mode}.npz"),
        curve=log,
    )


def fit(data, folder, modes=MODES, epochs=EPOCHS, seed=DEFAULT_SEED):
    train = read_split(data, "train")
    val = read_split(data, "val")
    for mode in modes:
        log = train_one(train, val, mode, folder, epochs=epochs, seed=seed)
        log["data"] = {s: digest(Path(data) / f"{s}.npz") for s in ("train", "val")}
        write_json(Path(folder) / f"{mode}.json", log)
        e = log["best_epoch"]
        print(
            f"{mode:8}: epoch {e:2}, val utility {log['curve'][e - 1]['val_utility']:.3f}",
            flush=True,
        )
