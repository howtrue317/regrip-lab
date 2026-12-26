"""Train on paired renders of each simulated pose, infer from a single image."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..data import digest, save_npz, write_json
from ..learning import configure
from .factors import load, views

SEED = 51171
EPOCHS = 14
HEADS = {"binary": 2, "semantic": 3}


def block(c, h, stride=1):
    return nn.Sequential(
        nn.Conv2d(c, h, 3, padding=1, stride=stride, bias=False), nn.BatchNorm2d(h), nn.ReLU()
    )


class Segmenter(nn.Module):
    """Retain full resolution edge features, but see enough context to reject a flat disc."""

    def __init__(self, classes):
        super().__init__()
        self.edge = block(3, 8)
        self.half_res = block(8, 12, 2)
        self.context = nn.Sequential(
            block(12, 20, 2), block(20, 24, 2), block(24, 24), block(24, 16)
        )
        self.join = block(28, 12)
        self.decode = nn.Sequential(block(20, 8), nn.Conv2d(8, classes, 1))

    def forward(self, im):
        x = im.permute(0, 3, 1, 2).float() / 127.5 - 1
        e = self.edge(x)
        mid = self.half_res(e)
        ctx = F.interpolate(self.context(mid), size=(32, 32), mode="bilinear", align_corners=False)
        y = self.join(torch.cat([mid, ctx], dim=1))
        y = F.interpolate(y, size=(64, 64), mode="bilinear", align_corners=False)
        return self.decode(torch.cat([e, y], dim=1))


def objective(logits, labels):
    """The two batches see the same object silhouette with independently varied colors."""
    classes = logits.size(1)
    weights = logits.new_tensor([1.0, 4.0, 4.0][:classes])
    y = labels if classes == 3 else (labels == 1).long()
    ce = F.cross_entropy(logits, y, weight=weights)
    prob = logits.softmax(1)[:, 1]
    obj = (labels == 1).float()
    overlap = 1 - (2 * (prob * obj).sum() + 1) / (prob.sum() + obj.sum() + 1)
    a, b = prob.chunk(2)
    united = (a + b).sum()
    disagreement = ((a - b) ** 2).sum() / (united + 1.0)
    return ce + overlap + 0.25 * disagreement


def fit(data, out, head, threads=3):
    if head not in HEADS or threads < 1:
        raise ValueError("Invalid head or thread count")
    configure(SEED)
    torch.set_num_threads(threads)
    d = load(data, "train")
    x = [torch.from_numpy(d[k]) for k in views("train")]
    y = torch.from_numpy(d["labels"]).long()
    model = Segmenter(HEADS[head]).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00025)
    # Keep the order fixed even though the two output layers have different sizes.
    order = torch.Generator().manual_seed(SEED + 1)
    curve = []
    for epoch in range(EPOCHS):
        total = 0
        model.train()
        for idx in torch.randperm(len(y), generator=order).split(24):
            opt.zero_grad(set_to_none=True)
            logits = model(torch.cat([v[idx] for v in x]))
            loss = objective(logits, torch.cat([y[idx]] * 2))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        scheduler.step()
        curve.append(total / len(y))
        print(head, epoch + 1, "of", EPOCHS, "loss", round(curve[-1], 5), flush=True)
    path = Path(out) / f"{head}.npz"
    save_npz(path, **{k: v.contiguous().numpy() for k, v in model.state_dict().items()})
    write_json(
        path.with_suffix(".json"),
        dict(
            head=head,
            epochs=EPOCHS,
            threads=threads,
            seed=SEED,
            parameters=sum(p.numel() for p in model.parameters()),
            poses=len(y),
            views=len(y) * 2,
            training_sha256=digest(Path(data) / "train.npz"),
            loss=curve,
            sha256=digest(path),
        ),
    )


def read(folder, head):
    path = Path(folder) / f"{head}.npz"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if meta["head"] != head or meta["sha256"] != digest(path):
        raise ValueError("Expected the frozen pixel model")
    net = Segmenter(HEADS[head])
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.from_numpy(z[k]) for k in net.state_dict()})
    return net.eval()


@torch.inference_mode()
def probabilities(net, rgb):
    if rgb.ndim != 4 or rgb.shape[1:] != (64, 64, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected RGB bytes")
    return torch.cat([net(x).softmax(1)[:, 1] for x in torch.from_numpy(rgb).split(64)]).numpy()
