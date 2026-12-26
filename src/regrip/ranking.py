"""Exploratory pairwise ranking on fixed-action outcomes, with a matched BCE control."""

from pathlib import Path

from .data import read_split, write_json
from .evaluation import paired_interval, select
from .learning import choose, load_model, predict, train_one


def ranking(data, out):
    out = Path(out)
    train, val = (read_split(data, k) for k in ("train", "val"))
    runs = []
    for seed in [1701, 1702, 1703]:
        models = {}
        row = dict(seed=seed)
        for method in ("bce", "bce_rank"):
            folder = out / f"{method}_{seed}"
            log = train_one(
                train,
                val,
                "fusion",
                folder,
                seed=seed,
                rank_weight=0.5 if method == "bce_rank" else 0.0,
            )
            net = load_model(folder / "fusion.npz")
            epoch = log["best_epoch"]
            row[method + "_hash"] = log["sha256"]
            models[method] = net
            row[method + "_epoch"] = epoch
        for split in ("test", "shift"):
            d = read_split(data, split)
            ys = {
                method: select(d["outcomes"], choose(predict(net, d["rgb"], d["trace"])))
                for method, net in models.items()
            }
            row[split] = {k: float(v.mean()) for k, v in ys.items()}
            row[split]["paired"] = paired_interval(d["group"], ys["bce_rank"], ys["bce"])
        print(seed, {s: (row[s]["bce"], row[s]["bce_rank"]) for s in ("test", "shift")}, flush=True)
        runs.append(row)
    write_json(out / "ranking.json", dict(runs=runs))
