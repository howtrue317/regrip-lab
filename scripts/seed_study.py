"""Training variability across three prespecified reruns of the same fusion architecture."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, stdev

from regrip.data import read_split, write_json
from regrip.evaluation import select
from regrip.learning import choose, load_model, predict, train_one


def main():
    parser = ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("examples/scenes"))
    parser.add_argument("--out", type=Path, default=Path("runs/repeats"))
    a = parser.parse_args()
    train = read_split(a.data, "train")
    val = read_split(a.data, "val")
    results = []
    for seed in [1701, 1702, 1703]:
        job = a.out / str(seed)
        log = train_one(train, val, "fusion", job, seed=seed)
        write_json(job / "log.json", log)
        net = load_model(job / "fusion.npz")
        row = dict(seed=seed, epoch=log["best_epoch"], weights=log["sha256"])
        for s in ("test", "shift"):
            d = read_split(a.data, s)
            ix = choose(predict(net, d["rgb"], d["trace"]))
            row[s] = float(select(d["outcomes"], ix).mean())
        print(row, flush=True)
        results.append(row)
    write_json(
        a.out / "seeds.json",
        dict(
            runs=results,
            **{
                s: dict(mean=mean(r[s] for r in results), sample_sd=stdev(r[s] for r in results))
                for s in ("test", "shift")
            },
        ),
    )


if __name__ == "__main__":
    main()
