"""Time one real policy decision per call on the released RGB observations, batch size one."""

import argparse
import itertools
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ..data import digest, write_json
from .retrieval import read_records, write_records
from .router import VIEWS

MODES = ("single", "active", "always")
ORDERS = tuple(itertools.permutations(MODES))
WARMUP = 48
REPEATS = 3
SEED = 3826


def schedule(n):
    if n % len(ORDERS):
        raise ValueError("Use a whole number of order blocks")
    rng = np.random.default_rng(SEED)
    for rep in range(REPEATS):
        for i, idx in enumerate(rng.permutation(n)):
            for position, mode in enumerate(ORDERS[i % len(ORDERS)]):
                yield rep, int(idx), position, mode


def summary(path, out, machine):
    query = read_records(out / "test.csv")
    rows = read_records(path)
    values = {k: [] for k in MODES}
    strata = {0: [], 1: []}
    by_pass = [{k: [] for k in MODES} for _ in range(REPEATS)]
    for r, (rep, idx, position, mode) in zip(rows, schedule(len(query)), strict=True):
        q = query[idx]
        if (
            (r["seed"], r["query"], r["method"], r["action"])
            != (q["seed"], q["query"], mode, q[mode])
            or int(r["rep"]) != rep
            or int(r["position"]) != position
            or int(r["ns"]) <= 0
            or int(r["read"]) != int(q.get(mode + "_request", 0))
        ):
            raise ValueError("Timing key, view or order differs from comparison")
        ns = int(r["ns"])
        values[mode].append(ns)
        by_pass[rep][mode].append(ns)
        if mode == "active":
            strata[int(r["read"])].append(ns)

    def summarize(samples):
        ms = np.array(samples, dtype=float) / 1e6
        return dict(
            calls=len(samples),
            mean_ms=round(float(ms.mean()), 4),
            p50_ms=round(float(np.quantile(ms, 0.5)), 4),
            p95_ms=round(float(np.quantile(ms, 0.95)), 4),
            p99_ms=round(float(np.quantile(ms, 0.99)), 4),
        )

    return dict(
        environment=machine,
        shuffle_seed=SEED,
        repeats=REPEATS,
        warmup_per_mode=WARMUP,
        queries=len(query),
        decisions=digest(out / "test.csv"),
        source=digest(__file__),
        sha256=digest(path),
        total={k: summarize(v) for k, v in values.items()},
        conditional={str(k): summarize(v) for k, v in strata.items()},
        passes=[{k: summarize(v) for k, v in run.items()} for run in by_pass],
        mean_saving_vs_always_pct=round(
            100 * (1 - sum(values["active"]) / sum(values["always"])), 4
        ),
    )


def benchmark(dest, cpu, root=Path(".")):
    import torch

    from ..learning import configure
    from .collect import load
    from .policy import TargetPolicy

    configure(0)
    policy = TargetPolicy(root)
    data = load("test", root / "examples/target")
    out = root / "results/target"
    queries = read_records(out / "test.csv")
    branches = {
        (r["seed"], r["query"], r["method"]): np.array([float(r["dx"]), float(r["dy"])])
        for r in read_records(out / "test_branches.csv")
    }
    machine = dict(
        cpu=cpu,
        arch=platform.machine(),
        os=platform.system(),
        python=platform.python_version(),
        numpy=np.__version__,
        torch=str(torch.__version__),
        intraop_threads=torch.get_num_threads(),
        batch=1,
        timer="perf_counter_ns",
        inputs="in-memory RGB, mount, trace, swatch",
    )

    def one(idx, mode):
        i, j = divmod(idx, 3)
        args = (
            data["rgb"][i, 0],
            data["swatches"][i, j],
            data["yaw"][i],
            data["pitch"][i],
            data["trace"][i],
        )
        calls = []

        def acquire(angle):
            calls.append(angle)
            return data["rgb"][i, VIEWS.index(angle)]

        start = perf_counter_ns()
        state = policy.decide(*args, acquire, mode=mode)
        elapsed = perf_counter_ns() - start
        q = queries[idx]
        if (
            len(calls) > 1
            or (calls and calls != [180])
            or not np.allclose(
                state.action_mm, branches[q["seed"], q["query"], q[mode]], atol=0.001, rtol=0
            )
        ):
            raise ValueError("Decision differs from recorded prediction")
        return dict(
            seed=q["seed"],
            query=q["query"],
            method=mode,
            read=len(calls),
            action=state.center + str(state.chosen.view),
            ns=elapsed,
        )

    for idx in range(WARMUP):
        for mode in ORDERS[idx % len(ORDERS)]:
            one(idx, mode)
    rows = []
    for rep, idx, position, mode in schedule(len(queries)):
        rows.append(dict(rep=rep, position=position, **one(idx, mode)))
        if len(rows) % (len(queries) * 3) == 0:
            print("Timed", len(rows), "decisions", flush=True)
    file = dest / "calls.csv"
    write_records(file, rows)
    report = summary(file, out, machine)
    write_json(dest / "report.json", report)
    print(report["total"])
    print("Mean time saved vs always reading both", report["mean_saving_vs_always_pct"], "%")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/v3/timing"))
    p.add_argument(
        "--cpu", default="unspecified", help="Generic CPU model for this local observation"
    )
    a = p.parse_args()
    benchmark(a.out, a.cpu)
