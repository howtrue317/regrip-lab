"""Sensitivity to incorrect extrinsics with all simulator observations held fixed."""

import csv
from pathlib import Path

import numpy as np

from .baselines import is_holding
from .data import read_split, write_json
from .evaluation import paired_interval
from .geometry import clamp, features
from .protocol import make_case
from .sim import Cell


def calibrations(case):
    # Perturb only the extrinsics assumed by the policy, not the true camera.
    yield "known", case.yaw, case.pitch
    yield "nominal_mount", 0.0, 0.0
    for error in (5, 15):
        signs = np.random.default_rng([case.seed, 983]).choice([-1, 1], 2)
        yield f"error_{error}", case.yaw + signs[0] * error, case.pitch + signs[1] * error


def sensitivity(data, models, out):
    from .learning import configure
    from .residual import correct, load_residual

    configure(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    net = load_residual(Path(models) / "residual.npz")
    d = read_split(data, "audit_shift")
    held = is_holding(d["trace"])
    records = []
    with Cell() as c:
        for i, seed in enumerate(d["seed"]):
            case = make_case("audit_shift", i)
            c.reset(case)
            cp = c.probe()
            if not np.allclose(c.history(), d["trace"][i], atol=0.001):
                raise ValueError("Unexpected simulator state")
            row = dict(seed=int(seed), group=case.group)
            for tag, yaw, pitch in calibrations(case):
                raw, z = features(d["rgb"][i], yaw, pitch, d["trace"][i])
                residual = correct(net, z) if z[4] > 0 else None
                for name, delta in (("plane", None), ("residual", residual)):
                    c.restore(cp)
                    r = c.execute(None if held[i] else clamp(raw, delta))
                    row[tag + "_" + name] = int(r.success)
            records.append(row)
            if (i + 1) % 100 == 0:
                print(f"camera sensitivity: {i + 1} / {len(d['seed'])}", flush=True)
    with (out / "sensitivity.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    scores = {}
    for name in ("plane", "residual"):
        base = np.array([r[f"known_{name}"] for r in records])
        for tag, _, _ in calibrations(make_case("audit_shift", 0)):
            key = f"{tag}_{name}"
            y = np.array([r[key] for r in records])
            scores[key] = dict(
                n=len(y),
                hits=int(y.sum()),
                success=float(y.mean()),
                against_known=paired_interval(d["group"], y, base),
            )
            print(f"{key}: {y.mean():.2%}")
    write_json(out / "sensitivity.json", scores)
