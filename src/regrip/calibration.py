"""Compare estimated mounts to nominal and known camera angles on new scenes."""

import csv
from pathlib import Path

import numpy as np

from .baselines import is_holding
from .board import SIDE, estimate, render_jig
from .data import digest, save_npz, write_json
from .evaluation import paired_interval
from .geometry import clamp, features
from .protocol import make_case
from .sim import Cell
from .vision import Camera


def compare(models, out, count=600):
    from .learning import configure
    from .residual import correct, load_residual

    if not 0 < count <= 100_000:
        raise ValueError("Invalid scene count")
    configure(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = Path(models) / "residual.npz"
    net = load_residual(path)
    rows = []
    samples = []
    with Cell() as c, Camera(c, width=SIDE, height=SIDE) as jig, Camera(c) as cam:
        for i in range(count):
            case = make_case("jig", i)
            c.reset(case)
            plate = render_jig(jig, c)
            try:
                a, b, rms = estimate(plate)
            except ValueError:
                a, b, rms = 0.0, 0.0, -1.0
            cp = c.probe()
            rgb = cam.observe(c)
            trace = c.history()
            held = is_holding(trace[None])[0]
            row = dict(
                seed=case.seed,
                group=case.group,
                yaw=case.yaw,
                pitch=case.pitch,
                estimated_yaw=a,
                estimated_pitch=b,
                rms_pixels=rms,
            )
            if i < 12:
                samples.append(plate)
            for name, yaw, pitch in [
                ("nominal", 0.0, 0.0),
                ("board", a, b),
                ("known", case.yaw, case.pitch),
            ]:
                raw, obs = features(rgb, yaw, pitch, trace)
                extra = correct(net, obs) if obs[4] > 0 else None
                c.restore(cp)
                outcome = c.execute(None if held else clamp(raw, extra))
                row[name + "_ok"] = int(outcome.success)
                row[name + "_error_mm"] = round(outcome.distance_mm, 3)
            rows.append(row)
            if (i + 1) % 100 == 0:
                print(f"plate exposures: {i + 1}/{count}", flush=True)
    save_npz(out / "plates.npz", images=np.array(samples))
    with (out / "calibration.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    groups = np.array([r["group"] for r in rows])
    ok = {k: np.array([r[k + "_ok"] for r in rows]) for k in ("nominal", "board", "known")}
    result = dict(
        n=count,
        weights=digest(path),
        rejected=sum(r["rms_pixels"] < 0 for r in rows),
        mae_deg={
            k: float(np.mean([abs(r[k] - r["estimated_" + k]) for r in rows]))
            for k in ["yaw", "pitch"]
        },
        hits={k: int(y.sum()) for k, y in ok.items()},
        board_minus_nominal=paired_interval(groups, ok["board"], ok["nominal"]),
        board_minus_known=paired_interval(groups, ok["board"], ok["known"]),
    )
    write_json(out / "calibration.json", result)
    print(result)
