"""Replay a seed on the live simulator. Video is optional, no window is opened."""

from dataclasses import asdict
from pathlib import Path

import numpy as np

from .baselines import color_servo, is_holding
from .data import save_npz, write_json
from .geometry import clamp, features
from .protocol import ACTIONS, JIG_BASE, SPLITS, make_case
from .sim import Cell
from .vision import Camera


def locate(seed):
    for split, base in {**SPLITS, "jig": JIG_BASE}.items():
        if base <= seed < base + 100_000:
            return split, seed - base
    raise ValueError("Unsupported seed. Try 510005 or 410200.")


def replay(seed, models, out, *, mount="known", video=False, gif=False, compare="fixed"):
    if compare not in ("fixed", "geometry"):
        raise ValueError("Use fixed or geometry for the left branch")
    from .learning import choose, configure, load_model, predict
    from .residual import correct, load_residual

    configure(0)
    models, out = Path(models), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    case = make_case(*locate(seed))
    arrays = {}
    with Cell() as cell, Camera(cell) as sensor:
        cell.reset(case)
        if mount == "board":
            from .board import SIDE, estimate, render_jig

            with Camera(cell, width=SIDE, height=SIDE) as sensor_jig:
                plate = render_jig(sensor_jig, cell)
            arrays["plate"] = plate
            yaw, pitch, _ = estimate(plate)
        elif mount == "nominal":
            yaw, pitch = 0.0, 0.0
        elif mount == "known":
            yaw, pitch = case.yaw, case.pitch
        else:
            raise ValueError("Choose known, nominal or board")
        cp = cell.probe()
        rgb = sensor.observe(cell)
        hist = cell.history()
        raw, obs = features(rgb, yaw, pitch, hist)
        fixed = int(color_servo(rgb[None], hist[None])[0])
        holding = bool(is_holding(hist[None])[0])
        net = load_residual(models / "residual.npz")
        correction = correct(net, obs) if obs[4] > 0 else None
        delta = None if holding else clamp(raw, correction)
        plane = None if holding else clamp(raw)
        prob = predict(load_model(models / "fusion.npz"), rgb[None], hist[None])
        fusion = int(choose(prob)[0])
        report = {
            "seed": seed,
            "mount": mount,
            "yaw_deg": yaw,
            "pitch_deg": pitch,
            "split": case.split,
            "stratum": case.group,
            "goal_m": cell.goal.tolist(),
            "decide_at": cp.steps,
            "color_action": ACTIONS[fixed],
            "fusion_action": ACTIONS[fusion],
            "fusion_scores": prob[0].tolist(),
            "plane_mm": None if holding else (1000 * plane).tolist(),
            "residual_mm": None if holding else (1000 * delta).tolist(),
            "results": {},
        }
        arrays.update(inspection_rgb=rgb, history=hist, goal=cell.goal)
        for name, a in [
            ("carry", 0),
            ("retry", 1),
            ("color", fixed),
            ("fusion", fusion),
            ("plane", plane),
            ("residual", delta),
        ]:
            cell.restore(cp)
            result = cell.execute(a) if name in ("plane", "residual") else cell.finish(a)
            report["results"][name] = asdict(result)
            arrays[name] = np.array(cell.rows)
    write_json(out / "replay.json", report)
    save_npz(out / "trajectory.npz", **arrays)
    if video or gif:
        from .video import render

        render(case, fixed, delta, report, out, video=video, gif=gif, compare=compare)
    return report
