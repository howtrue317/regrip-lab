"""Render a checkpoint fork with real trajectories and verify it against the CSV."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from ..video import canvas
from ..vision import Camera
from . import factors, scenes
from .policy import RecoveryPolicy

TITLES = {
    "legacy": "Red rule",
    "recovery": "First CNN",
    "semantic": "Paired CNN · 3 classes",
    "binary": "Paired CNN · 2 classes",
    "table": "Color table",
}


def prepare(root, source, split, seed, hand, view):
    if source not in ("variation", "factor"):
        raise ValueError("Unknown experiment")
    folder = root / "examples" / source
    path = root / "results" / source / f"{split}.csv"
    with path.open(encoding="utf8", newline="") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if int(r["seed"]) == seed and r["view"] == view and r.get("hand", "stock") == hand
        ]
    if len(rows) != 1:
        raise ValueError("Expected exactly one matching seed, hand and paint")
    d = (factors if source == "factor" else scenes).load(folder, split)
    selector = d["seed"] == seed
    if source == "factor":
        selector &= d["hand"] == hand
    (i,) = np.flatnonzero(selector)
    if source == "factor":
        t = factors.trial(split, int(d["pose"][i]), hand)
        case = t.case

        def style(cell):
            factors.colors(cell, t, view)
    else:
        case, _, _, tint = scenes.case_at(split, int(i))

        def style(cell):
            if view == "repaint":
                cell.model.geom("object0").rgba[:3] = tint
            if split == "compound":
                import colorsys

                rng = np.random.default_rng([case.seed, 904])
                cell.model.site("target0").rgba[:3] = colorsys.hsv_to_rgb(rng.random(), 0.88, 0.90)

    return case, style, d[view][i], d["trace"][i], rows[0], digest(path)


def encode(out, frames, phases, report):
    import imageio_ffmpeg

    first, second = report["methods"]
    spec = ((first, TITLES[first]), (second, TITLES[second]))
    count = max(map(len, frames.values()))
    start = report["decide_at"]
    movie = imageio_ffmpeg.write_frames(
        str(out.with_suffix(".mp4")),
        size=(1200, 672),
        fps=12.5,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    movie.send(None)
    try:
        for i in range(count):
            pics = [frames[k][min(i, len(frames[k]) - 1)] for k in (first, second)]
            state = [phases[k][i] if i < len(phases[k]) else "done" for k in (first, second)]
            note = state[0] if state[0] == state[1] else " / ".join(state)
            last = i == count - 1
            im = canvas(*pics, report, note, i, count, start, last, branches=spec)
            if last:
                im.save(out.with_suffix(".png"))
            frame = im.tobytes()
            for _ in range(20 if last else 8 if i == start else 1):
                movie.send(frame)
    finally:
        movie.close()


def render(root, out, *, source, split, seed, hand, view, first, second):
    from ..learning import configure

    configure(0)
    root, out = Path(root), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    case, style, rgb, trace, row, receipt = prepare(root, source, split, seed, hand, view)
    methods = (first, second)
    if first == second or any(k not in TITLES for k in methods):
        raise ValueError("Select two distinct supported policies")
    choices = {k: RecoveryPolicy(root, k).decide(rgb, case.yaw, case.pitch, trace) for k in methods}
    report = dict(
        seed=seed,
        source=source,
        split=split,
        view=view,
        hand=hand,
        width=int(row["width"]),
        group=case.group,
        methods=methods,
        records_sha256=receipt,
        results={},
        reasons={},
    )
    frames, phases, paths = {}, {}, {}
    with scenes.BlockCell(report["width"]) as cell, Camera(cell, width=560, height=400) as camera:
        cell.reset(case)
        style(cell)
        common = []
        stages = []

        def record(c, p):
            common.append(camera.overview(c))
            stages.append(p)

        cell.hook = record
        cp = cell.probe()
        if not np.allclose(trace, cell.history(), atol=0.001, rtol=0):
            raise ValueError("Probe changed")
        report["decide_at"] = cp.steps
        with Camera(cell) as decision_cam:
            observed = decision_cam.observe(cell)
            report["identical_sensor"] = bool(np.array_equal(observed, rgb))
        for name, decision in choices.items():
            frames[name] = common.copy()
            phases[name] = stages.copy()

            def follow(c, p, key=name):
                frames[key].append(camera.overview(c))
                phases[key].append(p)

            cell.restore(cp)
            cell.hook = follow
            offset = decision.correction_m
            outcome = cell.execute(offset)
            if (
                outcome.success != bool(int(row[name + "_ok"]))
                or abs(outcome.distance_mm - float(row[name + "_mm"])) > 0.002
            ):
                raise ValueError(f"Rendered outcome disagrees for {name}")
            for j, key in enumerate(("_dx", "_dy")):
                recorded = row[name + key]
                if (offset is None) != (recorded == "") or (
                    recorded != "" and abs(1000 * offset[j] - float(recorded)) > 0.0001
                ):
                    raise ValueError(f"Different action for {name}")
            report["results"][name] = asdict(outcome)
            report[name + "_mm"] = None if offset is None else (1000 * offset).tolist()
            report["reasons"][name] = decision.reason
            paths[name] = np.asarray(cell.rows)
            paths[name + "_mask"] = decision.visible
    np.testing.assert_array_equal(paths[first][: cp.steps], paths[second][: cp.steps])
    save_npz(out.with_suffix(".npz"), rgb=rgb, trace=trace, **paths)
    encode(out, frames, phases, report)
    report["artifacts"] = {
        suffix: digest(out.with_suffix(suffix)) for suffix in (".npz", ".mp4", ".png")
    }
    write_json(out.with_suffix(".json"), report)
    print(
        out.name,
        report["identical_sensor"],
        [(k, round(v["distance_mm"], 2)) for k, v in report["results"].items()],
    )
    return report


def gallery(root, manifest, out):
    for stem, spec in json.loads(Path(manifest).read_text(encoding="utf8")).items():
        render(root, Path(out) / stem, **spec)
