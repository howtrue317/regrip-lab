"""Render and cross-check silent comparison clips against recorded physical branches."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..data import digest, save_npz, write_json
from ..learning import configure
from ..video import font
from ..vision import Camera
from . import chain
from .perception import color_match
from .policy import TargetPolicy
from .quartet import Quartet
from .retrieval import read_records
from .router import VIEWS
from .traces import agree
from .world import Trio, layout

CLIPS = {
    "rescue": (8030921, 0, "single", "active", 135),
    "color": (8030158, 0, "color", "active", 210),
    "loss": (8030841, 1, "single", "active", 140),
    "sequence": (8060056, None, "front", "active", 135),
    "third": (8060028, None, "active", "escalate", 135),
    "four": (8080150, 1, "original", "revised", 135),
}
NAMES = {
    "single": "Front only",
    "front": "Front only",
    "color": "Color threshold",
    "active": "Selective view",
    "escalate": "Up to three views",
    "original": "Area only",
    "revised": "Area + uncertainty",
}
REASONS = {
    "ok": "Placed",
    "wrong_lift": "Wrong item",
    "disturbed": "Neighbor moved",
    "miss": "Off target",
    "no_lift": "No lift",
    "held": "Still held",
    "unstable": "Unstable",
}
W, H = 1280, 752
MINT, AMBER, LIGHT, MUTED = "#6be5c8", "#ffba78", "#eff5fc", "#a2b7cd"
FPS = 15


class Recorder:
    def __init__(self, observer, az):
        self.cam = observer
        self.az = az
        self.frames = []
        self.stages = []

    def start(self, stage, j, chip):
        self.stages.append(dict(stage=stage, target=j, chip=chip.tobytes().hex(), sensors=[]))

    def sense(self, rgb, mask, cue):
        self.stages[-1]["sensors"].append((cue.view, rgb, mask))

    def choose(self, cue):
        self.stages[-1]["selected"] = cue.view

    def frame(self, c, phase):
        orbit = self.cam.cam
        orbit.lookat[:] = c.pick + [0, 0.076, 0.057]
        orbit.distance = 0.725
        orbit.azimuth = self.az
        orbit.elevation = -38
        # Make only the observer's screen translucent. Restore before the policy reads it.
        panels = [c.model.geom("screen").rgba]
        if isinstance(c, Quartet):
            panels.append(c.model.geom("screen2").rgba)
        opacity = [p[3] for p in panels]
        try:
            for p in panels:
                p[3] *= 0.17
            view = self.cam._view(c)
        finally:
            for p, alpha in zip(panels, opacity, strict=True):
                p[3] = alpha
        self.frames.append((view, phase, len(self.stages) - 1))


def record(c, cam, observer, policy, key, mode, root):
    seed, j, _, _, az = CLIPS[key]
    show = Recorder(observer, az)
    res = root / "results/target"
    if key == "four":
        from .four_live import Logs, replay
        from .quartet import SETS

        _, _, score = replay(
            c,
            lambda a: cam.observe(c, azimuth_offset=a),
            policy,
            Logs(root),
            seed - SETS["test"][0],
            j,
            mode,
            show,
        )
        ok = score.clean
    elif j is None:
        t = chain.mission("test", seed - chain.SETS["test"][0])
        row = chain.rollout(c, cam, policy, t, mode, show)
        official = next(
            r
            for r in read_records(res / "chain/test.csv")
            if int(r["seed"]) == seed and r["mode"] == mode
        )
        if {k: str(v) for k, v in row.items()} != official:
            raise ValueError("Sequence replay does not match official row")
        for stage, rec in enumerate(show.stages, 1):
            rec.update(miss=float(row[f"miss{stage}"]), reason=row[f"reason{stage}"])
        ok = bool(row["ok"])
    else:
        t = layout("test", seed - 8030000)
        c.reset_layout(t)
        c.capture = show.frame
        chip = t.colors[j]
        show.start(1, j, chip)
        fork = c.probe()
        record = next(
            r
            for r in read_records(res / "test.csv")
            if int(r["seed"]) == seed and int(r["query"]) == j
        )
        row = next(
            r
            for r in read_records(res / "test_branches.csv")
            if int(r["seed"]) == seed and int(r["query"]) == j and r["method"] == record[mode]
        )
        params = chip, c.case.yaw, c.case.pitch, c.history()
        views = [0] + (
            [int(record["active_request"])]
            if mode == "active" and record["active_request"] != "0"
            else []
        )
        for k in views:
            x = cam.observe(c, azimuth_offset=VIEWS[k])
            cue, mask = policy.inspect(x, *params, angle=VIEWS[k])
            if mode == "color":
                mask = color_match(x, chip)
            show.sense(x, mask, cue)
            if k == (int(row["method"][-1]) if mode != "color" else 0):
                show.choose(cue)
        c.restore(fork)
        score = c.execute(np.array([float(row["dx"]), float(row["dy"])]) / 1000)[j]
        c.capture = None
        if not agree(score, row):
            raise ValueError("Single-pick replay does not match official row")
        ok = score.clean
        show.stages[0].update(miss=score.miss, reason=score.reason)
    arrays = {
        mode + "_xyz": np.stack(c.track),
        mode + "_trace": np.stack(c.rows)[:, [0, 1, 2, 6, 7, 8, 9, 10, 11]],
    }
    info = []
    for s in show.stages:
        info.append({k: v for k, v in s.items() if k != "sensors"})
        info[-1]["sensors"] = []
        for k, rgb, mask in s["sensors"]:
            stem = f"{mode}_{s['stage']}_{k}"
            arrays[stem + "_rgb"] = rgb
            arrays[stem + "_mask"] = mask
            info[-1]["sensors"].append(dict(view=VIEWS[k], index=k, pixels=int(mask.sum())))
    return show, dict(method=mode, success=ok, stages=info), arrays


def text(draw, xy, s, pts=19, tint=LIGHT, style="normal", anchor="lm"):
    draw.text(xy, s, fill=tint, font=font(pts, style), anchor=anchor)


def paint(frame, left, right, meta, t):
    d = ImageDraw.Draw(frame)
    side = t // 106
    local = t % 106
    current = left.stages[side]
    ends = local == 105
    display = local >= 30
    text(d, (34, 40), "REGRIP", 27, LIGHT, "bold")
    text(d, (147, 40), "LAB", 27, MINT, "bold")
    d.line((229, 24, 229, 56), fill="#3c5067", width=2)
    text(d, (254, 41), f"PICK {side + 1} / {len(left.stages)}", 20, MUTED, "mono")
    text(d, (470, 41), "Target", 23, LIGHT, "bold")
    d.rounded_rectangle(
        (558, 23, 636, 57), 7, fill="#" + current["chip"], outline="#afd4eb", width=1
    )
    text(d, (657, 41), "#" + current["chip"].upper(), 20, LIGHT, "mono")
    text(d, (1246, 41), f"MUJOCO   /   {meta['seed']}", 18, MUTED, "mono", "rm")
    for x, show, series, accent in (
        (32, left, meta["series"][0], AMBER),
        (650, right, meta["series"][1], MINT),
    ):
        view, phase, stage = show.frames[t]
        item = show.stages[stage]
        rec = series["stages"][stage]
        d.rounded_rectangle(
            (x, 81, x + 597, 658), radius=13, fill="#15263a", outline="#32475e", width=1
        )
        d.rounded_rectangle((x + 18, 101, x + 23, 126), radius=2, fill=accent)
        text(d, (x + 38, 114), NAMES[series["method"]], 24, LIGHT, "bold")
        if ends:
            success = rec["reason"] == "ok"
            text(
                d,
                (x + 578, 115),
                REASONS[rec["reason"]],
                21,
                MINT if success else AMBER,
                "bold",
                "rm",
            )
        else:
            text(
                d,
                (x + 578, 115),
                ("PROBE" if local < 30 else phase.upper()),
                18,
                MUTED,
                "mono",
                "rm",
            )
        frame.paste(Image.fromarray(view), (x + 1, 144))
        if display:
            active = next(r for r in rec["sensors"] if r["index"] == item["selected"])
            total = len(rec["sensors"])
            for i, (k, rgb, mask) in enumerate(item["sensors"]):
                panel = Image.fromarray(rgb).resize((78, 78), Image.Resampling.NEAREST)
                u = x + 18 + i * 91
                d.rounded_rectangle(
                    (u - 3, 557, u + 80, 640),
                    radius=3,
                    width=2,
                    outline=accent if k == item["selected"] else "#3c5067",
                )
                frame.paste(panel, (u, 560))
            x2 = x + 24 + total * 91
            text(
                d,
                (x2, 580),
                f"{active['view']:+d}°" if active["view"] else "Front",
                20,
                accent,
                "bold",
            )
            text(d, (x2, 618), f"{active['pixels']} px", 18, MUTED, "mono")
            value = (
                f"{rec['miss']:.1f} mm" if ends else f"{total} view" + ("s" if total > 1 else "")
            )
            text(d, (x + 578, 579), value, 23, LIGHT, "bold", "rm")
            text(
                d, (x + 578, 617), "final offset" if ends else "acquired", 18, MUTED, "normal", "rm"
            )
        else:
            text(
                d,
                (x + 22, 582),
                "Shared open-gripper probe" if side == 0 else "Continue from the first placement",
                23,
                LIGHT,
                "bold",
            )
            text(d, (x + 22, 618), "Waiting for the post-lift inspection frame", 18, MUTED)
    y = 699
    n = len(left.frames)
    text(d, (32, y), f"STEP {t + 1:03d} / {n}", 18, LIGHT, "mono")
    d.rounded_rectangle((240, y - 3, 1018, y + 3), 3, fill="#324459")
    d.rounded_rectangle((240, y - 3, 240 + round(778 * (t + 1) / n), y + 3), 3, fill=MINT)
    for i in range(len(left.stages)):
        u = 240 + int(778 * (i * 106 + 31) / n)
        d.line((u, y - 10, u, y + 10), fill=LIGHT, width=2)
    text(d, (1247, y), "24 mm goal radius", 20, MUTED, "normal", "rm")
    return frame


def render(root, key):
    import imageio_ffmpeg

    configure(0)
    out = root / "docs/media/targets"
    out.mkdir(parents=True, exist_ok=True)
    seed, j, a, b, _ = CLIPS[key]
    policy = TargetPolicy(root)
    world = Quartet if key == "four" else Trio
    with world() as cell, Camera(cell) as cam, Camera(cell, width=596, height=400) as observer:
        left, s1, p1 = record(cell, cam, observer, policy, key, a, root)
        right, s2, p2 = record(cell, cam, observer, policy, key, b, root)
    np.testing.assert_array_equal(p1[a + "_xyz"][:31], p2[b + "_xyz"][:31])
    save_npz(out / (key + ".npz"), **p1, **p2)
    meta = dict(
        seed=seed,
        query=j,
        steps=len(left.frames),
        fps=FPS,
        series=[s1, s2],
        observer="Baffle translucent in spectator view only. Camera chips show original RGB.",
    )
    filename = out / (key + ".mp4")
    stream = imageio_ffmpeg.write_frames(
        str(filename),
        size=(W, H),
        fps=FPS,
        codec="libx264",
        quality=8,
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=["-movflags", "+faststart", "-threads", "2"],
    )
    stream.send(None)
    frames = 0
    try:
        for t in range(len(left.frames)):
            frame = paint(Image.new("RGB", (W, H), "#0b1626"), left, right, meta, t)
            local = t % 106
            if t == (66 if key in ("rescue", "color") else len(left.frames) - 1):
                frame.save(out / (key + ".png"))
            repeat = 21 if local == 30 else (28 if local == 105 else 1)
            raw = frame.tobytes()
            for _ in range(repeat):
                stream.send(raw)
            frames += repeat
    finally:
        stream.close()
    meta["frames"] = frames
    meta["artifacts"] = {
        suffix: digest(out / (key + suffix)) for suffix in (".png", ".mp4", ".npz")
    }
    write_json(out / (key + ".json"), meta)
    print(key, seed, [s["success"] for s in meta["series"]], frames, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", choices=CLIPS)
    args = parser.parse_args()
    for key in args.keys:
        render(Path("."), key)
