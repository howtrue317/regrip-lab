"""Draw a comparison from simulated frames. All physics steps are recorded."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .protocol import ACTIONS, OFFSETS
from .sim import Cell
from .vision import Camera

INK = "#0b1320"
PALE = "#e8f0f7"
MINT = "#65e3cb"
GOLD = "#ffb65f"
GREY = "#99afc6"


@lru_cache(maxsize=24)
def font(size, mode="normal"):
    names = {
        "normal": ("Arial.ttf", "DejaVuSans.ttf"),
        "bold": ("Arial Bold.ttf", "DejaVuSans-Bold.ttf"),
        "mono": ("Andale Mono.ttf", "DejaVuSansMono.ttf"),
    }
    a, b = names[mode]
    for p in [
        "/System/Library/Fonts/Supplemental/" + a,
        "/usr/share/fonts/truetype/dejavu/" + b,
        b,
    ]:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def label(draw, pos, s, size=18, color=PALE, mode="normal", anchor="la"):
    draw.text(pos, s, font=font(size, mode), fill=color, anchor=anchor)


def canvas(left, right, report, phase, t, n, decision, final, *, compare="fixed", branches=None):
    im = Image.new("RGB", (1200, 672), INK)
    draw = ImageDraw.Draw(im)
    label(draw, (32, 22), "REGRIP", 30, PALE, "bold")
    label(draw, (159, 22), "LAB", 30, MINT, "bold")
    label(draw, (260, 28), "Counterfactual replay", 21, GREY)
    label(
        draw,
        (1168, 30),
        f"FETCH  /  {report['split'].upper()}  /  {report['seed']}",
        16,
        GREY,
        "mono",
        "ra",
    )
    draw.line((32, 78, 1168, 78), fill="#293948", width=1)
    left_key, left_title = (
        ("plane", "Geometry only") if compare == "geometry" else ("color", "Fixed correction")
    )
    if branches is None:
        branches = ((left_key, left_title), ("residual", "Calibrated + residual"))
    for x, frame, (name, title), accent in [
        (32, left, branches[0], GOLD),
        (610, right, branches[1], MINT),
    ]:
        label(draw, (x, 98), title, 23, PALE, "bold")
        a = report.get("color_action")
        off = (
            (None if a == "carry" else 1000 * np.array(OFFSETS[ACTIONS.index(a)]))
            if name == "color"
            else report[name + "_mm"]
        )
        correction = "Carry" if off is None else f"({off[0]:+.0f}, {off[1]:+.0f}) mm"
        label(
            draw,
            (x + 558, 100),
            correction if t >= decision else "Shared probe",
            16,
            accent,
            "mono",
            "ra",
        )
        im.paste(Image.fromarray(frame).resize((558, 398), Image.Resampling.LANCZOS), (x, 143))
        if final:
            result = report["results"][name]
            color = MINT if result["success"] else GOLD
            draw.rounded_rectangle((x + 14, 491, x + 544, 527), radius=6, fill=INK)
            label(draw, (x + 26, 500), "PLACED" if result["success"] else "MISS", 16, color, "bold")
            label(
                draw,
                (x + 530, 499),
                f"{result['distance_mm']:.1f} mm from target",
                16,
                PALE,
                "mono",
                "ra",
            )
    ratio = t / max(n - 1, 1)
    draw.line((32, 575, 1168, 575), fill="#344454", width=5)
    draw.line((32, 575, 32 + 1136 * ratio, 575), fill=MINT, width=5)
    x = 32 + 1136 * decision / (n - 1)
    draw.line((x, 568, x, 582), fill=PALE, width=2)
    label(draw, (32, 598), f"{min(t + 1, n):03d} / {n}", 18, MINT, "mono")
    label(draw, (175, 597), "Same state" if t < decision else "Branch replay", 18, PALE, "bold")
    label(draw, (1168, 598), phase.upper(), 16, GREY, "mono", "ra")
    label(
        draw,
        (32, 631),
        "MuJoCo simulation   /   25 Hz control   /   0.5x playback   /   Goal radius 24 mm",
        15,
        GREY,
    )
    return im


def render(case, fixed, delta, report, out, *, video, gif, compare="fixed"):
    out = Path(out)
    with Cell() as cell, Camera(cell, width=560, height=400) as cam:
        left, right, phases = [], [], []
        cell.reset(case)

        def snap(c, p):
            left.append(cam.overview(c))
            phases.append(p)

        cell.hook = snap
        cp = cell.probe()
        start = len(left)
        right.extend(left)
        cell.restore(cp)
        if compare == "geometry":
            left_key = "plane"
            correction = report["plane_mm"]
            left_outcome = cell.execute(
                None if correction is None else np.asarray(correction) / 1000
            )
        else:
            left_key = "color"
            left_outcome = cell.finish(fixed)
        cell.hook = lambda c, p: right.append(cam.overview(c))
        cell.restore(cp)
        r = cell.execute(delta)
        if any(
            abs(row.distance_mm - report["results"][k]["distance_mm"]) > 0.002
            for row, k in ((left_outcome, left_key), (r, "residual"))
        ):
            raise RuntimeError("Rendering changed simulation outcomes")
        n = max(len(left), len(right))
        left.extend([left[-1]] * (n - len(left)))
        right.extend([right[-1]] * (n - len(right)))
        phases.extend(["done"] * (n - len(phases)))
    writer = None
    if video:
        import imageio_ffmpeg

        writer = imageio_ffmpeg.write_frames(
            str(out / "replay.mp4"),
            size=(1200, 672),
            fps=12.5,
            codec="libx264",
            quality=8,
            macro_block_size=1,
            ffmpeg_log_level="error",
            output_params=["-movflags", "+faststart", "-threads", "2"],
        )
        writer.send(None)
    images = []
    try:
        for t in range(n):
            im = canvas(
                left[t], right[t], report, phases[t], t, n, start, t == n - 1, compare=compare
            )
            if t == n - 1:
                im.save(out / "result.png")
            if t == 0:
                im.save(out / "first.png")
            if gif and (t % 3 == 0 or t == n - 1 or t == start):
                images.append(
                    im.resize((800, 448), Image.Resampling.LANCZOS).quantize(
                        colors=128, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE
                    )
                )
            if writer:
                repeats = 20 if t == n - 1 else 8 if t == start else 1
                for _ in range(repeats):
                    writer.send(im.tobytes())
    finally:
        if writer:
            writer.close()
    if gif:
        times = [240] * len(images)
        times[-1] = 1700
        images[0].save(
            out / "replay.gif",
            save_all=True,
            append_images=images[1:],
            duration=times,
            loop=0,
            optimize=False,
        )
