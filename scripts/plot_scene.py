"""Build the README diagnostic directly from the saved paired simulator arrays."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from regrip.variation import factors
from regrip.variation.site import BASE, MINT, ORANGE
from regrip.video import GOLD, GREY, INK, PALE, label


def draw(root=Path(".")):
    media = root / "docs/media/factors"
    spec = json.loads((media / "marker.json").read_text(encoding="utf8"))
    d = factors.load(root / "examples/factor", "factor")
    (i,) = np.flatnonzero((d["seed"] == spec["seed"]) & (d["hand"] == spec["hand"]))
    goal = d["labels"][i] == 2
    with np.load(media / "marker.npz", allow_pickle=False) as frames:
        rgb = frames["rgb"]
        images = [rgb]
        counts = []
        for method in spec["methods"]:
            mask = frames[method + "_mask"]
            panel = np.where(mask[..., None], MINT, BASE)
            panel[mask & goal] = ORANGE
            counts.append(int((mask & goal).sum()))
            images.append(panel)
    im = Image.new("RGB", (1320, 474), INK)
    pen = ImageDraw.Draw(im)
    label(pen, (35, 23), "REGRIP", 29, PALE, "bold")
    label(pen, (156, 23), "LAB", 29, "#63dfc4", "bold")
    label(pen, (250, 28), "Why did the gripper move the wrong way?", 23, PALE, "bold")
    label(pen, (1285, 31), f"FETCH   /   SIM   /   {spec['seed']}", 16, GREY, "mono", "ra")
    pen.line((35, 76, 1285, 76), fill="#374658", width=1)
    for j, (title, subtitle) in enumerate(
        [
            ("Camera input", f"{spec['width']} mm block"),
            ("First CNN", f"{counts[0]} marker pixels"),
            ("Paired CNN", f"{counts[1]} marker pixels"),
        ]
    ):
        x = 35 + 277 * j
        im.paste(Image.fromarray(images[j]).resize((256, 256), Image.Resampling.NEAREST), (x, 105))
        pen.rectangle((x, 105, x + 255, 360), outline="#46596b")
        label(pen, (x, 381), title, 23, PALE, "bold")
        label(pen, (x, 418), subtitle, 20, [GREY, GOLD, "#63dfc4"][j], "mono")
    x = 897
    label(pen, (x, 106), "FINAL DISTANCE TO GOAL", 16, GREY, "mono")
    for j, k in enumerate(spec["methods"]):
        m = spec["results"][k]["distance_mm"]
        y = 146 + 99 * j
        accent = [GOLD, "#63dfc4"][j]
        label(pen, (x, y), ["First CNN", "Paired CNN"][j], 21, PALE, "bold")
        label(pen, (1285, y), f"{m:.1f} mm", 22, accent, "mono", "ra")
        pen.rectangle((x, y + 42, x + 384, y + 57), fill="#26394b")
        pen.rectangle((x, y + 42, x + round(m / 200 * 384), y + 57), fill=accent)
        cutoff = x + round(24 / 200 * 384)
        pen.line((cutoff, y + 36, cutoff, y + 63), fill=PALE, width=2)
    label(pen, (x, 331), "White tick = 24 mm limit", 18, GREY)
    for j, (color, txt) in enumerate(
        [("#63dfc4", "Predicted foreground"), (GOLD, "Goal mistaken for the block")]
    ):
        y = 385 + j * 35
        pen.rounded_rectangle((x, y, x + 15, y + 15), radius=3, fill=color)
        label(pen, (x + 26, y - 4), txt, 19, PALE)
    return im


if __name__ == "__main__":
    draw().save("docs/media/decision-388452.png")
