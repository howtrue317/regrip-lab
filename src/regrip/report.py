"""Write an interactive, self-contained HTML report. No remote services."""

import base64
import csv
import io
import json
from importlib.resources import files
from pathlib import Path

from PIL import Image

from .data import read_split


def b64(data):
    return base64.b64encode(data).decode("ascii")


def report(results, out, data=Path("examples/scenes"), demo=Path("docs/media")):
    results, out, media = Path(results), Path(out), Path(demo)
    stats = json.loads((results / "audit.json").read_text(encoding="utf-8"))
    with (results / "audit.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    for split in ["audit", "audit_shift"]:
        d = read_split(data, split)
        ref = [r for r in records if r["split"] == split]
        if [int(r["seed"]) for r in ref] != list(d["seed"]):
            raise ValueError("Image keys do not match the audit")
        for r, rgb in zip(ref, d["rgb"]):
            target = io.BytesIO()
            Image.fromarray(rgb).save(target, "PNG")
            r["frame"] = b64(target.getvalue())
    tmpl = files("regrip").joinpath("explorer.html").read_text(encoding="utf-8")

    def optional(filename):
        file = results / filename
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else None

    payload = json.dumps(
        dict(
            stats=stats["splits"],
            rows=records,
            camera=optional("sensitivity.json"),
            board=optional("calibration.json"),
            forecast=optional("forecast.json"),
            plan=optional("plan.json"),
            quality=optional("quality.json"),
            ranking=optional("ranking.json"),
        ),
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    output = tmpl.replace("@@DATA@@", payload).replace(
        "@@VIDEO@@", b64((media / "replay.mp4").read_bytes())
    )
    output = output.replace("@@POSTER@@", b64((media / "result.png").read_bytes()))
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(output, encoding="utf-8")
    print(f"Wrote {out} with {len(records):,} inspection frames")
