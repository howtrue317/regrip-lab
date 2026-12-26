"""Replay four-object acquisitions lazily against the frozen, all-view comparison."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..data import digest, write_json
from ..learning import configure
from .four import BASE, select
from .policy import TargetPolicy
from .quartet import SETS, Quartet, problem
from .retrieval import read_records
from .router import VIEWS
from .traces import agree


class Logs:
    def __init__(self, root=Path(".")):
        folder = Path(root) / "results/target/four"
        self.rows = read_records(folder / "test.csv")
        self.decisions = read_records(folder / "test_decisions.csv")
        revision = json.loads((folder / "frozen.json").read_text())["selected"]
        self.rules = {"original": BASE, "revised": revision}

    def validate(self, i, j, mode, cue, path, score):
        row, log = self.rows[4 * i + j], self.decisions[4 * i + j]
        k = str(cue.view)
        ref = {f: row[f + k] for f in ("wrong", "placed", "reason", "miss", "shift")}
        ref["clean"] = row["ok" + k]
        if (
            k != log[mode]
            or path != log[mode + "_path"]
            or not np.array_equal(cue.raw, [float(row[f + k]) for f in ("dx", "dy")])
            or not agree(score, ref)
        ):
            raise ValueError(f"Four-object replay differs for {row['seed']}/{j}/{mode}")


def inspect(policy, camera, chip, yaw, pitch, trace, rule, recorder=None):
    """camera receives a relative angle. Only called views can contribute an action."""
    seen = {}

    def read(index):
        angle = VIEWS[index]
        rgb = camera(angle)
        cue, mask = policy.inspect(rgb, chip, yaw, pitch, trace, angle=angle)
        if index in seen or cue.view != index:
            raise ValueError("Invalid camera request")
        seen[index] = cue
        if recorder:
            recorder.sense(rgb, mask, cue)
        return cue

    k, path = select(read, **rule)
    if recorder:
        recorder.choose(seen[k])
    return seen[k], path


def replay(cell, camera, policy, logs, i, j, mode, show=None, setup=None):
    if setup is None:
        task, sides, shifts = problem("test", i)
        cell.setup(task, sides, shifts)
        if show:
            cell.capture = show.frame
            show.start(1, j, task.colors[j])
        cp = cell.probe()
    else:
        task, cp = setup
    cell.restore(cp)
    cue, path = inspect(
        policy,
        camera,
        task.colors[j],
        task.case.yaw,
        task.case.pitch,
        cell.history(),
        logs.rules[mode],
        show,
    )
    score = cell.execute(cue.raw / 1000)[j]
    cell.capture = None
    logs.validate(i, j, mode, cue, path, score)
    if show:
        show.stages[0].update(miss=score.miss, reason=score.reason)
    return cue, path, score


def demo(seed, target):
    start, n = SETS["test"]
    i, j = seed - start, target - 1
    if not 0 <= i < n or j not in range(4):
        raise ValueError("Use seed 8080000 to 8080599 and object 1 to 4")
    configure(0)
    policy, logs = TargetPolicy(), Logs()
    with np.load("results/target/four/test_rgb.npz", allow_pickle=False) as z:
        rgb = z["rgb"][i]
    with Quartet() as c:
        task, sides, shifts = problem("test", i)
        c.setup(task, sides, shifts)
        cp = c.probe()
        print(f"Layout {seed}, target {target}, swatch #{task.colors[j].tobytes().hex()}")
        for mode in logs.rules:
            cue, path, result = replay(
                c, lambda a: rgb[VIEWS.index(a)], policy, logs, i, j, mode, setup=(task, cp)
            )
            angles = [VIEWS[int(k)] for k in path.split("-")]
            print(
                f"{mode} cameras {angles}, used {VIEWS[cue.view]} deg, "
                f"{result.reason}, {result.miss:.2f} mm, neighbor {result.shift:.2f} mm"
            )


def audit(root=Path(".")):
    configure(0)
    folder = root / "results/target/four"
    media = root / "docs/media/targets"
    media.mkdir(parents=True, exist_ok=True)
    policy, logs = TargetPolicy(root), Logs(root)
    source = folder / "test_rgb.npz"
    with np.load(source, allow_pickle=False) as z:
        rgb = z["rgb"]
    sheets = {}
    for i in range(0, len(rgb), 100):
        tiles = rgb[i : i + 100].reshape(-1, 10, 4, 64, 64, 3).transpose(0, 3, 1, 2, 4, 5)
        image = tiles.reshape(-1, 40 * 64, 3)
        file = media / f"four-{i // 100:02d}.png"
        Image.fromarray(image).save(file, compress_level=7)
        sheets[file.name] = digest(file)
    results = {}
    with Quartet() as cell:
        for i, images in enumerate(rgb):
            task, sides, shifts = problem("test", i)
            cell.setup(task, sides, shifts)
            cp = cell.probe()
            for j in range(4):
                for mode in logs.rules:
                    _, path, s = replay(
                        cell,
                        lambda a: images[VIEWS.index(a)],
                        policy,
                        logs,
                        i,
                        j,
                        mode,
                        setup=(task, cp),
                    )
                    counts = results.setdefault(mode, dict(attempts=0, clean=0, reads=0))
                    counts["attempts"] += 1
                    counts["reads"] += path.count("-")
                    counts["clean"] += int(s.clean)
            if (i + 1) % 100 == 0:
                print("Replayed", i + 1, "layouts", flush=True)
    write_json(
        media / "four-atlas.json", dict(sheets=sheets, source=digest(source), callbacks=results)
    )
    print(results)


if __name__ == "__main__":
    audit()
