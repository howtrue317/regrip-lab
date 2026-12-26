"""Optional second camera with explicit sensor cost and a frozen single-frame model."""

import colorsys
import csv
import json
from pathlib import Path

import numpy as np

from ..data import digest, save_npz, write_json
from ..evaluation import paired_interval
from ..protocol import make_case
from ..vision import Camera
from .factors import Trial, colors
from .scenes import BlockCell, MissedClose

SPLITS = {"dev": (90_000, 240), "test": (96_000, 1200)}
WIDTHS = (24, 42, 56, 66)
CUTS = (7, 20, 40)
POLICIES = ("single", "both", *(f"sparse{k}" for k in CUTS))


def cases(split):
    start, n = SPLITS[split]
    for i in range(n):
        case = make_case("shift", start + i // 5 * 6 + (0, 2, 3, 4, 5)[i % 5])
        opened = i // 20 % 2
        rng = np.random.default_rng([case.seed, 6919])
        yield Trial(
            i,
            "open" if opened else "close",
            MissedClose(**vars(case)) if opened else case,
            WIDTHS[i // 5 % 4],
            colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.05, 1), rng.uniform(0.55, 1)),
            colorsys.hsv_to_rgb(rng.random(), 0.88, 0.90),
        )


def collect(folder, split):
    trials = list(cases(split))
    slots = [None] * len(trials)
    for w in WIDTHS:
        with BlockCell(w) as c, Camera(c) as cam:
            for t in trials:
                if t.width != w:
                    continue
                c.reset(t.case)
                c.probe()
                colors(c, t, "color_marker")
                slots[t.pose] = dict(
                    seed=t.case.seed,
                    primary=cam.observe(c),
                    opposite=cam.observe(c, azimuth_offset=180),
                    trace=c.history(),
                )
        print(split, w, "mm captured", flush=True)
    path = Path(folder) / f"{split}.npz"
    save_npz(path, **{k: np.stack([s[k] for s in slots]) for k in slots[0]})
    write_json(path.with_suffix(".json"), dict(split=split, sha256=digest(path), count=len(slots)))


def load(folder, split):
    p = Path(folder) / f"{split}.npz"
    m = json.loads(p.with_suffix(".json").read_text(encoding="utf8"))
    n = SPLITS[split][1]
    if m["split"] != split or m["count"] != n or m["sha256"] != digest(p):
        raise ValueError("Invalid second-view observations")
    with np.load(p, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if (
        d["seed"].tolist() != [t.case.seed for t in cases(split)]
        or d["trace"].shape != (n, 20, 6)
        or not np.isfinite(d["trace"]).all()
        or any(
            d[k].shape != (n, 64, 64, 3) or d[k].dtype != np.uint8 for k in ("primary", "opposite")
        )
    ):
        raise ValueError("Bad second-view input")
    return d


def request(name, carry, support):
    """A routing decision based on camera 1 alone."""
    if name not in POLICIES:
        raise ValueError("Unknown second-view policy")
    return not carry and (name == "both" or (name.startswith("sparse") and support < 7))


def replace(name, support, other):
    return other >= 7 and (other > support if name == "both" else other >= int(name[6:]))


def decide(policy, rgb, yaw, pitch, trace, get_opposite, *, mode):
    """The live path does not even call the second sensor unless requested."""
    first = policy.decide(rgb, yaw, pitch, trace)
    a = first.correction_m
    pixels = int(first.visible.sum())
    if not request(mode, a is None, pixels):
        return a, False, False
    second = policy.decide(get_opposite(), yaw, pitch, trace)
    use = replace(mode, pixels, int(second.visible.sum()))
    return -second.correction_m if use else a, True, use


def summarize(rows):
    def col(k):
        return np.asarray([int(r[k]) for r in rows])

    strata = np.asarray([f"{r['hand']}/{r['group']}/{r['width']}" for r in rows])
    scores = {}
    for k in POLICIES:
        ok = col(k + "_ok")
        scores[k] = dict(
            n=len(ok),
            placed=int(ok.sum()),
            rate=float(ok.mean()),
            extra_reads=int(col(k + "_request").sum()),
            replaced=int(col(k + "_replace").sum()),
            paired=paired_interval(strata, ok, col("single_ok")),
        )
    return scores


def freeze(dev, out):
    dev = Path(dev)
    stats = json.loads(dev.read_text(encoding="utf8"))
    if stats["split"] != "dev" or stats["records_sha256"] != digest(dev.with_suffix(".csv")):
        raise ValueError("Select only on verified development observations")
    choice = max(CUTS, key=lambda n: (stats["scores"][f"sparse{n}"]["placed"], n))
    lock = dict(
        selected=f"sparse{choice}",
        development_sha256=digest(dev),
        policy_sha256=stats["policy_sha256"],
    )
    write_json(out, lock)
    return lock


def evaluate(root, data, split, out, lockfile=None):
    from ..learning import configure
    from .policy import RecoveryPolicy

    configure(0)
    root = Path(root)
    policy_id = digest(root / "results/factor/frozen.json")
    selected = None
    if split == "test":
        if not lockfile:
            raise ValueError("Lock the selective threshold first")
        lock = json.loads(Path(lockfile).read_text(encoding="utf8"))
        if lock["policy_sha256"] != policy_id:
            raise ValueError("Frozen single-frame policy changed")
        selected = lock["selected"]
    policy = RecoveryPolicy(root)
    d = load(data, split)
    rows = []
    for width in WIDTHS:
        with BlockCell(width) as cell:
            for t in cases(split):
                if t.width != width:
                    continue
                i = t.pose
                cell.reset(t.case)
                cp = cell.probe()
                trace = d["trace"][i]
                if not np.allclose(trace, cell.history(), atol=0.001, rtol=0):
                    raise ValueError("Changed probe")

                def read(k, idx=i, case=t.case, x=trace):
                    return policy.decide(d[k][idx], case.yaw, case.pitch, x)

                primary = read("primary")
                a = primary.correction_m
                count = int(primary.visible.sum())
                calls = {k: request(k, a is None, count) for k in POLICIES}
                # The dual-sensor baseline pays for this read on every retry.
                other = read("opposite") if any(calls.values()) else None
                support = int(other.visible.sum()) if other else 0
                row = dict(
                    seed=t.case.seed,
                    width=width,
                    hand=t.hand,
                    group=t.case.group,
                    carry=int(a is None),
                    primary=count,
                    opposite=support if other else "",
                )
                cache = {}
                for k in POLICIES:
                    use = calls[k] and replace(k, count, support)
                    if use not in cache:
                        cell.restore(cp)
                        cache[use] = cell.execute(-other.correction_m if use else a)
                    result = cache[use]
                    row.update(
                        {
                            k + "_request": int(calls[k]),
                            k + "_replace": int(use),
                            k + "_ok": int(result.success),
                            k + "_mm": round(result.distance_mm, 3),
                            k + "_failure": result.failure,
                        }
                    )
                rows.append(row)
        print(split, width, "mm", len(rows), "placements evaluated", flush=True)
    rows.sort(key=lambda r: r["seed"])
    p = Path(out) / f"{split}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    report = dict(
        split=split,
        selected=selected,
        policy_sha256=policy_id,
        records_sha256=digest(p),
        lock_sha256=digest(lockfile) if selected else None,
        sensor_sha256=digest(Path(data) / f"{split}.npz"),
        scores=summarize(rows),
    )
    write_json(p.with_suffix(".json"), report)
    print({k: (v["placed"], v["extra_reads"], v["replaced"]) for k, v in report["scores"].items()})
    return report


def verify(root, existing):
    from .controller import hold
    from .verify import read_json

    root = Path(root)
    results = root / "results/second"
    folder = root / "examples/second"
    lock = read_json(results / "frozen.json")
    policy_id = digest(root / "results/factor/frozen.json")
    if (
        lock["development_sha256"] != digest(results / "dev.json")
        or lock["policy_sha256"] != policy_id
    ):
        raise ValueError("Stale second-view selection")
    seen = set(existing)
    for split in SPLITS:
        d = load(folder, split)
        trials = list(cases(split))
        ids = set(d["seed"])
        if len(ids) != len(trials) or not seen.isdisjoint(ids):
            raise ValueError("Repeated second-view poses")
        seen.update(ids)
        report = read_json(results / f"{split}.json")
        path = results / f"{split}.csv"
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        if (
            report["split"] != split
            or report["policy_sha256"] != policy_id
            or report["records_sha256"] != digest(path)
            or report["sensor_sha256"] != digest(folder / f"{split}.npz")
            or summarize(rows) != report["scores"]
        ):
            raise ValueError("Invalid second-view results")
        for i, (t, r) in enumerate(zip(trials, rows, strict=True)):
            carry = hold(d["trace"][i], "relaxed")
            if (
                t.case.seed != int(r["seed"])
                or t.hand != r["hand"]
                or t.width != int(r["width"])
                or t.case.group != r["group"]
                or carry != int(r["carry"])
            ):
                raise ValueError("Inconsistent routing metadata")
            for k in POLICIES:
                ask = request(k, carry, int(r["primary"]))
                use = ask and replace(k, int(r["primary"]), int(r["opposite"]))
                if (
                    int(r[k + "_request"]) != ask
                    or int(r[k + "_replace"]) != use
                    or (
                        not use
                        and any(r[k + s] != r["single" + s] for s in ("_ok", "_mm", "_failure"))
                    )
                    or (r[k + "_failure"] == "ok") != int(r[k + "_ok"])
                ):
                    raise ValueError("Routing receipt mismatch")
        if split == "dev":
            key = max(CUTS, key=lambda i: (report["scores"][f"sparse{i}"]["placed"], i))
            if lock["selected"] != f"sparse{key}":
                raise ValueError("Incorrect selective threshold")
        elif report["selected"] != lock["selected"] or report["lock_sha256"] != digest(
            results / "frozen.json"
        ):
            raise ValueError("Mutable secondary criterion")
    print("Verified optional camera routing and 1,200 independent held-out probes.")
