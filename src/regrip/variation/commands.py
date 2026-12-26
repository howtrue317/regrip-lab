"""Separate camera capture, fitting, selection and frozen test commands."""

from pathlib import Path

OLD = Path("examples/variation")
NEW = Path("examples/factor")
RESIDUAL = Path("examples/weights/residual.npz")


def register(sub):
    p = sub.add_parser("experiments", help="Rebuild the matched-scene explorer in docs/")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--cameras", action="store_true", help="Regenerate eight RGB and mask sheets")
    p.add_argument("--videos", action="store_true", help="Replay the four simulator forks")
    p.set_defaults(run=experiments)
    p = sub.add_parser("second", help="Measure optional opposite-camera reads on a separate cohort")
    p.add_argument("stage", choices=["collect", "develop", "freeze", "test"])
    p.add_argument(
        "--split", choices=["dev", "test", "all"], default="all", help="Partition for collect"
    )
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--data", type=Path, default=Path("examples/second"))
    p.add_argument("--out", type=Path)
    p.add_argument("--lock", type=Path, default=Path("results/second/frozen.json"))
    p.set_defaults(run=second_view)
    for cmd, doc in [
        ("vary", "Width, paint and command ablations"),
        ("factor", "Factorial object, goal marker and probe study"),
    ]:
        p = sub.add_parser(cmd, help=doc)
        old = cmd == "vary"
        p.add_argument("stage", choices=["collect", "fit", "develop", "freeze", "test"])
        p.add_argument("--split", default="all", help="One capture or test partition, or all")
        p.add_argument("--data", type=Path, default=OLD if old else NEW)
        p.add_argument("--weights", type=Path, default=OLD if old else NEW)
        p.add_argument("--residual", type=Path, default=RESIDUAL)
        p.add_argument(
            "--lock",
            type=Path,
            default=Path("results/variation/frozen.json" if old else "results/factor/frozen.json"),
        )
        p.add_argument(
            "--out",
            type=Path,
            help="Defaults to separate data, weights or reports folders under runs",
        )
        p.add_argument("--threads", type=int, default=3, help="Torch CPU threads for fitting")
        if not old:
            p.add_argument("--original", type=Path, default=OLD / "mount")
            p.add_argument(
                "--workers", type=int, default=1, help="Simulator processes for evaluation"
            )
        p.set_defaults(run=run)


def experiments(a):
    from .site import build

    if a.videos:
        from .replay import gallery

        gallery(a.root, a.root / "results/factor/gallery.json", a.root / "docs/media/factors")
    build(a.root, render=a.cameras)
    print("Wrote", a.root / "docs/experiments.html")


def second_view(a):
    from . import second

    if a.stage == "collect":
        for split in chosen(a.split, second.SPLITS):
            second.collect(a.out or Path("runs/second/data"), split)
        return
    out = a.out or Path("runs/second/reports")
    if out.resolve() == a.data.resolve():
        raise SystemExit("Choose different sensor and results folders.")
    if a.stage == "freeze":
        print("Locked", second.freeze(out / "dev.json", out / "frozen.json")["selected"])
    else:
        second.evaluate(a.root, a.data, "dev" if a.stage == "develop" else "test", out, a.lock)


def run(a):
    home = Path("runs") / ("variation" if a.cmd == "vary" else "factor")
    a.out = a.out or home / {"collect": "data", "fit": "weights"}.get(a.stage, "reports")
    if a.stage in ("develop", "test", "freeze") and a.out.resolve() == a.data.resolve():
        raise SystemExit("Use a different output folder to keep sensor manifests intact.")
    if a.cmd == "vary":
        run_old(a)
    else:
        run_new(a)


def chosen(split, options):
    if split == "all":
        return list(options)
    if split not in options:
        raise SystemExit(f"Choose --split from {', '.join(options)} or all.")
    return [split]


def run_old(a):
    from . import controller, evaluate, lock, scenes

    if a.stage == "collect":
        for key in chosen(a.split, scenes.PARTITIONS):
            scenes.collect(key, a.out)
    elif a.stage == "fit":
        from .masks import fit

        for key in chosen(a.split, scenes.TRAINING):
            fit(a.data, a.out / ("pilot" if key == "fit" else key), a.threads, split=key)
    elif a.stage == "develop":
        for k in chosen(a.split, lock.RECIPES):
            training, group = lock.RECIPES[k]
            models = a.weights / ("pilot" if training == "fit" else training)
            methods = {
                "pilot": controller.PILOT,
                "matrix": controller.DEVELOPMENT,
                "comparison": controller.COMPARISON,
            }[group]
            evaluate.evaluate(a.data, models, a.residual, "dev", a.out / k, methods)
    elif a.stage == "freeze":
        lock.freeze(a.weights, a.out, a.residual, a.out / "frozen.json")
    else:
        for key in chosen(a.split, lock.TEST):
            evaluate.evaluate(a.data, a.weights, a.residual, key, a.out, lock_file=a.lock)


def run_new(a):
    from . import factorial, factors

    if a.stage == "collect":
        for key in chosen(a.split, factors.DESIGN):
            factors.collect(a.out, key)
    elif a.stage == "fit":
        from .semantic import HEADS, fit

        for key in chosen(a.split, HEADS):
            fit(a.data, a.out, key, a.threads)
    elif a.stage == "freeze":
        factorial.freeze(a.out / "dev.json", a.out / "frozen.json")
    else:
        options = ("dev",) if a.stage == "develop" else factors.EVAL
        for key in chosen(a.split, options):
            factorial.evaluate(
                a.data, a.weights, a.original, a.residual, key, a.out, a.workers, a.lock
            )
