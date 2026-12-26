"""CLI with separate fast (saved observation) and live simulator paths."""

import argparse
from pathlib import Path

from .protocol import COUNTS, SPLITS


def main(argv=None):
    cli = argparse.ArgumentParser(prog="regrip", description="Grasp recovery experiments in MuJoCo")
    sub = cli.add_subparsers(dest="cmd", required=True)
    from .field.commands import register as field_commands
    from .target.commands import register as target_commands
    from .variation.commands import register as variation_commands

    field_commands(sub)
    target_commands(sub)
    variation_commands(sub)
    for name, description in [
        ("export-h5", "Export train-only, time-aligned HDF5 episodes"),
        ("futures", "Collect short-term simulator targets for each saved action"),
        ("plan", "Select fixed actions using predicted retry lift"),
        ("forecast", "Fit or evaluate action-conditioned state forecasts"),
        ("curate", "Summarize training coverage and export strict preference pairs"),
        ("rank", "Compare outcome supervision with within-scene ranking"),
        ("collect", "Render scenes and roll out all fixed skills"),
        ("train", "Fit fixed-offset selectors and the continuous residual"),
        ("evaluate", "Score saved counterfactuals without rendering"),
        ("sensitivity", "Measure robustness to camera calibration errors"),
        ("audit", "Run both continuous policies on independent seeds"),
        ("replay", "Run a single live simulated episode and export traces"),
        ("calibrate", "Estimate a two-angle mount from a simulated dot plate"),
        ("verify", "Validate released data, weights and measured score tables"),
        ("report", "Generate the interactive offline score explorer"),
    ]:
        p = sub.add_parser(name, help=description)
        if name in ("collect", "train", "evaluate", "audit", "sensitivity"):
            p.add_argument(
                "--data",
                type=Path,
                default=Path("runs/data" if name == "collect" else "examples/scenes"),
            )
        if name in ("train", "evaluate", "audit", "sensitivity", "replay"):
            p.add_argument(
                "--models",
                type=Path,
                default=Path("runs/models" if name == "train" else "examples/weights"),
            )
        if name in ("evaluate", "audit", "sensitivity", "replay"):
            p.add_argument(
                "--out",
                type=Path,
                default=Path("runs/replay" if name == "replay" else "runs/results"),
            )
        if name == "collect":
            p.add_argument("--split", choices=[*SPLITS, "all"], default="all")
            p.add_argument("--count", type=int, help=f"Per split, default {COUNTS}")
            p.add_argument("--workers", type=int, default=1)
        if name == "replay":
            p.add_argument("--seed", type=int, default=510005)
            p.add_argument("--mount", choices=["known", "nominal", "board"], default="known")
            p.add_argument(
                "--compare",
                choices=["fixed", "geometry"],
                default="fixed",
                help="Left video branch, compared with geometry plus residual",
            )
            p.add_argument("--video", action="store_true")
            p.add_argument("--gif", action="store_true")
        if name == "calibrate":
            p.add_argument("--count", type=int, default=600)
            p.add_argument("--models", type=Path, default=Path("examples/weights"))
            p.add_argument("--out", type=Path, default=Path("runs/results"))
        if name == "export-h5":
            p.add_argument("--count", type=int, default=6)
            p.add_argument("--rgb", action="store_true", help="Render every frame in every branch")
            p.add_argument("--out", type=Path, default=Path("runs/episodes.h5"))
        if name in ("forecast", "plan", "futures", "export-h5"):
            p.add_argument("--data", type=Path, default=Path("examples/scenes"))
        if name == "futures":
            p.add_argument("--out", type=Path, default=Path("runs/futures"))
            p.add_argument("--workers", type=int, default=1)
        if name in ("plan", "forecast"):
            p.add_argument("--encoder", type=Path, default=Path("examples/weights/fusion.npz"))
            p.add_argument("--targets", type=Path, default=Path("examples/futures"))
            p.add_argument("--out", type=Path, default=Path("runs") / name)
            if name == "forecast":
                p.add_argument("--fit", action="store_true", help="Refit all neural controls")
            p.add_argument("--models", type=Path, default=Path("examples/forecast"))
        if name == "curate":
            p.add_argument("--data", type=Path, default=Path("examples/scenes"))
            p.add_argument("--out", type=Path, default=Path("runs/quality"))
        if name == "rank":
            p.add_argument("--data", type=Path, default=Path("examples/scenes"))
            p.add_argument("--out", type=Path, default=Path("runs/rank"))
        if name == "verify":
            p.add_argument("--root", type=Path, default=Path("."))
        if name == "report":
            p.add_argument("--data", type=Path, default=Path("examples/scenes"))
            p.add_argument("--demo", type=Path, default=Path("docs/media"))
            p.add_argument("--results", type=Path, default=Path("results"))
            p.add_argument("--out", type=Path, default=Path("runs/report.html"))
    a = cli.parse_args(argv)
    if hasattr(a, "run"):
        return a.run(a)
    if a.cmd == "collect":
        from .data import collect

        for split in SPLITS if a.split == "all" else [a.split]:
            collect(a.data, split, a.count, a.workers)
    elif a.cmd == "train":
        from .learning import fit
        from .residual import fit_residual

        fit(a.data, a.models)
        fit_residual(a.data, a.models)
    elif a.cmd == "evaluate":
        from .evaluation import evaluate

        evaluate(a.data, a.models, a.out)
    elif a.cmd == "sensitivity":
        from .sensitivity import sensitivity

        sensitivity(a.data, a.models, a.out)
    elif a.cmd == "audit":
        from .audit import audit

        audit(a.data, a.models, a.out)
    elif a.cmd == "replay":
        from .replay import replay

        d = replay(
            a.seed, a.models, a.out, mount=a.mount, video=a.video, gif=a.gif, compare=a.compare
        )
        for k, v in d["results"].items():
            print(f"{k:10} {v['failure']:14} {v['distance_mm']:6.1f} mm")
    elif a.cmd == "calibrate":
        from .calibration import compare

        compare(a.models, a.out, a.count)
    elif a.cmd == "export-h5":
        from .episodes import export

        export(a.data, a.out, a.count, a.rgb)
    elif a.cmd == "futures":
        from .futures import generate

        generate(a.data, a.out, a.workers)
    elif a.cmd == "plan":
        from .planning import study

        study(a.data, a.targets, a.encoder, a.models, a.out)
    elif a.cmd == "forecast":
        from .forecast import study

        study(a.data, a.targets, a.out, a.encoder, a.models, a.fit)
    elif a.cmd == "curate":
        from .curate import curate

        curate(a.data, a.out)
    elif a.cmd == "rank":
        from .ranking import ranking

        ranking(a.data, a.out)
    elif a.cmd == "verify":
        from .verify import verify

        verify(a.root)
    elif a.cmd == "report":
        from .report import report

        report(a.results, a.out, a.data, a.demo)
