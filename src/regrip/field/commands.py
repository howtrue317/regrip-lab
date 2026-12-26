"""Keep optional dependencies out of the base CLI."""

from pathlib import Path

from .sources import DEFAULT


def register(sub):
    for name, description in [
        ("field-prepare", "Verify pinned public sources and extract offline image features"),
        ("field-develop", "Fit external heads and freeze thresholds from validation only"),
        ("field-test", "Evaluate the external holdouts with a frozen development folder"),
    ]:
        p = sub.add_parser(name, help=description)
        p.set_defaults(run=run)
        p.add_argument("--root", type=Path, default=DEFAULT)
        if name == "field-prepare":
            p.add_argument("--dataset", choices=("ur5", "ur10", "both"), default="both")
            p.add_argument("--test", action="store_true", help="Prepare UR5 test images separately")
            p.add_argument(
                "--fetch", action="store_true", help="Download any missing pinned inputs"
            )
            p.add_argument("--threads", type=int, default=4)
        else:
            p.add_argument("--out", type=Path, help="Defaults to ROOT/study")
        if name == "field-test":
            p.add_argument("--development", type=Path, help="Defaults to ROOT/study")


def run(a):
    try:
        from . import study

        if a.cmd == "field-prepare":
            study.prepare(a.root, a.dataset, test=a.test, fetch=a.fetch, threads=a.threads)
        elif a.cmd == "field-develop":
            study.develop(a.root, a.out or a.root / "study")
        else:
            from .audit import audit

            study.evaluate(a.root, a.development or a.root / "study", a.out or a.root / "study")
            audit(a.root, a.out or a.root / "study", a.development or a.root / "study")
    except ModuleNotFoundError as exc:
        if exc.name not in ("pyarrow", "transformers", "safetensors"):
            raise
        raise SystemExit("Install external study dependencies: pip install -e '.[field]'") from exc
