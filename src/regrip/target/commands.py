"""One-command CPU demo and audits for the published multi-object experiments."""

from pathlib import Path


def register(sub):
    p = sub.add_parser("target", help="Replay a three-object, four-object or two-pick decision")
    p.add_argument("stage", choices=("demo", "sequence", "four", "verify", "site"))
    p.add_argument("--seed", type=int, help="Default 8030921, 8060056 (sequence) or 8080150 (four)")
    p.add_argument(
        "--object",
        dest="target",
        type=int,
        choices=(1, 2, 3, 4),
        help="One-based prompt number, as in the browser",
    )
    p.add_argument("--simulate", action="store_true", help="Re-execute both demo actions in MuJoCo")
    p.set_defaults(run=run)


def demo(seed, target, simulate=False):
    import numpy as np

    from ..learning import configure
    from .collect import load
    from .policy import TargetPolicy
    from .retrieval import read_records
    from .router import VIEWS
    from .traces import agree
    from .world import PARTITIONS, Trio, layout

    base, n = PARTITIONS["test"]
    i, j = seed - base, target - 1
    if not 0 <= i < n or j not in range(3):
        raise ValueError("Use seed 8030000 to 8031199 and object 1 to 3")
    configure(0)
    data = load("test", "examples/target")
    res = Path("results/target")
    row = read_records(res / "test.csv")[3 * i + j]
    branches = {
        r["method"]: r
        for r in read_records(res / "test_branches.csv")
        if int(r["seed"]) == seed and int(r["query"]) == j
    }
    policy = TargetPolicy()
    print(f"Layout {seed}, requested object {target}, swatch #{row['chip']}")
    pending = []
    for mode in ("single", "active"):
        calls = []

        def acquire(angle):
            calls.append(angle)
            return data["rgb"][i, VIEWS.index(angle)]

        reading = policy.decide(
            data["rgb"][i, 0],
            data["swatches"][i, j],
            data["yaw"][i],
            data["pitch"][i],
            data["trace"][i],
            acquire,
            mode=mode,
        )
        expected = branches[row[mode]]
        match = [float(expected[k]) for k in ("dx", "dy")]
        if not np.allclose(reading.action_mm, match, rtol=0.0, atol=0.001):
            raise ValueError("Action differs from the release")
        if len(calls) != (int(row["active_request"]) != 0 and mode == "active"):
            raise ValueError("Unexpected camera cost")
        pending.append((mode, reading.action_mm / 1000, expected))
        xy = ", ".join(f"{v:+.2f}" for v in reading.action_mm)
        print(
            f"{mode:<7} cameras {[0, *calls]}, used {VIEWS[reading.chosen.view]} deg, "
            f"XY [{xy}] mm, recorded {expected['reason']}, {float(expected['miss']):.2f} mm"
        )
    if simulate:
        with Trio() as c:
            c.reset_layout(layout("test", i))
            cp = c.probe()
            for mode, action, entry in pending:
                c.restore(cp)
                if not agree(c.execute(action)[j], entry):
                    raise ValueError(f"Replayed {mode} differs from the recorded trajectory")
        print("Both actions reproduced from one MuJoCo checkpoint.")


def sequence(seed):
    from ..learning import configure
    from ..vision import Camera
    from .chain import SETS, mission, rollout
    from .policy import TargetPolicy
    from .world import Trio

    configure(0)
    policy = TargetPolicy()
    item = mission("test", seed - SETS["test"][0])
    with Trio() as c, Camera(c) as cam:
        for mode in ("front", "active", "escalate"):
            r = rollout(c, cam, policy, item, mode)
            print(
                f"{seed} {mode:<9} #{r['chip1']} {r['reason1']} → #{r['chip2']} {r['reason2']}, "
                f"extra frames {r['reads']}, mission {'pass' if r['ok'] else 'fail'}"
            )


def run(a):
    if a.stage == "demo":
        demo(a.seed if a.seed is not None else 8030921, a.target or 1, a.simulate)
    elif a.stage == "four":
        from .four_live import demo as four_demo

        four_demo(a.seed if a.seed is not None else 8080150, a.target or 2)
    elif a.stage == "sequence":
        sequence(a.seed if a.seed is not None else 8060056)
    elif a.stage == "site":
        from .site import build

        build()
    elif a.stage == "verify":
        from .verify import verify

        verify()
