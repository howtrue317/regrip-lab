"""Behavioral tests beyond the release-level checksums and aggregate statistics."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from regrip.target import chain, confidence, four, point, revisit, router
from regrip.target.collect import load
from regrip.target.perception import ROTATIONS
from regrip.target.quartet import grade, problem
from regrip.target.retrieval import folds, read_records
from regrip.target.world import layout, score

OUT = Path("results/target")
PAIR = dict(center="raw", gate="support", angle="back", cut=55)
REVISION = json.loads((OUT / "four/frozen.json").read_text())["selected"]


def cue(index, support, risk, x=1.0):
    return router.Cue(index, np.array([x, -1.0]), np.array([0.0, 3.0]), support, risk)


def forbidden(*args):
    pytest.fail(f"Read an unrequested camera {args}")


def test_threshold_boundary_and_delayed_acquisition():
    first = cue(0, 55, 4)
    r = router.decide(first, forbidden, **PAIR)
    assert r.chosen is first and r.extra is None
    with pytest.raises(ValueError, match="wrong view"):
        router.decide(cue(0, 54, 5), lambda _: cue(2, 150, 1), **PAIR)
    for risk, take in [(2, 1), (3, 0), (4, 0)]:
        calls = []

        def acquire(idx):
            calls.append(idx)
            return cue(idx, 160, risk, -3)

        r = router.decide(cue(0, 54, 3), acquire, **PAIR)
        assert calls == [1] and r.extra.view == 1
        assert r.chosen.view == take and r.action_mm[0] == (-3 if take else 1)


def test_rotations_are_inverse_pairs():
    v = np.array([2.1, -9.6])
    np.testing.assert_array_equal(ROTATIONS[90] @ ROTATIONS[-90] @ v, v)
    np.testing.assert_array_equal(ROTATIONS[180] @ v, -v)


@pytest.mark.parametrize(
    "views, expected_path, choice",
    [
        ([cue(0, 55, 40)], "0", 0),
        ([cue(0, 150, 40.1), cue(1, 80, 2)], "0-1", 1),
        ([cue(0, 2, 11), cue(1, 20, 25), cue(2, 142, 1)], "0-1-2", 2),
        ([cue(0, 1, 60), cue(1, 19, 18, -1), cue(3, 15, 24)], "0-1-3", 1),
    ],
)
def test_four_only_observes_requested_views(views, expected_path, choice):
    calls = []

    def inspect(k):
        v = views[len(calls)]
        assert k == v.view
        calls.append(k)
        return v

    assert four.select(inspect, **REVISION) == (choice, expected_path)
    assert len(calls) == len(views)


def test_physical_score_requires_lift_release_and_retention():
    track = np.zeros((8, 3, 3))
    jaw = np.full(7, 0.08)
    goal = np.zeros(3)

    def judge():
        return score(track, jaw, 0, goal, 0)

    track[1, 0, 2] = 0.05
    assert judge().reason == "no_lift"
    track[1, 0, 2] = 0.051
    track[3:, 0, 0] = 0.024
    track[2, 1, 1] = 0.020
    assert judge().clean
    jaw[-5] = 0.074
    assert judge().reason == "held"
    jaw[-5] = 0.08
    track[3:, 0, 0] = 0.02401
    assert judge().reason == "miss"
    track[3, 0, 0] = 0.019
    assert judge().reason == "unstable"
    track[3:, 0, 0] = 0.023
    track[2, 1, 1] += 0.00001
    assert judge().placed and judge().reason == "disturbed"
    track[1, 2, 2] = 0.052
    assert judge().wrong and judge().reason == "wrong_lift"
    with pytest.raises(ValueError):
        score(track, jaw[:-1], 0, goal, 0)


def test_four_uses_all_neighbors_even_if_extremes_differ():
    track = np.zeros((8, 4, 3))
    track[1, 1, 2] = 0.06
    track[2, 2, 2] = 0.06
    track[3, 3, 1] = 0.04
    r = grade(track, np.full(7, 0.08), 1, np.zeros(3), 0)
    assert r.wrong and r.disturbed and r.placed and not r.clean
    assert r.shift == pytest.approx(40)


def test_mission_checks_early_neighbor_motion_and_first_target_drift():
    track = np.zeros((12, 3, 3))
    goals = np.zeros((2, 3))
    order = (2, 0)
    assert chain.end_check(track, goals, order, 0)[:2] == (True, True)
    track[1, 1, 2] = 0.051
    track[-5:, 2, 0] = 0.025
    retained, safe, shift, miss = chain.end_check(track, goals, order, 0)
    assert not retained and not safe and shift == 0 and miss == pytest.approx(25)


def test_balanced_splits_and_distinct_prompts():
    assert {layout("test", i).stratum for i in range(4)} == {
        "apart_clear",
        "apart_screen",
        "near_clear",
        "near_screen",
    }
    groups = {(chain.mission("dev", i).order, chain.mission("dev", i).screen) for i in range(24)}
    assert len(groups) == 24
    tasks = [problem("test", i) for i in range(12)]
    assert len({(t.near, angles) for t, angles, _ in tasks}) == 12
    assert all(np.unique(t.colors, axis=0).shape == (4, 3) for t, _, _ in tasks)
    with pytest.raises(ValueError):
        problem("test", 600)


@pytest.fixture(scope="module")
def policy():
    from regrip.learning import configure
    from regrip.target.policy import TargetPolicy

    configure(0)
    return TargetPolicy()


@pytest.fixture(scope="module")
def observations():
    return load("test", "examples/target")


def test_changing_swatch_only_changes_action(policy, observations):
    d = observations
    actions = []
    for j in range(3):
        r = policy.decide(
            d["rgb"][0, 0],
            d["swatches"][0, j],
            d["yaw"][0],
            d["pitch"][0],
            d["trace"][0],
            forbidden,
            mode="single",
        )
        actions.append(r.action_mm)
    assert min(np.linalg.norm(a - b) for a, b in zip(actions, actions[1:] + actions[:1])) > 60


def test_live_recovery_and_input_validation(policy, observations):
    d, i = observations, 921
    params = (d["rgb"][i, 0], d["swatches"][i, 0], d["yaw"][i], d["pitch"][i])
    calls = []

    def read(a):
        calls.append(a)
        return d["rgb"][i, router.VIEWS.index(a)]

    r = policy.decide(*params, d["trace"][i], read)
    assert calls == [180] and r.chosen.view == 1 and r.chosen.support >= 100
    with pytest.raises(ValueError, match="gripper history"):
        policy.inspect(*params, d["trace"][i][1:])
    with pytest.raises(ValueError, match="missed"):
        policy.inspect(*params, np.zeros((20, 6)))
    with pytest.raises(ValueError, match="RGB"):
        policy.inspect(params[0].astype(float), *params[1:], d["trace"][i])


def test_stale_weights_are_rejected(tmp_path):
    from regrip.target.policy import TargetPolicy

    base = tmp_path / "examples/target"
    base.mkdir(parents=True)
    out = tmp_path / "results/target"
    out.mkdir(parents=True)
    (base / "grounder.npz").write_bytes(b"changed")
    (out / "frozen.json").write_bytes((OUT / "frozen.json").read_bytes())
    with pytest.raises(ValueError, match="weights"):
        TargetPolicy(tmp_path)


def test_retrieval_only_asks_if_ambiguous():
    params = dict(floor=0.55, delta=0.01)
    assert revisit.decide(0.55, 0.05, forbidden, **params) == (False, False)
    assert revisit.decide(0.54, 0.15, lambda: 0.55, **params) == (True, False)
    assert revisit.decide(0.80, 0.04, lambda: 0.82, **params) == (True, True)


def test_reference_folds_skip_own_scene_and_leave_pairs_disjoint():
    records = np.array([[s, f, i, i + 1, 200] for s in [1, 2] for f in range(4) for i in range(3)])
    seen = set()
    for s, f, g, a, b, refs in folds(records, np.ones(len(records)), "hope_val"):
        assert f < g and not seen.intersection({(s, f), (s, g)})
        seen.update({(s, f), (s, g)})
        assert set(refs) == {1, 2, 3} and all(records[j, 0] != s for j in refs.values())
        assert set(a).isdisjoint(b)
    assert len(seen) == 8


def test_dense_grid_margin_excludes_local_plateau():
    m = np.zeros((point.H, point.W))
    m[0, 0], m[0, 2], m[0, 3] = 1.0, 0.99, 0.85
    assert point.peak(m) == (0, 1.0, 0.15)
    assert point.pixel(0, 480, 640) == (10, 10)
    assert point.pixel(point.H * point.W - 1, 480, 640) == (630, 470)


def test_calibration_cannot_see_annotations_or_future():
    samples = read_records(OUT / "point/tless.csv")
    cfg = json.loads((OUT / "point/confidence.json").read_text())
    r = next(r for r in samples if int(r["hybrid_hit1"]))
    frame = confidence.inputs(r, 1)
    changed = dict(r)
    for k in r:
        if k.endswith("2") or k in ("ref", "target", "scene", "pixels1") or "hit" in k:
            changed[k] = "hidden"
    assert frame == confidence.inputs(changed, 1)
    # A gate below all probabilities must not invoke the second-frame callback.
    got = confidence.decide(cfg["model"], frame, forbidden, mode="hybrid", cut=0, margin=0)
    assert got[0] == 1 and got[4] == 0
    assert all(set(v["train"]) == set(confidence.PILOTS) - {k} for k, v in cfg["folds"].items())


def test_paired_interval_keeps_all_requests_from_a_sequence_together():
    from regrip.target.transfer import paired

    rows = [{"scene": s} for s in ("1", "1", "2", "2")]
    result = paired(rows, np.array([0, 1, 0, 1]), np.array([1, 0, 1, 0]))
    assert result["groups"] == 2 and result["ci_pp"] == [0.0, 0.0]


@pytest.mark.render
@pytest.mark.skipif(os.getenv("REGRIP_RENDER") != "1", reason="Requires offscreen OpenGL")
def test_rendered_two_pick_replay(policy):
    from regrip.target.world import Trio
    from regrip.vision import Camera

    task = chain.mission("test", 56)
    with Trio() as c, Camera(c) as camera:
        a, b = [chain.rollout(c, camera, policy, task, k) for k in ("front", "active")]
    assert a["fork"] == b["fork"] and a["steps"] == b["steps"] == 212
    assert (a["ok"], b["ok"]) == (0, 1) and b["safe"] and b["retained"]


@pytest.mark.render
@pytest.mark.skipif(os.getenv("REGRIP_RENDER") != "1", reason="Requires offscreen OpenGL")
def test_live_four_replay(policy):
    from regrip.target.four_live import Logs, replay
    from regrip.target.quartet import Quartet
    from regrip.vision import Camera

    logs = Logs()
    with Quartet() as c, Camera(c) as cam:
        cue, path, s = replay(
            c, lambda a: cam.observe(c, azimuth_offset=a), policy, logs, 150, 1, "revised"
        )
    assert path == "0-1-3" and cue.view == 3 and s.clean


def test_budget_diagnostics_are_conditioned_on_locked_views():
    from regrip.target import budget

    reports, first, extra2, extra3, old, second, count = budget.setup_four(OUT)
    assert not (old & ~second).any()
    assert len(first) == 2400 and second.sum() == 667 and count == 206
    assert first.sum() + extra2[old].sum() == reports["original"]["clean"]
    assert reports["guard_near"]["reads"] == reports["revised"]["reads"] == 873
    expected = first.sum() + extra2[second].sum() + count * extra3[second].mean()
    saved = json.loads((OUT / "budget.json").read_text())["random_allocations"][
        "keep_revised_second"
    ]
    assert expected == pytest.approx(saved["expectation"], abs=1e-5)


def test_interleaved_cpu_schedule():
    from collections import Counter

    from regrip.target import timing

    n = 12
    schedule = list(timing.schedule(n))
    assert len(schedule) == n * len(timing.MODES) * timing.REPEATS
    assert len(set((rep, idx, m) for rep, idx, _, m in schedule)) == len(schedule)
    for rep in range(timing.REPEATS):
        counts = Counter((pos, mode) for r, _, pos, mode in schedule if r == rep)
        assert len(counts) == 9 and set(counts.values()) == {n // 3}


def test_demo_rejects_invalid_user_ids_before_running_a_policy():
    from regrip.target.commands import demo
    from regrip.target.four_live import demo as four_demo

    with pytest.raises(ValueError, match="object 1 to 3"):
        demo(8030000, 4)
    with pytest.raises(ValueError, match="object 1 to 4"):
        four_demo(8080600, 1)


def test_offline_page_contains_release_and_deep_links():
    import re

    page = Path("docs/targets.html").read_text()
    assert "@@TARGETS@@" not in page
    assert all(f'id="{k}Export"' in page for k in ("scene", "mission", "four"))
    assert set(re.findall(r'<script[^>]*src="([^"]+)"', page)) == set()
    for doc in (Path("README.md"), Path("docs/README.zh-CN.md")):
        body = doc.read_text()
        for fragment in ("clip-four", "clip-sequence", "clip-loss", "four-fail", "transfer"):
            assert f"targets.html#{fragment}" in body
        assert (doc.parent / re.search(r"\]\(([^()]*media/targets/four\.png)\)", body)[1]).exists()
