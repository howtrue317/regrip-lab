<h1 align="center">ReGrip Lab</h1>

<p align="center"><strong>When a robot misses a grasp, where should it try again?</strong><br>
A paired MuJoCo benchmark for visual grasp recovery with a Fetch arm.</p>

<p align="center">
  <a href="https://howtrue317.github.io/regrip-lab/"><strong>Open interactive demo ↗</strong></a> ·
  <a href="docs/README.zh-CN.md"><strong>中文说明</strong></a> ·
  <a href="docs/PROTOCOL.md">Protocol</a> ·
  <a href="docs/REPRODUCE.md">Reproduce</a> ·
  <a href="results/audit.csv">Raw results</a>
</p>

<p align="center">
  <a href="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml"><img src="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml/badge.svg?branch=main" alt="GitHub Actions CPU checks"></a>
</p>

[![Two Fetch arms replay the same pickup. A fixed X offset misses. The continuous XY correction places the cube.](docs/media/replay.gif)](https://howtrue317.github.io/regrip-lab/#demo-510005)

**Same checkpoint, one retry.** The left arm moves 51 mm along −X and misses the target by **305.0 mm**. The right arm corrects both axes and finishes **7.7 mm** from the target. Geometry alone also succeeds here, at 3.3 mm. [Watch seed 510005](https://howtrue317.github.io/regrip-lab/#demo-510005) · [Inspect the six policies](docs/media/replay.json)

On **600 new scenes** with changes in viewpoint, friction, color and pickup error, calibrated geometry with a learned residual placed **591/600 cubes (98.50%)**. Of the 500 scenes where continuing the original carry would have failed, it recovered **491 (98.20%)**. Both rates describe this single-cube simulation.

## What the experiment adds

1. **Replay every alternative from the same physics state.** The [simulator](src/regrip/sim.py) saves a checkpoint after a probe lift and restores it before every alternative. This gives **5,160 decision states and 30,960 fixed-action branches**. The shared history lets us ask which failures *any* of six actions could solve.
2. **Separate action coverage from model quality.** A [vision and proprioception model](src/regrip/learning.py) scores six skills. A second controller [projects a color centroid onto the cube's center plane](src/regrip/geometry.py) and predicts a continuous XY correction. A small [residual network](src/regrip/residual.py) trained on 1,706 visible training examples can adjust each axis by at most **18 mm**.
3. **Test what the robot can predict before it acts.** A [frozen encoder with action-conditioned prediction heads](src/regrip/forecast.py) estimates cube displacement and gripper opening at four horizons. A [one-step planner](src/regrip/planning.py) then turns predicted lift into an action so we can measure the gap between prediction and placement.

## Where the gains came from

Each policy makes one decision after the same 31-step probe. The two evaluation splits below use fresh seeds and include 100 scenes from each of [six strata](docs/PROTOCOL.md#scenes).

| Decision after the probe | Regular · 600 | Shifted · 600 |
|:--|--:|--:|
| Continue carrying | 122 · 20.33% | 100 · 16.67% |
| Always retry in place | 303 · 50.50% | 300 · 50.00% |
| Color centroid + fixed offsets | 548 · 91.33% | 545 · 90.83% |
| RGB + hand history, six learned scores | 553 · 92.17% | 517 · 86.17% |
| Best of six fixed actions in hindsight¹ | 555 · 92.50% | 554 · 92.33% |
| Calibrated continuous geometry | **583 · 97.17%** | 584 · 97.33% |
| Same geometry + learned residual | **583 · 97.17%** | **591 · 98.50%** |

¹ The hindsight row reads all six outcomes after execution. It bounds what a selector can achieve with those actions.

**Why change the action space?** All six fixed actions failed in 46 shifted scenes. The continuous controller with the residual solved all 46, but missed nine other scenes where a fixed action would have worked. Moving from fixed offsets to continuous geometry also supplies the camera angles. The 39 additional placements over the color rule combine both changes.

**What does the network add?** The last two rows hold camera information and motion primitives constant. On shifted scenes, the residual rescued seven placements and lost none, a gain of **1.17 percentage points** (paired 95% interval +0.33 to +2.00). On regular scenes it rescued two and lost two, a net **0.00 points** (−0.67 to +0.67). The intervals resample scenes within strata and exclude retraining variability.

[![All 11 decisions where the residual changed the binary outcome, plotted by final distance. Nine improved and two regressed.](docs/media/changes-en.svg)](results/audit.csv)

[Inspect all 1,200 scenes](https://howtrue317.github.io/regrip-lab/) · [Paired statistics](results/audit.json) · [Regenerate this chart](scripts/plot_changes.py)

## See the residual help and hurt

Both clips compare geometry alone on the left with the same geometry plus the residual on the right. Click a frame to open its replay and decision record.

| [Recovered · seed 510129 ↗](https://howtrue317.github.io/regrip-lab/#demo-510129) | [Regressed · seed 410200 ↗](https://howtrue317.github.io/regrip-lab/#demo-410200) |
|:--|:--|
| [![A missed placement becomes a success](docs/media/residual-510129.png)](https://howtrue317.github.io/regrip-lab/#demo-510129) | [![A good placement becomes a miss](docs/media/residual-410200.png)](https://howtrue317.github.io/regrip-lab/#demo-410200) |
| **27.1 → 3.7 mm** · [Decision log](docs/media/residual-510129.json) | **2.8 → 26.7 mm** · [Decision log](docs/media/residual-410200.json) |

A successful episode requires a lift above 50 mm. During the last five control steps the gripper must be open, the cube must stay within 24 mm of the goal, and its displacement between consecutive steps must stay below 2 mm.

## Reproduce the results

**In a browser** · [Launch the explorer](https://howtrue317.github.io/regrip-lab/) or open `docs/index.html` from a checkout. The self-contained Chinese report embeds the three videos, decision frames and score tables.

**On CPU** · Python 3.12, a POSIX shell and the bundled [data and numeric weights](examples/) are enough to check the release and rescore the learned models. No GPU, API key or training run is required.

```bash
git clone https://github.com/howtrue317/regrip-lab.git
cd regrip-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,video]"
regrip verify
regrip evaluate
regrip forecast
regrip plan
python -m pytest -q -m "not render"
```

**In MuJoCo** · `regrip audit` re-executes continuous controllers with recorded observations. Rendering new videos requires an offscreen OpenGL context.

```bash
regrip audit
regrip replay --seed 510005 --video --out runs/diagonal
regrip replay --seed 510129 --compare geometry --video --out runs/saved
regrip replay --seed 410200 --compare geometry --video --out runs/regression
```

Each replay writes an MP4, `replay.json` and `trajectory.npz`. The [reproduction guide](docs/REPRODUCE.md) also covers collection, training, calibration and synchronized HDF5 export.

## Other experiments

<details>
<summary><strong>Calibration</strong> · How much does camera alignment matter?</summary>

With independent signed 15° errors on the two assumed angles, shifted success fell from 98.50% to **87.17%**. On 600 additional scenes, a [four-dot plate](src/regrip/board.py) recovered the camera yaw and pitch. The same controller placed **538/600** with nominal angles and **593/600** with estimated angles. The fit assumes known camera distance, field of view, roll and anchor, with an unobstructed plate.

[Camera sensitivity](results/sensitivity.csv) · [Plate trials](results/calibration.csv)

</details>

<details>
<summary><strong>Prediction and planning</strong> · What changes when the model knows the action?</summary>

With a common image, hand history and destination, the heads predict displacement and jaw opening at 0.20, 0.60, 1.20 and 1.44 seconds. Mean 3D cube displacement error across all six branches, four horizons and three training seeds is shown below.

| Initial split | No action | Carry vs. regrasp | Full skill ID |
|:--|--:|--:|--:|
| Regular | 18.90 mm | 11.28 mm | **4.35 mm** |
| Shifted | 16.48 mm | 10.90 mm | **4.66 mm** |

At 0.60 s on shifted scenes the two-way code performs better (1.56 vs. 2.07 mm). At 1.44 s the full model averages 8.26 mm, rising to 14.65 mm when the cube moves at least 25 mm. Selecting retries by predicted lift at 1.44 s yields **546/600 (91.00%)** on the initial shift split, between direct skill scoring (517) and the color rule (552). The planner uses three heads and a commanded destination. These experiments use the earlier splits, separate from the audit above.

[Forecasts by horizon](results/forecast.json) · [Per-scene choices](results/plan.csv) · [Prediction protocol](docs/PROTOCOL.md#forecasting-short-term-state)

</details>

<details>
<summary><strong>Training data</strong> · Would a ranking loss fix the failures?</summary>

A [SQLite analysis](src/regrip/curate.py) finds **12,666** strict win/loss pairs across 2,400 training states. All six actions failed in **171** states, including 142 Y-offset faults. Adding a supervised pairwise loss moved mean success on the initial shift split from 85.67% to 86.44%, but two of three paired training seeds got worse.

```bash
regrip curate
regrip rank
regrip export-h5 --count 6 --out runs/episodes.h5
```

[Coverage counts](results/quality.json) · [Matched ranking runs](results/ranking.json) · [HDF5 schema](docs/REPRODUCE.md#export-time-aligned-training-episodes)

</details>

## Scope and attribution

The initial pick proposal comes from a noisy simulator pose. The table height is known, the cube has a distinctive color and low-level motion is scripted. Results apply to this balanced simulation protocol. Hardware, cluttered scenes, general object recognition and language-conditioned control remain untested.

ReGrip Lab extends [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) FetchPickAndPlace in [MuJoCo](https://github.com/google-deepmind/mujoco) with [PyTorch](https://github.com/pytorch/pytorch) models. [MIT license](LICENSE) · [Upstream assets and notices](THIRD_PARTY.md) · [Tests](tests/)
