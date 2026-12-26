# ReGrip Lab

**A paired MuJoCo benchmark for grasp recovery.** Given the same failed pickup, should a robot retry in place, move by a fixed offset, or estimate a continuous correction from an image?

[中文说明](docs/README.zh-CN.md) · [Experiment design](docs/PROTOCOL.md) · [Reproduction](docs/REPRODUCE.md) · [Offline explorer](docs/index.html) · [Score tables](results/)

![Two branches of a simulated Fetch arm. A fixed X step misses while the calibrated controller places the cube on the target.](docs/media/replay.gif)

*One selected example, seed 510005. The left branch shifts 51 mm along −X. The right branch shifts approximately 59 mm along −X and 23 mm along +Y. Both start from the same simulator checkpoint. Pure continuous geometry also solves this example. [MP4](docs/media/replay.mp4) · [Episode record](docs/media/replay.json)*

## What changed the outcome?

The largest gain in the shift audit came from **geometric calibration and continuous actions**. The learned residual added seven successful placements in 600 shifted cases. Its net gain on the regular audit was zero.

| One decision after a probe lift | Regular, 600 | Shifted, 600 |
|---|---:|---:|
| Continue carrying | 122 · 20.33% | 100 · 16.67% |
| Always retry in place | 303 · 50.50% | 300 · 50.00% |
| Color centroid + fixed offsets | 548 · 91.33% | 545 · 90.83% |
| RGB + proprioception, six learned scores | 553 · 92.17% | 517 · 86.17% |
| Back-projection + continuous XY | **583 · 97.17%** | 584 · 97.33% |
| Same geometry + learned residual | **583 · 97.17%** | **591 · 98.50%** |

Both continuous policies use the camera mount angles. The fixed policies do not. Only the **last two rows** isolate the extra value of the residual. On shifted scenes, the paired change was +1.17 percentage points (95% stratified bootstrap interval +0.33 to +2.00). On regular scenes it was 0.00 points (−0.67 to +0.67). See [per-scene outcomes](results/audit.csv) and [paired statistics](results/audit.json).

This is a **single-cube simulation stress test** with six equally represented strata and a noisy, simulator-provided initial pick proposal. Motion primitives are scripted. The learning problems are supervised skill scoring and a bounded regression update. Results do not measure production reliability, end-to-end visual control, VLA training or hardware performance.

## Try it

1. **Without installation**, download the repository, open `docs/index.html` locally and filter the 1,200 audit scenes. The video, thumbnails and score tables are embedded. GitHub's source viewer shows the HTML code.
2. **With Python 3.12**, start in the repository root. The released data and weights are included, with no account, API key or GPU required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,video]"
regrip verify
regrip evaluate
python -m pytest -q -m "not render"
```

3. **With an offscreen OpenGL context**, run the robot, generate an MP4 or reproduce the independent audit.

```bash
regrip replay --seed 510005 --video
regrip replay --seed 610003 --mount board --out runs/calibrated
regrip audit
```

The first replay writes `runs/replay/replay.mp4`, a decision log and full trajectories. [Setup, batch collection, training, and failure cases](docs/REPRODUCE.md).

## An observation that changed the design

On the initial shifted split, three differently seeded RGB + proprioception models averaged **85.67%** (sample SD 1.17 points). The fixed color rule reached **92.00%**. This motivated a second study with new seeds and an expanded action set. [Training runs](results/seeds.json) · [Ablations](results/metrics.json).

How sensitive is the improvement to camera calibration? On the shift audit, independent signed errors of 15° on both assumed angles reduced the residual controller from **98.50% to 87.17%**. On 600 additional shifted scenes, a simulated four-dot plate recovered the mount angles using a known camera radius, field of view, roll and anchor. The same controller placed **538/600** with nominal angles and **593/600** with estimated angles. This restricted problem covers two angles only. [Camera stress](results/sensitivity.csv) · [Plate results](results/calibration.csv).

## What happens after the command?

A separate frozen-encoder study predicts **cube displacement and jaw opening** at 0.20, 0.60, 1.20 and 1.44 seconds. The predictor sees the current image, hand history and commanded destination. Three matched heads either miss the candidate action, see carry vs. regrasp, or see the full skill ID. Mean 3D displacement error over all six branches and four horizons, averaged over three training seeds:

| Initial evaluation set | No skill | Carry vs. regrasp | Six skill IDs |
|---|---:|---:|---:|
| Regular | 18.90 mm | 11.28 mm | **4.35 mm** |
| Shifted | 16.48 mm | 10.90 mm | **4.66 mm** |

Early on, the coarse code can be better. At 0.60 s on shifted scenes it scores **1.56 mm** vs. **2.07 mm** for the full code. At 1.44 s the full code reaches **8.26 mm**, or **14.65 mm** on branches where the cube moved at least 25 mm. These direct state predictions are evaluated offline, separately from the placement policies. [All controls and horizons](results/forecast.json) · [Method](docs/PROTOCOL.md#forecasting-short-term-state).

### Does a good forecast lead to a good action?

A [separate offline planner](results/plan.json) carries a held cube or ranks the five retries by predicted vertical displacement at 1.44 s. On the original shift set it places **546/600** cubes (91.00%), versus 517 for the learned selector and 552 for the color rule. It uses three forecast heads and a commanded goal. See [decisions per branch](results/plan.csv). These initial splits have already been inspected. The independent audit at the top uses different seeds and a different decision policy.

## Can better labels solve every failure?

A [training-only SQLite audit](results/quality.json) finds **171 of 2,400** states where every fixed action fails. Of these, 142 are Y-offset faults. The other outcomes yield 12,666 strictly ordered within-scene pairs. Adding a pairwise loss changed mean shifted success from 85.67% to 86.44%, with two of three seeds getting worse. [Matched ranking runs](results/ranking.json).

```bash
regrip forecast  # score the bundled forward models
regrip plan      # evaluate the one-step forecast-based policy
regrip export-h5 # create six scenes of time-aligned state and action data
regrip curate    # generate a SQLite database and strict preferences
```

## Repository map

| Path | Contents |
|---|---|
| [src/regrip/sim.py](src/regrip/sim.py) | Fetch task, state branching and sustained placement checks |
| [src/regrip/learning.py](src/regrip/learning.py) | CNN + temporal encoder, single-label and budget controls |
| [src/regrip/geometry.py](src/regrip/geometry.py) · [residual.py](src/regrip/residual.py) | Camera back-projection and residual supervision |
| [src/regrip/board.py](src/regrip/board.py) | Four-point mount fit and ambiguity rejection |
| [src/regrip/forecast.py](src/regrip/forecast.py) · [futures.py](src/regrip/futures.py) | Action-conditioned dynamics, matched controls and trajectory validation |
| [src/regrip/curate.py](src/regrip/curate.py) · [ranking.py](src/regrip/ranking.py) | Coverage queries and supervised pairwise comparisons |
| [src/regrip/planning.py](src/regrip/planning.py) · [episodes.py](src/regrip/episodes.py) | Forecast-based choice and synchronized HDF5 data export |
| [examples/](examples/) | Compressed observations, outcome matrices, numeric weights and training curves |
| [results/](results/) | Independent decisions, calibration sensitivity and paired intervals |
| [tests/](tests/) | Checkpoint invariance, input boundaries, scoring, release checks and live camera tests |

Built on [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics), [MuJoCo](https://github.com/google-deepmind/mujoco) and [PyTorch](https://github.com/pytorch/pytorch). The project imports the upstream environment and adds its own protocol. [MIT](LICENSE) · [Third-party notices and asset provenance](THIRD_PARTY.md).
