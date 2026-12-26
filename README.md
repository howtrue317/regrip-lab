<h1 align="center">ReGrip Lab</h1>

<p align="center"><strong>Multi-object manipulation and active visual recovery</strong><br>
Which object should the arm retry, and when should it look again?</p>

<p align="center">
  <a href="https://howtrue317.github.io/regrip-lab/targets.html"><strong>Open the interactive demo ↗</strong></a> ·
  <a href="docs/README.zh-CN.md">中文说明</a> ·
  <a href="docs/target/README.md">Reproduce v0.3</a> ·
  <a href="docs/target/LOG.md">Experiment log</a> ·
  <a href="results/target">Decision records</a>
</p>

<p align="center">
  <a href="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml"><img src="https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml/badge.svg?branch=main" alt="GitHub Actions CPU checks"></a>
</p>

**One missed grasp, one retry.** The Fetch arm gets a color swatch and a 64 × 64 RGB frame. It must lift the requested block, place it within 24 mm of a goal and leave its neighbors undisturbed. When a screen can block any side of the table, requesting another view raises two-pick mission success from **416 to 473 out of 480** in MuJoCo.

[![Four blocks on the same table. With a pixel-count trigger the gripper disturbs another block. With the uncertainty trigger it selects a side view and places the purple target 1.3 mm from the goal. Click to play.](docs/media/targets/four.png)](https://howtrue317.github.io/regrip-lab/targets.html#clip-four)

[Play the four-object comparison](https://howtrue317.github.io/regrip-lab/targets.html#clip-four) · [Watch two consecutive picks](https://howtrue317.github.io/regrip-lab/targets.html#clip-sequence) · [See a regression](https://howtrue317.github.io/regrip-lab/targets.html#clip-loss) · [Change the target](https://howtrue317.github.io/regrip-lab/targets.html#case-8030921-0)

## What makes a second look useful?

| Held-out simulation | Comparison | Selected policy | Extra frames | Paired change, 95% interval |
|---|---:|---:|---:|---|
| [Three objects, one request](results/target/test.json) | Front 3,384 / 3,600 | **3,571 / 3,600** | 497 | +5.19 pp [+4.50, +5.94] |
| [Two picks without a reset](results/target/chain/test.json) | Front 416 / 480 | **473 / 480** | 170 over 960 picks | +11.88 pp [+9.38, +14.58] |
| [Four widths, two screens](results/target/four/test.json) | Previous gate 2,320 / 2,400 | **2,385 / 2,400** | 873 vs 483 | +2.71 pp [+2.13, +3.33] |

**Change the prompt while holding physics fixed.** A [12,625-parameter CNN](src/regrip/target/segment.py) segments target, neighbors and background. A [calibrated projection](src/regrip/target/policy.py) converts the estimate to an XY retry. Each swatch starts from the same post-probe state. Scoring uses the full motion. Resampling keeps all prompts for each layout together. In the two-pick task the second pick starts where the first ended, even after failure.

**Separate camera placement from camera selection.** In the first test, selective reads recover 191 instructions and break 4. Random selection at the same budget gets 3,415. A fixed −90° camera gets **3,600/3,600** because the baffle can only appear in front. With changing obstruction, that same mount gets 421/480 missions. A three-view alternative gets **479/480** at 330 extra reads. [Compare the policies](https://howtrue317.github.io/regrip-lab/targets.html#sequence).

**Use error estimates to decide when to look.** A learned XY correction hurt development placement despite a lower median error. Keep the geometric action and use predicted uncertainty to rank views. With four objects the original area threshold skipped 8 of 11 development failures. The revised policy also checks uncertainty and can request a third view. It recovers 65 test cases with zero new failures. [All 15 remaining misses](https://howtrue317.github.io/regrip-lab/targets.html#four-fail) are inspectable. A four-camera sweep gets 2,399/2,400 at 7,200 extra reads.

**Hold the sensor budget fixed.** In a [post-hoc check](docs/target/BUDGET.md), keep the same 667 second views and reassign only the 206 third views at random. Across 4,000 assignments the average is 2,348.54 clean placements. Choosing when to escalate yields 2,385 with the same 873 extra reads. [Ablations and draws](results/target/budget.json).

## Do the visual decisions transfer?

Use [DINOv2-S/14](https://github.com/facebookresearch/dinov2) and [OpenCV](https://github.com/opencv/opencv) on [BOP images](https://bop.felk.cvut.cz/datasets/). Compare ranking annotated regions with pointing into a full RGB frame given one masked reference. These offline tasks measure visual recognition. The manipulation results above are simulation only.

* On HomebrewedDB, full-frame hits rise from 1,330 to 1,432/1,693. The same rule **loses 7 hits on YCB-V and 6 on HOPE**. [Compare all four initial collections](https://howtrue317.github.io/regrip-lab/targets.html#external).
* Fit confidence on those four collections and test once on **T-LESS**. Extra reads drop **74.62%** (1,722 → 437) with 1,519 → 1,520 hits out of 2,018. The paired interval includes zero. The one-frame control still wins at our assumed cost of 0.04 per extra frame. [Explore costs](https://howtrue317.github.io/regrip-lab/targets.html#transfer) · [Fifth-collection protocol](docs/target/TRANSFER.md) · [Results](results/target/point/tless.json).

## Run locally

Use Python 3.12 from the repository root. The demo and checks use included observations. No GPU or external image download is required.

```bash
python -m pip install -e ".[dev]"
regrip target demo --simulate        # same physical checkpoint, two actions
regrip target four                   # replay a high-uncertainty four-object case
regrip verify                        # check all releases and rebuild the statistics
regrip target sequence               # two live picks, needs offscreen OpenGL
```

[65-file reproduction check](results/target/reproduction.json) · [Installation and full replay](docs/target/README.md) · [How the experiments changed](docs/target/LOG.md) · [Source projects and data](THIRD_PARTY.md) · [Earlier single-object demo](https://howtrue317.github.io/regrip-lab/experiments.html)

The scripted probe keeps the gripper open to induce a miss. The arm uses a fixed servo, known camera calibration and a small set of fixed views. The policy gets no object identifier, ground-truth mask or target position. Frame counts exclude acquisition delays and robot motion. In [32,400 single-thread CPU calls](results/target/timing/report.json) on an Apple M5, selective sensing averages **1.27 ms** per decision vs 2.24 ms for always reading both views. The timer starts with the images in memory.

---

## Earlier releases

<details>
<summary><strong>v0.2 · Appearance shifts and selective observations</strong></summary>

**4,683 successful placements in 4,800 paired MuJoCo trials.** The first CNN finished 3,990. The new single-frame policy gained **14.44 percentage points** (83.13% → 97.56%, paired 95% interval +12.75 to +16.15). We used 600 new positions, each under eight conditions. All eight outcomes for one position travel together during resampling.

[![A green block and a green goal. The first network includes 214 goal pixels in its grasp mask and misses by 180.9 mm. The paired model excludes the marker and finishes 5.7 mm away.](docs/media/decision-388452.png)](https://howtrue317.github.io/regrip-lab/experiments.html#clip-marker)

[Watch the recovery](https://howtrue317.github.io/regrip-lab/experiments.html#clip-marker) · [Watch a regression](https://howtrue317.github.io/regrip-lab/experiments.html#clip-miss) · [Inspect the input and masks](https://howtrue317.github.io/regrip-lab/experiments.html#case-open-color_marker-388452) · [Reproduce v0.2](docs/research/README.md)

## What changed in v0.2

**The first visual model mistook the goal for the block.** On a compound challenge it placed only 418/600 warm blocks, below the original red rule's 528. We kept the [failed run](results/variation/compound.json), then isolated three factors on fresh poses. Each position crosses the gripper command, object paint and marker paint. From each probe the simulator restores exactly the same state before trying a different correction.

**Learn what to localize.** A [20,939-parameter CNN](src/regrip/variation/semantic.py) sees two differently painted views per training pose. Its loss rewards overlap with the visible block and agreement across appearances. At inference, [one 64 × 64 RGB frame, mount angles and a 20-step hand trace](src/regrip/variation/policy.py) drive a calibrated XY correction. Renderer IDs supply labels during training and later diagnostics. The arm still gets at most one retry.

| New evaluation | First CNN | Paired model | Evidence |
|---|---:|---:|---|
| All eight conditions at 600 positions | 3,990 / 4,800 | **4,683 / 4,800** | [Paired statistics](results/factor/factor.json) |
| Missed close, both colors randomized¹ | 398 / 600 | **582 / 600** | [Per-view records](results/factor/factor.csv) |
| Standard 50 mm, regular | **589 / 600** | 588 / 600 | [Table](results/factor/regular.json) |
| Standard 50 mm, shifted | 598 / 600 | **600 / 600** | [Table](results/factor/shifted.json) |

¹ One of the eight conditions above. Across all 4,800 trials, the paired model recovered **699** misses and introduced **6**. A binary version trained the same way reached **4,685**. The data support the overall intervention. They do not isolate a gain from the extra marker class. We kept the [development-selected model](results/factor/frozen.json).

**When is another camera worth reading?** On [1,200 separate test poses](results/second/test.json), the single-view policy placed 1,169 blocks. Requesting the opposite view on low-support retries produced **1,187 placements with 72 extra reads**. Reading both on every retry gave 1,185 with 1,080 extra reads. This simulated camera experiment does not model latency. [Browse the 72 observations](https://howtrue317.github.io/regrip-lab/experiments.html#second).

**Two real-robot checks.** [UR10 logs](https://huggingface.co/datasets/benudavis/cluttered_grasp) exposed collection bias. [UR5-Fail](https://huggingface.co/datasets/paulpacaud/ur5fail_test_dataset) exposed ambiguous image-only labels and a drop from 57.24% to 51.70% test balanced accuracy. Both heads remain offline diagnostics. Hardware deployment is untested. [Protocol](docs/research/DESIGN.md) · [All results and rejected changes](docs/research/LOG.md) · [Frozen scores](results/field/holdout.json)

```bash
python -m pip install -e ".[dev]"
regrip verify                         # Rebuild the published statistics offline
regrip factor test --workers 4          # Run the paired physics comparisons on CPU
regrip second test                     # Evaluate the optional opposite camera
```

</details>

<details>
<summary><strong>v0.1 · Single-object recovery and calibration</strong></summary>

The following results use the earlier red-block protocol and its own seed partitions. [Open the original explorer](https://howtrue317.github.io/regrip-lab/index.html).

[![Two Fetch arms replay the same pickup. A fixed X offset misses. The continuous XY correction places the cube.](docs/media/replay.gif)](https://howtrue317.github.io/regrip-lab/index.html#demo-510005)

**Same checkpoint, one retry.** The left arm moves 51 mm along −X and misses the target by **305.0 mm**. The right arm corrects both axes and finishes **7.7 mm** from the target. Geometry alone also succeeds here, at 3.3 mm. [Watch seed 510005](https://howtrue317.github.io/regrip-lab/index.html#demo-510005) · [Inspect the six policies](docs/media/replay.json)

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

[Inspect all 1,200 scenes](https://howtrue317.github.io/regrip-lab/index.html) · [Paired statistics](results/audit.json) · [Regenerate this chart](scripts/plot_changes.py)

## See the residual help and hurt

Both clips compare geometry alone on the left with the same geometry plus the residual on the right. Click a frame to open its replay and decision record.

| [Recovered · seed 510129 ↗](https://howtrue317.github.io/regrip-lab/index.html#demo-510129) | [Regressed · seed 410200 ↗](https://howtrue317.github.io/regrip-lab/index.html#demo-410200) |
|:--|:--|
| [![A missed placement becomes a success](docs/media/residual-510129.png)](https://howtrue317.github.io/regrip-lab/index.html#demo-510129) | [![A good placement becomes a miss](docs/media/residual-410200.png)](https://howtrue317.github.io/regrip-lab/index.html#demo-410200) |
| **27.1 → 3.7 mm** · [Decision log](docs/media/residual-510129.json) | **2.8 → 26.7 mm** · [Decision log](docs/media/residual-410200.json) |

A successful episode requires a lift above 50 mm. During the last five control steps the gripper must be open, the cube must stay within 24 mm of the goal, and its displacement between consecutive steps must stay below 2 mm.

## Reproduce the results

**In a browser** · [Launch the explorer](https://howtrue317.github.io/regrip-lab/index.html) or open `docs/index.html` from a checkout. The self-contained Chinese report embeds the three videos, decision frames and score tables.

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

In v0.1 the initial pick proposal comes from a noisy simulator pose. The table height is known, the scene contains one box and low-level motion is scripted. Results apply to this balanced simulation protocol. Hardware, cluttered scenes, general object recognition and language-conditioned control remain untested.

</details>

ReGrip Lab extends [Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) FetchPickAndPlace in [MuJoCo](https://github.com/google-deepmind/mujoco) with [PyTorch](https://github.com/pytorch/pytorch) models. [MIT license](LICENSE) · [Upstream assets and notices](THIRD_PARTY.md) · [Tests](tests/)
