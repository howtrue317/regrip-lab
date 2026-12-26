# Reproduce ReGrip Lab v0.2

[Explore 4,800 observations](https://howtrue317.github.io/regrip-lab/experiments.html) · [中文实验解读](NOTES.zh-CN.md) · [Every experiment and rejected change](LOG.md) · [Original release](../REPRODUCE.md)

All controller scores measure a **single box on a simulated table**. The two external studies assess offline failure detection. None measures physical deployment of the Fetch controller. The external prediction heads never control the simulator.

## Quick checks from the repository root

The reference machine ran Python 3.12.16 on macOS arm64. The simulator and CPU paths have separate dependency sets. Use a virtual environment. The bundled tables allow verification without downloading observations or model weights from third parties.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
regrip verify
python -m pytest -q -m "not render"
```

`regrip verify` validates data/weight digests, the locked validation choices, matched seed lists, actions, failure reasons, scene summaries, paired intervals, the count of optional camera reads and the aggregate external confusion matrices. Tests additionally check simulator setup, the causal cutoff, missing and repeated frames, single-frame inference, trajectory prefixes and explorer data. To run the optional frame tests with an available OpenGL context, use `REGRIP_RENDER=1 python -m pytest -q`. For exact local package versions on the reference platform, add `-c constraints-macos-py312.txt` to the install command. On a different platform use wheels built for that platform.

### CPU physics replay without a camera renderer

```bash
regrip factor test --workers 4
regrip second test
regrip vary test
```

Each command loads the released RGB and hand sensor observations, recomputes the actions and replays the physics. It fails if a probe trace differs by more than 0.001 in recorded units. Each exact action at one checkpoint is integrated once. A table row is a decision, so several rows may share a physical continuation. These paths need the simulation engine but no display. Allow a few minutes for each suite. Use fewer workers on memory-constrained machines.

| Suite | Inputs and frozen weights | Published outputs | Purpose |
|---|---|---|---|
| `vary` | [captures](../../examples/variation/) | [records](../../results/variation/) | Initial visual model, widths, paint and compound failure |
| `factor` | [captures](../../examples/factor/) | [records](../../results/factor/) | Independent gripper × block paint × marker paint comparison |
| `second` | [captures](../../examples/second/) | [records](../../results/second/) | Cost of a calibrated opposite camera |

Outputs go to `runs/variation/reports`, `runs/factor/reports` and `runs/second/reports`. By default each stage reads released inputs. Choosing a custom `--out` does not implicitly select it as an input for a later stage. On the reference platform we compare regenerated CSV and JSON files byte for byte. GPU kernels, other CPUs, renderer drivers, library versions and optimizer implementations can affect results. Keep changed runs in a separate output directory.

### Inspect one placement

```python
from regrip.variation.factors import load, trial
from regrip.variation.policy import RecoveryPolicy
from regrip.variation.scenes import BlockCell

sensors = load("examples/factor", "factor")
i = int(((sensors["seed"] == 388452) & (sensors["hand"] == "open")).nonzero()[0].item())
t = trial("factor", int(sensors["pose"][i]), "open")
policy = RecoveryPolicy()
decision = policy.decide(
    sensors["color_marker"][i], t.case.yaw, t.case.pitch, sensors["trace"][i]
)
with BlockCell(t.width) as cell:
    cell.reset(t.case)
    cell.probe()
    outcome = cell.execute(decision.correction_m)
    print(decision.reason, decision.correction_m, outcome.distance_mm, outcome.success)
```

The example uses the saved image with both colors changed. Color does not enter physics. The policy returns either `None` for carry or a two-element offset in metres. The released case gives approximately (−0.0580, −0.0056) m and a 5.7 mm final error. See [the replay](https://howtrue317.github.io/regrip-lab/experiments.html#clip-marker). The trace contains the last 20 steps of left/right finger opening, relative gripper XYZ in millimetres and a jaw command. The initial pick proposal is a noisy simulation pose and low-level control is scripted. The final policy uses the last jaw gap in the 8 to <74 mm interval as a carry cue. If fewer than seven foreground pixels remain on a retry, the single-view fallback is (0, +80) mm. This is a prior specific to this environment. The optional [second camera](../../src/regrip/variation/second.py) can replace that fallback.

## Retrain and lock before evaluation

The first three recipes share training physics. `fit` has the original camera range, `mount` widens it, and `pad` also varies the marker paint. For the paired study, two independent output heads share a training recipe and data order. Models are numeric NPZ state dictionaries, loaded without pickle. The baseline continuous residual remains unchanged.

```bash
# Optional. Re-render instead of using the saved observations. Requires OpenGL.
regrip vary collect
regrip factor collect
regrip second collect

# Using bundled training observations. Re-rendered data can be selected with --data.
regrip vary fit
regrip vary develop --weights runs/variation/weights
regrip vary freeze --weights runs/variation/weights
regrip vary test --weights runs/variation/weights --lock runs/variation/reports/frozen.json

regrip factor fit
regrip factor develop --weights runs/factor/weights --workers 4
regrip factor freeze
regrip factor test --weights runs/factor/weights --lock runs/factor/reports/frozen.json --workers 4

# The opposite-camera study intentionally uses the frozen release policy.
regrip second develop
regrip second freeze
regrip second test --lock runs/second/reports/frozen.json
```

`collect` writes to `runs/{variation,factor,second}/data`. With a different simulator or renderer, pass that suite’s matching `--data` path to every step that consumes observations. If substituting a new first CNN for the paired experiment, pass its directory through `--original` to both `factor develop` and `factor test`. The default loads the actual frozen `mount` reference. The specialized CLI options are listed by `regrip factor --help` and `regrip vary --help`.

**History and selection.** The first [design](DESIGN.md), [factorial study](FACTORIAL.md) and [second view](SECOND_VIEW.md) have separate decisions and held-out positions. The [log](LOG.md) identifies the commits before each evaluation. The first study used the failure of a fully configured controller to propose a new experiment. All subsequent training and evaluation seeds are new. The development set chooses the highest worst-cell placement count, then total placements, then simpler model and fallback. Each comparison retains its original cohorts. The bootstrap intervals use paired position draws and do not include training variance.

## External data

The optional [registry](../../src/regrip/field/sources.json) pins 15 public files totaling 427,054,518 bytes. Review the [credits](../../THIRD_PARTY.md) and upstream terms. The loader checks each size and SHA-256. It never executes code from a dataset archive. The loader reads selected regular PNG members without extracting their names onto disk. Reserve approximately 1.5 GB for source and intermediate files, in addition to Python dependencies. The only step that downloads data is `field-prepare --fetch`. The test flag selects UR5-Fail test media. UR10 recordings are stored in shared parquet files and are filtered by episode before analysis.

```bash
python -m pip install -e '.[field]'
regrip field-prepare --fetch --threads 4
regrip field-develop
regrip field-prepare --test --fetch --threads 4
regrip field-test
```

The final command checks the validation scores, head digests and selection. It writes `holdout.json` followed by `audit.json` in `runs/external/study`. That folder also holds `development.json`, `models/` and the four `records/*.csv` tables with sample-level scores. They remain local. The [published statistics](../../results/field/) link to those files through digests. Re-running the image cache verifies a manifest before reading features. Exact model digests and close ordering ties may differ across numerical stacks.

- **UR10.** Use a 25-tick prefix starting at the first recorded close command. The endpoint is 24 sample intervals later, nominally 0.8 s of recorded data. The label is one minus final `next.success`. Interventions may change the final outcome. Only after scoring does the audit load the intervention flag. All records are supplied as train by the source. Our split is ordered by episode ID.
- **UR5-Fail.** The official execution labels and six images are used as provided. Frozen DINOv2-S features are read from ordered views at 224 × 224. The image-only classifier cannot see task instructions. Ordered bundles with conflicting execution outcomes and frames appearing in earlier splits are counted. The strict check retains at most one occurrence of each six-frame bundle and excludes any row with a frame seen during development. Outcomes do not determine eligibility. Scores are reported for all official test rows and for the strict subset.
- For both, failure is positive. Balanced accuracy averages failure recall and success specificity. We choose thresholds on validation only. Paired external 95% intervals use 5,000 resamples of UR10 episodes or UR5 task variants. Resamples containing only one class are omitted and counted.

## Rebuild the demonstrations

```bash
regrip report --out docs/index.html
regrip experiments
# Optional full rebuild of the 4 clips and 8 RGB/mask sheets.
python -m pip install -e '.[video]'
regrip experiments --videos --cameras
python scripts/plot_scene.py
```

The new page loads its relative `media/factors` assets, so keep the directory alongside the HTML file. The original explorer is still self-contained. [Gallery selectors](../../results/factor/gallery.json) specify the hand, paint, seed and two methods for each video. A replay checks the saved camera frame, the shared trajectory prefix, action and final error. `.npz` files contain simulator rows, predicted masks and the input frame. No video uses real robot footage.
