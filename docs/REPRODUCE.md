# Reproduce the release

For the paired paint study, optional opposite sensor and external UR10 and UR5-Fail checks, see the [v0.2 reproduction guide](research/README.md). The original v0.1 pipeline remains below.

[Open the interactive report](https://howtrue317.github.io/regrip-lab/) · [Inspect a recovery](https://howtrue317.github.io/regrip-lab/#demo-510129) · [Inspect a regression](https://howtrue317.github.io/regrip-lab/#demo-410200)

Use the repository root as the working directory. Python 3.12 on macOS arm64 was used for the recorded run. Other systems may differ in rendering, floating-point contact dynamics and installable wheels. The following commands use a POSIX shell.

## Install

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,video]"
python -m pip check
regrip verify
```

For the exact versions used on macOS arm64, replace the install line with `python -m pip install -c constraints-macos-py312.txt -e ".[dev,video]"`. Other platforms should use the normal install and the appropriate PyTorch wheel. The optional video extra supplies the encoder for the silent MP4. No API credentials are used.

## Reuse the recorded data

```bash
# Shape, ID, outcome, weight, and aggregate checks
regrip verify
# Recompute the learned and scripted fixed-action policy scores
regrip evaluate
# Replay the continuous decisions in physics with the recorded RGB inputs
regrip audit
# Change only the extrinsics assumed by the two continuous policies
regrip sensitivity
# Generate a self-contained HTML file from the release records
regrip report --out runs/report.html
# Rebuild the two README charts directly from results/audit.csv
python scripts/plot_changes.py
```

`verify` reads the release files under `examples/`, `results/` and `docs/`. It checks internal consistency and reruns the two-angle fit on twelve included exposures. It does not repeat every simulation. Most CLI commands write to `runs/` by default. The chart script rewrites `docs/media/changes-{en,zh}.svg`.

To explore a new audit use `regrip report --results runs/results --out runs/new.html`. Use `--data runs/data` for regenerated scenes. The top panel plays prerecorded reference clips from `docs/media`. Selecting a video also selects its seed in the results when present. Other scenes can be inspected using the filters, original decision image, per-policy results and replay command. For custom audits, the clips and their captions still describe the release run. An alternate `--demo` folder must provide the same reference `replay.mp4` and `result.png`. The two `residual-<seed>.mp4` / `.png` pairs are optional.

## Refit from the released observations

```bash
regrip train
regrip evaluate --models runs/models
regrip audit --models runs/models
python scripts/seed_study.py
```

The first command trains five selectors and one residual regressor. It regenerates privileged training targets by replaying probe motions against the installed physics engine. If the histories differ, regenerate all splits locally instead of combining different physics builds. The seed study trains only the fusion selector and writes to `runs/repeats/`.

## Training coverage and ranking

```bash
regrip curate
regrip rank
```

`curate` writes `runs/quality/training.sqlite`, `quality.json` and `preferences.csv`. Only the training split is accepted by the export path. The query below returns the number of states with no successful action, and the number with more than one successful action.

```sql
SELECT stratum, SUM(positives=0) AS unsolved, SUM(positives>1) AS multi
FROM quality GROUP BY stratum ORDER BY unsolved DESC;
```

`rank` retrains both objectives for seeds 1701, 1702 and 1703. Inspect `runs/rank/ranking.json`. The loss is built directly from the training outcome matrix, so running `curate` first is optional.

## Predict short-term object motion

```bash
# Score nine released heads and three heuristic controls
regrip forecast
# Refit the nine heads with the frozen release encoder
regrip forecast --fit --out runs/refit
# Score that exact refit
regrip forecast --models runs/refit/models --out runs/rescore
# Optional: rebuild all future targets by replaying the original decision states
regrip futures --workers 3
regrip forecast --targets runs/futures --fit --out runs/refit-live
```

The inputs are the scene files plus `examples/futures/{train,val,test,shift}.npz`. Each sidecar binds a source digest, ordered seed IDs, an N × 2 command (`goal_xy_mm`) and a separate N × 6 × 4 × 4 label array (`target`). Axes are scene, skill, horizon and channel. Channels are cube ΔX, ΔY, ΔZ and jaw opening, all in mm. The last two axes are explicitly named in the file. `futures` does not need a renderer. It rejects a mismatch between regenerated and saved hand histories or fixed outcomes. If the physics version differs, generate the scenes and all targets in one installation.

## Choose a recovery from predicted motion

```bash
regrip plan
regrip plan --models runs/refit/models --out runs/refit-plan
```

The first command writes `runs/plan/plan.csv` and `plan.json`. Each row in the CSV records the five retry lift predictions, chosen skill and observed result for each controller. The HDF5 export below is independent of this step.

## Export time-aligned training episodes

The development install includes h5py. A minimal installation can add it with `python -m pip install -e ".[hdf5]"`. Choose an unused destination on a local filesystem with hard-link support.

```bash
regrip export-h5 --count 6 --out runs/episodes.h5
# Optional: render every step, including the decision state
regrip export-h5 --count 6 --rgb --out runs/episodes-rgb.h5
```

This is a custom HDF5 layout. The first six train states cover all six strata, with six **candidate** continuations each. Both positive and negative trajectories are retained. Under `scenes/<seed>` the file stores `history`, `decision_rgb` and `goal_xyz_m`. Each `branches/<skill>` group starts at the post-probe decision. The local index t=0 is global control step 31. For T actions there are T+1 states at 25 Hz. Action t moves state t to state t+1. The file stores one 4-D control per step, a 5-D end-effector and finger state in metres, an optional RGB array, and privileged cube positions under `labels/`. Keep the labels out of policy inputs. See the group attributes for the skill identifier and final outcome.

```python
import h5py

with h5py.File("runs/episodes.h5", "r") as data:
    branch = data["scenes/10000/branches/carry"]
    state = branch["observations/state"][:]
    action = branch["action"][:]
    assert len(state) == len(action) + 1
    print(state[:-1].shape, action.shape, state[1:].shape)
```

## Recreate the data and run the whole experiment

Collection, live replays and calibration need a working MuJoCo offscreen renderer. On macOS run these commands in a logged-in desktop session. On Linux configure the appropriate [MuJoCo rendering backend](https://mujoco.readthedocs.io/en/stable/python.html) before starting Python. A GPU-backed EGL system can use `MUJOCO_GL=egl`. Use `MUJOCO_GL=osmesa` only if the system's OSMesa libraries are available. Reducing `--workers` to 1 limits concurrent graphics contexts.

```bash
regrip collect --split all --workers 3
regrip train --data runs/data
regrip evaluate --data runs/data --models runs/models
regrip audit --data runs/data --models runs/models
regrip sensitivity --data runs/data --models runs/models
regrip calibrate --models runs/models
regrip futures --workers 3 --data runs/data
regrip forecast --data runs/data --encoder runs/models/fusion.npz --targets runs/futures --fit --out runs/results
regrip plan --data runs/data --encoder runs/models/fusion.npz --targets runs/futures --models runs/results/models --out runs/results
regrip curate --data runs/data --out runs/results
regrip rank --data runs/data --out runs/results
regrip report --results runs/results --data runs/data --out runs/report.html
```

For a quick renderer test use `regrip collect --split train --count 12 --data runs/smoke`. Keep tiny experiments apart from the benchmark. The CLI replaces the destination for a newly generated split. Full splits use fixed seeds. The release was run with a single PyTorch CPU thread and three parallel simulator workers for data collection. Use the CPU-only commands above if a graphics context is unavailable.

## Inspect both wins and regressions

```bash
regrip replay --seed 510005 --video --gif --out runs/diagonal
regrip replay --seed 510129 --compare geometry --video --out runs/saved
regrip replay --seed 410200 --compare geometry --video --out runs/regression
regrip replay --seed 410063 --out runs/miss
regrip replay --seed 610003 --mount nominal --out runs/nominal
regrip replay --seed 610003 --mount board --out runs/board
```

- **510005** shows a diagonal error outside the six fixed actions. Both continuous methods place the cube.
- **510129** shows a geometry-only failure corrected by the residual.
- **410200** shows a regression. The residual branch ends 26.7 mm from the goal, beyond the 24 mm acceptance radius.
- **410063** exposes an occluded or displaced pick that neither continuous method recovers.
- **610003** demonstrates a change in task outcome from fitting the camera angles with a simulated plate. The default `--mount known` uses the configured angles.

The default `--compare fixed` puts the fixed color rule on the left. Use `--compare geometry` for the geometry-only controller instead. The right side always shows continuous geometry plus the residual. This switch changes only the rendered comparison. See `replay.json` for all six policy outcomes. `trajectory.npz` records the end-effector XYZ, cube XYZ, two jaw positions and four action components per control step. For board mode it also stores the plate image. Physical positions are metres. The visual overlay reports final 3D distance in millimetres.

## Data contract

Each `examples/scenes/<split>.npz` can be opened with `np.load(path, allow_pickle=False)`. It stores one row per initial state, ordered by seed.

| Key | Shape | Use |
|---|---|---|
| `rgb` | N × 64 × 64 × 3, uint8 | Pre-decision camera exposure |
| `trace` | N × 20 × 6, float32 | Pre-decision proprioception and final action component |
| `outcomes` | N × 6 | Binary scores for the six fixed branches |
| `steps`, `path_m`, `miss_mm`, `fail` | N × 6 each | Episode length, path, last-step distance and outcome tag |
| `group`, `seed` | N each | Evaluation and deterministic replay only |
| `actions`, `version`, `split` | Metadata | Action order and validation |

`examples/weights/*.npz` contain numeric arrays, with no pickled Python objects. Training curves, source-file digests and optimizer seeds are recorded beside them. The extra calibration CSV includes estimated and true camera angles, per-method status and distance. A rejected plate would be tagged with negative RMS.

## Tests

```bash
ruff check src tests scripts
ruff format --check src tests scripts
python -m pytest -q -m "not render"
REGRIP_RENDER=1 python -m pytest -q
```

The [GitHub Actions job](https://github.com/howtrue317/regrip-lab/actions/workflows/checks.yml) runs the CPU checks on Linux. The three optical tests run locally when enabled. The pinned constraints file describes the tested Mac.
