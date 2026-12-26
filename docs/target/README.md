# Reproduce the v0.3 experiments

[Interactive report](https://howtrue317.github.io/regrip-lab/targets.html) · [中文解读](NOTES.zh-CN.md) · [Lab log](LOG.md) · [Code](../../src/regrip/target) · [Record files](../../results/target) · [Provenance](../../THIRD_PARTY.md)

This release asks which object to retry after a missed close, whether to acquire another observation, and what happens on the next pick. It also tests a separate reference-image matching problem on real RGB images.

## 1. Replay the published decisions

Use a checkout, including `examples`, `results` and `docs`. Run the commands from its root. The CLI imports code from the installed package and reads research artifacts from the current directory. Python 3.12 is the reference interpreter. No device or external image dataset is needed for the first group.

```bash
git clone https://github.com/howtrue317/regrip-lab.git
cd regrip-lab
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
regrip target demo --simulate
regrip target demo --seed 8030841 --object 2 --simulate
regrip target four
regrip target verify
regrip verify
python -m pytest -q -m "not render"
```

| Command or file | Expected observation |
|---|---|
| `regrip target demo --simulate` | [8030921, target 1](https://howtrue317.github.io/regrip-lab/targets.html#case-8030921-0). The target is absent in the front image. The opposite view yields 147 predicted pixels. Recorded final error falls from 279.1 to 3.4 mm. |
| `regrip target demo --seed 8030841 --object 2 --simulate` | [Regression](https://howtrue317.github.io/regrip-lab/targets.html#clip-loss). A good 7.0 mm placement becomes a 26.7 mm miss. |
| `regrip target four` | [8080150, target 2](https://howtrue317.github.io/regrip-lab/targets.html#four-8080150-1). Both policies run from one checkpoint. The revised rule uses +90° and places the item 1.3 mm from its goal. |
| `regrip target verify` | Recompute the development choices, intervals, decisions, original and revised acquisition costs, external scores, CPU timing summaries, trace offsets, atlas manifests, movies and browser payload. |
| `regrip verify` | Run the above and all checks for earlier releases. No training, rendering or network required. |
| `docs/targets.html` | Open locally with the accompanying `media/targets` directory. The modern browser needs `DecompressionStream` to draw trajectories. |

In the browser, expand **复现此样本 · 保存记录** to get the exact CLI command and a downloadable JSON for the current example. The export labels angles, units and the zero-based query index. The numeric display is rounded. Use the linked CSVs for analysis.

The CLI uses **one-based** `--object` values. CSV `query` and URL suffixes start at zero. Three-object test seeds are 8030000–8031199, ordered missions 8060000–8060479 and four-object tests 8080000–8080599. The two non-rendering demos read recorded sensor images. They compute their own camera requests through a callback. The optional three-object `--simulate` flag also executes the resulting offsets in physics. Four-object mode always runs the physics check.

### Live renderer and presentation

```bash
python -m pip install -e ".[dev,video]"
regrip target sequence --seed 8060056
REGRIP_RENDER=1 python -m pytest -q
regrip target site
```

The sequence command renders from the evolving world. It prints each swatch, result, read count and mission success for fixed front, selective and escalation. Set up the offscreen OpenGL backend for the host first. On Linux with EGL available, set `MUJOCO_GL=egl` before importing MuJoCo. The Apple Silicon runs used the default macOS backend. An absent display context only affects commands that render images. Small differences in rasterization and floating-point order can change a mask near threshold.

An optional [Playwright check](../../scripts/check_targets.cjs) exercises five viewport sizes, plays all six MP4s, tests both cost controls and checks every displayed camera tile. With Node.js, Playwright and Chromium installed, run `node scripts/check_targets.cjs`. Set `CHROME_BIN` to a local Chrome executable if needed. A supplied URL and comma-separated widths override the defaults.

```bash
node scripts/check_targets.cjs https://howtrue317.github.io/regrip-lab/targets.html 1400,390
```

## 2. What the policy can see

| Component | Input and role |
|---|---|
| [World](../../src/regrip/target/world.py) | Three free rigid bodies, friction and camera variation, a common shallow probe with a deliberately open jaw. Physical checkpoints restore the whole integration state for matched alternatives. |
| [Target mask](../../src/regrip/target/segment.py) | A 64 × 64 RGB frame and one material-color swatch. The input includes brightness-normalized differences. The network learns target, other object and background with weighted cross-entropy and Dice loss. Training samples the front half the time and each other camera one sixth of the time. |
| [Projection](../../src/regrip/target/features.py) | The predicted foreground, measured mount angles and a 20 × 6 hand history give a local correction. Fewer than seven predicted pixels produces a zero local estimate. The known camera azimuth rotates the offset into robot coordinates. |
| [Uncertainty](../../src/regrip/target/calibration.py) | A 3,092-parameter network learns two bounded corrections and two Laplace scales. The scale norm is a ranking score. Learning the correction lowered median development localization error but hurt placement, so the released action uses geometric projection. |
| [Policy](../../src/regrip/target/policy.py) | The default rule asks for 180° below 55 predicted target pixels. Keep the estimate with lower uncertainty. The first view wins ties. The callback receives a relative angle in degrees. `action_mm` must be converted to meters before executing. |
| [Score](../../src/regrip/target/world.py) | Target lifted >50 mm. During the final five steps the jaw opening stays >74 mm, target distance ≤24 mm and step-to-step motion <2 mm. After the probe, no neighbor may rise >50 mm or move horizontally >20 mm. Individual flags can overlap. The main reason is ordered by priority. |

The controller does not get the seed, class index, object coordinates, simulator IDs, ground-truth masks or outcomes. The simulator uses them for initialization, supervision, privileged diagnostics and grading. The full bank contains every alternative so that different sensing rules can be compared. The deployed decision function observes additional images only if requested. Reading the same sensor again would incur a call. There is a single recovery attempt and no learned failure detector, free-form language parser, physical sensor transport or arm-driven camera move.

## 3. Tasks and statistical units

| Protocol | Development | Evaluation | Pairing and checks |
|---|---:|---:|---|
| [Primary](PLAN.md) | 320 layouts, 960 requests | 1,200 layouts, 3,600 requests | Color changes from one state. Four strata cross color proximity and a front baffle. 11 action branches per request. Resample layouts, including all prompts together. |
| [Ordered](CHAIN.md) | 120 missions | 480 missions | Six ordered target pairs × four screen directions. Execute both stages for all policies. Both placements must survive the second retreat. Resample entire missions within the order and screen strata. |
| [Transfer](FOUR.md) | 144 layouts, 576 requests | 600 layouts, 2,400 requests | Four widths from 34 to 58 mm, two screens and no model retraining. Resample complete layouts within six screen pairs × two color conditions. |
| [Offline visual transfer](TRANSFER.md) | 4,424 requests across four collections | 2,018 T-LESS requests | Fit on four development collections, then evaluate once on 20 sequences. Bootstrap whole sequences. |

All reported intervals use 4,000 paired bootstrap replicates. The 2,400 training layouts start at 8010000. Development seeds start at 8020000, 8050000 and 8070000 respectively. The repeated commands in one layout are correlated. The manipulator studies intentionally change several factors, so their success percentages cannot isolate the causal effect of object count. No estimates pool distinct tasks.

The default selection criterion subtracts 0.04 per extra frame from the success count. It is an explicit trade-off used on development only. The browser can recompute the consequences of changing a threshold or charge after evaluation. Such adjustments do not change the release rules.

### Direct comparison files

* [Primary instructions](../../results/target/test.csv) join [sensor evidence](../../results/target/test_views.csv) by `seed, query`. Join the value of `single` or `active` to `method` in [physical alternatives](../../results/target/test_branches.csv). Suffixes 0, 1, 2 and 3 are 0°, 180°, −90° and +90°. `gt*` columns are audit-only. `shift` and `miss` are in mm.
* [Ordered rollouts](../../results/target/chain/test.csv) use `seed, mode`. Check `fork` to pair policies. `views1` and `views2` list the cameras actually requested. The stage endpoint flags and final retention check are separate.
* [Transfer paths](../../results/target/four/test_decisions.csv) use the same suffixes to select one of the [four-object scores](../../results/target/four/test.csv). Suffix 4 in the score file is privileged centering. A path such as `0-1-3` incurs two extra reads.
* [Training curves](../../examples/target/grounder.json) · [Calibration loss](../../examples/target/projection.json) · [All selected and rejected rules](../../results/target/frozen.json) · [Early failed trials](LOG.md).

Run `python -m regrip.target.budget` to reconstruct [same-budget counterfactuals](BUDGET.md) from these branches. With the 667 revised second calls fixed, 206 random third calls give an expectation of 2,348.53 and a central 95% random-allocation range of 2,342–2,355. The frozen policy completes 2,385. [Full table](../../results/target/budget.json) · [All draws](../../results/target/budget.csv). This post-hoc calculation is conditional on the archived layouts.

## 4. Regenerate physics and presentation assets

**Use a separate checkout for these commands.** They write into `results/target`, `examples/target` and `docs/media/targets`. Save local modifications first. Immutable reference scores, fitted weights and sampled images can be restored from the corresponding release commit in a new checkout. The read-only commands in section 1 do not replace these files.

Start with released weights and observations, without training. Set `OMP_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1` to avoid nested CPU pools. Only the ordered and four-object simulations below require live rendering.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m regrip.target.pilot --root examples/target --workers 4
python -m regrip.target.bank dev --root examples/target --workers 4
python -m regrip.target.route dev
python -m regrip.target.bank test --root examples/target --workers 4
python -m regrip.target.route test
python -m regrip.target.chain dev --workers 3
python -m regrip.target.chain test --workers 3
python -m regrip.target.four dev --workers 4
python -m regrip.target.four test --workers 4
```

To retrain, first run the following block **before** the comparison block. Skip `collect` to use the released images with their original segmentation labels. Training uses 14 passes of 7,200 prompts, batch size 48, seed 441023. The uncertainty model uses 55 passes and seed 74513. The same public training split supplies both. Recomputing the features on a different PyTorch build can introduce small numeric differences.

```bash
python -m regrip.target.collect train dev --root examples/target
python -m regrip.target.segment --root examples/target --threads 4
python -m regrip.target.features dev train --root examples/target --threads 3
python -m regrip.target.calibration --root examples/target
```

If rebuilding the held-out images, after `route dev` and before `bank test` run the next two commands. The test set plays no role in training or threshold selection.

```bash
python -m regrip.target.collect test --root examples/target
python -m regrip.target.features test --root examples/target --threads 4
```

For full offline playback, regenerate the display assets from the corresponding score files. `traces` checks unquantized outcomes and then stores half-millimeter positions. `atlas` and `four_live` exercise the actual lazy callbacks. The videos include separately saved originals of the policy images. The spectator cameras reduce visibility of the optical barriers only for the viewer. A 15 fps movie pauses at decision and release, so the duration is illustrative.

```bash
python -m regrip.target.traces --workers 4
python -m regrip.target.atlas
python -m regrip.target.four_live
python -m regrip.target.film rescue color sequence third four loss
regrip target site
```

For [timing](../../results/target/timing/report.json), run `python -m regrip.target.timing`. The default destination is `runs/v3/timing`. After warming up, the program interleaves single, selective and unconditional modes in all six possible orders and repeats all 3,600 prompts three times. It checks the chosen action and read count for each call. The timer includes the in-memory callback and inference. It excludes data loading, camera hardware, rendering and physics. Record the CPU model with `--cpu` if desired. Fixed timing data in the release are preserved independently from a new benchmark.

| Apple M5 · batch 1 · one PyTorch intra-op thread | Mean | Median | p95 | p99 |
|---|---:|---:|---:|---:|
| Front | 1.117 ms | 1.088 | 1.286 | 1.724 |
| Selective | 1.271 ms | 1.095 | 2.200 | 2.476 |
| Both | 2.241 ms | 2.182 | 2.583 | 3.265 |

Release verification is deliberately strict. Historical pilot hashes, featured examples, model fingerprints and timing references identify the archived runs. Compare results of your own retraining in a separate checkout. A model change can invalidate a saved example. The frozen verifier can reject such a new study even when its code is correct.

## 5. External RGB experiments

The official source revisions, archive lengths and SHA-256 digests are pinned for [the first four collections](../../src/regrip/target/bop.json), [T-LESS](../../src/regrip/target/texture.py) and [DINOv2-S/14](../../src/regrip/field/sources.json). Read the [source terms and credits](../../THIRD_PARTY.md). The commands below opt in to fetching about 4.1 GB of image archives plus the model. Allow additional storage for feature caches. The source ZIPs are read without extracting their members. Local materials stay under ignored `runs/v3` and `runs/external`. The unused HOPE test archive is excluded.

Use a fresh checkout. The release used Python 3.12.16, NumPy 2.3.5, PyTorch 2.16.0, MuJoCo 4.2.0, OpenCV 4.11.0 and Transformers 4.57.6. Re-run the encoding once per collection. The subsequent comparison commands can be repeated offline with the same verified caches. Use the `target` optional dependencies only for this part.

```bash
python -m pip install -e ".[dev,target]"
python -m regrip.target.encode lmo ycbv hope_val hb --fetch
python -m regrip.target.retrieval lmo ycbv hope_val
python -m regrip.target.revisit freeze
python -m regrip.target.retrieval hb
python -m regrip.target.revisit test

python -m regrip.target.point_rgb lmo ycbv hope_val hb --threads 5
python -m regrip.target.point lmo
python -m regrip.target.point ycbv hope_val hb
python -m regrip.target.transfer freeze
python -m regrip.target.texture --fetch --threads 5
python -m regrip.target.transfer test
```

### What counts as a hit?

* **Proposal retrieval** supplies anonymous ground-truth visible regions to every matcher. Each prediction chooses the most similar candidate to a masked reference. Compare HSV, CLS, pooled patches and score fusion with matched rectangular crops. Each ordered pair of frames yields a request per first-frame class if at least three instances meet the 100-pixel threshold. Keep second-frame absences. These are 5,785 requests, including development.
* **Full-frame pointing** gives one annotated reference and a whole new RGB image without query boxes or masks. Encode a 448 × 336 image into 32 × 24 DINOv2 tokens. The local score contrasts target tokens against hard and uniformly spaced background tokens in the reference. Combine local rejection, the background-adjusted prototype and HSV evidence. An answer counts when the chosen grid-center pixel lies in an eligible visible instance of the requested category. Labels define tasks and grade answers. The query predictor receives only the RGB and its features.
* **Calibration** fits two regularized logistic models using peak scores, gaps and within-frame agreement, weighting four development datasets equally. Validate across datasets and lock a single threshold and replacement margin. Apply once to the fifth dataset. [Original study](PLAN.md) · [Fifth dataset](TRANSFER.md) · [All 4,424 cross-fitted decisions](../../results/target/point/cross.csv) · [2,018 T-LESS decisions](../../results/target/point/tless_decisions.csv).

| Collection | Annotated proposal, single → first rule | Full RGB, single → first rule | Full RGB, revised rule | Use for revised pointing |
|---|---:|---:|---:|---|
| LM-O | 601 → 622 / 661 | 473 → 541 / 661 | 538 / 661 | Development |
| YCB-V | 1,716 → 1,715 / 1,760 | 1,713 → 1,706 / 1,760 | 1,714 / 1,760 | Development |
| HOPE validation | 194 → 209 / 310 | 132 → 126 / 310 | 131 / 310 | Development |
| HomebrewedDB | 2,865 → 2,903 / 3,054 | 1,330 → 1,432 / 1,693 | 1,413 / 1,693 | Development |
| T-LESS | — | 1,507 → 1,519 / 2,018 | **1,520 / 2,018** | Independent evaluation |

The first four revised pointing scores are cross-fitted development estimates. They participate in threshold selection. HB uses disjoint frames across retrieval and pointing from the same sequences. HOPE validation uses references from the other nine scenes and second images with changed lighting. In all collections a second observation is a prerecorded image, without physical camera action. These custom metrics have no official BOP leaderboard meaning. The same images or scenes can contribute to multiple tasks.

## 6. Evidence and change history

An independent export on the same host reproduced [65 files](../../results/target/reproduction.json) byte for byte. This includes both retrained models, their feature caches, the physical rollouts, decision tables, calibration fits and equal-budget schedules. The comparison reused the released synthetic training observations and already verified external descriptors. A fresh renderer, OS or numerical backend can give different bytes. See [the reproduction log](LOG.md#26--same-host-release-reproduction) for scope.

| Selection point | Frozen record | Evaluation |
|---|---|---|
| [Three prompts](https://github.com/howtrue317/regrip-lab/commit/5c5740b) | [108 candidates](../../results/target/frozen.json) | [Primary](../../results/target/test.json) |
| [Two consecutive picks](https://github.com/howtrue317/regrip-lab/commit/43dcaf0) | [Mission lock](../../results/target/chain/frozen.json) | [Missions](../../results/target/chain/test.json) |
| [Four objects](https://github.com/howtrue317/regrip-lab/commit/b65bca8) | [Initial 12](../../results/target/four/pilot.json) · [Expanded 27](../../results/target/four/frozen.json) | [Transfer](../../results/target/four/test.json) |
| [Retrieval revision](https://github.com/howtrue317/regrip-lab/commit/8cfa7b1) | [Trigger selection](../../results/target/bop/revisit.json) | [HB](../../results/target/bop/transfer.json) |
| [Full-frame pointing](https://github.com/howtrue317/regrip-lab/commit/946270e) | [LM-O selection](../../results/target/point/frozen.json) | [RGB results](../../results/target/point) |
| [Confidence revision](https://github.com/howtrue317/regrip-lab/commit/dda9c35) | [Thresholds and calibration](../../results/target/point/confidence.json) | [T-LESS](../../results/target/point/tless.json) |

[Complete decision log](LOG.md) · [Earlier v0.2 experiments](../research/README.md) · [Single-object benchmark](../REPRODUCE.md)
