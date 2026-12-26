# Experiment diary · monitoring and recovery

## 00 · Freeze the evaluation design

Base `e8b4059` passed 37 local tests. [Design](DESIGN.md) and [source registry](../../src/regrip/field/sources.json) were committed at `c878a86` before scoring. Raw observations, image filenames, feature banks and foundation weights are local only. Each URL is pinned. All 15 files were verified by size and SHA-256. The UR10 dataset card describes 994 episodes in its composition table. The actual snapshot contains 1,393. Episodes 994–1392 are treated as an additional cohort of unknown composition.

## 01 · First validation pass

| Candidate | Balanced accuracy | AUROC | Failed episodes detected | Successful episodes flagged |
|---|---:|---:|---:|---:|
| UR10 · single reading, quadratic logistic | 69.23% | 0.7045 | 20/28 | 60/182 |
| UR5 · end frame, view 0 | 56.67% | 0.4911 | 9/15 | 7/15 |
| UR5 · end frame, view 1 | 66.67% | 0.6556 | 15/15 | 10/15 |
| UR5 · end frame, view 2 | 63.33% | 0.6600 | 4/15 | 0/15 |
| UR5 · concatenate three end views | 63.33% | 0.6333 | 8/15 | 4/15 |

**Diagnosis.** Among UR10 validation episodes predicted successful, the eight missed failures and the 122 true successes have similar mean finger readings at tick 24 (0.447 vs 0.441 in native units). Mean commanded minus measured position differs (0.031 vs 0.041). The next pass will compare closure dynamics, tracking discrepancy and arm motion, retaining the original cutoff. On UR5, view 1 over-alerted and view 2 missed most failures. The next pass will compare before/after changes and per-view local changes. Only 30 validation labels are available. A winning validation threshold may not travel to new tasks.

**Media audit.** The 2,400 referenced training frames contain 1,827 distinct RGB arrays, and the 180 validation references contain 129. Multiple references often show the same manipulation state. Some archive paths literally reveal failure categories. The vision pipeline reads only ordered RGB frames and strips all paths before fitting.
