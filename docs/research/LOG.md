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

## 02 · Development after the error analysis

**UR10.** Finger motion alone lifted validation balanced accuracy to 70.60% and AUROC to 0.7510. Adding tracking error to the jaw baseline reached only 68.13%, with 103 false alarms. Using all summary statistics and arm motion reached 70.19%. We tried six four-tick finger increments to see whether a simpler time series would suffice. This selected the window head at **71.02%**, with 23/28 failures detected but 73 false positives. Its weaker AUROC of 0.6648 is a warning. We are keeping the declared selection criterion, including the tradeoff.

**UR5.** Replacing final states by signed changes across three views raised validation balanced accuracy to 73.33% and AUROC to 0.7133. Pooling the most changed local patches alone reached 66.67%. Normalizing each camera's change vector to unit length before concatenation removes motion magnitude as a camera weight. This reached **76.67%** and AUROC 0.7844. We also tried averaging the changes (73.33%). The 400 training rows reduce to 381 distinct ordered six-image bundles. Eight bundles have conflicting rewards. One of 28 distinct validation bundles also has conflicting rewards. No training frame was reused in validation. An image-only verification model cannot distinguish instructions that imply different outcomes for the same pixels.

**Freeze.** The code selects window and change_unit by the criterion in DESIGN.md. Hereafter the comparison on the two external holdouts is for reporting only. Every candidate's threshold is selected on validation, including both baselines. Exact row-level predictions stay in a local evidence folder. Publish summary statistics and digests only.

## 03 · External holdouts after lock 48ceb3f

The UR10 window model scored 64.41% balanced accuracy versus 53.23% for the instantaneous reading (paired difference +11.19 points, episode bootstrap interval +6.97 to +15.53). This number mixes 1/284 failures in the recovery collection and 304/399 failures in the later block. In the latter, the model raised 86 false alarms among 95 successful trials, scored 47.83% balanced accuracy and had AUROC 0.4584. In the recovery collection 276/284 episodes ended with the intervention flag set. The flag and phases were examined only after scoring. The recovery cohort has one failure and its balanced accuracy and interval are particularly unreliable. Treat the pooled gain as confounded by collection regime.

The UR5 change model scored 51.70% versus 57.24% on the 140 official test rows. Difference −5.53 points, cluster interval −12.67 to +1.04. Of 510 unique decoded frames, 36 also occurred in development. The strict 102-row subset yielded 56.54% versus 58.81%. Ten of the 118 distinct test bundles had conflicting labels. Neither the end-view concatenation on UR5 nor the settling rule on UR10, which look better in hindsight, can be promoted by reading test scores.

**Decision.** Keep both as offline diagnostics. Neither is attached to the Fetch controller. Test a separate hypothesis with controlled physics. Restrict the image model to a localizable quantity, the visible target mask. Check whether finger evidence can improve the hold decision when object sizes change. Preserve the old baseline and count newly introduced errors. These tests do not transfer any UR10 coefficients or UR5 labels into MuJoCo.

## 04 · Fetch pilot, before the holdouts

Gymnasium-Robotics resets the mocap weld in the initial model. Simply recompiling a resized box lost this adjustment and displaced the arm. We restored the weld before collecting data. A nominal probe now lifts all four development widths (22, 36, 50, 62 mm). The original 50 mm cell follows its unmodified path. Width is the full extent along the closing direction. Body mass, X/Z extent and the reward test are fixed.

The old pixel predicate found zero pixels in all 384 repainted renders. Conversely, an actual grip on a 22 mm block did not clear the original 26 mm lower bound. We trained a 6,041-parameter foreground model from scratch on 1,536 regular training scenes with two paints each, then evaluated the **same** 384 new shifted states under two appearances. The renderer ID mask is supervision and a retrospective diagnostic only. The same numeric v1 residual and servo serve every method. The relaxed gate lowers the gap floor to 8 mm. The settled version also demands five closing commands and less than 2 mm variation in the last five readings.

| Development policy | Warm | Repaint |
|---|---:|---:|
| Original red + original gate | 360 | 75 |
| Red + settled | 376 | 91 |
| RGB histogram + settled | 159 | 136 |
| CNN at 0.5 + original gate | 339 | 335 |
| CNN at 0.5 + relaxed instantaneous | 352 | 348 |
| CNN at 0.5 + settled | 352 | 348 |

[Summary](../../results/variation/pilot/dev.json) · [Rows](../../results/variation/pilot/dev.csv) · [Training curve](../../examples/variation/pilot/visible.json)

Predicted masks picked up the white fingertip boundary in novel camera views. In warm seed 322009 the object is completely hidden, yet the CNN predicted 43 pixels. On repaint 322038 it covered 85 true pixels and included 82 false ones. The network lost 30 previous warm successes. The temporal check and the simple relaxed gap produced exactly the same scores. We will rerender the same training states under more varied camera angles, test a higher pixel threshold and keep the red expert when it has enough support. Prefer the simpler instantaneous gate on ties. No new evaluation outcome has been inspected.

## 05 · Replace the camera distribution, then compare the rules

We re-rendered the exact training cases at uniform yaw offsets ±18° and pitch offsets ±12°. All 1,536 traces, paints, and widths match the original training partition. Same initialization, optimizer, loss and epoch count. Both runs use exactly 3,072 views. No new labels or validation images were added to the training set.

| Development policy, relaxed gate | Warm | Repaint |
|---|---:|---:|
| RGB table | 362 | 287 |
| CNN at 0.50 | **382** | **372** |
| CNN at 0.80 | 382 | 368 |
| CNN at 0.90 | 382 | 360 |
| Red if ≥7 pixels, otherwise CNN at 0.50 | 380 | 372 |
| Same hybrid at 0.80 | 380 | 368 |
| Same hybrid at 0.90 | 380 | 360 |

[Summary](../../results/variation/matrix/dev.json) · [Rows](../../results/variation/matrix/dev.csv) · [Training curve](../../examples/variation/mount/visible.json)

The CNN at 0.50 with wider camera training gained 30 warm and 24 repaint successes over the same recipe with regular cameras. Eleven of its twelve repaint misses involved teal, close to the goal indicator color. Seven had no effective close command. Every miss used the unsupported-mask fallback (0,+80) mm. There are also 26 successful uses of this fallback on Y offsets across the two views. We will compare a conditional in-place retry when the camera has <7 pixels and the measured fingers stayed open under an open command. The other fallback stays fixed. We also test whether varying the training goal paint helps separate the two similar colors without losing placement precision.

**Reproduction check.** After adding atomic feature caches, both field studies reproduced the original development and holdout files byte for byte from the verified sources. No thresholds changed.

## 06 · Close the development loop and freeze

The [wide-camera model](../../results/variation/trial-mount/dev.json) with conditional retry reached **382/384 warm and 379/384 repaint**. Using the relaxed gate and unconditional (+0,+80) mm fallback gave 382 and 372. The last-five-reading settling test added no placements over the instantaneous 8–74 mm check. The [randomized goal paint](../../results/variation/trial-pad/dev.json) changed 645 of 1,536 warm training images, leaving gripper traces and ID masks identical. It lowered development results to 364 and 361, including 57/64 teal placements versus 60/64. We kept the wide-camera weights. We implemented the choice as the larger minimum success count, then total, with simpler training on ties. This is a development decision made with those scores visible.

**Locked test plan.** Use [frozen.json](../../results/variation/frozen.json) with the original residual. The declared intervention is `recovery` with the single 8–74 mm check (upper bound excluded), foreground probability ≥0.5 and a conditional in-place retry if the mask contains fewer than seven pixels, the last five commands were open and the measured last gap was at least 74 mm. Keep the original unsupported-mask fallback in all other cases. The RGB table is trained from the same images and has the same gate and retry rule. All methods use one probe and at most one retry.

- Primary stress comparison, 1,200 fresh shifted states with 18/38/50/64 mm widths. Compare `recovery` to `legacy` and `table` on six non-warm repaints. Report the original warm views separately and give every side effect in paired counts. The paints are intentionally outside the old color rule. Gains here are specific to this stress design.
- Two 600-case warm controls with the stock 50 mm block and fresh regular and shifted poses. Allow at most a 1 percentage point loss in observed success on each versus legacy before recommending the new option on these tasks. This guard is descriptive.
- Challenge, 600 shifted states with widths 24/42/56/66 mm, randomized goal marker hue and the probe deliberately commanded open in *every* pose stratum. Score both warm and random continuous HSV. This breaks the correlation between an open command and a well-centered first proposal. Inspect `recovery` versus `gap` for adverse effects of the conditional retry. Keep the challenge separate from the primary comparison.
- Hold test outcomes for reporting only. Use 4,000 paired scene bootstrap draws within width × pose strata. Never count two renders as independent physics trials. Publish all eight variants and both successful and failed examples. The endpoints are placement success and the number of retries. Pixel IoU is descriptive.

## 07 · Holdouts after lock 6962946

| Split · appearance | Old | Table with new signals | CNN and gap | Frozen recovery |
|---|---:|---:|---:|---:|
| [Regular](../../results/variation/regular.json) · warm | 580 | 579 | 579 | 579 / 600 |
| [Shifted](../../results/variation/shifted.json) · warm | 595 | 588 | 599 | 599 / 600 |
| [Stress](../../results/variation/stress.json) · warm | 1,132 | 1,157 | 1,180 | 1,180 / 1,200 |
| Stress · six repaints | 236 | 967 | 1,140 | 1,158 / 1,200 |
| [Compound](../../results/variation/compound.json) · warm | 528 | 417 | 432 | 418 / 600 |
| Compound · random HSV | 90 | 411 | 414 | 411 / 600 |

One method decision for each of 4,800 views × 8 policies. Exactly equal actions from a single checkpoint share a continuation. 12,704 distinct continuations. The primary repaints gained 924 and lost 2 versus the red rule. The stronger table control gives a more useful comparison of +15.92 points [13.83, 18.00], 202 wins and 11 losses. Warm variable widths gained 57 and lost 9 against legacy. The v1 red rule remains better at regular seed 46215. A 24.187 mm miss exceeds the 24 mm limit.

**Adverse result.** Although both 50 mm controls stayed within the stated guard, the compound warm challenge lost 18.33 points versus legacy. Switching only the unsupported-mask retry rule also lost 14 placements versus `gap`. In 182 warm failures, the median predicted mask contained 67.5 false positive pixels. At seed 370000 the CNN detects all 63 object pixels and an extra 45. A colored goal marker is often present in these frames. The compound challenge changed both marker and gripper behavior, so it cannot isolate either effect.

**External audit.** [Decomposing the frozen scores](../../results/field/audit.json) shows that 86,127 of 115,290 possible UR10 failure/success pairs cross the two collections. Window AUROC on these cross-collection pairs is 0.7737. Within collections it is only 0.4629. UR5 test inputs include at least ten unavoidable label errors for a deterministic RGB-only predictor on those exact images. This does not set a ceiling for methods that also use task intent.

## 08 · Factorial development and second freeze

We fixed the [follow-up design](FACTORIAL.md) after seeing the previous regression. We excluded the original open-only pose stratum and explicitly crossed command with five pose strata. The 2,400 new training poses contain 1,200 standard and 1,200 open probes. Exactly 1,009 show the marker. For both models, the two views of one training pose share the same object silhouette. The paired loss penalizes disagreement between their object probabilities. The network has 20,930 parameters for two classes or 20,939 for three. We trained for 14 epochs. The semantic head uses an extra goal class only in training and returns a visible-object probability at inference.

[Development scores](../../results/factor/dev.json) · [Rows](../../results/factor/dev.csv) · [New lock](../../results/factor/frozen.json)

| Method | Worst cell (200) | Mean over eight conditions |
|---|---:|---:|
| Original red rule | 34 | 58.06% |
| First frozen CNN and conditional retry | 135 | 83.75% |
| Binary, conditional retry | 188 | 96.13% |
| Semantic, conditional retry | 188 | 96.25% |
| Binary, original unsupported-mask fallback | 196 | 98.25% |
| Semantic, original unsupported-mask fallback | 196 | 98.38% |

Under missed closure and warm paint, altering the goal marker lowered the first model from 186 to 138 placements. Of the 4,098 marker pixels in that condition, it labeled 3,138 as part of the object. The new binary model labeled one. The semantic model labeled two. Both reached 197 placements with either marker. The first-stage conditional retry rule lost placements with both new heads. The locked choice is semantic without that rule. It won by two placements over binary in 1,600 views. The paired training, scene coverage, architecture and labeled marker class changed together versus the first model. Only the same-backbone binary comparison can isolate the benefit of explicit marker supervision.

## 09 · Factorial test after lock a054d2c

The frozen paired CNN placed **4,683/4,800** compared with 3,990/4,800 for the first model. The paired increase of **14.44 percentage points** has a 95% interval of +12.75 to +16.15 across 600 poses. There were 699 changed decisions from miss to success and 6 regressions. Summing over all eight outcomes of each pose yields 195 improved poses, two worse poses and 403 ties. All three counts describe **poses** at that aggregation. The rows are correlated. The same-backbone binary control reached 4,685. The difference of −0.04 points [−0.42, +0.31] does not establish that the explicit third class adds placement performance. Keep the frozen selection.

| Standard 50 mm controls | Red rule | First CNN | Locked paired CNN |
|---|---:|---:|---:|
| [Regular](../../results/factor/regular.json) | 589 | 589 | 588 / 600 |
| [Shifted](../../results/factor/shifted.json) | 595 | 598 | 600 / 600 |

The improvement and both control checks meet the predeclared release rule. Under randomized marker paints, 37,702 of 50,256 visible marker pixels were classified as the object by the first model. The paired binary model classified 661 that way, and the paired semantic model 634. These are pixel counts, not independent trials. With a missed close and random object and goal, placements rose from 398 to 582 out of 600. [Factorial table](../../results/factor/factor.json) · [Row-level corrections](../../results/factor/factor.csv)

**Residual failure.** 97 of the 117 remaining misses were Y-axis offsets. In 96 of the misses the predicted mask covered fewer than seven pixels. On 346 retries triggered with such sparse evidence, the original (+0,+80) fallback still placed 250 blocks. A second view could help, but unconditional replacement could lose some of those placements. We will test this as a separate sensor-budget experiment. The locked single-view results above will remain intact.

## 10 · One optional opposite camera, separate budget

[Protocol adcf656](SECOND_VIEW.md) · [Development](../../results/second/dev.json). The original one-camera model placed 232/240 blocks in this new cohort. Always reading both views for a retry placed 236 with 216 extra reads. The selective policy requested 15 opposite views. Requiring 7, 20 and 40 supporting pixels in the requested image respectively placed 236, 235 and 234. Freeze the 7-pixel rule. This uses camera geometry in a new way. Both views share the same pitch, distance, aim and local calibration. The second camera has a 180° azimuth rotation, so both predicted local XY components change sign. The original control budget stays fixed.

## 11 · Second-view results after lock 355ee5b

[Full comparison](../../results/second/test.json) · [Per-scene reads, switches, failures and distances](../../results/second/test.csv). With 1,200 new probes, the frozen camera rule placed 1,187 blocks (98.92%) versus 1,169 (97.42%) using only the main camera. It queried the opposite sensor 72 times, adopted its correction 68 times, rescued 18 episodes and lost none. The paired gain was +1.50 points [0.83, 2.17]. The unconditional dual-view comparator took 1,080 additional reads for 1,185 placements. The selective policy used 93.33% fewer *additional* reads in this test. This count does not measure total inference cost, elapsed time or energy. No real robot or active camera motion was tested. The two-placement difference between dual and selective sensing is small.

The first camera alone is still useful because it avoids hardware assumptions. The second-camera option is a sensor-budget prototype. All three stages preserve their own frozen test population. No earlier result is re-labeled with a later policy.
