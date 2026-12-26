# Targeted recovery · experiment ledger

## 00 · Baseline and design

* Base `3c6a973`. Re-ran `python -m regrip verify` and `python -m pytest -q` with off-screen rendering enabled. The archived results matched and 55 tests passed.
* [Prospective plan](PLAN.md). The [source list](../../src/regrip/target/bop.json) pins file size, revision and SHA-256. No raw external image or model weights will be redistributed.
* All changes are on a descendant branch. Original results stay under the original protocol.

## 01 · HOPE source check, before encoding or scoring

The four downloads matched the upstream hashes. The RealSense **test** archive contains 40 `scene_camera.json` files and no `scene_gt.json` or `scene_gt_info.json`. Its identities are unavailable. Do not score it. Amend only this cohort of the plan to a **leave-one-scene-out validation diagnostic** on the 10 labeled HOPE RealSense validation scenes. In each fold choose one reference per ID using the same rule but exclusively from the other nine scenes. A frame never serves as a reference in its own fold. Folds share reference data and cannot be treated as independent held-out scenes. Report coverage of IDs without references. Keep the unused archive entry for the audit trail and skip it for reproduction.

## 02 · Encoder integrity and LM-O development

* A strict pixel-count check stopped preprocessing. Comparing all 6,562 annotated regions showed a 1–2 px disagreement on 13/1,517 LM-O, 84/4,125 YCB-Video and 48/920 HOPE rows. Zero threshold crossings. Use the mask count, assert difference ≤2 and identical inclusion at 100 px. This leaves 1,498 + 4,125 + 920 proposals.
* [LM-O](../../results/target/bop/lmo.json) is one scene. A visible-region OpenCV HSV histogram retrieved 577/661 targets, against 562 for DINOv2 CLS. The 60% CLS + 25% mean focused patch + 15% histogram candidate retrieved 601. The histogram contribution helps this pilot. All descriptors, including context-retaining box controls, are logged.
* Choose among 3 descriptors × 2 replacement rules × 7 confidence cutoffs using (correct − 0.04 × extra reads)/queries. The cost is a design preference. [Freeze](../../results/target/bop/frozen.json) the ensemble. If the first top-two gap is below 0.05, pay for frame two. Switch only on greater top affinity. This rescued 25 and lost 4 on 92 requests (622/661). Always checking scored 625, with 12 losses. These are policy costs on a pre-encoded cache.

## 03 · Simulator smoke and capture

* For 24 unused smoke layouts, post-probe center coordinates gave 72/72 clean placements. All three bodies have 2 kg simulator mass. The translucent-state switch changes the opacity of a non-contact visual screen. Camera 1 in development had zero visible target pixels on 28/960 queries, versus 0 with an opposite view. This justifies testing a visibility-dependent fallback.
* Train on 2,400 layouts from 8010000 and select on 320 from 8020000. Four camera poses per layout. Hold out 8030000–8031199. The initial probe deliberately combines a shallow approach and a missed close at the center shared by all three instructions. No pre-grasped object in this primary task.

## 04 · Locked external check and counterexample

* First freeze commit `1136e27`. [YCB-Video](../../results/target/bop/ycbv.json) 1,716 → 1,715/1,760, 57 requests, 3 gains and 4 regressions. Requesting every second frame reached 1,724. In sequence 49, nine recoverable target-9 errors had first margins 0.054–0.097, above the trigger. Their absolute similarities were 0.527–0.557. All four new errors had second-vs-first score gains below 0.017.
* [HOPE validation](../../results/target/bop/hope_val.json) 194 → 209/310, 136 extra frames, 18 rescues and 3 regressions. The second sample changes lighting, so this score cannot establish a benefit from moving a camera.
* **Follow-up hypothesis**. A high margin with low absolute similarity should trigger a read too. A small second-frame improvement may be noise. Test a score floor and replacement margin on the now-inspected cohorts. Treat all three as development in round 2. Evaluate the locked choice independently on the 3-scene PrimeSense validation split of HomebrewedDB. Use 100 equally spaced frames per scene, reserve the first 10 for references, then form 45 pairs from the remaining 90. Same minimum proposal area, query construction and metric. No tuning on this fourth collection.

## 05 · Transfer freeze and source extension

* Adding HomebrewedDB (HB) to the loader changes three source hashes. [pilot.json](../../results/target/bop/pilot.json) preserves the first lock byte-for-byte. Recomputed all three pre-existing CSVs and reports. They match the versions in `6492aa4` byte-for-byte. [frozen.json](../../results/target/bop/frozen.json) differs only in those three source hashes.
* The earlier estimate of three HB sequences was incorrect. The archive directory already shows more than three. Include **all** labeled sequences, up to 100 evenly spaced frames in each. If fewer than 100 exist, keep them all. All other criteria stand. These are sequences, not necessarily independent arrangements.
* Among 49 alternatives, maximize equally weighted mean utility across the three inspected datasets. [Second freeze](../../results/target/bop/revisit.json) adds a 0.55 absolute-similarity trigger. No replacement margin wins. Development replays score 627/661 LM-O, 1,722/1,760 YCB-V and 212/310 HOPE. Additional read counts rise to 177, 79 and 149. These are not new independent confirmations.

## 06 · First closed-loop pilot

* [12,625-parameter target model](../../examples/target/grounder.json). Each training pass sees every prompt once with a sampled camera, 7,200 observations per epoch × 14 epochs. Learn visible target, neighbor and background. Pixel IDs provide training labels. A normalized RGB rule supplies the prompt-aware control.
* [Development physics log](../../results/target/pilot.csv) and [per-query projection audit](../../results/target/localization.csv). One layout with three different requests is a group. v0.2 ignores the prompt (32/960 clean), color gets 803, prompted CNN 886, and privileged visible-mask input 900. All four keep the original residual. Camera 1 has 28 entirely hidden targets. A support rule below 80 pixels asks 206 times and reaches 946, always choosing the larger of front/back reaches 954. Giving the controller the actual target center yields 960.
* **Two reasons to extend the controls.** Median error with a perfect visible mask is 11.67 mm and with a predicted mask 11.74 mm. Removing or refitting the old residual deserves a separate test. Also, a fixed side-only camera already gets 959. Access to a side view is a genuine confound. Compare with a fixed alternative and a matched-cost random selector. Add a separate changing-obstruction task, keeping the original primary partition and disclosed first pilot unchanged.

## 07 · Independent transfer to HB

* Frozen at `8cfa7b1`. 13 labeled sequences × 340 frames. Subsampled 100 from each as planned, producing 6,769 candidates. The resulting 585 frame pairs yield 3,054 requests. The requested category is missing in 25 second frames. We keep those cases.
* [R1 replay](../../results/target/bop/hb.json) and [R2 transfer](../../results/target/bop/transfer.json). The masked ensemble gets 2,865 on one frame. The margin trigger gets 2,903 with 214 reads. The new rule gets 2,911 with 502 reads (14 gains, 6 regressions against R1). Always inspecting gets 2,945 with 3,054 reads.
* The extension improves plain accuracy but **loses on the declared utility**. Additional net wins 8, charged reads 288 × 0.04 = 11.52. Prefer the original margin rule at this cost. This is a proposal-ranking experiment with privileged segmentation, separate from the manipulation policy.

## 08 · Reprojection and routing design, before selection

* Calibrate on 28,744 training query-views with ≥7 predicted pixels. Fit a 3,092-parameter network predicting bounded XY corrections and Laplace scales. Use the norm of those scales as an uncertainty score. On development its front-view median center error falls to 1.01 mm but the 95th percentile reaches 62.58 mm, versus 2.29 and 45.28 mm for geometry alone. Compare a guarded version that keeps the raw center above uncertainty 3.
* Select the single-view controller by clean placements, breaking ties on average capped center error. Keep this controller fixed across view comparisons. Compare a pixel threshold, uncertainty routing, unconditional retrieval, fixed single cameras and a uniform subset of the same size. Choose the active rule by clean placements − 0.04 × extra reads. Treat the cost as a design preference. Report both endpoints and disagreements.

## 09 · Primary policy freeze

* [Development branches](../../results/target/dev_branches.csv) give 885/960 on the uncorrected front projection, 866 with a refit, 884 with the guarded refit. The model improves precision for many easy cases but hurts tail placements. Use the **raw geometric action**. Retain its learned uncertainty only for view selection. Two fixed side sensors alone yield 960 and 959.
* [Locked grid](../../results/target/frozen.json). The 108 policies have four second-camera choices and 27 triggers. The best four tie. Take the first predefined camera (180°). Request below 55 visible target pixels. Retain the lower uncertainty, ties to the first. The result on development is 954/960 with 147 extra reads vs 892 at the same randomized budget. The uncertainty-only trigger scores 959 on 312 reads. Both rules and the always-read control go to the same test set. Define sensor utility as one success minus 0.04 per request, for selection only.
* [Live interface](../../src/regrip/target/policy.py) uses a callback. Offline evaluation computes every branch for comparison and reuses outcomes only for identical actions within one physical fork. `*_views.csv` includes GT pixel counts for diagnostics. Selectors receive a restricted `Cue` with estimated support, predicted uncertainty and candidate actions. Uniform controls use a fixed permutation of indices (seed 349781) and the total active budget, no outcomes.
* Headline comparison is active vs the same front model on 1,200 fresh layouts. Primary score is clean placement. Compare side-only cameras openly. The motion horizon remains fixed. No camera latency or calibration measurement is inferred from the read counts.

## 10 · Ordered-pick development and freeze

* [Task design](CHAIN.md) committed at `ce82900`. The optical baffle now rotates among four sides. An initial 24-mission smoke run checked identical forks and the 212-step horizon. Front 20, side 21, active 23, risk 23, always 23, escalation 24 complete. The [development table](../../results/target/chain/dev.json) uses 120 additional missions.
* The support gate reaches 119/120 with 31 extra reads. The risk gate and an always-read pair both reach 120 with 58 and 240. If both estimates exceed risk 3, escalation reads the side toward the estimated X coordinate and compares uncertainty again. It reaches 120 with 70. Keep the support policy at the stated cost. Its utility edge over risk is only 0.08 (117.76 vs 117.68). Report every method. [Locked policy](../../results/target/chain/frozen.json).
* Stage 2 continues after the first retreat even if stage 1 missed. No object's state is teleported. The marker changes destination and the arm executes the same open probe. Final goal and neighbor tests are evaluator-only.

## 11 · Primary test after `5c5740b`

* [3,600 requests](../../results/target/test.csv) on 1,200 unseen layouts, [39,600 scored alternatives](../../results/target/test_branches.csv) including the privileged center and all projection controls. The swatch rule plus raw projection scores 3,165 clean placements, with 41 wrong lifts and 133 disturbances. Prompt-conditioned segmentation plus the same projection reaches 3,384, with 1 wrong lift and 48 disturbances.
* Selective reads get 3,571/3,600 (99.19%) at 497 extra frames. Paired difference +5.19 pp (95% layout bootstrap +4.50 to +5.94), 191 rescues, 4 losses. Equal-budget random gets 3,415. Always inspecting the opposite camera gets 3,578 on 3,600 reads. One static −90° camera gets **3,600** on this geometry. The direction of the visual screen was fixed in this test. An unobstructed mounting location is the first intervention to try where available.
* 1,171/1,200 layouts succeed for all three instructions. Of the 29 remaining misses, 22 arise among the close-color pairs with a screen. Each regression (`8030653/0`, `8030807/2`, `8030841/1`, `8030927/2`) has <35 predicted target pixels in **both** acquired views. They miss the 24 mm threshold by 0.22–2.68 mm. Do not retrofit a new threshold to this partition.

## 12 · Held-out, ordered two-pick results after `43dcaf0`

* [All six methods](../../results/target/chain/test.json) and [2,880 mission rollouts](../../results/target/chain/test.csv). Fixed front 416/480, fixed −90° 421/480, support gate **473/480** with 170 extra frames over 960 pickups. Paired difference vs front +11.88 pp (95% interval +9.38 to +14.58), 57 rescues, zero losses.
* With the baffle in front, the fixed side view gets 120/120, but with the baffle directly on its side it gets 61/120. This changes the recommendation for installations with changing obstructions.
* Risk-driven escalation up to three views gets **479/480** with 330 extra frames. This was a prespecified alternative. It gains 64 and loses one vs the front, and costs 160 more reads than the locked default. Keep the default and the alternative visible. No real motion costs were measured.

## 13 · Remove the oracle proposals

The BOP pilot isolated retrieval using annotated candidate masks. Add a **pointing** task. Give only one fully annotated reference example (RGB plus binary mask) and the entire new RGB image. Predict a location on a 32 × 24 grid. A hit requires the predicted pixel inside the requested visible region. No ground-truth proposal, box, size or ID reaches the query matcher. Report the copied reference point as a spatial baseline. Use LM-O for selecting a descriptor and sensing rule. Keep the same YCB-V frames and HOPE folds for diagnostic comparisons. For HB, select 60 evenly spaced images per sequence from the 240 frames **not** used in the earlier 100-frame subsets. Assign 10 reference frames and 25 disjoint pairs. This holds out frames, not entire environments. Freeze before scoring. All external input images and patch tokens stay local.

## 14 · First point-localization pilot

* The HB calibration JSON contains 1,000 entries per video but only 340 RGB files exist. Enumerate actual RGB paths. The 780 selected paths share zero frames with the earlier HB subset. Encode full 448 × 336 frames with frozen DINOv2-S/14. Only the annotated reference mask determines positive tokens.
* LM-O first development pass, 661 point requests. Copying the reference centroid gets 17, HSV backprojection 174, mean DINOv2 prototype 324, background-subtracted prototype 336 and score fusion 408. With the fused map, a 0.075 top-vs-distant-peak gap requests 514 frames for 500 hits (+110/−18). Always reading both yields 502. This exposes the gap between localization and selecting a perfect proposal.
* One more development change before freezing. Test explicit **local background rejection**, matching each query patch against positive and negative tokens, with and without color evidence. Keep this first pass in Git.

## 15 · Dense pointing refinement and freeze

First results are preserved at `22cbf0d`. Replace global background subtraction with a per-patch comparison against reference target tokens, 64 difficult negatives and up to 64 uniformly spaced negatives from the same reference frame. The resulting local contrast score hits 417/661 LM-O requests. Combine local score, prototype contrast and HSV in a 45/40/15 mixture. This gets **473** on one frame and **541** with 401 extra frames. The earlier pilot got 500 at 514 reads. Freeze a 0.05 gap from the strongest peak outside a 2-patch radius. When queried, prefer the stronger peak. These are observed gains on one development sequence.

## 16 · Full-frame transfer after `946270e`

* [HB](../../results/target/point/hb.json). 1,693 queries. Copy reference 259, HSV 211, DINOv2 prototype 1,207, pure local rejection 1,351, frozen hybrid 1,330. The hybrid improves to 1,432 after 1,172 extra frames, including 139 rescues and 37 regressions. Always checking scores 1,440. Report the stronger local-only control even though it did not win on LM-O.
* [YCB-V](../../results/target/point/ycbv.json) 1,713 → 1,706/1,760 with 1,674 reads. [HOPE validation](../../results/target/point/hope_val.json) 132 → 126/310 with 283 reads. The absolute peak and gap are poorly calibrated across scene types and lighting. Automatic second reads do not generalize uniformly. Do not deploy this threshold as a real grasp policy.
* The 4,424 requests consist of 661 development, 1,760 YCB-V, 310 HOPE and 1,693 HB. These counts cannot be added to proposal retrieval or simulation as independent trials.

## 17 · Playback audit

* Run the live callback once per held-out instruction. All 3,600 actions and 497 requests match the comparison log. 496 second frames replace the first estimate. [Camera receipts](../media/targets/atlas.json).
* Re-simulate every front and active trajectory. Reuse identical predictions for the same instruction only. 4,096 records × 106 control steps each. The score is checked **before** half-millimeter display quantization. [Trace metadata](../../results/target/walk.json). The full numeric traces for the five featured videos use native precision.
* Cases were chosen for illustration after scoring. The paired overview makes the optical baffle translucent for the spectator only. Policy sensor inputs retain the original occlusion. Both branches in a video start with the same physical probe.

## 18 · Four-object pilot

* First 12 smoke layouts were reachable (48/48 with true centers). On the 144 new [development layouts](../../results/target/four/dev.csv) the same diagnostic reaches 576/576. The 55-pixel rule scores 565/576 with 121 additional views. Its score net of read cost wins the first 12-way grid. Simply adding a third view to that support trigger still yields 565 with 26 more calls.
* Review the eleven development failures before any four-object holdout. Eight failures never requested a second frame. Seven of those eight estimates had uncertainty >10 despite 55 or more predicted pixels. Three failures had both opposing views weak. Amend the candidate list on development only to test a higher uncertainty threshold alongside support. Also compare switching to the far side when the paired observations both remain weak. Preserve the first grid as `pilot.json`.

## 19 · Four-object transfer freeze

Retain the first 12 development alternatives exactly. [Expanded grid](../../results/target/four/frozen.json) adds 15 combinations using support <55 or uncertainty above one of 6/10/15/25/40. Selection favors 40, opposite first, then the side away from the lower-uncertainty estimate if both observations are still weak. A tie on horizontal position deterministically takes −90° as that third view. Development result 573/576 at 209 extra reads including 41 third calls. The old rule gets 565/576 at 121 reads. The extra calls add value on development, which calls for separate verification. Leave the original three-object rule and weights untouched.

## 20 · Four-object transfer after `b65bca8`

* [600 new layouts](../../results/target/four/test.json), each restored for four instructions. The original two-view rule completes 2,320/2,400 with 483 extra reads. The revised rule completes **2,385/2,400** with 873 extra reads. Paired improvement +2.71 pp, 95% stratified layout bootstrap [+2.13, +3.33]. It gains 65, breaks 0 previously clean requests and improves perfect layouts from 522 to 585. Different target sizes, object count and two simultaneous baffles all change together.
* The new rule requests a second view 667 times and a third view 206 times. In 20 rescues it newly requests only the opposite view, in 43 it extends a previous two-view observation, and in two it adds both observations. The 15 residual failures are 10 placement misses, 3 failed lifts, 1 wrong lift and 1 neighbor disturbance. Four failures never requested another frame. Five remained after two views, six after three. The original policy disturbed neighbors on 22 attempts, the new policy on 2 (including a wrong lift).
* Always querying the other three cameras gives 2,399/2,400 on 7,200 extra reads. The new policy saves 87.88% of those extra reads but gives up 14 net placements. The full sweep fixes all 15 remaining errors and introduces one new failure. True centers give 2,400/2,400. No threshold was adjusted on these holdout rows. [All action scores](../../results/target/four/test.csv) · [Acquisition paths](../../results/target/four/test_decisions.csv).

## 21 · Confidence calibration before scoring T-LESS

* [Fifth-dataset protocol](TRANSFER.md) committed at `77e98e9`. The new archive has 20 annotated sequences and 1,000 RGB frames. Verify the pinned 825,276,992-byte archive and cache full-frame patch tokens locally. No T-LESS query or label was used for selection.
* Fit two ridge logistic models on the other three collections in turn, using both peak scores, log-transformed gaps and seven within-frame agreement features. No true area, class, sequence or second-frame evidence enters a first-frame prediction. Each collection gets equal total weight. Model fitting uses both views from the training folds. Future responses are hidden until a read is requested. The threshold search uses all four development folds.
* [Cross-fitted predictions](../../results/target/point/cross.csv) and [165 selections, coefficients and bins](../../results/target/point/confidence.json). Keep hybrid predictions and acquire below estimated hit probability 0.50. Replace only if the estimated probability rises by >0.10. Mean development utility 0.75333 vs 0.72507 for the same matcher with no additional reads. The runner-up is within 0.00002. Treat these specific thresholds cautiously.
* Original rule → revised rule on **development**, shown as hits / extra reads. LM-O 541/401 → 538/264. YCB-V 1706/1674 → 1714/11. HOPE 126/283 → 131/56. HB 1432/1172 → 1413/348. One-frame HOPE still scores 132. Calibration error on HOPE is 0.234 with ten bins. Refit on the four inspected datasets and hold all parameters fixed for T-LESS.

## 22 · Industrial-object transfer after `dda9c35`

* [T-LESS](../../results/target/point/tless.json), 2,018 category requests from 20 sequences. Every first-frame request has a reference. 17 second frames lack an eligible target. Retain them. The copied reference point hits 400, HSV 39, DINOv2 prototype 1,305, local-negative matching 1,443 and the single-frame hybrid 1,507.
* Against the original gap rule the confidence gate reduces extra reads from 1,722 to 437 (−74.62%) and changes 1,519 hits to 1,520. There are 38 gains and 37 losses. Paired 95% interval across sequences −1.15 to +1.26 pp. The measured saving is large. Accuracy superiority and equivalence are both unproven.
* Against one frame, 41 gains and 28 losses (+0.64 pp, 95% interval −0.40 to +1.70). At the design charge of 0.04 per read the net score is 1,502.52 vs 1,507 for one frame. The break-even charge here would be 13 / 437 ≈ 0.030. Prefer a single view at the declared cost on this dataset. A random subset at identical read count gets 1,511. Always inspecting with the new switching rule gets 1,515. Brier 0.148 and ten-bin calibration error 0.063 on the first frame.
* [Per-frame results](../../results/target/point/tless.csv) · [decisions](../../results/target/point/tless_decisions.csv). All 2,018 callback results matched their vectorized evaluation. Total full-frame pointing queries across the two rounds are 6,442, including development. The four training collections overlap the first evaluation round.

## 23 · Live replay audit and CPU timing plan

* Replay all four-object holdout branches of the original and revised policy, using a callback that only provides frames already requested. All 4,800 actions, sensor paths and physical scores match the [logs](../media/targets/four-atlas.json). Add a sixth video showing a high-support, high-uncertainty failure on `8080150/1`. This case was chosen after scoring.
* Measure batch-one policy latency on in-memory RGB, excluding data load, rendering, physical motion and device acquisition. Use a single PyTorch intra-op thread and a warm-up of 48 calls per mode. Randomize the order of all 3,600 held-out commands three times and interleave the three modes within each request using all six orders equally often. Time only `TargetPolicy.decide`, including a requested callback. Check actions, costs and order separately. Preserve all calls and report mean, median and tail time. Treat this as one machine observation, independent of the 0.04 decision utility.

## 24 · CPU measurements after `e29e34c`

[All 32,400 calls](../../results/target/timing/calls.csv) passed the action and view checks. [Machine summary and separate passes](../../results/target/timing/report.json). Apple M5, single PyTorch intra-op thread, preloaded images. Front only, selective, always paired mean latencies 1.117 / 1.271 / 2.241 ms. Selective reduces mean decision time by 43.29% relative to always acquiring both, median 1.095 ms and p95 2.200 ms. The decision still occasionally pays the second-view cost. There were 1,491 additional reads across the three selective passes. These times exclude exposure, transport, motor commands and simulation. The second observation has zero physical acquisition delay in this setup.

## 25 · Where did the four-object improvement come from?

* [Analysis design](BUDGET.md) recorded at `f0d217f` after the holdout results were known. Change one part of the acquisition algorithm at a time and replay completed actions. This analysis reuses the evaluation set. It does not confirm a new policy on a fresh sample.
* The original gate gets 2,320 clean placements on 483 extra reads. Adding uncertainty to its trigger but limiting it to two cameras gives 2,330 on 667. Allowing an extra far-side camera with the original area trigger gives 2,355 on 611. At identical cost of 873 reads, the joint trigger with near-side escalation reaches 2,376 while the locked far-side rule reaches 2,385. Contributions depend on the order of changes.
* [Exact expected scores and observed distributions](../../results/target/budget.json) · [4,000 allocations per control](../../results/target/budget.csv). Every four-object comparator receives 667 second and 206 third reads. Uniform scheduling expects 2,176.50 successes. Preserve every original second read and randomly assign only the remaining budget for 2,335.96. Preserve the revised set of second reads and randomize only which receive a third for 2,348.53. The latter's simulated mean was 2,348.54, central 95% range 2,342–2,355, maximum 2,362. The full revision completes 2,385.
* The primary three-object equal-budget random allocation expects 3,410.78/3,600 vs 3,571 achieved. T-LESS random selection expects 1,508.73 vs 1,520 achieved. In 17 of the 4,000 T-LESS assignments, the score matches or exceeds 1,520. These are distributions conditional on the existing images and assignments, distinct from bootstrap intervals across layouts or sequences.

## 26 · Same-host release reproduction

* Export `f8fa943` into separate fresh directories. Rebuild the 14-epoch grounder from the published training observations, recompute all split features, and retrain the 55-epoch projection model. Both weight files, both model histories and all six feature files match byte for byte. This check holds the training images and software versions fixed.
* Execute the original pilot, development and held-out action banks and their selection reports from the released synthetic observations. Render all ordered and four-object tasks again, including development. A directory comparison initially identified only the two later same-budget outputs, which did not yet exist at the export commit. Recompute those from `4e89733` against the new simulation rows. All comparison files then match.
* Rebuild the proposal retrieval and dense pointing requests, refit cross-dataset confidence and rerun T-LESS from the verified local feature banks and source images. This checks scoring and calibration without downloading or re-encoding the vision backbone. The [65-file SHA-256 manifest](../../results/target/reproduction.json) excludes earlier superseded pilot snapshots, timings and videos.
* Export `c53dffe`, build and install a wheel in isolation from the source folder, and compare 91 Python, JSON and HTML files. Exercise the CLI examples, CPU verification, forecasting, planning, curation and evaluation. 79 tests pass with rendering enabled, 73 pass when excluding the six rendering tests. All six videos play in Chrome. The [browser test](../../scripts/check_targets.cjs) exercises filters, step controls, links, three per-example JSON downloads, cost settings and tile indexing at five widths from 320 to 1,400 pixels.
