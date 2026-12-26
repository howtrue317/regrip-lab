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
