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
