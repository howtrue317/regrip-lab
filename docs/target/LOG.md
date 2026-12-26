# Targeted recovery · experiment ledger

## 00 · Baseline and design

* Base `3c6a973`. Re-ran `python -m regrip verify` and `python -m pytest -q` with off-screen rendering enabled. The archived results matched and 55 tests passed.
* [Prospective plan](PLAN.md). The [source list](../../src/regrip/target/bop.json) pins file size, revision and SHA-256. No raw external image or model weights will be redistributed.
* All changes are on a descendant branch. Original results stay under the original protocol.
## 01 · HOPE source check, before encoding or scoring

The four downloads matched the upstream hashes. The RealSense **test** archive contains 40 `scene_camera.json` files and no `scene_gt.json` or `scene_gt_info.json`. Its identities are unavailable. Do not score it. Amend only this cohort of the plan to a **leave-one-scene-out validation diagnostic** on the 10 labeled HOPE RealSense validation scenes. In each fold choose one reference per ID using the same rule but exclusively from the other nine scenes. A frame never serves as a reference in its own fold. Folds share reference data and cannot be treated as independent held-out scenes. Report coverage of IDs without references. Keep the unused archive entry for the audit trail and skip it for reproduction.
