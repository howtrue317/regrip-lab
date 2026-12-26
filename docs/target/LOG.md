# Targeted recovery · experiment ledger

## 00 · Baseline and design

* Base `3c6a973`. Re-ran `python -m regrip verify` and `python -m pytest -q` with off-screen rendering enabled. The archived results matched and 55 tests passed.
* [Prospective plan](PLAN.md). The [source list](../../src/regrip/target/bop.json) pins file size, revision and SHA-256. No raw external image or model weights will be redistributed.
* All changes are on a descendant branch. Original results stay under the original protocol.
