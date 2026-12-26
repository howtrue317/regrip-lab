"""Build a training-only quality ledger with reproducible within-scene preferences."""

import csv
import hashlib
import sqlite3
from pathlib import Path

from .data import digest, read_split, write_json
from .protocol import ACTIONS

# Label pairs are emitted only when one option succeeds and the other fails.
# Do not infer a strict ranking between two successful or two failed skills.
SCHEMA = """
CREATE TABLE scene (
  seed INTEGER PRIMARY KEY, stratum TEXT NOT NULL, sensor_id TEXT NOT NULL
);
CREATE TABLE attempt (
  seed INTEGER REFERENCES scene(seed), skill TEXT, ok INTEGER CHECK(ok in (0,1)),
  miss_mm REAL CHECK(miss_mm >= 0), steps INTEGER CHECK(steps > 0), failure TEXT,
  PRIMARY KEY(seed,skill)
);
CREATE VIEW quality AS
  SELECT seed, stratum, sensor_id, sum(ok) AS positives,
         max(CASE WHEN skill='carry' THEN ok END) AS carry_ok,
         count(*) AS trials
  FROM scene JOIN attempt USING(seed)
  GROUP BY seed, stratum, sensor_id;
CREATE VIEW preferences AS
  SELECT a.seed, a.skill AS chosen, b.skill AS rejected, b.failure AS reason
  FROM attempt a JOIN attempt b ON a.seed=b.seed
  WHERE a.ok=1 AND b.ok=0;
"""
COVERAGE = """
SELECT stratum, count(*) AS scenes, count(DISTINCT sensor_id) AS exact_sensor_pairs,
       sum(positives=0) AS unsolved, sum(positives>1) AS multiple_wins,
       sum(carry_ok=0 AND positives>0) AS recoverable,
       sum(positives*(trials-positives)) AS preference_pairs
FROM quality GROUP BY stratum ORDER BY stratum
"""


def curate(data, out):
    """The fixed training path prevents exporting held-out outcomes as labels."""
    d = read_split(data, "train")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.executescript(SCHEMA)
        with db:
            for j, seed in enumerate(d["seed"]):
                h = hashlib.sha256(d["rgb"][j].tobytes())
                h.update(d["trace"][j].tobytes())
                db.execute(
                    "INSERT INTO scene VALUES(?,?,?)",
                    (int(seed), str(d["group"][j]), h.hexdigest()),
                )
                db.executemany(
                    "INSERT INTO attempt VALUES(?,?,?,?,?,?)",
                    [
                        (
                            int(seed),
                            skill,
                            int(d["outcomes"][j, i]),
                            float(d["miss_mm"][j, i]),
                            int(d["steps"][j, i]),
                            str(d["fail"][j, i]),
                        )
                        for i, skill in enumerate(ACTIONS)
                    ],
                )
        groups = [dict(r) for r in db.execute(COVERAGE)]
        pairs = [
            dict(r) for r in db.execute("SELECT * FROM preferences ORDER BY seed,chosen,rejected")
        ]
        unique = db.execute("SELECT count(DISTINCT sensor_id) FROM scene").fetchone()[0]
        assert len(pairs) == sum(r["preference_pairs"] for r in groups)
        with (out / "preferences.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["seed", "chosen", "rejected", "reason"])
            w.writeheader()
            w.writerows(pairs)
        summary = dict(
            partition="train",
            sha256=digest(Path(data) / "train.npz"),
            n=len(d["seed"]),
            unique_inputs=unique,
            pairs=len(pairs),
            strata=groups,
        )
        write_json(out / "quality.json", summary)
        with sqlite3.connect(out / "training.sqlite") as destination:
            db.backup(destination)
        print(
            f"Training only: {len(d['seed'])} states, {unique} unique inputs, {len(pairs)} strict preferences"
        )
        return summary
    finally:
        db.close()
