"""Step 5 (rebuild only): raw aspect labels -> one row per review point (review_points table).

    python scripts/build_review_points.py
"""
import json

import pandas as pd

from papermentor import config
from papermentor.dataio.store import load_table, table_path

records = {}
for line in (config.ASPECTS_DIR / config.VENUE_KEY / "tags.jsonl").open():
    record = json.loads(line)
    records[record["note_id"]] = record   # a re-labelled review replaces its older line

points = pd.DataFrame([
    {"paper_id": r["paper_id"], "note_id": r["note_id"], "side": r["side"], "section": p["section"],
     "point_id": p["id"], "text": p["text"], "aspect": r["tags"][p["id"]][0], "aspects": r["tags"][p["id"]]}
    for r in records.values() for p in r["points"]
])
reviewers = load_table("reviews")[["note_id", "reviewer"]]   # anonymous ids, e.g. Reviewer_AbCd
points = points.merge(reviewers, on="note_id", how="left")
points.to_parquet(table_path("review_points"), index=False)
print(f"{len(records)} reviews, {len(points)} points; incomplete labels: {sum(not r['complete'] for r in records.values())}")

weak = points[points["section"] == "weaknesses"]
share = weak.groupby(["aspect", "side"])["paper_id"].nunique().unstack() / points.groupby("side")["paper_id"].nunique()
print((share.assign(gap=share["weak"] - share["strong"])).round(2).sort_values("gap", ascending=False).to_string())
