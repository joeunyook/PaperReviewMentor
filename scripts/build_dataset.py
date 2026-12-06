"""Step 2 (rebuild only): raw forums -> papers, reviews, responses and meta_reviews tables.

    python scripts/build_dataset.py
Keeps papers with at least MIN_REVIEWS reviews and at least one rating above HOPELESS_MAX_RATING.
"""
import json

import pandas as pd

from papermentor import config
from papermentor.dataio import openreview_fetch as fetch
from papermentor.dataio import parse
from papermentor.dataio.store import table_path

tables = {"papers": [], "reviews": [], "responses": [], "meta_reviews": []}
dropped = 0
for group in config.DEFAULT_GROUPS:
    path = fetch.raw_path(group)
    if not path.exists():
        raise SystemExit(f"{path} not found: run scripts/fetch_openreview.py first")
    for record in fetch.read_records(path):
        forum = parse.parse_forum(record, group)
        if not parse.keep_paper(forum["paper"]):
            dropped += 1
            continue
        tables["papers"].append(forum["paper"])
        for name in ("reviews", "responses", "meta_reviews"):
            tables[name].extend(forum[name])

for name, rows in tables.items():
    frame = pd.DataFrame(rows)
    if "fields" in frame:   # mixed-type form fields are stored as JSON text
        frame["fields"] = frame["fields"].map(json.dumps)
    table_path(name).parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(table_path(name), index=False)
    print(f"{name}: {len(frame)} rows")
print(f"dropped {dropped} papers by the filters")
print(pd.DataFrame(tables["papers"]).groupby("tier")["mean_rating"].describe()[["count", "mean"]].round(2))
