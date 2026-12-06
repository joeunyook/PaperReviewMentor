"""Step 1 (rebuild only): download ICLR 2026 submissions with reviews, author responses, meta-reviews and decisions.

    python scripts/fetch_openreview.py --check       # log in and read one page, save nothing
    python scripts/fetch_openreview.py               # everything (resumable)
Requires an OpenReview account (read-only access to public notes).
"""
import argparse
import logging

from papermentor import config
from papermentor.dataio import openreview_fetch as fetch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
parser = argparse.ArgumentParser()
parser.add_argument("--groups", nargs="+", default=list(config.DEFAULT_GROUPS), choices=config.VENUE_GROUPS)
parser.add_argument("--limit", type=int, default=None, help="max submissions per group")
parser.add_argument("--check", action="store_true", help="test login and one page, save nothing")
args = parser.parse_args()

client = fetch.connect()
print("Logged in to OpenReview.")
for group in args.groups:
    if args.check:
        notes = fetch.fetch_page(client, config.VENUE_GROUPS[group], offset=0)
        replies = notes[0].details.get("replies", []) if notes else []
        print(f"{group}: page of {len(notes)} submissions; first has {len(replies)} replies")
    else:
        total = fetch.fetch_group(client, group, limit=args.limit)
        print(f"{group}: {total} submissions in {fetch.raw_path(group)}")
