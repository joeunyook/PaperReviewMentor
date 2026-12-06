"""Download submissions with all replies (reviews, author responses, meta-review, decision) to raw JSONL.

Read-only: only public notes are requested. One gzipped file per decision group
(data/raw/<venue>/<group>.jsonl.gz, one forum per line). Downloads resume from the last saved forum.
"""
import functools
import gzip
import json
import logging
import time
import zlib
from pathlib import Path

import openreview

from papermentor import config
from papermentor.credentials import load_openreview_login

log = logging.getLogger(__name__)


def connect() -> openreview.api.OpenReviewClient:
    login = load_openreview_login()
    client = openreview.api.OpenReviewClient(
        baseurl=config.OPENREVIEW_BASEURL, username=login.username, password=login.password
    )
    # openreview-py sends requests without a timeout; a stalled connection would hang forever
    client.session.request = functools.partial(client.session.request, timeout=config.REQUEST_TIMEOUT)
    return client


def raw_path(group: str) -> Path:
    return config.RAW_DIR / config.VENUE_KEY / f"{group}.jsonl.gz"


def read_records(path: Path):
    """Yield one forum per line, stopping cleanly at a cut-off tail left by an interrupted download."""
    with gzip.open(path, "rt") as f:
        try:
            for line in f:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    return
        except (EOFError, zlib.error, gzip.BadGzipFile):
            return


def repair(path: Path) -> int:
    """Rewrite the file keeping only complete records; returns how many (the resume point)."""
    if not path.exists():
        return 0
    records = list(read_records(path))
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    tmp.replace(path)
    return len(records)


def note_to_record(note) -> dict:
    record = note.to_json()
    record["details"] = note.details or {}   # to_json() drops details, which holds the replies
    return record


def fetch_page(client, venueid: str, offset: int) -> list:
    """One page of submissions, retried with exponential backoff."""
    for attempt in range(config.MAX_RETRIES):
        try:
            return client.get_notes(content={"venueid": venueid}, details="replies",
                                    sort="number:asc", limit=config.PAGE_SIZE, offset=offset)
        except Exception as error:
            if attempt == config.MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt * 5
            log.warning("offset %d failed (%s), retrying in %ds", offset, type(error).__name__, wait)
            time.sleep(wait)


def fetch_group(client, group: str, limit: int | None = None) -> int:
    """Append every submission of one decision group to its file. Returns the total saved."""
    path = raw_path(group)
    path.parent.mkdir(parents=True, exist_ok=True)
    offset = repair(path)
    log.info("%s: starting at offset %d", group, offset)
    while limit is None or offset < limit:
        notes = fetch_page(client, config.VENUE_GROUPS[group], offset)
        if not notes:
            break
        if limit is not None:
            notes = notes[: limit - offset]
        with gzip.open(path, "at") as f:   # one complete gzip block per page
            for note in notes:
                f.write(json.dumps(note_to_record(note)) + "\n")
        offset += len(notes)
        log.info("%s: %d saved", group, offset)
        if len(notes) < config.PAGE_SIZE:
            break
    return offset
