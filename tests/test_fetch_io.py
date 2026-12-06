"""Raw file safety: a download killed mid-write must resume without losing or duplicating records."""
import gzip
import json

from papermentor.dataio.openreview_fetch import read_records, repair


def write_block(path, records):
    with gzip.open(path, "at") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_repair_drops_cut_off_tail(tmp_path):
    path = tmp_path / "group.jsonl.gz"
    write_block(path, [{"id": 1}, {"id": 2}])
    write_block(path, [{"id": 3}])
    data = path.read_bytes()
    path.write_bytes(data[:-10])          # simulate a kill: last block loses its end
    assert [r["id"] for r in read_records(path)][:2] == [1, 2]
    kept = repair(path)
    write_block(path, [{"id": kept + 1}])  # resume appends after the repaired records
    ids = [r["id"] for r in read_records(path)]
    assert ids == list(range(1, len(ids) + 1))  # contiguous, no duplicates
