"""Step 4 (rebuild only): label the review points of all strong and weak papers with aspects.

    python scripts/tag_reviews.py --limit 20     # pilot on a fixed random sample
    python scripts/tag_reviews.py                # everything not yet labelled (parallel, resumable)
About 15.8k reviews; roughly $2.40 with the configured model. Output: data/aspects/<venue>/tags.jsonl
"""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from papermentor import config
from papermentor.aspects.tagger import AspectTagger, review_points
from papermentor.dataio.store import load_table
from papermentor.llm.client import OpenRouterClient
from papermentor.retrieval.retriever import side

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--budget", type=float, default=3.0, help="stop when spend reaches this many dollars")
args = parser.parse_args()

papers = load_table("papers")
papers["side"] = [side(row) for _, row in papers.iterrows()]
pool = papers.loc[papers["side"].notna(), ["paper_id", "side"]]
reviews = load_table("reviews").merge(pool, on="paper_id").sample(frac=1, random_state=0)   # reproducible order

out = config.ASPECTS_DIR / config.VENUE_KEY / "tags.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
done = {r["note_id"] for r in map(json.loads, out.open()) if r["complete"]} if out.exists() else set()
todo = reviews[~reviews["note_id"].isin(done)]
if args.limit is not None:
    todo = todo.head(max(0, args.limit - len(done)))
print(f"{len(done)} done, labelling {len(todo)} of {len(reviews)} reviews", flush=True)

tagger = AspectTagger(OpenRouterClient(config.TAGGER_MODEL))


def tag_one(review: dict) -> dict:
    points = review_points(review)
    result = tagger.tag(points)
    return {"note_id": review["note_id"], "paper_id": review["paper_id"], "side": review["side"],
            "model": config.TAGGER_MODEL, "points": points, **result}


cost, failed, start = 0.0, 0, time.time()
with out.open("a") as f, ThreadPoolExecutor(args.workers) as executor:
    futures = [executor.submit(tag_one, row) for row in todo.to_dict("records")]
    for n, future in enumerate(as_completed(futures), start=1):
        try:
            record = future.result()
        except Exception as error:   # skipped reviews are retried on the next run
            failed += 1
            print(f"failed: {type(error).__name__}: {error}", flush=True)
            continue
        f.write(json.dumps(record) + "\n")
        f.flush()
        cost += record["usage"].get("cost", 0.0)
        if n % 250 == 0 or n == len(futures):
            print(f"{n}/{len(futures)}  ${cost:.3f}  failed {failed}  {time.time() - start:.0f}s", flush=True)
        if cost >= args.budget:
            print(f"Budget ${args.budget} reached; rerun to resume.")
            for pending in futures:
                pending.cancel()
            break
