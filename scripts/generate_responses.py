"""Q4 step 1: generate system answers for the rubric evaluation queries.

    python scripts/generate_responses.py
Input: data/eval/rubric_queries.csv. Output: results/rubric_responses.jsonl (query, evidence pack, answer)
and results/rubric_human_scores.csv (a sheet for manual scoring, created only if it does not exist).
"""
import json

import pandas as pd

from papermentor import config
from papermentor.evaluation.rubric import CRITERIA
from papermentor.pipeline import PaperMentor

queries = pd.read_csv(config.EVAL_DIR / "rubric_queries.csv")
mentor = PaperMentor.load()
config.RESULTS_DIR.mkdir(exist_ok=True)

with (config.RESULTS_DIR / "rubric_responses.jsonl").open("w") as f:
    for q in queries.itertuples():
        response = mentor.ask(q.query)
        f.write(json.dumps({"query_id": q.query_id, "query": q.query, "abstained": response.result.abstained,
                            "evidence": response.evidence, "answer": response.answer,
                            "display": response.to_markdown(), "seconds": response.seconds}) + "\n")
        print(f"{q.query_id}: {response.seconds:.1f}s  {response.answer[:90]!r}")

sheet = config.RESULTS_DIR / "rubric_human_scores.csv"
if not sheet.exists():
    queries[["query_id", "query"]].assign(**{c.key: "" for c in CRITERIA}).to_csv(sheet, index=False)
    print(f"Created {sheet}: fill in 1-5 scores by hand, reading results/rubric_responses.jsonl")
