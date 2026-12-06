"""Q4 step 2: score every generated answer on each rubric criterion with the LLM judge.

    python scripts/judge_responses.py
Output: results/rubric_llm_scores.csv (scores) and results/rubric_llm_reasons.csv (one-sentence reasons)
"""
import json

import pandas as pd

from papermentor import config
from papermentor.evaluation.judge import RubricJudge
from papermentor.llm.client import OpenRouterClient

judge = RubricJudge(OpenRouterClient(config.JUDGE_MODEL, reasoning=config.JUDGE_REASONING))
scores, reasons = [], []
for line in (config.RESULTS_DIR / "rubric_responses.jsonl").open():
    item = json.loads(line)
    result = judge.score(item["query"], item["evidence"], item["answer"])
    scores.append({"query_id": item["query_id"], "query": item["query"], **{k: v["score"] for k, v in result.items()}})
    reasons.append({"query_id": item["query_id"], **{k: v["reason"] for k, v in result.items()}})
    print(item["query_id"], {k: v["score"] for k, v in result.items()})

pd.DataFrame(scores).to_csv(config.RESULTS_DIR / "rubric_llm_scores.csv", index=False)
pd.DataFrame(reasons).to_csv(config.RESULTS_DIR / "rubric_llm_reasons.csv", index=False)
print(f"Judge model: {config.JUDGE_MODEL}")
