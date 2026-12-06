"""Q2: objective evaluation of the retrieval stage (Precision@10 and abstention accuracy).

    python scripts/evaluate_retrieval.py
Input: data/eval/retrieval_queries.csv. Output: results/retrieval_eval.csv and results/retrieval_summary.json
"""
import json

from papermentor import config
from papermentor.evaluation.retrieval_eval import evaluate, load_queries
from papermentor.retrieval.retriever import Retriever

queries = load_queries(config.EVAL_DIR / "retrieval_queries.csv")
table, summary = evaluate(Retriever.load(), queries)

config.RESULTS_DIR.mkdir(exist_ok=True)
table.to_csv(config.RESULTS_DIR / "retrieval_eval.csv", index=False)
(config.RESULTS_DIR / "retrieval_summary.json").write_text(json.dumps(summary, indent=2))
print(table[["query_id", "difficulty", "abstained", "precision@10", "top10_areas"]].to_string(index=False, max_colwidth=60))
print(json.dumps(summary, indent=2))
