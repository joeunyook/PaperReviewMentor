"""Objective evaluation of the retrieval stage.

Precision@k: for a topic query q with manually verified relevant ICLR primary areas R_q, and the top-k
fused results d_1..d_k,  P@k(q) = (1/k) * sum_i 1[area(d_i) in R_q].  Reported as the mean over topic queries.
Abstention accuracy: share of all queries where the system abstained exactly when the query is off-topic.
"""
import pandas as pd

from papermentor.retrieval.retriever import Retriever

K = 10


def load_queries(path) -> pd.DataFrame:
    queries = pd.read_csv(path, keep_default_na=False)
    queries["relevant_areas"] = queries["relevant_areas"].map(lambda s: [a.strip() for a in s.split("|") if a.strip()])
    return queries


def precision_at_k(ranked_areas: list[str], relevant: list[str], k: int = K) -> float:
    top = ranked_areas[:k]
    return sum(area in relevant for area in top) / k if top else 0.0


def evaluate(retriever: Retriever, queries: pd.DataFrame, k: int = K) -> tuple[pd.DataFrame, dict]:
    area_of = dict(zip(retriever.papers["paper_id"], retriever.papers["primary_area"]))
    title_of = dict(zip(retriever.papers["paper_id"], retriever.papers["title"]))
    rows = []
    for q in queries.itertuples():
        result = retriever.search(q.query)
        off_topic = q.difficulty == "off_topic"
        top_ids = [] if result.abstained else result.ranked_ids[:k]
        areas = [area_of[pid] for pid in top_ids]
        rows.append({
            "query_id": q.query_id, "difficulty": q.difficulty, "query": q.query,
            "relevant_areas": " | ".join(q.relevant_areas) or "(none: off-topic)",
            "abstained": result.abstained, "abstention_correct": result.abstained == off_topic,
            f"precision@{k}": None if off_topic else (0.0 if result.abstained else precision_at_k(areas, q.relevant_areas, k)),
            "top3_results": " || ".join(f"{title_of[pid]} [{area_of[pid]}]" for pid in top_ids[:3]),
            "top10_areas": " | ".join(areas),
        })
    table = pd.DataFrame(rows)
    topic = table[table["difficulty"] != "off_topic"]
    summary = {
        "n_queries": len(table), "n_topic": len(topic), "n_off_topic": len(table) - len(topic),
        f"mean_precision@{k}": round(float(topic[f"precision@{k}"].mean()), 3),
        **{f"mean_precision@{k}_{d}": round(float(g[f"precision@{k}"].mean()), 3) for d, g in topic.groupby("difficulty")},
        "abstention_accuracy": round(float(table["abstention_correct"].mean()), 3),
    }
    return table, summary
