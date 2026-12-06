"""Q4 step 3: per-criterion agreement between the manual scores and the LLM judge.

    python scripts/compare_scores.py
Inputs: results/rubric_human_scores.csv (filled in by hand) and results/rubric_llm_scores.csv
Output: results/rubric_agreement.csv and results/rubric_all_scores.csv (10 x 4 human and LLM scores side by side)
"""
import pandas as pd

from papermentor import config
from papermentor.evaluation.agreement import agreement
from papermentor.evaluation.rubric import CRITERIA

human = pd.read_csv(config.RESULTS_DIR / "rubric_human_scores.csv")
llm = pd.read_csv(config.RESULTS_DIR / "rubric_llm_scores.csv")
keys = [c.key for c in CRITERIA]
if human[keys].isna().any().any():
    raise SystemExit("rubric_human_scores.csv has empty cells: score every response on every criterion first.")

merged = human.merge(llm, on="query_id", suffixes=("_human", "_llm"))
rows = [{"criterion": key, **agreement(merged[f"{key}_human"], merged[f"{key}_llm"])} for key in keys]
table = pd.DataFrame(rows)
table.to_csv(config.RESULTS_DIR / "rubric_agreement.csv", index=False)
merged[["query_id", *[f"{k}_{who}" for k in keys for who in ("human", "llm")]]].to_csv(
    config.RESULTS_DIR / "rubric_all_scores.csv", index=False)
print(table.to_string(index=False))
print(f"\nLeast agreed criterion: {table.sort_values(['weighted_kappa', 'mean_abs_error'], ascending=[True, False]).iloc[0]['criterion']}")
