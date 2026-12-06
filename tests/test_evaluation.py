"""Evaluation metrics and the judge's output handling."""
import pytest

from papermentor.evaluation.agreement import agreement, quadratic_weighted_kappa
from papermentor.evaluation.judge import RubricJudge
from papermentor.evaluation.retrieval_eval import precision_at_k
from papermentor.evaluation.rubric import CRITERIA
from papermentor.llm.client import Completion, LLMClient


def test_precision_at_k():
    areas = ["rl"] * 7 + ["graphs"] * 3
    assert precision_at_k(areas, ["rl"]) == 0.7
    assert precision_at_k(areas, ["rl", "graphs"]) == 1.0
    assert precision_at_k([], ["rl"]) == 0.0


def test_kappa_perfect_chance_and_ordinal_penalty():
    assert quadratic_weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    near = quadratic_weighted_kappa([1, 2, 3, 4, 5], [2, 3, 4, 5, 5])
    far = quadratic_weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
    assert near > 0.5 > far          # off-by-one is penalized far less than reversed scores


def test_agreement_summary():
    result = agreement([5, 4, 3, 2], [5, 3, 3, 4])
    assert result["exact_agreement"] == 0.5 and result["within_one"] == 0.75 and result["mean_abs_error"] == 0.75


class ScriptedJudge(LLMClient):
    """Returns a valid score, then a self-corrected reply, then garbage, then an out-of-range score."""
    replies = ['{"score": 4, "reason": "ok"}', '{"score": 9} wait, corrected: {"score": 2, "reason": "fixed"}',
               "not json", '{"score": 7, "reason": "out of range"}']

    def __init__(self):
        self.i = 0

    def complete(self, system, user, json_mode=False, max_tokens=800):
        self.i += 1
        return Completion(text=self.replies[self.i - 1], model="fake")


def test_judge_scores_each_criterion_separately_and_validates():
    scores = RubricJudge(ScriptedJudge()).score("q", "evidence", "answer")
    assert list(scores) == [c.key for c in CRITERIA] and len(CRITERIA) >= 4
    assert [scores[c.key]["score"] for c in CRITERIA] == [4, 2, None, None]
