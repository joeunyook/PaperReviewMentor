"""LLM judge: scores one answer on one criterion at a time, so criteria do not influence each other."""
from papermentor.evaluation.rubric import CRITERIA, Criterion, criterion_prompt
from papermentor.llm.client import LLMClient, last_json_object

SYSTEM_PROMPT = """You are a careful evaluator of a decision support system for machine learning researchers.
The system answers: "how did reviewers judge ICLR 2026 papers similar to my topic, accepted vs rejected?"
You receive the user query, the evidence pack the system was given, and the system's answer.
Score the answer on exactly one criterion using its scale. Be strict and use the whole scale.
Reply with JSON only: {"score": <integer 1-5>, "reason": "<one sentence>"}."""


def judge_input(query: str, evidence: str, answer: str, criterion: Criterion) -> str:
    return (f"{criterion_prompt(criterion)}\n\n=== User query ===\n{query}\n\n=== Evidence pack ===\n{evidence}\n\n"
            f"=== System answer ===\n{answer}")


class RubricJudge:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def score(self, query: str, evidence: str, answer: str) -> dict:
        """{criterion_key: {"score": int | None, "reason": str}}"""
        scores = {}
        for criterion in CRITERIA:
            completion = self.llm.complete(SYSTEM_PROMPT, judge_input(query, evidence, answer, criterion),
                                           json_mode=True, max_tokens=2000)
            parsed = last_json_object(completion.text) or {}
            score = parsed.get("score")
            scores[criterion.key] = {"score": int(score) if str(score).isdigit() and 1 <= int(score) <= 5 else None,
                                     "reason": str(parsed.get("reason", "")).strip()}
        return scores
