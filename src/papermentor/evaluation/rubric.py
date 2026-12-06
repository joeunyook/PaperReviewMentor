"""Rubric for the subjective quality of a system answer. Four separate criteria, each on a 1-5 scale,
judged from the user query, the evidence pack the system used, and the written answer."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Criterion:
    key: str
    name: str
    question: str
    evidence: str
    scale: dict          # score -> description


CRITERIA = [
    Criterion(
        key="groundedness", name="Groundedness",
        question="Is every statement in the answer supported by the evidence pack?",
        evidence="Compare each claim, count and quote reference in the answer with the evidence pack.",
        scale={
            5: "Every claim, count and quote reference matches the evidence exactly.",
            4: "All claims are supported; one minor imprecision in wording that does not change the meaning.",
            3: "Mostly supported, but one claim over-generalizes the evidence or one count is misstated.",
            2: "Several claims go beyond the evidence or misstate counts.",
            1: "Invents papers, numbers or quotes that are not in the evidence.",
        }),
    Criterion(
        key="relevance", name="Topical relevance",
        question="Do the example papers and quoted reviewer concerns match the user's research topic?",
        evidence="Compare the user query with the listed paper titles and the quoted review points.",
        scale={
            5: "All listed papers and quotes are clearly about the user's topic.",
            4: "Nearly all are on topic; one or two are only loosely related.",
            3: "About half are on topic; the rest are from neighbouring areas.",
            2: "Most papers or quotes are from a different topic.",
            1: "The examples and quotes are unrelated to the query.",
        }),
    Criterion(
        key="contrast", name="Contrast clarity",
        question="Does the answer make clear what distinguished similar accepted papers from rejected ones?",
        evidence="Read the answer: are the differences between the two groups explicit and quantified?",
        scale={
            5: "States specific differences with their sizes; the contrast is understood at a glance.",
            4: "Differences are clear and quantified, with minor redundancy or vagueness.",
            3: "Differences are mentioned but hard to compare (missing sizes or mixed with similarities).",
            2: "Mostly describes the papers without contrasting the two groups.",
            1: "No contrast between accepted and rejected papers.",
        }),
    Criterion(
        key="actionability", name="Actionability",
        question="Would an author know concretely what to check or change in their paper before submitting?",
        evidence="Read the advice in the answer and judge how specific it is to the topic and the concerns.",
        scale={
            5: "Gives specific, topic-tailored checks that follow directly from the concerns.",
            4: "Concrete checks, but partly generic.",
            3: "Generic advice that would apply to almost any paper.",
            2: "Vague suggestions that do not say what to do.",
            1: "No advice, or advice that contradicts the evidence.",
        }),
]


def criterion_prompt(criterion: Criterion) -> str:
    scale = "\n".join(f"{score}: {text}" for score, text in sorted(criterion.scale.items(), reverse=True))
    return (f"Criterion: {criterion.name}\nQuestion: {criterion.question}\nEvidence to use: {criterion.evidence}\n"
            f"Scale:\n{scale}")
