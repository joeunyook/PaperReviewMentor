"""Label each review point with the aspect of the paper it discusses (offline, once per review).

Polarity is known from the section (strengths / weaknesses), so the model only chooses aspects. It returns
point ids and labels, never text: every quote shown to users is the reviewer's own words.
"""
from papermentor.aspects.split import split_points
from papermentor.llm.client import LLMClient, last_json_object

MAX_POINT_CHARS = 700    # the gist of a point is at its start; bounds cost on very long points

ASPECTS = {
    "novelty": "originality vs prior work: incremental, already done, new idea; also missing discussion or citation of related work",
    "soundness": "correctness of method, theory, claims or experimental protocol: proofs, assumptions, unsupported claims, fair setup",
    "performance": "size and reliability of empirical gains: SOTA, marginal improvement, variance, significance",
    "scope": "breadth of experiments: datasets, tasks, scale, domains, settings evaluated",
    "baselines": "experimental comparison to other methods: missing, weak or unfair baselines in the results",
    "ablation": "analysis of components, hyperparameter sensitivity, why the method works",
    "clarity": "writing, notation, figures, organization, missing details for understanding",
    "reproducibility": "code, implementation details, compute, ability to replicate",
    "significance": "motivation, importance, impact, practical relevance, applicability",
    "efficiency": "computational cost, memory, speed, scalability of the method",
    "other": "only if none of the above fits (ethics, page-limit or formatting rules)",
}

SYSTEM_PROMPT = (
    "You label points from ICLR peer reviews by the aspect of the paper they discuss.\n"
    "Aspects:\n" + "\n".join(f"- {name}: {desc}" for name, desc in ASPECTS.items()) +
    "\n\nFor each point id, give the single aspect that is its main subject. Add a second aspect only when the "
    "point makes two separate complaints or praises of equal weight. "
    'Reply with JSON only, mapping every id to a list, e.g. {"S1": ["novelty"], "W1": ["baselines", "scope"]}.'
)


def review_points(review: dict) -> list[dict]:
    """[{id, section, text}] for one review; ids are S1.. for strengths and W1.. for weaknesses."""
    points = []
    for section, prefix in (("strengths", "S"), ("weaknesses", "W")):
        for i, text in enumerate(split_points(review.get(section)), start=1):
            points.append({"id": f"{prefix}{i}", "section": section, "text": text})
    return points


def build_prompt(points: list[dict]) -> str:
    lines = [f"{p['id']} ({p['section'][:-1]}): {p['text'][:MAX_POINT_CHARS]}" for p in points]
    return "Review points:\n" + "\n".join(lines)


def validate(tags: dict, points: list[dict]) -> dict:
    """Keep known ids and aspects only, at most 2 per point; unlabelled points become ['other']."""
    clean = {}
    for p in points:
        labels = [a for a in tags.get(p["id"], []) if a in ASPECTS][:2]
        clean[p["id"]] = labels or ["other"]
    return clean


class AspectTagger:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def tag(self, points: list[dict]) -> dict:
        """{"tags": {id: [aspects]}, "complete": bool, "usage": {...}}"""
        completion = self.llm.complete(SYSTEM_PROMPT, build_prompt(points), json_mode=True, max_tokens=400)
        raw = last_json_object(completion.text)
        complete = raw is not None and all(p["id"] in raw for p in points)
        return {"tags": validate(raw or {}, points), "complete": complete, "usage": completion.usage}
