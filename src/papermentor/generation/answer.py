"""Turn retrieval evidence into a short answer for an author about to submit.

The evidence pack is plain text built without an LLM. The writer may only use what is in it, and every
concern it mentions cites quote ids ([Q1], ...) that the interface links to that review on OpenReview.
"""
import re

from papermentor import config
from papermentor.aspects.contrast import AspectGap
from papermentor.llm.client import LLMClient
from papermentor.retrieval.retriever import Hit, SearchResult

SYSTEM_PROMPT = """You help machine learning researchers anticipate how ICLR reviewers may perceive a paper before they submit it.
You receive evidence from human reviews of similar ICLR 2026 papers: accepted (strong) papers, borderline rejected (weak)
papers, and the concerns that reviewers raised much more often for the rejected ones, with verbatim reviewer quotes.

Write at most 150 words in this structure:
1. One sentence saying what the comparison is based on (numbers of similar accepted and rejected papers).
2. "Before you submit:" two or three concise, concrete checks for the author, one per concern in the given order.
   Each states its counts (e.g. "raised by several reviewers in 12 of 20 rejected vs 4 of 20 accepted papers")
   and grounds it in one or two named reviewers, e.g. "Reviewer 4VTq [Q1] of a similar rejected paper asked for ...".
3. "Most worth reading:" name one reviewer and paper with its quote id, e.g. "Reviewer 4VTq on *Paper title* [Q3]",
   and say in one sentence why: pick the quote that is most specific and checkable (it names a concrete experiment,
   baseline, assumption or result) over generic remarks such as "novelty is limited".

Rules: use only the evidence; never invent papers, reviewers, numbers or quotes; do not predict acceptance; describe what
reviewers of similar papers did, not what will happen. Cite only quote ids like [Q1], never concern ids like C1.
Plain text with simple bullets, no headings beyond the labels above."""


def describe(hit: Hit) -> str:
    rating = f"mean rating {hit.mean_rating:.1f}" if hit.mean_rating is not None else "no rating"
    return f"- {hit.title} ({hit.tier}, {rating})"


def evidence_pack(result: SearchResult, gaps: list[AspectGap]) -> str:
    """Everything the writer (and later the judge) may rely on, as numbered plain text."""
    lines = [f"User query: {result.query}", "",
             f"Similar accepted papers ({len(result.strong)} compared, top {config.SHOW_PER_SIDE} listed):"]
    lines += [describe(h) for h in result.strong[: config.SHOW_PER_SIDE]]
    lines += ["", f"Similar borderline rejected papers ({len(result.weak)} compared, top {config.SHOW_PER_SIDE} listed):"]
    lines += [describe(h) for h in result.weak[: config.SHOW_PER_SIDE]]
    lines += ["", "Concerns raised by at least two reviewers of the same paper, rejected vs accepted:"]
    quote_id = 0
    for i, gap in enumerate(gaps, start=1):
        lines.append(f"[C{i}] {gap.label}: {gap.weak_count} of {len(result.weak)} rejected vs "
                     f"{gap.strong_count} of {len(result.strong)} accepted papers")
        for quote in gap.quotes:
            quote_id += 1
            who = f"Reviewer {quote.reviewer}" if quote.reviewer else "A reviewer"
            lines.append(f'  [Q{quote_id}] {who} of "{quote.paper_title}": "{quote.text}"')
    if not gaps:
        lines.append("(none: no aspect separated the two groups clearly)")
    return "\n".join(lines)


def fallback_answer(result: SearchResult, gaps: list[AspectGap]) -> str:
    """Deterministic answer used when there are no clear concerns or the LLM is unavailable."""
    head = (f"Based on {len(result.strong)} similar accepted and {len(result.weak)} similar borderline rejected "
            f"ICLR 2026 papers.")
    if not gaps:
        return head + (" Reviewers raised similar concerns for both groups, so no single aspect separated them. "
                       "Read the example papers below to compare how their reviews differ.")
    bullets = [f"- {g.label}: raised by several reviewers in {g.weak_count} of {len(result.weak)} rejected vs "
               f"{g.strong_count} of {len(result.strong)} accepted papers." for g in gaps]
    return "\n".join([head, "What separated similar papers:", *bullets])


def grounding_errors(text: str, result: SearchResult, gaps: list[AspectGap]) -> list[str]:
    """Citations, reviewer names and "N of M" counts in the answer that are not in the evidence (empty if none)."""
    quotes = [q for gap in gaps for q in gap.quotes]
    reviewers = {q.reviewer for q in quotes if q.reviewer}
    n_weak, n_strong = len(result.weak), len(result.strong)
    true_counts = {(n_weak, n_weak), (n_strong, n_strong)} | {(g.weak_count, n_weak) for g in gaps} \
        | {(g.strong_count, n_strong) for g in gaps}
    cited = [int(i) for group in re.findall(r"\[(Q[^\]]*)\]", text) for i in re.findall(r"\d+", group)]
    errors = [f"citation Q{i}" for i in cited if not 1 <= i <= len(quotes)]
    errors += [f"reviewer {r}" for r in re.findall(r"\bReviewer ([A-Za-z0-9]{4})\b", text) if r not in reviewers]
    errors += [f"count {a} of {b}" for a, b in ((int(a), int(b)) for a, b in re.findall(r"\b(\d+) of (\d+)\b", text))
               if b in (n_weak, n_strong) and (a, b) not in true_counts]
    return sorted(set(errors))


class AnswerWriter:
    def __init__(self, llm: LLMClient | None, attempts: int = 2):
        self.llm = llm
        self.attempts = attempts

    def write(self, result: SearchResult, gaps: list[AspectGap]) -> tuple[str, dict]:
        """(answer text, LLM usage). No LLM call when there is nothing to explain. An answer that cites a quote,
        reviewer or count not in the evidence is regenerated once, then replaced by the template answer."""
        if result.abstained:
            return result.message, {}
        if not gaps or self.llm is None:
            return fallback_answer(result, gaps), {}
        usage: dict = {}
        for _ in range(self.attempts):
            try:
                completion = self.llm.complete(SYSTEM_PROMPT, evidence_pack(result, gaps), max_tokens=2500)
            except Exception:   # network or quota problems must not break the answer
                break
            usage = completion.usage
            text = completion.text.strip()
            if text and not grounding_errors(text, result, gaps):
                return text, usage
        return fallback_answer(result, gaps), usage
