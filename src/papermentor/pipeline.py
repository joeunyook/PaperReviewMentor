"""The full system: query -> retrieval with abstention -> aspect comparison -> written answer.

    mentor = PaperMentor.load()
    response = mentor.ask("offline reinforcement learning benchmarks")
    print(response.to_markdown())
"""
import time
from dataclasses import dataclass, field

import pandas as pd

from papermentor import config
from papermentor.aspects.contrast import AspectGap, aspect_gaps
from papermentor.generation.answer import AnswerWriter, evidence_pack, fallback_answer
from papermentor.retrieval.retriever import Retriever, SearchResult


@dataclass
class Response:
    result: SearchResult
    gaps: list[AspectGap]
    answer: str
    evidence: str                     # exactly what the writer saw (also given to the judge)
    usage: dict = field(default_factory=dict)
    seconds: float = 0.0

    def to_markdown(self) -> str:
        if self.result.abstained:
            return f"**I can't answer this one.** {self.answer}"
        parts = [self.answer, self.gaps_markdown(), self.papers_markdown()]
        if self.result.message:
            parts.append(f"_Note: {self.result.message}_")
        return "\n".join(part for part in parts if part)

    def gaps_markdown(self) -> str:
        """Top aspect gaps with verbatim review quotes."""
        r = self.result
        if not self.gaps:
            return ""
        parts = ["\n### What separated similar papers"]
        quote_id = 0
        for gap in self.gaps:
            parts.append(f"**{gap.label}**: shared concern in {gap.weak_count}/{len(r.weak)} rejected vs "
                         f"{gap.strong_count}/{len(r.strong)} accepted papers")
            for quote in gap.quotes:
                quote_id += 1
                parts.append(f'> [Q{quote_id}] "{quote.text}"  \n> ([{quote.paper_title}]({quote.url}))')
        return "\n".join(parts)

    def papers_markdown(self) -> str:
        parts = []
        for label, hits in (("Similar accepted papers", self.result.strong),
                            ("Similar borderline rejected papers", self.result.weak)):
            parts.append(f"\n### {label}")
            parts += [f"- [{h.title}]({h.url}) ({h.tier}, mean rating {h.mean_rating:.1f})"
                      for h in hits[: config.SHOW_PER_SIDE]]
        return "\n".join(parts)


class PaperMentor:
    def __init__(self, retriever: Retriever, points: pd.DataFrame, writer: AnswerWriter):
        self.retriever = retriever
        self.points = points
        self.writer = writer

    @classmethod
    def load(cls, use_llm: bool = True) -> "PaperMentor":
        from papermentor.dataio.store import load_table
        from papermentor.llm.client import OpenRouterClient
        llm = None
        if use_llm:
            try:
                llm = OpenRouterClient(config.WRITER_MODEL, reasoning=config.WRITER_REASONING)
            except RuntimeError:   # no API key: everything works except the written summary
                print("OPENROUTER_API_KEY not set: showing retrieval and aspect results with a template answer.")
        points = load_table("review_points")
        if config.COUNT_SECOND_ASPECT:   # one row per (point, aspect)
            points = points.drop(columns="aspect").explode("aspects").rename(columns={"aspects": "aspect"})
        return cls(Retriever.load(), points.reset_index(drop=True), AnswerWriter(llm))

    def ask(self, query: str, area: str | None = None, summarize: bool = True) -> Response:
        """Retrieval and aspect comparison (no LLM); the written summary only when summarize is True."""
        start = time.time()
        result = self.retriever.search(query.strip(), area=area or None)
        gaps = [] if result.abstained else aspect_gaps(self.points, result.strong, result.weak)
        if summarize:
            answer, usage = self.writer.write(result, gaps)
        else:
            answer, usage = (result.message if result.abstained else fallback_answer(result, gaps)), {}
        evidence = "" if result.abstained else evidence_pack(result, gaps)
        return Response(result, gaps, answer, evidence, usage, round(time.time() - start, 2))
