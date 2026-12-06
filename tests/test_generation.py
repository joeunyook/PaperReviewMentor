"""Answer writing with fake LLMs: evidence pack content, abstention, fallback when the LLM fails."""
from papermentor.aspects.contrast import AspectGap, Quote
from papermentor.generation.answer import AnswerWriter, evidence_pack
from papermentor.llm.client import Completion, LLMClient
from papermentor.retrieval.retriever import Hit, SearchResult


def hit(pid, tier, mean):
    return Hit(paper_id=pid, title=f"Paper {pid}", url=f"https://openreview.net/forum?id={pid}",
               primary_area="reinforcement learning", tier=tier, mean_rating=mean, ratings=[mean], cosine=0.9, fused=0.1)


RESULT = SearchResult(query="offline rl", mode="topic",
                      strong=[hit(f"s{i}", "poster", 7.0) for i in range(10)],
                      weak=[hit(f"w{i}", "reject", 5.0) for i in range(10)])
GAPS = [AspectGap("baselines", "Baselines & comparison", 0.6, 0.2, 6, 2,
                  [Quote("No comparison to CQL.", "Paper w0", "https://openreview.net/forum?id=w0", reviewer="Ab12",
                         review_url="https://openreview.net/forum?id=w0&noteId=r1")])]


class EchoLLM(LLMClient):
    def __init__(self):
        self.calls = []

    def complete(self, system, user, json_mode=False, max_tokens=800):
        self.calls.append(user)
        return Completion(text="summary [Q1]", model="fake", usage={"cost": 0.0001})


class BrokenLLM(LLMClient):
    def complete(self, system, user, json_mode=False, max_tokens=800):
        raise ConnectionError("offline")


def test_evidence_pack_holds_counts_and_numbered_quotes():
    pack = evidence_pack(RESULT, GAPS)
    assert "[C1] Baselines & comparison: 6 of 10 rejected vs 2 of 10 accepted papers" in pack
    assert '[Q1] Reviewer Ab12 of "Paper w0": "No comparison to CQL."' in pack
    assert "Paper s0 (poster, mean rating 7.0)" in pack


def test_writer_uses_llm_only_when_there_is_something_to_explain():
    llm = EchoLLM()
    writer = AnswerWriter(llm)
    assert writer.write(RESULT, GAPS)[0] == "summary [Q1]" and len(llm.calls) == 1
    no_gaps, _ = writer.write(RESULT, [])
    assert "no single aspect separated them" in no_gaps and len(llm.calls) == 1
    abstained = SearchResult(query="pizza", mode="topic", abstained=True, message="No similar papers.")
    assert writer.write(abstained, [])[0] == "No similar papers." and len(llm.calls) == 1


def test_writer_falls_back_when_llm_fails():
    text, usage = AnswerWriter(BrokenLLM()).write(RESULT, GAPS)
    assert "Baselines & comparison: raised by several reviewers in 6 of 10 rejected" in text and usage == {}


def test_ask_without_summary_never_calls_the_llm():
    from tests.test_retriever import PAPERS, VECTORS, FakeEncoder
    import pandas as pd
    from papermentor.pipeline import PaperMentor
    from papermentor.retrieval.retriever import Retriever
    llm = EchoLLM()
    mentor = PaperMentor(Retriever(PAPERS, VECTORS, FakeEncoder([1, 0])), pd.DataFrame(
        columns=["paper_id", "note_id", "section", "aspect", "text"]), AnswerWriter(llm))
    mentor.ask("offline rl benchmark", summarize=False)
    assert llm.calls == []


def test_grounding_check_catches_invented_citations_reviewers_and_counts():
    from papermentor.generation.answer import grounding_errors
    good = "Baselines: 6 of 10 rejected vs 2 of 10 accepted. Reviewer Ab12 [Q1] asked for CQL."
    assert grounding_errors(good, RESULT, GAPS) == []
    bad = "Baselines: 7 of 10 rejected. Reviewer Zz99 [Q4] asked for CQL [Q1, Q2]."
    assert grounding_errors(bad, RESULT, GAPS) == ["citation Q2", "citation Q4", "count 7 of 10", "reviewer Zz99"]


class InventingLLM(EchoLLM):
    def complete(self, system, user, json_mode=False, max_tokens=800):
        self.calls.append(user)
        return Completion(text="Reviewer Zz99 [Q9] said so.", model="fake", usage={})


def test_writer_retries_then_falls_back_when_answer_is_not_grounded():
    llm = InventingLLM()
    text, _ = AnswerWriter(llm).write(RESULT, GAPS)
    assert len(llm.calls) == 2 and "Zz99" not in text and "Baselines & comparison" in text
