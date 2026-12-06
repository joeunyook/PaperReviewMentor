"""Retriever logic with a fake encoder: fusion, strong/weak split, area filter, abstention."""
import numpy as np
import pandas as pd

from papermentor import config
from papermentor.retrieval.retriever import Retriever, confident, reciprocal_rank_fusion, side


class FakeEncoder:
    """Maps a query to a fixed unit vector, so the test controls the dense scores."""
    def __init__(self, vector):
        self.vector = np.asarray(vector, dtype=np.float32)

    def encode_query(self, query):
        return self.vector / np.linalg.norm(self.vector), "topic"


def paper(pid, title, tier, mean, area="reinforcement learning"):
    return {"paper_id": pid, "title": title, "abstract": f"{title} abstract", "keywords": [],
            "primary_area": area, "tier": tier, "decision": None, "mean_rating": mean,
            "ratings": [mean], "url": f"https://openreview.net/forum?id={pid}"}


PAPERS = pd.DataFrame([
    paper("s1", "offline rl benchmark suite", "oral", 7.0),
    paper("w1", "offline rl benchmark critique", "reject", 4.5),
    paper("p1", "offline rl average poster", "poster", 5.0),          # neither side
    paper("x1", "image diffusion model", "oral", 8.0, area="generative models"),
])
VECTORS = np.array([[1, 0], [0.9, 0.1], [0.95, 0.05], [0, 1]], dtype=np.float32)
VECTORS /= np.linalg.norm(VECTORS, axis=1, keepdims=True)


def test_side_rules():
    assert side(PAPERS.iloc[0]) == "strong" and side(PAPERS.iloc[1]) == "weak" and side(PAPERS.iloc[2]) is None
    assert side({"tier": "poster", "mean_rating": config.STRONG_POSTER_MIN_MEAN}) == "strong"
    assert side({"tier": "reject", "mean_rating": 2.0}) is None   # clear reject, not borderline


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion(np.array([3.0, 2.0, 1.0]), np.array([1.0, 3.0, 2.0]))
    assert fused.argmax() == 1  # ranked 2nd and 1st beats 1st and 3rd


def test_search_splits_and_ranks():
    result = Retriever(PAPERS, VECTORS, FakeEncoder([1, 0])).search("offline rl benchmark")
    assert not result.abstained
    assert [h.paper_id for h in result.strong][0] == "s1"
    assert [h.paper_id for h in result.weak] == ["w1"]
    assert "p1" not in [h.paper_id for h in result.strong + result.weak]


def test_area_filter_and_abstain(monkeypatch):
    retriever = Retriever(PAPERS, VECTORS, FakeEncoder([0.1, 1]))   # leans toward the diffusion paper
    only_gen = retriever.search("image diffusion model", area="generative models")
    assert [h.paper_id for h in only_gen.strong] == ["x1"] and only_gen.weak == []
    assert only_gen.message.startswith("Few comparable") and "rejected" in only_gen.message  # flagged, not padded
    monkeypatch.setitem(config.GATE, "topic", {"strong_cosine": 0.99, "min_cosine": 0.99, "bm25_confirm": 1e9})
    assert Retriever(PAPERS, VECTORS, FakeEncoder([-1, -1])).search("pizza near me").abstained


def test_gate_rule():
    gate = config.GATE["topic"]
    assert confident(gate["strong_cosine"], 0.0, "topic")                          # strong semantic match
    assert confident(gate["min_cosine"], gate["bm25_confirm"], "topic")             # moderate + exact terms
    assert not confident(gate["min_cosine"], gate["bm25_confirm"] - 1, "topic")     # moderate alone
    assert not confident(gate["min_cosine"] - 0.01, 1e9, "topic")                   # terms alone


def test_relevance_floor_drops_off_topic_padding():
    result = Retriever(PAPERS, VECTORS, FakeEncoder([1, 0])).search("offline rl benchmark")
    assert all(h.cosine >= result.strong[0].cosine - config.RELEVANCE_MARGIN["topic"] for h in result.strong)
    assert "x1" not in [h.paper_id for h in result.strong]   # orthogonal oral never pads the strong side


def test_short_queries_need_research_vocabulary():
    from papermentor.retrieval.lexical import TitleVocabulary
    vocab = TitleVocabulary(["LoRA adapters", "LoRA merging", "GNN pooling", "transformers for graphs"])
    assert vocab.rarest("LoRA") == 2 and vocab.rarest("transformer") == 1   # plural matches singular
    assert vocab.rarest("pizza") == 0 and vocab.rarest("LoRA pizza") == 0     # every term must be known
    assert vocab.terms("how do you train LoRA") == ["train", "lora"]           # question words ignored
    retriever = Retriever(PAPERS, VECTORS, FakeEncoder([1, 0]))
    assert retriever.answerable("offline rl", 0.9, 0.0, "topic")
    assert not retriever.answerable("weather today", 0.9, 0.0, "topic")       # high cosine, everyday words
