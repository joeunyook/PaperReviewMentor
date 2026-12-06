"""Hybrid retrieval (SPECTER2 + BM25 fused by reciprocal rank) with an abstention gate,
returning similar strong (accepted) and weak (borderline rejected) papers."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from papermentor import config
from papermentor.retrieval.encoder import Encoder
from papermentor.retrieval.lexical import BM25Index, TitleVocabulary


def side(paper) -> str | None:
    """'strong', 'weak', or None (papers that are neither are never shown as examples)."""
    mean = paper["mean_rating"]
    if paper["tier"] in config.STRONG_TIERS:
        return "strong"
    if paper["tier"] == "poster" and mean is not None and mean >= config.STRONG_POSTER_MIN_MEAN:
        return "strong"
    if paper["tier"] == "reject" and mean is not None and mean >= config.WEAK_REJECT_MIN_MEAN:
        return "weak"
    return None


def confident(best_cosine: float, best_bm25: float, mode: str) -> bool:
    """Strong semantic match, or a moderate one confirmed by exact term matches."""
    gate = config.GATE[mode]
    if best_cosine >= gate["strong_cosine"]:
        return True
    return best_cosine >= gate["min_cosine"] and best_bm25 >= gate["bm25_confirm"]


def reciprocal_rank_fusion(*score_lists: np.ndarray, k: int = config.RRF_K) -> np.ndarray:
    """Sum over rankers of 1 / (k + rank). Uses ranks only, so cosine and BM25 scales never mix."""
    fused = np.zeros(len(score_lists[0]), dtype=np.float64)
    for scores in score_lists:
        ranks = np.empty(len(scores), dtype=np.int64)
        ranks[np.argsort(-scores, kind="stable")] = np.arange(1, len(scores) + 1)
        fused += 1.0 / (k + ranks)
    return fused


@dataclass
class Hit:
    paper_id: str
    title: str
    url: str
    primary_area: str
    tier: str
    mean_rating: float | None
    ratings: list
    cosine: float      # SPECTER2 similarity to the query
    fused: float       # RRF score used for ranking


@dataclass
class SearchResult:
    query: str
    mode: str                                  # "topic" or "abstract"
    strong: list[Hit] = field(default_factory=list)
    weak: list[Hit] = field(default_factory=list)
    ranked_ids: list[str] = field(default_factory=list)   # top fused papers before the split (for evaluation)
    abstained: bool = False
    message: str = ""
    top_areas: list[tuple[str, int]] = field(default_factory=list)


class Retriever:
    def __init__(self, papers: pd.DataFrame, vectors: np.ndarray, encoder: Encoder):
        self.papers = papers.reset_index(drop=True)
        self.vectors = vectors
        self.encoder = encoder
        self.sides = np.array([side(row) for _, row in self.papers.iterrows()], dtype=object)
        documents = (self.papers["title"].fillna("") + " " + self.papers["abstract"].fillna("") + " "
                     + self.papers["keywords"].map(" ".join))
        self.bm25 = BM25Index(documents.tolist())
        self.vocabulary = TitleVocabulary((self.papers["title"].fillna("") + " "
                                           + self.papers["keywords"].map(" ".join)).tolist())

    def answerable(self, query: str, best_cosine: float, best_bm25: float, mode: str) -> bool:
        """Abstention gate: short topic queries need research vocabulary, others the calibrated score rule."""
        short = config.SHORT_QUERY
        if mode == "topic" and len(self.vocabulary.terms(query)) <= short["max_terms"]:
            needed = max(1, round(short["min_title_share"] * len(self.papers)))
            return best_cosine >= short["min_cosine"] and self.vocabulary.rarest(query) >= needed
        return confident(best_cosine, best_bm25, mode)

    @classmethod
    def load(cls, encoder: Encoder | None = None) -> "Retriever":
        from papermentor.dataio.store import load_index
        from papermentor.retrieval.encoder import Specter2Encoder
        papers, vectors = load_index()
        return cls(papers, vectors, encoder or Specter2Encoder())

    def areas(self) -> list[str]:
        return sorted(self.papers["primary_area"].dropna().unique())

    def search(self, query: str, area: str | None = None, per_side: int = config.COMPARE_PER_SIDE) -> SearchResult:
        query_vector, mode = self.encoder.encode_query(query)
        cosine = self.vectors @ query_vector
        lexical = self.bm25.scores(query)
        fused = reciprocal_rank_fusion(cosine, lexical)
        if area:
            fused = np.where(self.papers["primary_area"].to_numpy() == area, fused, -np.inf)

        order = np.argsort(-fused)
        order = order[np.isfinite(fused[order])]
        gate_pool = order[: config.GATE_POOL]
        result = SearchResult(query=query, mode=mode, ranked_ids=self.papers.loc[order[:50], "paper_id"].tolist())
        if len(gate_pool) == 0 or not self.answerable(query, cosine[gate_pool].max(), lexical[gate_pool].max(), mode):
            result.abstained = True
            result.message = ("No sufficiently similar ICLR 2026 papers were found, so I cannot say how reviewers "
                              "would perceive this. Try describing a machine learning research topic or paste an abstract.")
            return result

        # Each side is ranked over the whole corpus: strong papers are only ~6% of submissions and would be
        # crowded out of a shared top-N list. The relevance floor keeps both sides on-topic.
        floor = cosine[gate_pool].max() - config.RELEVANCE_MARGIN[mode]
        on_topic = order[cosine[order] >= floor]
        for name, bucket in (("strong", result.strong), ("weak", result.weak)):
            for i in on_topic[self.sides[on_topic] == name][:per_side]:
                bucket.append(self._hit(i, cosine[i], fused[i]))

        result.top_areas = list(self.papers.loc[order[:30], "primary_area"].value_counts().head(3).items())
        short = [name for name, hits in (("accepted", result.strong), ("rejected", result.weak))
                 if len(hits) < config.MIN_PER_SIDE]
        if short:
            result.message = f"Few comparable {' and '.join(short)} papers for this topic; treat the comparison with caution."
        return result

    def _hit(self, i: int, cosine: float, fused: float) -> Hit:
        row = self.papers.iloc[i]
        return Hit(paper_id=row["paper_id"], title=row["title"], url=row["url"], primary_area=row["primary_area"],
                   tier=row["tier"], mean_rating=row["mean_rating"], ratings=list(row["ratings"]),
                   cosine=round(float(cosine), 4), fused=round(float(fused), 5))
