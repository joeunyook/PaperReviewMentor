"""BM25 over title + abstract + keywords: catches exact terms (method names, acronyms) that dense
embeddings can blur."""
import re

import numpy as np
from rank_bm25 import BM25Okapi

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the this to we
with our these their which using use via based new paper propose proposed show results method approach""".split())


QUESTION_WORDS = set("how what why who whom where when which you your i me my do does can could should would".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in STOPWORDS]


class BM25Index:
    def __init__(self, documents: list[str]):
        self.bm25 = BM25Okapi([tokenize(doc) for doc in documents])

    def scores(self, query: str) -> np.ndarray:
        return np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)


def stem(token: str) -> str:
    """Plural to singular, enough to match "transformers" with "transformer"."""
    return token[:-1] if len(token) > 3 and token.endswith("s") and not token.endswith("ss") else token


class TitleVocabulary:
    """How many papers use each term in their title or keywords: a short query is on-topic only if all its terms
    are established research vocabulary (e.g. "LoRA", "GNN"), not everyday words (e.g. "weather", "pizza")."""

    def __init__(self, documents: list[str]):
        self.counts: dict[str, int] = {}
        for doc in documents:
            for term in {stem(t) for t in tokenize(doc)}:
                self.counts[term] = self.counts.get(term, 0) + 1

    @staticmethod
    def terms(query: str) -> list[str]:
        return [stem(t) for t in tokenize(query) if t not in QUESTION_WORDS]

    def rarest(self, query: str) -> int:
        """Paper count of the query's least used term (0 if it has no content terms)."""
        return min((self.counts.get(t, 0) for t in self.terms(query)), default=0)
