"""Dense text encoders.

SPECTER2 (Singh et al., 2023) belongs to the scientific-document embedding family that OpenReview uses to
score reviewer-paper affinity. Papers are encoded as title [SEP] abstract with the proximity adapter.
Short topic queries use the ad-hoc query adapter and pasted abstracts the proximity adapter; both map into
the same space, so one paper index serves both query types.
"""
from abc import ABC, abstractmethod

import numpy as np
import torch
from adapters import AutoAdapterModel
from transformers import AutoTokenizer

from papermentor import config


class Encoder(ABC):
    """Maps papers and queries to unit-length vectors (dot product = cosine similarity)."""

    @abstractmethod
    def encode_papers(self, titles: list[str], abstracts: list[str], batch_size: int = 32) -> np.ndarray:
        ...

    @abstractmethod
    def encode_query(self, query: str) -> tuple[np.ndarray, str]:
        """Returns (vector, mode) with mode 'topic' or 'abstract'."""


def query_mode(query: str) -> str:
    return "abstract" if len(query.split()) >= config.ABSTRACT_QUERY_WORDS else "topic"


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Specter2Encoder(Encoder):
    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.tokenizer = AutoTokenizer.from_pretrained(config.ENCODER_BASE)
        self.model = AutoAdapterModel.from_pretrained(config.ENCODER_BASE)
        self.model.load_adapter(config.PAPER_ADAPTER, source="hf", load_as="proximity")
        self.model.load_adapter(config.QUERY_ADAPTER, source="hf", load_as="adhoc_query")
        self.model.set_active_adapters("proximity")
        self.model.to(self.device).eval()

    @torch.no_grad()
    def _encode(self, texts: list[str], adapter: str, batch_size: int = 32) -> np.ndarray:
        self.model.set_active_adapters(adapter)
        chunks = []
        for start in range(0, len(texts), batch_size):
            inputs = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                    max_length=512, return_tensors="pt", return_token_type_ids=False)
            output = self.model(**inputs.to(self.device))
            chunks.append(output.last_hidden_state[:, 0].float().cpu().numpy())   # [CLS] embedding
        vectors = np.concatenate(chunks)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def encode_papers(self, titles, abstracts, batch_size=32):
        texts = [f"{t or ''}{self.tokenizer.sep_token}{a or ''}" for t, a in zip(titles, abstracts)]
        return self._encode(texts, "proximity", batch_size)

    def encode_query(self, query):
        mode = query_mode(query)
        return self._encode([query], "proximity" if mode == "abstract" else "adhoc_query")[0], mode
