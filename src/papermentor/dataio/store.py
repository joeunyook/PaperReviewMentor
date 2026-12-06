"""Locations and loaders for the processed tables and the paper index."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from papermentor import config


def table_path(name: str) -> Path:
    """papers, reviews, responses, meta_reviews or review_points."""
    return config.PROCESSED_DIR / config.VENUE_KEY / f"{name}.parquet"


def index_dir() -> Path:
    return config.INDEX_DIR / config.VENUE_KEY


def load_table(name: str) -> pd.DataFrame:
    path = table_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. See the README section 'Data' to rebuild it.")
    return pd.read_parquet(path)


def save_index(paper_ids: list[str], vectors: np.ndarray, info: dict) -> Path:
    out = index_dir()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "paper_vectors.npy", vectors.astype(np.float32))
    (out / "manifest.json").write_text(json.dumps({"paper_ids": paper_ids, **info}))
    return out


def load_index() -> tuple[pd.DataFrame, np.ndarray]:
    """Papers in index order and their unit vectors (row i of the vectors is paper i)."""
    manifest = json.loads((index_dir() / "manifest.json").read_text())
    vectors = np.load(index_dir() / "paper_vectors.npy")
    papers = load_table("papers").set_index("paper_id").loc[manifest["paper_ids"]].reset_index()
    if len(papers) != len(vectors):
        raise RuntimeError("Index and papers table are out of sync: rerun scripts/build_index.py")
    return papers, vectors
