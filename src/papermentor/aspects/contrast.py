"""What separated similar accepted and rejected papers in the eyes of reviewers.

For each aspect: the share of similar weak papers where at least two reviewers independently criticized it
(a shared concern rather than one reviewer's view), minus the same share for similar strong papers.
Only the largest gaps are kept, each with real reviewer quotes.
"""
from dataclasses import dataclass, field

import pandas as pd

from papermentor import config

QUOTE_CHARS = 260
QUOTES_PER_ASPECT = 2

LABELS = {
    "novelty": "Novelty", "soundness": "Soundness", "performance": "Empirical gains", "scope": "Experimental scope",
    "baselines": "Baselines & comparison", "ablation": "Ablation & analysis", "clarity": "Clarity",
    "reproducibility": "Reproducibility", "significance": "Significance", "efficiency": "Efficiency",
}


@dataclass
class Quote:
    text: str
    paper_title: str
    url: str             # OpenReview forum of the paper
    reviewer: str = ""   # anonymous OpenReview id, e.g. "4VTq"
    review_url: str = ""  # link to this review inside the forum


@dataclass
class AspectGap:
    aspect: str
    label: str
    weak_share: float       # fraction of similar rejected papers with this shared concern
    strong_share: float     # same for similar accepted papers
    weak_count: int
    strong_count: int
    quotes: list[Quote] = field(default_factory=list)   # weakness points from the most similar rejected papers


def shorten(text: str, limit: int = QUOTE_CHARS) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def shared_concerns(points: pd.DataFrame, paper_ids: list[str]) -> pd.DataFrame:
    """(paper_id, aspect) pairs criticized by at least MIN_REVIEWERS different reviewers."""
    weak_points = points[points["paper_id"].isin(paper_ids) & (points["section"] == "weaknesses")]
    reviewers = weak_points.groupby(["paper_id", "aspect"])["note_id"].nunique().reset_index()
    return reviewers[reviewers["note_id"] >= config.MIN_REVIEWERS]


def concern_counts(points: pd.DataFrame, paper_ids: list[str]) -> pd.Series:
    """aspect -> number of these papers where the aspect was a shared concern."""
    return shared_concerns(points, paper_ids).groupby("aspect")["paper_id"].nunique()


def aspect_gaps(points: pd.DataFrame, strong_hits: list, weak_hits: list, top: int = config.TOP_ASPECTS) -> list[AspectGap]:
    if len(strong_hits) < config.MIN_COMPARE_PER_SIDE or len(weak_hits) < config.MIN_COMPARE_PER_SIDE:
        return []
    weak_ids = [h.paper_id for h in weak_hits]                  # in similarity order
    weak_n = concern_counts(points, weak_ids)
    strong_n = concern_counts(points, [h.paper_id for h in strong_hits])
    weak_share, strong_share = weak_n / len(weak_hits), strong_n / len(strong_hits)
    gaps = weak_share.sub(strong_share, fill_value=0).drop("other", errors="ignore").sort_values(ascending=False)

    concerned = shared_concerns(points, weak_ids)
    hit_of = {h.paper_id: h for h in weak_hits}
    results = []
    for aspect, gap in gaps.items():
        if gap < config.MIN_GAP or len(results) == top:
            break
        ids = set(concerned.loc[concerned["aspect"] == aspect, "paper_id"])
        candidates = points[(points["aspect"] == aspect) & (points["section"] == "weaknesses") & points["paper_id"].isin(ids)]
        candidates = candidates.assign(rank=candidates["paper_id"].map(weak_ids.index),
                                       too_short=candidates["text"].str.len() < 60)
        # one quote per paper, most similar rejected papers first, readable-length points preferred
        best = candidates.sort_values(["rank", "too_short"]).drop_duplicates("paper_id").head(QUOTES_PER_ASPECT)
        quotes = [Quote(shorten(row.text), hit_of[row.paper_id].title, hit_of[row.paper_id].url,
                        reviewer=str(getattr(row, "reviewer", "") or "").removeprefix("Reviewer_"),
                        review_url=f"{hit_of[row.paper_id].url}&noteId={row.note_id}")
                  for row in best.itertuples()]
        results.append(AspectGap(aspect=aspect, label=LABELS.get(aspect, aspect),
                                 weak_share=round(float(weak_share.get(aspect, 0)), 2),
                                 strong_share=round(float(strong_share.get(aspect, 0)), 2),
                                 weak_count=int(weak_n.get(aspect, 0)), strong_count=int(strong_n.get(aspect, 0)),
                                 quotes=quotes))
    return results
