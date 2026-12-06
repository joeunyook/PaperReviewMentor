"""Aspect gaps between similar strong and weak papers, on synthetic review points."""
from types import SimpleNamespace

import pandas as pd

from papermentor.aspects.contrast import aspect_gaps


def hit(pid):
    return SimpleNamespace(paper_id=pid, title=f"Paper {pid}", url=f"https://openreview.net/forum?id={pid}")


def point(pid, aspect, text="This is a reasonably long reviewer complaint about the paper.", section="weaknesses"):
    """The same concern from two reviewers (r1, r2): it counts as shared."""
    return [{"paper_id": pid, "note_id": f"{pid}-{r}", "section": section, "aspect": aspect, "text": text}
            for r in ("r1", "r2")]


def flat(groups):
    return [row for group in groups for row in group]


STRONG = [hit(f"s{i}") for i in range(8)]   # s4..s7 have no criticism
WEAK = [hit(f"w{i}") for i in range(8)]     # w4..w7 have no criticism
POINTS = pd.DataFrame(flat(
    [point(f"w{i}", "baselines", text=f"w{i}: no comparison to the strongest recent baseline method.") for i in range(4)]
    + [point("s0", "baselines")]                                                       # gap 4/8 - 1/8
    + [point(f"w{i}", "clarity") for i in range(2)] + [point(f"s{i}", "clarity") for i in range(2)]  # no gap
    + [point("w0", "novelty"), point("w1", "novelty")]                                   # gap 2/8
    + [point(f"w{i}", "other") for i in range(4)]                                        # never shown
    + [point(f"s{i}", "baselines", section="strengths") for i in range(4)]               # strengths ignored
))


def test_top_gaps_ranked_and_filtered():
    gaps = aspect_gaps(POINTS, STRONG, WEAK)
    assert [g.aspect for g in gaps] == ["baselines", "novelty"]
    assert (gaps[0].weak_count, gaps[0].strong_count) == (4, 1)
    assert gaps[0].weak_share == 0.5 and gaps[0].strong_share == 0.12


def test_quotes_come_from_most_similar_rejected_papers():
    quotes = aspect_gaps(POINTS, STRONG, WEAK)[0].quotes
    assert [q.text[:3] for q in quotes] == ["w0:", "w1:"]          # one quote per paper, in similarity order
    assert quotes[0].url.endswith("id=w0") and quotes[0].paper_title == "Paper w0"


def test_too_few_papers_gives_nothing():
    assert aspect_gaps(POINTS, STRONG[:7], WEAK) == []


def test_single_reviewer_complaint_is_not_a_shared_concern():
    one_reviewer = pd.DataFrame([{"paper_id": f"w{i}", "note_id": f"w{i}-r1", "section": "weaknesses",
                                  "aspect": "clarity", "text": "The notation in Section 3 is hard to follow."} for i in range(4)])
    assert aspect_gaps(one_reviewer, STRONG, WEAK) == []


def test_quotes_link_to_the_exact_review():
    points = POINTS.assign(reviewer="Reviewer_Xy12")
    quote = aspect_gaps(points, STRONG, WEAK)[0].quotes[0]
    assert quote.reviewer == "Xy12" and quote.review_url.endswith("id=w0&noteId=w0-r1")
