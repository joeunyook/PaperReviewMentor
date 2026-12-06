"""Parser tests on a small hand-made forum in the OpenReview v2 format."""
from papermentor.dataio import parse

PREFIX = "ICLR.cc/2026/Conference/Submission7"


def reply(kind, note_id, content, signature, replyto="p1"):
    return {"id": note_id, "replyto": replyto, "invitations": [f"{PREFIX}/-/{kind}"],
            "signatures": [signature], "content": {k: {"value": v} for k, v in content.items()}}


FORUM = {
    "id": "p1", "number": 7,
    "content": {"title": {"value": "A Paper"}, "abstract": {"value": "We study X."},
                "primary_area": {"value": "reinforcement learning"}, "venue": {"value": "ICLR 2026 Oral"}},
    "details": {"replies": [
        reply("Official_Review", "r1", {"strengths": "Clear.", "weaknesses": "Few baselines.",
                                        "rating": "8: accept, good paper", "confidence": 4}, f"{PREFIX}/Reviewer_Ab"),
        reply("Official_Review", "r2", {"strengths": "Novel.", "weaknesses": "No ablation.", "rating": 6},
              f"{PREFIX}/Reviewer_Cd"),
        reply("Official_Comment", "c1", {"comment": "We added baselines."}, f"{PREFIX}/Authors", replyto="r1"),
        reply("Official_Comment", "c2", {"comment": "Thanks."}, f"{PREFIX}/Reviewer_Ab"),  # not an author
        reply("Meta_Review", "m1", {"metareview": "Strong paper."}, f"{PREFIX}/Area_Chair_x"),
        reply("Decision", "d1", {"decision": "Accept (Oral)"}, "ICLR.cc/2026/Conference/Program_Chairs"),
    ]},
}


def test_parse_forum():
    out = parse.parse_forum(FORUM, "accepted")
    paper = out["paper"]
    assert paper["tier"] == "oral" and paper["decision"] == "Accept (Oral)"
    assert paper["ratings"] == [8.0, 6.0] and paper["mean_rating"] == 7.0
    assert paper["url"] == "https://openreview.net/forum?id=p1"
    assert [r["reviewer"] for r in out["reviews"]] == ["Reviewer_Ab", "Reviewer_Cd"]
    assert out["reviews"][0]["weaknesses"] == "Few baselines."
    assert [r["note_id"] for r in out["responses"]] == ["c1"]  # only author comments count as rebuttals
    assert out["responses"][0]["replyto"] == "r1"
    assert out["meta_reviews"][0]["metareview"] == "Strong paper."


def test_score_and_filter():
    assert parse.score("6: marginally above") == 6.0 and parse.score(None) is None
    paper = parse.parse_forum(FORUM, "accepted")["paper"]
    assert parse.keep_paper(paper)
    assert not parse.keep_paper({**paper, "max_rating": 2.0})   # every reviewer rejected
    assert not parse.keep_paper({**paper, "n_reviews": 1})


def test_clean_keywords():
    assert parse.clean_keywords(["LLMs; Benchmark", "benchmark", " RL "]) == ["llms", "benchmark", "rl"]
    assert parse.clean_keywords(None) == []


def test_tier_from_venue_when_no_decision():
    assert parse.tier(None, "ICLR 2026 Poster") == "poster"
    assert parse.tier("Reject", "Submitted to ICLR 2026") == "reject"
