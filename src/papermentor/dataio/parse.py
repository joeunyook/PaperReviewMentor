"""Turn raw OpenReview forums into four tables: papers, reviews, author responses, meta-reviews.

Field names follow the ICLR review form, but every content field is kept in `fields`
so a form change between years does not lose data.
"""
import re

from papermentor import config

REVIEW, META_REVIEW, DECISION, COMMENT = "Official_Review", "Meta_Review", "Decision", "Official_Comment"
REVIEW_TEXT_FIELDS = ("summary", "strengths", "weaknesses", "questions")
REVIEW_SCORE_FIELDS = ("rating", "confidence", "soundness", "presentation", "contribution")


def value(content: dict, key: str):
    """OpenReview v2 wraps every field as {"value": ...}."""
    item = (content or {}).get(key)
    return item.get("value") if isinstance(item, dict) else item


def plain(content: dict) -> dict:
    return {key: value(content, key) for key in content or {}}


def score(raw):
    """Numeric score from an int or a label such as '6: marginally above the acceptance threshold'."""
    if isinstance(raw, (int, float)):
        return float(raw)
    match = re.match(r"\s*(-?\d+(?:\.\d+)?)", str(raw or ""))
    return float(match.group(1)) if match else None


def clean_keywords(raw) -> list[str]:
    """Author keywords: split 'a; b' strings, lowercase, strip, de-duplicate in order."""
    items = raw if isinstance(raw, list) else [raw or ""]
    words = [part.strip().lower() for item in items for part in re.split(r"[;,]", str(item))]
    return list(dict.fromkeys(word for word in words if word))


def reply_type(reply: dict) -> str:
    invitations = reply.get("invitations") or []
    return invitations[0].split("/-/")[-1] if invitations else ""


def is_author(reply: dict) -> bool:
    return any(signature.endswith("/Authors") for signature in reply.get("signatures") or [])


def tier(decision: str | None, venue: str | None) -> str:
    """oral / spotlight / poster / reject / other, from the decision note or the venue string."""
    text = f"{decision or ''} {venue or ''}".lower()
    for name in ("oral", "spotlight", "poster"):
        if name in text:
            return name
    return "reject" if "reject" in text else "other"


def parse_forum(record: dict, group: str) -> dict:
    """One raw forum -> {"paper": row, "reviews": [...], "responses": [...], "meta_reviews": [...]}."""
    content = record.get("content") or {}
    replies = (record.get("details") or {}).get("replies") or []
    paper_id = record["id"]

    reviews, responses, meta_reviews, decision = [], [], [], None
    for reply in replies:
        kind, fields = reply_type(reply), plain(reply.get("content"))
        base = {"paper_id": paper_id, "note_id": reply["id"], "replyto": reply.get("replyto")}
        if kind == REVIEW:
            reviews.append({
                **base,
                "reviewer": (reply.get("signatures") or [""])[0].split("/")[-1],  # anonymous id, e.g. Reviewer_AbCd
                **{name: fields.get(name) for name in REVIEW_TEXT_FIELDS},
                **{name: score(fields.get(name)) for name in REVIEW_SCORE_FIELDS},
                "fields": fields,
            })
        elif kind == COMMENT and is_author(reply):
            responses.append({**base, "title": fields.get("title"), "comment": fields.get("comment")})
        elif kind == META_REVIEW:
            meta_reviews.append({**base, "metareview": fields.get("metareview"), "fields": fields})
        elif kind == DECISION:
            decision = fields.get("decision")

    ratings = [r["rating"] for r in reviews if r["rating"] is not None]
    venue = value(content, "venue")
    paper = {
        "paper_id": paper_id,
        "number": record.get("number"),
        "group": group,
        "title": value(content, "title"),
        "abstract": value(content, "abstract"),
        "keywords": clean_keywords(value(content, "keywords")),
        "primary_area": value(content, "primary_area"),
        "venue": venue,
        "decision": decision,
        "tier": tier(decision, venue),
        "n_reviews": len(reviews),
        "ratings": ratings,
        "mean_rating": sum(ratings) / len(ratings) if ratings else None,
        "max_rating": max(ratings) if ratings else None,
        "url": config.FORUM_URL.format(paper_id),
    }
    return {"paper": paper, "reviews": reviews, "responses": responses, "meta_reviews": meta_reviews}


def keep_paper(paper: dict) -> bool:
    """Drop papers that teach nothing: too few reviews, or every reviewer said reject / strong reject."""
    if paper["n_reviews"] < config.MIN_REVIEWS:
        return False
    return paper["max_rating"] is not None and paper["max_rating"] > config.HOPELESS_MAX_RATING
