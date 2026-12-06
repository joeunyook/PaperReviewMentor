"""All paths, data sources, model names and thresholds in one place."""
from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                  # OpenReview downloads (rebuild only, not committed)
PROCESSED_DIR = DATA_DIR / "processed"      # parsed tables
INDEX_DIR = DATA_DIR / "index"              # SPECTER2 paper vectors
ASPECTS_DIR = DATA_DIR / "aspects"          # raw LLM aspect labels (rebuild only, not committed)
EVAL_DIR = DATA_DIR / "eval"                # evaluation inputs and ground truth
RESULTS_DIR = PROJECT_ROOT / "results"      # evaluation outputs

# --- Data source: OpenReview API v2, ICLR 2026 ---
OPENREVIEW_BASEURL = "https://api2.openreview.net"
FORUM_URL = "https://openreview.net/forum?id={}"
VENUE = "ICLR.cc/2026/Conference"
VENUE_KEY = VENUE.replace("/", "_")
VENUE_GROUPS = {
    "accepted": VENUE,
    "rejected": f"{VENUE}/Rejected_Submission",
    "withdrawn": f"{VENUE}/Withdrawn_Submission",
    "desk_rejected": f"{VENUE}/Desk_Rejected_Submission",
}
DEFAULT_GROUPS = ("accepted", "rejected")   # withdrawn / desk-rejected papers have no full review process
PAGE_SIZE = 50
MAX_RETRIES = 5
REQUEST_TIMEOUT = 60        # seconds

# --- Dataset filters ---
MIN_REVIEWS = 2
HOPELESS_MAX_RATING = 3     # drop papers whose every rating is <= this (2026 scale: 0, 2, 4, 6, 8, 10)

# --- Strong vs weak examples (ICLR 2026 tiers: oral / poster / reject) ---
STRONG_TIERS = ("oral", "spotlight")
STRONG_POSTER_MIN_MEAN = 6.5    # top ~10% of posters also count as strong
WEAK_REJECT_MIN_MEAN = 4.5      # top ~25% of rejects: borderline, reviewers were split

# --- Retrieval ---
ENCODER_BASE = "allenai/specter2_base"
PAPER_ADAPTER = "allenai/specter2"                # proximity: paper <-> paper similarity
QUERY_ADAPTER = "allenai/specter2_adhoc_query"    # short search queries, same embedding space
ABSTRACT_QUERY_WORDS = 40       # a query at least this long is treated as an abstract
RRF_K = 60                      # reciprocal rank fusion constant (Cormack et al., 2009)
GATE_POOL = 150                 # top fused candidates inspected by the abstention gate
SHOW_PER_SIDE = 6               # example papers shown per side
COMPARE_PER_SIDE = 20           # similar papers per side used for the aspect comparison
MIN_PER_SIDE = 3                # fewer than this on a side -> warning
MIN_COMPARE_PER_SIDE = 8        # the aspect comparison needs at least this many papers per side

# Abstention gate per query mode (checked with scripts/calibrate_gate.py): answer if the best SPECTER2
# cosine is strong, or moderate and confirmed by exact term matches (BM25).
GATE = {
    "topic": {"strong_cosine": 0.79, "min_cosine": 0.765, "bm25_confirm": 20.0},
    "abstract": {"strong_cosine": 0.92, "min_cosine": 0.92, "bm25_confirm": float("inf")},
}
# Short topic queries (a few words) give high cosine with almost anything, so they must also use established
# research vocabulary: every term in the titles/keywords of at least this share of papers (12 of 13,420).
SHORT_QUERY = {"max_terms": 3, "min_title_share": 0.0009, "min_cosine": 0.75}
RELEVANCE_MARGIN = {"topic": 0.08, "abstract": 0.05}   # keep papers within this cosine of the best match

# --- Aspect comparison ---
TOP_ASPECTS = 3
MIN_GAP = 0.15                  # smaller strong-vs-weak differences are noise with ~20 papers per side
MIN_REVIEWERS = 2               # a concern counts when at least this many reviewers of a paper raised it
COUNT_SECOND_ASPECT = True      # a point labelled with two aspects counts toward both

# --- LLMs (through OpenRouter, an OpenAI-compatible gateway to many model families) ---
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
TAGGER_MODEL = "anthropic/claude-haiku-5.5"       # offline: labels review points with aspects
WRITER_MODEL = "anthropic/claude-sonnet-5.5"      # online: writes the short answer for each query
WRITER_REASONING = {"effort": "low"}              # this model requires reasoning; keep it short
JUDGE_MODEL = "google/gemini-3.5-flash"           # evaluation: rubric judge from a different model family
JUDGE_REASONING = {"effort": "low"}               # this model requires reasoning; keep it short
