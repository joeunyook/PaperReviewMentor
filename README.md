# Overview

Project Topic: A RAG research assistant that helps junior authors see examples of good (accepted as oral, spotlight, or with high scores) vs. weak (borderline rejected) papers before submission by showing what peer reviewers in the community identified as strengths and weaknesses in similar papers of their topic. The user query specifies a research topic or the full tentative abstract, for example, “offline RL benchmarks,” then system retrieves comparable papers with their OpenReview reviews, rebuttals, and decisions. The idea is to intuitively retreive the community's perceptions based on human reviews, with direct OpenReview links to good and bad papers.

Dataset: I used the ICLR 2026 public dataset from OpenReview (13,420 papers) as ICLR is one of the very few conferences that release rejected papers.
* Dropped: withdrawn and desk rejected papers, papers with fewer than 2 reviews, and papers every reviewer rejected (because clear rejection will not teach anything useful.
* Preprocessed: each review split into points, each point labelled with a review aspect by an LLM.
* In this repo under /data folder : papers, labelled review points, SPECTER2 vectors are all there
* This repo runs without API key so retrieval works fully, but not LLM summary (see below pipeline diagram for more information)


## Coding Tool and Resource Disclosure

For most of the coding tasks I used Claude Code (Claude Opus 5.5). Regarding LLM usage inside the system, I used Claude Haiku 5.5 as an LLM labeller for preprocessing the ICLR 2026 reviews, and Claude Sonnet 5.5 for the LLM summary, which generates a summary every time the summary button is clicked. For the rubric evaluation (Q4), I used Gemini 3.5 Flash as the LLM judge. All of these models are accessed through OpenRouter. For the embedding model, I used SPECTER2 (Singh et al., 2023). I used mermaid to generate the diagram below. All of the writing for the assignment questions was written by myself. I have checked that the generated code aligns with my own understanding and design intentions

## Pipeline

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontSize": "28px", "fontFamily": "Helvetica, Arial, sans-serif", "lineColor": "#8C8C8C"}, "flowchart": {"nodeSpacing": 50, "rankSpacing": 70, "padding": 24, "wrappingWidth": 460}}}%%
flowchart LR
    Q["<b>Query</b><br/>“offline RL benchmarks”"]
    G1["<b>Gate 1 · Retrieve</b><br/>Accepted vs Rejected papers<br/>+ OpenReview links"]
    G2["<b>Gate 2 · Compare</b><br/>Top-3 review aspects separating<br/>Accepted vs Rejected<br/>+ verbatim reviewer quotes"]
    L["<b>LLM summary</b><br/>(needs LLM API)"]
    T["<b>Review aspects</b><br/>novelty · soundness · baselines<br/>clarity · reproducibility · etc"]

    Q --> G1 --> G2 --> L
    T --> G2
    linkStyle default stroke:#8C8C8C,stroke-width:3px

    classDef query fill:#FFFFFF,stroke:#222222,stroke-width:3px,color:#111111
    classDef blue fill:#B3DDF0,stroke:#1F77A8,stroke-width:3px,color:#111111
    classDef orange fill:#FAD7A8,stroke:#C77A1A,stroke-width:3px,color:#111111
    classDef red fill:#F8D7D5,stroke:#B5443A,stroke-width:3px,color:#111111,stroke-dasharray:8 6
    classDef source fill:#FFFFFF,stroke:#222222,stroke-width:2px,color:#111111
    class Q query
    class G1 blue
    class G2 orange
    class L red
    class T source
```

* Preprocessing was done once offline and reviews were split into 103,503 points of strengths and weaknesses, then every
  paper was embedded with SPECTER2.
* For query understanding I used SPECTER2 (Singh et al., 2023) which is a small embedding model (110M parameters) trained on scientific papers and their citations. BM25 keyword search runs alongside to catch exact terms such as method names. This query processing was inspired by ICLR 2027 reviewer bidding process, which I believe used embedding-based similarity of paper titles and abstracts.
* There are core axis, (I will call them "Review Aspects") and I adopted from the ASAP-Review taxonomy (Yuan, Liu and Neubig, 2022), which used 10 aspects: novelty, soundness, empirical gains, experimental scope, baselines, ablation, clarity, reproducibility,
  significance, efficiency. The LLM choose the label of each reviewers quote on strengths and weaknesses
* **Gate 1 · Retrieve** (no LLM needed (i.e. no API): returns similar **Accepted** papers (oral, or poster with mean
  rating 6.5 or more) and **Borderline rejected** papers (mean rating 4.5 or more), each with its OpenReview link.
  Queries with no similar papers are refused.
* **Gate 2 · Compare** (still no LLM at query time): counts, for each aspect, the papers where at least two reviewers raised
  it, and shows the 3 aspects with the largest gap between rejected and accepted papers, with quotes linked to the
  exact review.
* **LLM summary** (button, **requires an API key** and this repo does not include it - but will be shown in class demo): short tips that cite only the reviewers, quotes and counts on the page. I made the format precisely so zero hallucination. 

## Written answers and slides

* Q1 to Q4 answers: [docs/answers.pdf](docs/answers.pdf)
* Q5 slides: [docs/slides.pdf](docs/slides.pdf)

## How to use

1. Clone the repository (the data needed to run is included) and install it with Python 3.10 or newer:
   ```bash
   git clone <repository-url> && cd <repository-folder>
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[dev]"
   ```
2. Start the web demo. The first start downloads the SPECTER2 model (about 440 MB) automatically.
   ```bash
   python app.py        # open http://127.0.0.1:7860
   ```
3. Type a research topic or paste an abstract and click **Ask**. Click **Summarize tips with LLM** for the summary.

Command line instead of the web page: `python scripts/ask.py "offline RL benchmarks"`. Unit tests: `pytest`.

**API key.** Everything except the LLM summary and the LLM judge runs without a key. For those, run
`python scripts/init_secrets.py` and set `OPENROUTER_API_KEY` in the file it creates outside the repository, or
export it. A temporary key can be provided on request.

**Where an LLM is used:** aspect labelling (`scripts/tag_reviews.py`, offline), the summary button
(`src/papermentor/generation/answer.py`) and the rubric judge (`src/papermentor/evaluation/judge.py`). Models are set
in `src/papermentor/config.py`.

## Evaluation

Each result in the written answers comes from one script and is saved in `results/`.

| Question | Code | Output in `results/` |
|---|---|---|
| Q2 Precision@10 and abstention | `python scripts/evaluate_retrieval.py` | `retrieval_eval.csv`, `retrieval_summary.json` |
| Q3 rubric | `src/papermentor/evaluation/rubric.py` | |
| Q4 system answers | `python scripts/generate_responses.py` | `rubric_responses.jsonl` |
| Q4 LLM judge | `python scripts/judge_responses.py` | `rubric_llm_scores.csv`, `rubric_llm_reasons.csv` |
| Q4 human vs LLM agreement | `python scripts/compare_scores.py` | `rubric_agreement.csv`, `rubric_all_scores.csv` |

Evaluation queries and ground truth are in `data/eval/`. Manual scores are in `results/rubric_human_scores.csv`.
The abstention thresholds were checked with `scripts/calibrate_gate.py` on separate calibration queries.

## Data

Committed (67 MB): `data/processed/ICLR.cc_2026_Conference/papers.parquet`, `review_points.parquet` and
`data/index/ICLR.cc_2026_Conference/` (SPECTER2 vectors). Only public, anonymous OpenReview content is used.
Rebuilding from OpenReview is optional and needs an account:

```bash
python scripts/fetch_openreview.py && python scripts/build_dataset.py && python scripts/build_index.py
python scripts/tag_reviews.py && python scripts/build_review_points.py
```

## File tree

```
├── app.py                  web demo
├── pyproject.toml          package and dependencies
├── .env.example            names of the required secrets (template only)
├── src/papermentor/
│   ├── config.py           paths, models, thresholds
│   ├── credentials.py      secrets from the environment or a private file
│   ├── pipeline.py         query to retrieval, aspect comparison and summary
│   ├── dataio/             OpenReview download, parsing, storage
│   ├── retrieval/          SPECTER2, BM25, rank fusion, abstention gate
│   ├── aspects/            review points, aspect labels, accepted vs rejected comparison
│   ├── llm/                LLM client interface and OpenRouter implementation
│   ├── generation/         evidence, summary writer, grounding check
│   └── evaluation/         Precision@k, rubric, LLM judge, agreement
├── scripts/                pipeline steps, command line, evaluations
├── tests/                  unit tests
├── data/                   processed data, index, evaluation queries
├── results/                evaluation outputs
└── docs/                   answers and slides (PDF)
```

## Resources

* SPECTER2: Singh et al., "SciRepEval", EMNLP 2023. Models `allenai/specter2_base`, `allenai/specter2` and
  `allenai/specter2_adhoc_query`, loaded with the `adapters` library.
* BM25 with `rank-bm25`. Reciprocal rank fusion: Cormack, Clarke and Buettcher, SIGIR 2009.
* Review aspects adapted from ASAP-Review: Yuan, Liu and Neubig, "Can We Automate Scientific Reviewing?", JAIR 2022.
* Data: ICLR 2026 on OpenReview, collected with `openreview-py`.
* LLM access through OpenRouter. Web interface with Gradio.
