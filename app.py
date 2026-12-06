"""Web interface for the live demo.

    python app.py          # then open http://127.0.0.1:7860
"""
import re
from html import escape

import gradio as gr

from papermentor import config
from papermentor.pipeline import PaperMentor

mentor = PaperMentor.load()
AREAS = ["(all areas)"] + mentor.retriever.areas()

EXAMPLES = [
    ["offline reinforcement learning benchmarks", "(all areas)"],
    ["parameter-efficient fine-tuning with LoRA", "(all areas)"],
    ["jailbreak attacks on large language models", "(all areas)"],
]

CSS = """
.prose, .prose p, .prose li { font-size: 18px !important; line-height: 1.5; }
.pm-columns { display: flex; gap: 20px; margin: 10px 0 24px 0; }
.pm-column { flex: 1; border-radius: 12px; padding: 14px 18px; border: 3px solid; }
.pm-accepted { background: #EAF6FB; border-color: #1F77A8; }
.pm-rejected { background: #FDF0EF; border-color: #B5443A; }
.pm-column h2 { margin: 0 0 10px 0; font-size: 26px; color: #111; }
.pm-paper { margin: 10px 0; font-size: 18px; line-height: 1.35; }
.pm-paper a { font-weight: 600; color: #111; text-decoration: none; }
.pm-paper a:hover { text-decoration: underline; }
.pm-badge { display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: 14px; font-weight: 700;
         margin-right: 6px; vertical-align: 2px; }
.pm-oral { background: #F2B705; color: #111; }
.pm-poster { background: #1F77A8; color: #fff; }
.pm-reject { background: #B5443A; color: #fff; }
.pm-gaps h2 { font-size: 26px; margin: 8px 0 12px 0; }
.pm-gap { border-left: 6px solid #C77A1A; background: #FFF6EA; border-radius: 8px; padding: 12px 18px; margin: 14px 0; }
.pm-gap h3 { margin: 0 0 6px 0; font-size: 22px; }
.pm-gap .pm-count { font-weight: 400; font-size: 18px; color: #444 !important; }
.pm-quote { font-size: 17px; line-height: 1.45; margin: 10px 0 0 0; }
.pm-quote a { font-size: 15px; color: #1F77A8 !important; }
.pm-llm-btn { background: linear-gradient(90deg, #1F77A8, #6B4FA0) !important; color: #fff !important;
              font-size: 18px !important; font-weight: 700 !important; border: none !important; border-radius: 10px !important; }
.pm-summary { background: #F3EFFA; border: 3px solid #6B4FA0; border-radius: 12px; padding: 6px 18px; margin: 8px 0 18px 0; }
.pm-summary, .pm-summary * { color: #111 !important; }
.pm-summary a { color: #1F77A8 !important; font-weight: 600; }
.pm-column, .pm-column *, .pm-gap, .pm-gap h3, .pm-quote { color: #111 !important; }   /* dark text on light cards, also in dark mode */
.pm-column a, .pm-column a:visited { color: #111 !important; }
.pm-column .pm-badge.pm-poster, .pm-column .pm-badge.pm-reject { color: #fff !important; }
"""


def paper_column(title: str, css_class: str, hits) -> str:
    rows = "".join(
        f'<div class="pm-paper"><span class="pm-badge pm-{h.tier}">{h.tier.upper()} ({h.mean_rating:.1f})</span>'
        f'<a href="{escape(h.url)}" target="_blank">{escape(h.title)}</a></div>'
        for h in hits[: config.SHOW_PER_SIDE])
    return f'<div class="pm-column {css_class}"><h2>{title}</h2>{rows}</div>'


def plain(text: str) -> str:
    """Drop markdown markers from a quoted review point for display (the words are unchanged)."""
    return re.sub(r"^\s*([-*•]|\d+[.)])\s+", "", text.replace("**", "").replace("__", ""))


def gaps_html(response) -> str:
    r = response.result
    if not response.gaps:
        return ""
    cards, n = [], 0
    for gap in response.gaps:
        quotes = []
        for quote in gap.quotes:
            n += 1
            who = f"Reviewer {escape(quote.reviewer)}" if quote.reviewer else "Reviewer"
            quotes.append(f'<div class="pm-quote">[{n}] “{escape(plain(quote.text))}”<br/>'
                          f'<a href="{escape(quote.review_url or quote.url)}" target="_blank">— {who} · '
                          f'{escape(quote.paper_title)}</a></div>')
        cards.append(f'<div class="pm-gap"><h3>{escape(gap.label)} <span class="pm-count">· shared concern in '
                     f'{gap.weak_count}/{len(r.weak)} rejected vs {gap.strong_count}/{len(r.strong)} accepted</span></h3>'
                     + "".join(quotes) + "</div>")
    return '<div class="pm-gaps"><h2>What separated similar papers</h2>' + "".join(cards) + "</div>"


def display(text: str, response) -> str:
    """Citations [Q3] become clickable [3] links to that review, matching the quote numbers on the page."""
    links = [q.review_url or q.url for gap in response.gaps for q in gap.quotes]
    def link(match):
        i = int(match.group(1)) - 1
        return f"[[{i + 1}]]({links[i]})" if 0 <= i < len(links) else f"[{i + 1}]"
    return re.sub(r"\[Q(\d+)\]", link, text)


def answer(query: str, area: str):
    """Ask: retrieval and aspect comparison only (no LLM, under a second)."""
    hidden = gr.update(visible=False)
    if not query.strip():
        return "Describe your research topic or paste your abstract.", "", "", None, hidden, hidden
    response = mentor.ask(query, area=None if area == "(all areas)" else area, summarize=False)
    r = response.result
    if r.abstained:
        return response.to_markdown(), "", "", None, hidden, hidden
    head = (f"Compared with **{len(r.strong)} similar accepted** and **{len(r.weak)} similar borderline rejected** "
            f"ICLR 2026 papers <sub>({response.seconds:.1f} s)</sub>")
    if r.message:
        head += f"\n\n_Note: {r.message}_"
    papers = ('<div class="pm-columns">' + paper_column("Accepted", "pm-accepted", r.strong)
              + paper_column("Borderline rejected", "pm-rejected", r.weak) + "</div>")
    can_summarize = gr.update(visible=bool(response.gaps))
    return head, papers, gaps_html(response), response, can_summarize, gr.update(value="", visible=False)


def summarize(response):
    """LLM tips grounded only in the reviews shown on the page."""
    if response is None:
        return gr.update(value="", visible=False)
    if mentor.writer.llm is None:
        text = "The LLM summary needs an OpenRouter API key (see README). Everything else on this page works without it."
    else:
        text, _ = mentor.writer.write(response.result, response.gaps)
    return gr.update(value=display(text, response), visible=True)


with gr.Blocks(title="PaperReviewMentor") as demo:
    gr.HTML(f"<style>{CSS}</style>")
    gr.Markdown("# PaperReviewMentor\nHow did ICLR 2026 reviewers judge papers like yours? "
                "Similar accepted vs borderline rejected papers, and the concerns that separated them.")
    with gr.Row():
        query = gr.Textbox(label="Your research topic or abstract", lines=3, scale=4)
        area = gr.Dropdown(AREAS, value="(all areas)", label="ICLR primary area (optional)", scale=1)
    ask = gr.Button("Ask", variant="primary")
    state = gr.State(None)
    head = gr.Markdown()
    llm_button = gr.Button("✨ Summarize tips with LLM (from these human reviews)", elem_classes="pm-llm-btn", visible=False)
    summary = gr.Markdown(visible=False, elem_classes="pm-summary")
    papers = gr.HTML()
    gaps = gr.HTML()
    gr.Examples(EXAMPLES, inputs=[query, area])
    outputs = [head, papers, gaps, state, llm_button, summary]
    ask.click(answer, inputs=[query, area], outputs=outputs)
    query.submit(answer, inputs=[query, area], outputs=outputs)
    llm_button.click(summarize, inputs=state, outputs=summary)

if __name__ == "__main__":
    demo.launch()
