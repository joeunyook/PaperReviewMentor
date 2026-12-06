"""Ask from the command line (one query, or an interactive loop without arguments).

    python scripts/ask.py "offline reinforcement learning benchmarks"
    python scripts/ask.py --no-llm "diffusion model distillation"
    python scripts/ask.py
"""
import argparse

from papermentor.pipeline import PaperMentor

parser = argparse.ArgumentParser()
parser.add_argument("query", nargs="?", help="a research topic or a pasted abstract")
parser.add_argument("--area", default=None, help="restrict to one ICLR primary area")
parser.add_argument("--no-llm", action="store_true", help="skip the written summary (no API key needed)")
args = parser.parse_args()

mentor = PaperMentor.load(use_llm=not args.no_llm)


def show(query: str) -> None:
    response = mentor.ask(query, area=args.area)
    print(f"\n{response.to_markdown()}\n\n({response.seconds:.1f} s)\n")


if args.query:
    show(args.query)
else:
    while (query := input("Your topic or abstract (empty to quit): ").strip()):
        show(query)
