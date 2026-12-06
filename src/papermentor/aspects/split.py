"""Split a review's strengths / weaknesses text into individual points (no LLM).

Reviewers write numbered lists, dashes, bold headers or plain paragraphs. A new point starts at a
list marker; lines without one (quotes, wrapped text) continue the current point. Text with no list
markers is split on blank lines, or kept as a single point.
"""
import re

MARKER = re.compile(r"^\s*(?:\(?\d{1,2}[.)]|[-*•▪●]|\*\*[^*]{2,60}\*\*\s*[:.]?)\s*")
MIN_POINT_CHARS = 25     # shorter fragments are merged into the previous point
MAX_POINTS = 15          # per section; beyond this reviews are usually line-wrapped prose


# a reference list: "References:" / "**References**" / "## Reference" directly followed by [1] or 1.
REFERENCES = re.compile(r"^[-#*\s]*(?:references?|citations?)[\s*:#]*\[?1[\].]", re.IGNORECASE)
INTRO = re.compile(r"^(?:i|we)\s+(?:discuss|list|summari[sz]e|outline|describe|have)\b.{0,80}(?:weakness|strength|concern|issue|below)",
                   re.IGNORECASE)


def is_header(chunk: str) -> bool:
    """A heading or intro sentence that announces points instead of making one."""
    stripped = chunk.strip("#*-_ ")
    return (len(stripped) < 60 and stripped.endswith(":")) or (len(stripped) < 140 and bool(INTRO.match(stripped)))


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def split_points(text: str | None) -> list[str]:
    if not text or not text.strip():
        return []
    lines = [line for line in text.splitlines()]
    if sum(bool(MARKER.match(line)) for line in lines) >= 2:
        chunks, current = [], []
        for line in lines:
            if MARKER.match(line) and current:
                chunks.append("\n".join(current))
                current = []
            current.append(line)
        chunks.append("\n".join(current))
    else:
        chunks = re.split(r"\n\s*\n", text)

    points, header = [], ""
    for chunk in map(clean, chunks):
        if not chunk or REFERENCES.match(chunk):
            continue
        if is_header(chunk):          # "### Claims:" or "I list the weaknesses below:" -> prefix of next point
            header = f"{header} {chunk}".strip()
            continue
        chunk = f"{header} {chunk}".strip() if header else chunk
        header = ""
        if points and len(chunk) < MIN_POINT_CHARS:
            points[-1] += " " + chunk
        else:
            points.append(chunk)
    if header:                        # a trailing header with nothing after it stays as text
        if points:
            points[-1] += " " + header
        else:
            points.append(header)
    if len(points) > MAX_POINTS:  # treat as prose rather than a list
        return [clean(text)]
    return points
