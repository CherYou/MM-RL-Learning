"""Query-focused passage selection for browsed papers and web pages.

Ranks fixed-size chunks of the raw browse text with a small in-process BM25
and returns the opening (title/abstract) plus the highest-scoring passages,
in document order, under a character budget. No LLM call and no network.

The output is a pure function of ``(text, query, budget)``, so identical
browses render byte-identical tool messages (prompt-cache friendly), while
the raw text itself stays query-agnostic and can be cached and reused across
queries (PaperDB.full_text, browse disk cache).
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter

__all__ = ["select_query_passages", "query_excerpt_enabled"]

_FOCUS_PREFIX_RE = re.compile(r"^\s*\[Focus query\][^\n]*\n+", re.I)
_TRUNC_MARK_RE = re.compile(r"\n*\[\.\.\. content truncated \.\.\.\]\s*$")
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+.+|(?:\d+(?:\.\d+){0,3}|[IVX]{1,5})\.?\s+[A-Z][^\n]{2,80})$"
)
_REFS_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:\d+\.?\s*)?(?:references|bibliography|参考文献)\s*$", re.I
)
_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[一-鿿]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")

_STOP = frozenset(
    """a an the and or of to in on for with by from as at is are was were be been
    being this that these those it its into via over under than then their there
    which what when where who whom how why do does did can could should would may
    might will shall not no nor but if so such also more most other some any each
    all both about across between within without using use used based our we you
    they them he she his her paper papers work study studies approach approaches
    method methods propose proposed show shows survey review e g i etc""".split()
)


def query_excerpt_enabled() -> bool:
    raw = os.getenv("BROWSE_QUERY_EXCERPT_ENABLED", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    for tok in _WORD_RE.findall((text or "").lower()):
        if tok[0] >= "一":
            # CJK run: character bigrams (unigram if single char)
            if len(tok) == 1:
                out.append(tok)
            else:
                out.extend(tok[i : i + 2] for i in range(len(tok) - 1))
            continue
        if len(tok) < 2 or tok in _STOP or tok.isdigit():
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]
        out.append(tok)
    return out


def _clean(text: str) -> str:
    text = _FOCUS_PREFIX_RE.sub("", text or "", count=1)
    text = _TRUNC_MARK_RE.sub("", text)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _drop_references(lines: list[str]) -> list[str]:
    # Only cut a references heading in the back half, so a short "References"
    # line near the top (e.g. a nav menu) does not swallow the page.
    start = len(lines) // 2
    for idx in range(start, len(lines)):
        if _REFS_RE.match(lines[idx].strip()):
            return lines[:idx]
    return lines


def _split_long(par: str, limit: int) -> list[str]:
    if len(par) <= limit:
        return [par]
    pieces: list[str] = []
    buf = ""
    for sent in _SENT_SPLIT_RE.split(par):
        if buf and len(buf) + 1 + len(sent) > limit:
            pieces.append(buf)
            buf = ""
        while len(sent) > limit:
            pieces.append(sent[:limit])
            sent = sent[limit:]
        buf = f"{buf} {sent}".strip()
    if buf:
        pieces.append(buf)
    return pieces


def _chunk(body: str, chunk_chars: int) -> list[tuple[str, str]]:
    """Return ``(section_heading, chunk_text)`` pairs in document order."""
    lines = _drop_references(body.split("\n"))
    chunks: list[tuple[str, str]] = []
    heading = ""
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if buf:
            text = " ".join(" ".join(buf).split())
            if len(text) >= 40:
                for piece in _split_long(text, chunk_chars):
                    chunks.append((heading, piece))
        buf, buf_len = [], 0

    for raw in lines:
        line = raw.strip()
        if not line:
            if buf_len >= chunk_chars // 2:
                flush()
            continue
        if len(line) <= 90 and _HEADING_RE.match(line):
            flush()
            heading = line.lstrip("#").strip()[:80]
            continue
        if buf_len and buf_len + len(line) > chunk_chars:
            flush()
        buf.append(line)
        buf_len += len(line) + 1
    flush()
    return chunks


def _bm25(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> list[float]:
    n = len(docs)
    if not n or not query_tokens:
        return [0.0] * n
    avgdl = sum(len(d) for d in docs) / n or 1.0
    df: Counter[str] = Counter()
    for d in docs:
        df.update(set(d))
    q = Counter(query_tokens)
    scores: list[float] = []
    for d in docs:
        tf = Counter(d)
        dl = len(d) or 1
        s = 0.0
        for term, qf in q.items():
            f = tf.get(term)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += qf * idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores


def select_query_passages(
    text: str,
    query: str,
    *,
    max_chars: int = 6000,
    head_chars: int = 1200,
    chunk_chars: int = 700,
) -> str:
    """Return the opening plus the passages most relevant to ``query``.

    Falls back to the plain leading excerpt when the text already fits, the
    query is empty, or nothing in the body matches the query.
    """
    body = _clean(text).strip()
    if not body:
        return ""
    if len(body) <= max_chars:
        return body
    q_tokens = _tokens(query)

    head = body[:head_chars]
    cut = max(head.rfind("\n"), head.rfind(". "))
    if cut > head_chars // 2:
        head = head[: cut + 1]
    head = head.strip()
    rest = body[len(head):]

    chunks = _chunk(rest, chunk_chars)
    scores = _bm25(q_tokens, [_tokens(f"{h} {c}") for h, c in chunks])
    if not chunks or not any(scores):
        return body[:max_chars].rstrip() + "\n\n[... leading excerpt; no query-matching passages found ...]"

    budget = max_chars - len(head) - 120
    ranked = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    picked: list[int] = []
    used = 0
    for i in ranked:
        if scores[i] <= 0:
            break
        cost = len(chunks[i][1]) + len(chunks[i][0]) + 30
        if used + cost > budget:
            continue
        picked.append(i)
        used += cost
    picked.sort()

    parts = [f"[Opening]\n{head}"]
    for i in picked:
        heading, chunk = chunks[i]
        label = f"[Passage {i + 1}/{len(chunks)}" + (f" · {heading}]" if heading else "]")
        parts.append(f"{label}\n{chunk}")
    parts.append(
        f"[Query-ranked excerpt: {len(picked)} of {len(chunks)} passages; full text cached]"
    )
    return "\n\n".join(parts)
