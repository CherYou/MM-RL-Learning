"""Shared helpers for browsing and search-result formatting.

These functions were previously duplicated between ``outline_react_agent.py``
and ``draft_leaf_agent.py``.
"""

from __future__ import annotations

import re
from typing import Any

try:
    from seer.retrieval.paper_db import Paper, PaperDB, make_paper_id
    from seer.retrieval import search as search_tools
    from seer.utils.evidence_select import query_excerpt_enabled, select_query_passages
except ImportError:  # pragma: no cover - script-style execution
    from seer.retrieval.paper_db import Paper, PaperDB, make_paper_id  # type: ignore
    from seer.retrieval import search as search_tools  # type: ignore
    from seer.utils.evidence_select import query_excerpt_enabled, select_query_passages  # type: ignore


# Truncation limits (named constants for previously magic numbers)
BROWSE_ABSTRACT_MAX_CHARS = 1200
BROWSE_RESULT_MAX_CHARS = 6000
SEARCH_RESULT_SUMMARY_CHARS = 240


def browse_excerpt(
    content: str,
    query: str,
    *,
    max_chars: int = BROWSE_RESULT_MAX_CHARS,
    head_chars: int = 1200,
) -> str:
    """Query-focused view of raw browse text for a tool message.

    The raw text stays query-agnostic in PaperDB.full_text / the browse cache;
    only the rendered view is ranked by ``query`` (local BM25, no LLM call).
    Set ``BROWSE_QUERY_EXCERPT_ENABLED=0`` to restore the old leading excerpt.
    """
    if not content:
        return ""
    if not query_excerpt_enabled():
        return content[:max_chars]
    return select_query_passages(content, query, max_chars=max_chars, head_chars=head_chars)


def clean_direct_browse_target(target: str) -> str:
    """Strip ``url:`` / ``arxiv:`` prefixes from a browse target."""
    raw = (target or "").strip()
    if raw.startswith("url:"):
        return raw.split(":", 1)[1].strip()
    if raw.startswith("arxiv:"):
        return raw.split(":", 1)[1].strip()
    return raw


def arxiv_id_from_target(target: str) -> str:
    """Extract an arXiv id from a URL, ``arxiv:<id>``, or bare id string."""
    raw = clean_direct_browse_target(target)
    if not raw:
        return ""
    match = re.search(r"arxiv\.org/(?:abs|pdf)/([^/?#]+)", raw)
    if match:
        return match.group(1).removesuffix(".pdf")
    if re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", raw):
        return raw
    return ""


def paper_from_direct_browse_target(target: str, content: str) -> Paper | None:
    """Build a ``Paper`` from a direct browse target and its raw content."""
    raw = clean_direct_browse_target(target)
    if not raw:
        return None
    arxiv_id = arxiv_id_from_target(raw)
    url = raw if raw.startswith(("http://", "https://")) else ""
    if arxiv_id and not url:
        url = f"https://arxiv.org/pdf/{arxiv_id}"
    source = "arxiv" if arxiv_id else "web"
    title = arxiv_id or url or raw
    abstract = " ".join((content or "").split())[:BROWSE_ABSTRACT_MAX_CHARS]
    paper_id = make_paper_id(arxiv_id=arxiv_id, url=url, title=title)
    if not paper_id:
        return None
    return Paper(
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        url=url,
        arxiv_id=arxiv_id,
        source=source,
        full_text=content or "",
    )


def find_paper_by_target(db: PaperDB, target: str) -> Paper | None:
    """Find a paper in ``db`` by paper_id, arxiv id, url, or title prefix."""
    needle = (target or "").strip()
    if not needle:
        return None
    paper = db.get(needle)
    if paper is not None:
        return paper
    bare = needle
    for prefix in ("arxiv:", "url:", "title:"):
        if bare.startswith(prefix):
            bare = bare[len(prefix):].strip()
            break
    if not bare:
        return None
    for paper in db.all():
        if bare == (paper.arxiv_id or "").strip() or bare == (paper.url or "").strip():
            return paper
    return None


def normalize_browse_target(paper: Paper, fallback: str) -> str:
    """Return the best browse target for a paper (URL, arxiv id, or fallback)."""
    if paper.url:
        return paper.url
    if paper.arxiv_id:
        return f"arxiv:{paper.arxiv_id}"
    return fallback


def format_search_results_brief(
    items: list[dict[str, Any]],
    *,
    max_items: int = 6,
    summary_chars: int = SEARCH_RESULT_SUMMARY_CHARS,
    show_header: bool = False,
    flag_survey_like: bool = False,
) -> str:
    """Format a list of search-result dicts as a brief, readable string.

    Parameters mirror the two previous duplicated implementations so both
    outline and draft agents can keep their original output styles.
    """
    if not items:
        return "No results found."

    lines: list[str] = []
    if show_header:
        lines.append(
            "Search results retained for this task. Browse important sources before using them for precise claims."
        )

    for idx, item in enumerate(items[:max_items], start=1):
        paper = search_tools.dict_to_paper(item)
        flags: list[str] = []
        if flag_survey_like:
            text = " ".join(
                part for part in (paper.title, paper.tldr, paper.abstract) if part
            )
            if re.search(r"\b(survey|review|overview|taxonomy|tutorial|systematic)\b", text, re.IGNORECASE):
                flags.append("survey-like: reference for landscape, do not copy its structure")
            if paper.source == "web":
                flags.append("web")
        flag_text = f" [{' | '.join(flags)}]" if flags else ""
        ident = paper.paper_id
        lines.append(
            f"[{idx}] {paper.title}{flag_text}\n"
            f"    paper_id: {ident} | year: {paper.year or 'unknown'} | source: {paper.source or 'unknown'}"
        )
        summary = (paper.tldr or paper.abstract or "").replace("\n", " ").strip()
        if summary:
            suffix = "..." if len(summary) > summary_chars else ""
            lines.append(f"    summary: {summary[:summary_chars]}{suffix}")

    if len(items) > max_items:
        omitted = len(items) - max_items
        if show_header:
            lines.append(
                f"[retained externally] {omitted} additional results omitted from "
                "this compact tool response; their full search payload remains "
                "available for submission grounding."
            )
        else:
            lines.append(
                f"[omitted] {omitted} additional low-priority results are not "
                "shown in this compact response."
            )

    return "\n".join(lines)
