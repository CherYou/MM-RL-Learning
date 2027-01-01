"""Thin adapters over the vendored DeepXiv / web-search / browse tools.

Two surfaces are exposed:

- **Raw-dict APIs** (``deepxiv_search_raw``, ``web_search_raw``, ``browse``)
  used by the Phase-1 ``SearchAgent`` so the LLM-driven ReAct loop sees the
  exact same dict shape as the parent ``searchagent.py`` (titles, ids, snippets).

- **Paper-typed APIs** (``deepxiv_arxiv``, ``deepxiv_bio``, ``web_search``)
  return ``Paper`` objects with canonical ``paper_id``s for direct insertion
  into ``PaperDB``.

Both surfaces share a single normalisation step so the de-dup keys, abstracts,
and ``arxiv_id``/``url`` fields stay consistent across the pipeline.
"""

from __future__ import annotations

from typing import Any

from seer.tools.deepxiv import deepxiv_search as _deepxiv_search
from seer.tools.websearch import web_search as _web_search
from seer.tools.browse import browse_paper as _browse_paper
from seer.tools.websearch import browse_web as _browse_web

from seer.retrieval.paper_db import Paper, make_paper_id


# ---------------------------------------------------------------------------
# Normalisation: parent search tool dict → unified shape used everywhere
# ---------------------------------------------------------------------------

def _normalize_deepxiv_dict(d: dict[str, Any], src_label: str) -> dict[str, Any]:
    """Make a deepxiv result match the shape used by searchagent.py."""
    arxiv_id = (d.get("arxiv_id") or "").strip()
    title = (d.get("title") or "").strip()
    url = ""
    if arxiv_id:
        url = f"https://arxiv.org/pdf/{arxiv_id}"
    return {
        "title": title,
        "arxiv_id": arxiv_id,
        "url": url,
        "year": str(d.get("year") or "").strip(),
        "authors": str(d.get("authors") or "").strip(),
        "tldr": (d.get("tldr") or "").strip(),
        "abstract": (d.get("abstract") or "").strip(),
        "source": src_label,
    }


def _normalize_web_dict(d: dict[str, Any]) -> dict[str, Any]:
    """Normalise a web_search result. The parent jina/serper outputs are
    inconsistent — some put the URL into ``arxiv_id``; we move it back."""
    url = (d.get("url") or d.get("arxiv_id") or "").strip()
    title = (d.get("title") or "").strip()
    abstract = (
        (d.get("abstract") or d.get("snippet") or d.get("content") or "").strip()
    )
    return {
        "title": title,
        "arxiv_id": "",
        "url": url,
        "year": str(d.get("year") or "").strip(),
        "authors": "",
        "tldr": (d.get("tldr") or "").strip(),
        "abstract": abstract,
        "source": "web",
    }


def _dict_to_paper(d: dict[str, Any]) -> Paper:
    """Materialise a normalised dict as a ``Paper`` with canonical id."""
    pid = make_paper_id(arxiv_id=d.get("arxiv_id", ""),
                        url=d.get("url", ""),
                        title=d.get("title", ""))
    return Paper(
        paper_id=pid,
        title=d.get("title", ""),
        tldr=d.get("tldr", ""),
        abstract=d.get("abstract", ""),
        authors=d.get("authors", ""),
        year=d.get("year", ""),
        url=d.get("url", ""),
        arxiv_id=d.get("arxiv_id", ""),
        source=d.get("source", ""),
    )


# ---------------------------------------------------------------------------
# RAW-DICT APIs (consumed by Phase-1 SearchAgent's tool dispatcher)
# ---------------------------------------------------------------------------

def deepxiv_search_raw(query: str, num: int, source: str = "arxiv") -> list[dict[str, Any]]:
    """Run a deepxiv search and return *normalised* dicts (no Paper objects).

    ``source`` is "arxiv" (default) or "biorxiv/medxiv".
    """
    raw = _deepxiv_search(query, num=num, source=source)
    src_label = "biorxiv" if "biorxiv" in (source or "") or "medxiv" in (source or "") else "arxiv"
    return [_normalize_deepxiv_dict(p, src_label) for p in raw if p.get("title")]


def web_search_raw(query: str, top_k: int) -> list[dict[str, Any]]:
    """Run a web search and return *normalised* dicts."""
    raw = _web_search(query, top_k=top_k)
    return [_normalize_web_dict(p) for p in raw if p.get("title")]


def browse(target: str, query: str = "") -> str:
    """Browse a paper (arxiv_id) or webpage (URL).

    Mirrors the ``browse`` tool used by the parent searchagent.py: if the
    target starts with http, it's read as a webpage; otherwise as a paper.
    """
    t = (target or "").strip()
    if not t:
        return ""
    if t.startswith("http://") or t.startswith("https://"):
        return _browse_web(t, query)
    if t.startswith("arxiv:"):
        t = t.split(":", 1)[1].strip()
    return _browse_paper(t, query)


# ---------------------------------------------------------------------------
# PAPER-TYPED APIs (kept for backward compatibility with phase 2 sub-search)
# ---------------------------------------------------------------------------

def deepxiv_arxiv(query: str, num: int) -> list[Paper]:
    return [_dict_to_paper(d) for d in deepxiv_search_raw(query, num=num, source="arxiv")]


def deepxiv_bio(query: str, num: int) -> list[Paper]:
    return [_dict_to_paper(d) for d in deepxiv_search_raw(query, num=num, source="biorxiv/medxiv")]


def web_search(query: str, top_k: int) -> list[Paper]:
    return [_dict_to_paper(d) for d in web_search_raw(query, top_k=top_k)]


def dict_to_paper(d: dict[str, Any]) -> Paper:
    """Public alias so other modules can materialise dicts without a search."""
    return _dict_to_paper(d)


def browse_arxiv(arxiv_id: str, query: str = "") -> str:
    return _browse_paper(arxiv_id, query)


def browse_url(url: str, query: str = "") -> str:
    return _browse_web(url, query)
