"""DeepXiv-compatible paper search for SEER (aligned with survey DeepXivClient.search)."""

from __future__ import annotations

import json
import os
import re
import ssl
import time as _time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from dotenv import load_dotenv

load_dotenv()

DEEPXIV_URL = (
    os.getenv("DEEPXIV_URL")
    or os.getenv("DEEPXIV_SEARCH_URL")
    or os.getenv("PAPER_SEARCH_API_URL")
    or "https://search-gateway.example/v1"
)

# urllib uses the system CA store, which is empty in the runtime image, so every
# https request failed with CERTIFICATE_VERIFY_FAILED. The requests-based tools
# in this package work because they go through certifi; use the same bundle.
def _build_ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


_SSL_CONTEXT = _build_ssl_context()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def extract_year(raw_value: Any) -> int:
    if isinstance(raw_value, int):
        return raw_value
    match = re.search(r"(19|20)\d{2}", str(raw_value or ""))
    return int(match.group(0)) if match else 0


def _extract_arxiv_id(paper_id: str = "", url: str = "") -> str:
    candidates = [str(paper_id or "").strip(), str(url or "").strip()]
    patterns = [
        r"(?:arxiv:)?((?:\d{4}\.\d{4,5})(?:v\d+)?)",
        r"arxiv\.org/(?:abs|pdf)/((?:\d{4}\.\d{4,5})(?:v\d+)?)",
        r"arxiv\.org/(?:abs|pdf)/([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?",
        r"(?:arxiv:)?([a-z\-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        cleaned = candidate.replace(".pdf", "").strip()
        for pattern in patterns:
            match = re.search(pattern, cleaned, flags=re.IGNORECASE)
            if match:
                return match.group(1)
    return ""


def _normalize_paper(raw: dict[str, Any]) -> dict[str, Any]:
    paper_id = str(
        raw.get("id") or raw.get("arxiv_id") or raw.get("paper_id")
        or raw.get("biorxiv_id") or raw.get("medrxiv_id") or ""
    ).strip()
    title = str(raw.get("title") or "").strip()
    authors = raw.get("authors") or raw.get("author") or []
    if isinstance(authors, str):
        authors = [item.strip() for item in authors.split(",") if item.strip()]
    elif isinstance(authors, list):
        normalized_authors: list[str] = []
        for author in authors:
            if isinstance(author, str):
                cleaned_author = author.strip()
                if cleaned_author:
                    normalized_authors.append(cleaned_author)
            elif isinstance(author, dict):
                cleaned_author = str(
                    author.get("name")
                    or author.get("full_name")
                    or author.get("author")
                    or author.get("display_name")
                    or ""
                ).strip()
                if cleaned_author:
                    normalized_authors.append(cleaned_author)
            else:
                cleaned_author = str(author).strip()
                if cleaned_author:
                    normalized_authors.append(cleaned_author)
        authors = normalized_authors
    abstract = str(raw.get("abstract") or raw.get("summary") or "").strip()
    tldr = str(raw.get("tldr") or raw.get("TLDR") or "").strip()
    roc = str(raw.get("roc") or raw.get("content") or raw.get("retrieval_oriented_content") or "").strip()
    if not roc:
        roc = " ".join(part for part in [tldr, abstract] if part)
    year = extract_year(raw.get("year") or raw.get("date") or raw.get("published"))
    url_field = str(raw.get("url") or raw.get("pdf_url") or "").strip()
    return {
        "title": title,
        "authors": authors,
        "year": year,
        "id": paper_id or re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_"),
        "tldr": tldr,
        "abstract": abstract,
        "roc": roc,
        "url": url_field,
        "score": safe_int(raw.get("score"), default=0),
    }


def _to_research_paper(n: dict[str, Any]) -> dict[str, Any]:
    """Map normalized survey schema to flat dict expected by searchagent / utils."""
    authors = n.get("authors") or []
    authors_str = ", ".join(authors) if isinstance(authors, list) else str(authors)
    arxiv_id = _extract_arxiv_id(paper_id=n.get("id", ""), url=n.get("url", ""))
    abstract = n.get("abstract") or ""
    if not abstract and n.get("roc"):
        abstract = str(n["roc"])[:4000]
    year_val = n.get("year") or ""
    return {
        "arxiv_id": arxiv_id,
        "title": n.get("title", ""),
        "authors": authors_str,
        "year": year_val if year_val else "",
        "id": n.get("id", ""),
        "tldr": n.get("tldr", ""),
    }


def _parse_deepxiv_response(data: Any) -> list[dict]:
    if isinstance(data, dict):
        result = data.get("result")
        if isinstance(result, list):
            return [item for item in result if isinstance(item, dict)]
        return []
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    return []


def _fetch_deepxiv(
    query: str,
    top_k: int,
    source: str | None = None,
    _max_retries: int = 3,
) -> list[dict]:
    """GET retrieve against DEEPXIV_URL (e.g. https://search-gateway.example/v1

    The search-gateway.example endpoint expects query params ``type=retrieve`` and ``query=...``.
    Do not send ``source=arxiv`` — it returns 401; omit source for default arxiv search.
    """
    params: list[tuple[str, str]] = [
        ("type", "retrieve"),
        ("query", query),
        ("top_k", str(top_k)),
    ]
    src = (source or "").strip().lower()
    if src and src not in ("arxiv",):
        params.append(("source", source or ""))

    base = DEEPXIV_URL.rstrip("/")
    url = f"{base}/?{urllib.parse.urlencode(params)}"
    headers: dict[str, str] = {"User-Agent": "survey-auto-agent/1.0"}
    token = (os.getenv("ARXIV_TOKEN") or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    for attempt in range(_max_retries):
        try:
            request = urllib.request.Request(url, method="GET", headers=headers)
            with urllib.request.urlopen(request, timeout=60, context=_SSL_CONTEXT) as response:
                data = json.loads(response.read().decode("utf-8"))
            return _parse_deepxiv_response(data)
        except Exception as e:
            print(f"[DeepXiv] attempt {attempt + 1}/{_max_retries} failed (source={source}): {e}")
            if attempt < _max_retries - 1:
                _time.sleep(0.5)
            else:
                print(f"[DeepXiv] Search failed after {_max_retries} attempts (source={source})")
                return []
    return []


def deepxiv_search(
    query: str,
    num: int = 10,
    source: str | None = None,
    _max_retries: int = 3,
) -> list[dict]:
    """Search academic papers via DeepXiv.

    source:
      None / "arxiv"        → single request with source="arxiv"
      "biorxiv/medxiv"      → two parallel requests (biorxiv + medrxiv), results merged & deduped
    Returns SEER paper dicts compatible with searchagent / utils.
    """
    if not query.strip():
        return []
    if not DEEPXIV_URL.strip():
        return []

    top_k = max(1, min(int(num) if num else 10, 50))
    src = (source or "arxiv").strip().lower()

    if src == "biorxiv/medxiv":
        # Run both sub-searches and merge; deduplicate by URL
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bio = pool.submit(_fetch_deepxiv, query, top_k, "biorxiv", _max_retries)
            f_med = pool.submit(_fetch_deepxiv, query, top_k, "medrxiv", _max_retries)
            raw_bio = f_bio.result()
            raw_med = f_med.result()
        print(f"[DeepXiv] biorxiv: {len(raw_bio)} results, medrxiv: {len(raw_med)} results")
        seen_urls: set[str] = set()
        merged: list[dict] = []
        for item in raw_bio + raw_med:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            key = url or str(item.get("biorxiv_id") or item.get("medrxiv_id") or "")
            if key and key in seen_urls:
                continue
            if key:
                seen_urls.add(key)
            merged.append(item)
        raw_results = merged[:top_k * 2]
    else:
        raw_results = _fetch_deepxiv(query, top_k, None, _max_retries)

    normalized = [_normalize_paper(item) for item in raw_results if isinstance(item, dict)]
    return [_to_research_paper(p) for p in normalized]
