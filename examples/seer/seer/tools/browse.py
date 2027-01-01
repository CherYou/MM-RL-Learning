import json
import os
import re
from typing import Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI

from seer.prompts.visit_summary import VISIT_SUMMARY_PROMPT
from seer.utils.cache import cache_enabled, cache_get, cache_set, stable_key
from seer.utils.jina_cache import get_jina_cache, seer_legacy_arxiv_key
from seer.utils.llm import chat_completions_create_sync, openai_client_kwargs

load_dotenv()

ARXIV_URL = os.getenv("ARXIV_URL", "https://search-gateway.example/v1")
ARXIV_TOKEN = os.getenv("ARXIV_TOKEN", "")


def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


VISIT_SUMMARY_ENABLED = _env_flag("VISIT_SUMMARY_ENABLED", False)
PAPER_SEARCH_OPENAI_API_KEY = os.getenv("PAPER_SEARCH_OPENAI_API_KEY", "")
PAPER_SEARCH_OPENAI_API_BASE = os.getenv("PAPER_SEARCH_OPENAI_API_BASE", "")
PAPER_SEARCH_SUMMARY_MODEL_NAME = os.getenv(
    "PAPER_SEARCH_SUMMARY_MODEL_NAME", "gpt-5-mini"
)
VISIT_SUMMARY_MAX_INPUT_CHARS = int(os.getenv("VISIT_SUMMARY_MAX_INPUT_CHARS", "24000"))


def _fetch_raw_paper(arxiv_id: str) -> str:
    """Fetch raw paper text, served from the shared compressed SQLite cache.

    The raw text is query-independent, so it is cached by arxiv_id alone and
    reused across leaves, outline nodes, restarts and different topics without
    inflating local disk with loose uncompressed JSON files.
    """
    norm_id = (arxiv_id or "").strip().lower()
    legacy_hash = stable_key("arxiv_raw", norm_id)
    arxiv_key = seer_legacy_arxiv_key(norm_id)
    jcache = get_jina_cache()
    use_cache = cache_enabled("browse_raw") and jcache.enabled()
    if use_cache:
        hit_rec, _, _ = jcache._sqlite_get("reader", [arxiv_key])
        if isinstance(hit_rec, dict) and hit_rec.get("content"):
            return str(hit_rec["content"])
        cached = cache_get("browse_raw", legacy_hash)
        if isinstance(cached, str) and cached:
            jcache.put_raw_hash_entry(arxiv_key, cached, engine="arxiv_raw")
            return cached
    content = _fetch_raw_paper_uncached(arxiv_id)
    if content and use_cache:
        jcache.put_raw_hash_entry(arxiv_key, content, engine="arxiv_raw")
    return content


def _fetch_raw_paper_uncached(arxiv_id: str) -> str:
    params = {"token": ARXIV_TOKEN, "type": "raw", "arxiv_id": arxiv_id}
    resp = requests.get(ARXIV_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    content = data.get("raw", "")
    if len(content) > 58000:
        content = content[:58000] + "\n\n[... content truncated ...]"
    return content


def _parse_summary_json(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict) and data.get("summary") is not None:
            return str(data["summary"]).strip()
    except json.JSONDecodeError:
        pass
    m = re.search(r'"summary"\s*:\s*"([^"]*)"', cleaned, re.DOTALL)
    if m:
        return m.group(1).strip()
    return cleaned


def _run_browse_summary(paper_content: str, query: str) -> Optional[str]:
    key = stable_key(
        "paper_summary",
        PAPER_SEARCH_SUMMARY_MODEL_NAME,
        VISIT_SUMMARY_MAX_INPUT_CHARS,
        query,
        paper_content[:VISIT_SUMMARY_MAX_INPUT_CHARS],
    )
    cached = cache_get("browse_summary", key)
    if isinstance(cached, str) and cached:
        return cached
    summary = _run_browse_summary_uncached(paper_content, query)
    if summary:
        cache_set("browse_summary", key, summary)
    return summary


def _run_browse_summary_uncached(paper_content: str, query: str) -> Optional[str]:
    if not (PAPER_SEARCH_OPENAI_API_BASE and PAPER_SEARCH_SUMMARY_MODEL_NAME):
        print("[Browse] Summary skipped: PAPER_SEARCH_OPENAI_API_BASE or model not set")
        return None
    client = OpenAI(**openai_client_kwargs(
        api_key=PAPER_SEARCH_OPENAI_API_KEY,
        base_url=PAPER_SEARCH_OPENAI_API_BASE,
    ))
    user_content = VISIT_SUMMARY_PROMPT.format(
        query=query,
        paper_content=paper_content[:VISIT_SUMMARY_MAX_INPUT_CHARS]
        if len(paper_content) > VISIT_SUMMARY_MAX_INPUT_CHARS
        else paper_content,
    )
    try:
        response = chat_completions_create_sync(
            client,
            model=PAPER_SEARCH_SUMMARY_MODEL_NAME,
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert in AI and academic literature.",
                },
                {"role": "user", "content": user_content},
            ],
            temperature=0.6,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        print(f"[Browse] Summary model error: {e}")
        return None
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        return None
    return _parse_summary_json(raw)


def browse_paper(arxiv_id: str, query: str) -> str:
    """Browse a paper and return query-focused content."""
    if not arxiv_id:
        return ""
    try:
        content = _fetch_raw_paper(arxiv_id)
    except Exception as e:
        print(f"[Browse] Error fetching paper {arxiv_id}: {e}")
        return ""

    if not content:
        return ""

    if not VISIT_SUMMARY_ENABLED:
        return content

    q = (query or "").strip() or (
        "Summarize the paper's main problem, method, contributions, and key results."
    )
    summary = _run_browse_summary(content[:VISIT_SUMMARY_MAX_INPUT_CHARS], q)
    if summary:
        return (
            "[Query-focused summary]\n"
            f"{summary}\n\n"
            "[Note: Full raw text was summarized; truncated excerpt was used if the paper is long.]"
        )
    print("[Browse] Summary failed; returning raw excerpt for context")
    return content[: min(len(content), VISIT_SUMMARY_MAX_INPUT_CHARS)]

