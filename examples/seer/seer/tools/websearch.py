import os
import json
import re
import urllib.parse
from typing import Any
import time

import requests
from dotenv import load_dotenv
from openai import OpenAI
from seer.prompts.visit_summary import VISIT_SUMMARY_PROMPT
from seer.utils.cache import cache_enabled, cache_get, stable_key
from seer.utils.jina_cache import get_jina_cache
from seer.utils.llm import chat_completions_create_sync, openai_client_kwargs

load_dotenv()

SERPER_API_KEY = os.getenv("SERPER_API_KEY", "")
JINA_API_KEY = os.getenv("JINA_API_KEY", "")
WEB_SEARCH_ENGINE = os.getenv("WEB_SEARCH_ENGINE", "jina").strip().lower()
JINA_SEARCH_URL = os.getenv("JINA_SEARCH_URL", "https://s.jinaai.cn/").rstrip("/") + "/"
JINA_READER_URL = os.getenv("JINA_READER_URL", "https://r.jinaai.cn/").rstrip("/") + "/"
SERPER_SEARCH_URL = os.getenv("SERPER_SEARCH_URL", "https://google.serper.dev/search")
SERPER_TOKEN = os.getenv("SERPER_TOKEN", "")

VISIT_PAGES_URL = os.getenv("VISIT_PAGES_URL", "")
WEB_VISIT_ENGINE = os.getenv("WEB_VISIT_ENGINE", "visit_pages").strip().lower().replace("-", "_")
BROWSER_API_TIMEOUT = int(os.getenv("BROWSER_API_TIMEOUT", "120"))

_ARXIV_ID_RE = re.compile(r"(?P<id>\d{4}\.\d{4,5})(?:v\d+)?")


def _visit_pages_token() -> str:
    return os.getenv("VISIT_PAGES_TOKEN", "").strip() or SERPER_TOKEN


def _normalize_reader_url(url: str) -> str:
    candidate = (url or "").strip()
    if candidate.startswith("http://") or candidate.startswith("https://"):
        return candidate
    arxiv_id = _ARXIV_ID_RE.search(candidate)
    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id.group('id')}"
    return candidate


_API_ERROR_PAYLOAD_RE = re.compile(
    r'"(?:code|status)"\s*:\s*(?:[45]\d{2}|[45]\d{4})|'
    r'"name"\s*:\s*"[A-Za-z]*(?:Error|Exception)"|'
    r'"error"\s*:\s*(?!null)',
    flags=re.I,
)


def _is_api_error_payload(text: str) -> bool:
    """True when a reader handed back an API error envelope instead of page text.

    Some visit_pages endpoints proxy to an upstream reader and, when that
    upstream rejects the request, returns the rejection *as* the page body --
    e.g. {"data":null,"code":402,"name":"InsufficientBalanceError",...}. That is
    non-empty, so without this check browse_web treats it as a successful read,
    skips the fallback engine, and feeds the error JSON to the drafting agent.
    """
    candidate = (text or "").strip()
    if not candidate.startswith(("{", "[")) or len(candidate) > 4000:
        return False
    if _API_ERROR_PAYLOAD_RE.search(candidate):
        return True
    try:
        payload = json.loads(candidate)
    except Exception:
        return False
    if not isinstance(payload, dict):
        return False
    for key in ("code", "status"):
        value = payload.get(key)
        if isinstance(value, (int, float)) and not 200 <= int(value) < 300:
            return True
    return bool(payload.get("error")) or payload.get("data", "") is None


def _current_visit_engine() -> str:
    engine = WEB_VISIT_ENGINE
    if engine in ("visit_pages", "rag", "rag_visit", "serper"):
        return "visit_pages"
    if engine in ("jina", "jinaai", "jina_ai"):
        return "jina"
    print(f"[BrowseWeb] Unknown WEB_VISIT_ENGINE={engine!r}; using visit_pages")
    return "visit_pages"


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


def _headers() -> dict[str, str]:
    h = {"Accept": "application/json"}
    if JINA_API_KEY:
        h["Authorization"] = f"Bearer {JINA_API_KEY}"
    return h


def _jina_search(query: str, top_k: int) -> list[dict[str, Any]]:
    clean_q = re.sub(r"\s+", " ", (query or "")).strip().strip('"').strip("'")
    if len(clean_q) > 180:
        clean_q = clean_q[:180].rsplit(" ", 1)[0] or clean_q[:180]
    jcache = get_jina_cache()
    if cache_enabled("browse_raw"):
        cached = jcache.get_search(clean_q, top_k)
        if cached:
            print(f"[WebSearch] Jina search cache hit: {clean_q[:80]!r} (top_k={top_k})")
            return cached
    url = f"{JINA_SEARCH_URL}{urllib.parse.quote(clean_q, safe='')}"
    print(f"[WebSearch] Jina search url: {url}")
    r = requests.get(url, headers=_headers(), timeout=120)
    r.raise_for_status()
    data = r.json().get("data", [])[:top_k]
    out = []
    for i, item in enumerate(data, 1):
        u = item.get("url", "")
        out.append(
            {
                "id": f"web_{i}",
                "title": item.get("title", "") or u,
                "url": u,
                "arxiv_id": u,
                "abstract": item.get("description", ""),
                "year": item.get("publishedTime", ""),
                "tldr": item.get("content", "")
            }
        )
    if out and cache_enabled("browse_raw"):
        jcache.put_search(clean_q, top_k, out)
    return out


def _serper_search(query: str, top_k: int) -> list[dict[str, Any]]:
    # Prefer rag serper_v1 API: {query,page,search_type,token}
    # Fallback to google serper if URL points there.
    if "google.serper.dev" in SERPER_SEARCH_URL:
        if not SERPER_API_KEY:
            return []
        r = requests.post(
            SERPER_SEARCH_URL,
            headers={"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"},
            json={"q": query, "num": top_k},
            timeout=300,
        )
        r.raise_for_status()
        raw = r.json().get("organic", [])[:top_k]
        out = []
        for i, item in enumerate(raw, 1):
            out.append(
                {
                    "id": f"web_{i}",
                    "title": item.get("title", ""),
                    "url": item.get("link", ""),
                    "snippet": item.get("snippet", ""),
                    "content": "",
                    "year": "",
                }
            )
        return out

    if not SERPER_TOKEN:
        return []
    r = requests.post(
        SERPER_SEARCH_URL,
        headers={"Content-Type": "application/json"},
        json={
            "query": query,
            "page": 1,
            "search_type": os.getenv("SERPER_SEARCH_TYPE", "search"),
            "token": SERPER_TOKEN,
        },
        timeout=300,
    )
    r.raise_for_status()
    payload = r.json()
    data = payload.get("data") or payload.get("results") or payload.get("organic") or []
    data = data[:top_k]
    out = []
    for i, item in enumerate(data, 1):
        out.append(
            {
                "id": f"web_{i}",
                "title": item.get("title", ""),
                "url": item.get("url", "") or item.get("link", ""),
                "snippet": item.get("description", "") or item.get("snippet", ""),
                "content": item.get("content", ""),
                "year": item.get("publishedTime", "") or item.get("date", ""),
            }
        )
    return out


def web_search(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """Search web and return compact result list for candidate selection."""
    if _env_flag("SURVEY_OFFLINE_PAPER_DB_ONLY", False):
        return []
    q = (query or "").strip()
    if not q:
        return []
    top_k = max(1, min(int(top_k or 5), 10))
    eg = (WEB_SEARCH_ENGINE or "jina").lower()
    primary = _jina_search if eg == "jina" else _serper_search
    backup = _serper_search if eg == "jina" else _jina_search
    # Simple robustness: retry primary twice, then fallback once.
    for i in range(2):
        try:
            results = primary(q, top_k)
            if results:
                return results
            print(f"[WebSearch] primary attempt {i+1}/2 returned no results")
        except Exception as e:
            print(f"[WebSearch] primary attempt {i+1}/2 failed: {e}")
        time.sleep(0.4)
    try:
        results = backup(q, top_k)
        if results:
            return results
        print("[WebSearch] fallback returned no results")
        return []
    except Exception as e:
        print(f"[WebSearch] fallback failed: {e}")
        return []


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


def _run_browse_summary(page_content: str, query: str) -> str | None:
    key = stable_key(
        "web_summary",
        PAPER_SEARCH_SUMMARY_MODEL_NAME,
        VISIT_SUMMARY_MAX_INPUT_CHARS,
        query,
        page_content[:VISIT_SUMMARY_MAX_INPUT_CHARS],
    )
    cached = cache_get("browse_summary", key)
    if isinstance(cached, str) and cached:
        return cached
    summary = _run_browse_summary_uncached(page_content, query)
    if summary:
        cache_set("browse_summary", key, summary)
    return summary


def _run_browse_summary_uncached(page_content: str, query: str) -> str | None:
    if not (PAPER_SEARCH_OPENAI_API_BASE and PAPER_SEARCH_SUMMARY_MODEL_NAME):
        print("[BrowseWeb] Summary skipped: PAPER_SEARCH_OPENAI_API_BASE or model not set")
        return None
    client = OpenAI(**openai_client_kwargs(
        api_key=PAPER_SEARCH_OPENAI_API_KEY,
        base_url=PAPER_SEARCH_OPENAI_API_BASE,
    ))
    user_content = VISIT_SUMMARY_PROMPT.format(
        query=query,
        paper_content=page_content[:VISIT_SUMMARY_MAX_INPUT_CHARS]
        if len(page_content) > VISIT_SUMMARY_MAX_INPUT_CHARS
        else page_content,
    )
    try:
        response = chat_completions_create_sync(
            client,
            model=PAPER_SEARCH_SUMMARY_MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are an expert in AI and academic literature."},
                {"role": "user", "content": user_content},
            ],
            temperature=0.6,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        print(f"[BrowseWeb] Summary model error: {e}")
        return None
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        return None
    return _parse_summary_json(raw)


def _read_url_with_visit_pages(url: str) -> str:
    """Read a webpage or arXiv target via the visit_pages_v1 API.

    Modeled on the reader in WideSearch_Opt's agent/tools.py.
    Returns the extracted text, or "" when no token, no URL, or no result.
    Raises RuntimeError if the API reports an error field.
    """
    token = _visit_pages_token()
    if not token:
        print("[BrowseWeb] visit_pages token not available")
        return ""

    target_url = _normalize_reader_url(url)
    if not target_url:
        return ""

    try:
        r = requests.post(
            VISIT_PAGES_URL,
            headers={"Content-Type": "application/json"},
            json={"token": token, "urls": [target_url]},
            timeout=BROWSER_API_TIMEOUT,
        )
        r.raise_for_status()
        payload = r.json()
    except Exception as e:
        print(f"[BrowseWeb] visit_pages request failed for {target_url}: {e}")
        return ""

    if not isinstance(payload, dict):
        return ""
    if payload.get("error"):
        raise RuntimeError(str(payload["error"]))

    results = payload.get("results") or {}
    if not isinstance(results, dict):
        return ""

    content = results.get(target_url)
    if content is None:
        normalized = target_url.rstrip("/")
        for key, value in results.items():
            if str(key).rstrip("/") == normalized:
                content = value
                break
    body = str(content or "").strip()
    if _is_api_error_payload(body):
        print(f"[BrowseWeb] visit_pages returned an API error payload for {target_url}; treating as failure")
        return ""
    return body


def _read_url_with_jina_structured(url: str) -> dict[str, str] | None:
    """Read a webpage via Jina Reader and preserve title/description/content metadata."""
    target_url = _normalize_reader_url(url)
    if not target_url:
        return None
    headers = {"Accept": "application/json", "Connection": "close"}
    reader_key = os.getenv("JINA_READER_API_KEY", JINA_API_KEY)
    if reader_key:
        headers["Authorization"] = f"Bearer {reader_key}"
    max_attempts = max(1, int(os.getenv("JINA_READER_MAX_RETRIES", "4") or "4"))
    last_err = ""
    for attempt in range(max_attempts):
        try:
            r = requests.get(
                f"{JINA_READER_URL}{target_url}",
                headers=headers,
                timeout=BROWSER_API_TIMEOUT,
            )
            if r.status_code in {408, 429, 500, 502, 503, 504}:
                last_err = f"HTTP {r.status_code}"
                if attempt + 1 < max_attempts:
                    time.sleep(min(10.0, 1.5 * (2 ** attempt)))
                    continue
                print(f"[BrowseWeb] jina reader failed for {target_url}: {last_err}")
                return None
            r.raise_for_status()
            data = r.json()
            payload = data.get("data") if isinstance(data, dict) else None
            content = (payload or {}).get("content", "") if isinstance(payload, dict) else ""
            content = content or ""
            if not content:
                serialized = json.dumps(data, ensure_ascii=False) if isinstance(data, (dict, list)) else str(data)
                if _is_api_error_payload(serialized):
                    print(f"[BrowseWeb] jina reader returned an API error payload for {target_url}; treating as failure")
                    return None
                content = serialized
            elif _is_api_error_payload(content):
                print(f"[BrowseWeb] jina reader returned an API error payload inside content for {target_url}; treating as failure")
                return None
            if not content:
                return None
            p_dict = payload if isinstance(payload, dict) else {}
            return {
                "url": str(p_dict.get("url") or target_url),
                "title": str(p_dict.get("title") or ""),
                "description": str(p_dict.get("description") or ""),
                "content": content,
                "publish_time": str(p_dict.get("publishedTime") or "unknown"),
                "engine": "jina",
            }
        except Exception as e:
            last_err = str(e)
            if attempt + 1 < max_attempts:
                time.sleep(min(10.0, 1.5 * (2 ** attempt)))
                continue
            print(f"[BrowseWeb] jina reader failed for {target_url}: {last_err}")
            return None
    return None


def _read_url_with_jina(url: str) -> str:
    """Read a webpage via Jina Reader with transient proxy/HTTP retries."""
    res = _read_url_with_jina_structured(url)
    return res["content"] if res else ""


def _apply_browse_web_postprocess(content: str, query: str) -> str:
    """Apply optional query-focused summary or focus-prefix / truncation."""
    q = (query or "").strip()
    if VISIT_SUMMARY_ENABLED and content:
        q_for_summary = q or "Summarize the webpage's key points and evidence relevant to the query."
        summary = _run_browse_summary(content[:VISIT_SUMMARY_MAX_INPUT_CHARS], q_for_summary)
        if summary:
            return (
                "[Query-focused summary]\n"
                f"{summary}\n\n"
                "[Note: Full webpage text was summarized; truncated excerpt was used if content is long.]"
            )
        print("[BrowseWeb] Summary failed; returning raw excerpt for context")
        return content[: min(len(content), VISIT_SUMMARY_MAX_INPUT_CHARS)]
    prefix = f"[Focus query] {q}\n\n" if q else ""
    return prefix + content[:58000]


def browse_web(url: str, query: str) -> str:
    """Read one webpage using visit_pages by default, falling back to Jina Reader.

    Uses the shared compressed JinaCache (L0 RAM + L1 SQLite + L2 Colab/Drive/Server)
    with URL canonicalization and singleflight deduplication across projects.
    """
    u = (url or "").strip()
    if not u:
        return ""

    engine = _current_visit_engine()

    def _call_engine(eng_name: str, target: str) -> dict[str, str] | None:
        if eng_name == "jina":
            res = _read_url_with_jina_structured(target)
            return res if res and res.get("content") else None
        body = _read_url_with_visit_pages(target)
        if not body:
            return None
        return {
            "url": target,
            "title": "",
            "description": "",
            "content": body,
            "publish_time": "unknown",
            "engine": "visit_pages",
        }

    primary_name, fallback_name = (
        ("jina", "visit_pages") if engine == "jina" else ("visit_pages", "jina")
    )

    jcache = get_jina_cache()
    use_cache = cache_enabled("browse_raw") and jcache.enabled()

    if use_cache:
        hit = jcache.get_reader(u)
        if hit and hit.get("content"):
            return _apply_browse_web_postprocess(str(hit["content"]), query)

        # Seamless fallback + migration from legacy loose .json browse_raw cache
        raw_key = stable_key("web_raw", u)
        legacy = cache_get("browse_raw", raw_key)
        if isinstance(legacy, str) and legacy:
            jcache.put_reader(u, legacy, extra_keys=(f"seer_web:{raw_key}",), engine="seer_legacy")
            return _apply_browse_web_postprocess(legacy, query)

    def _fetch_live(target: str) -> dict[str, str] | None:
        res: dict[str, str] | None = None
        try:
            res = _call_engine(primary_name, target)
        except Exception as e:
            print(f"[BrowseWeb] {primary_name} error for {target}: {e}")

        if not res:
            print(f"[BrowseWeb] {primary_name} returned no content; trying {fallback_name}")
            try:
                res = _call_engine(fallback_name, target)
            except Exception as e:
                print(f"[BrowseWeb] {fallback_name} error for {target}: {e}")
        return res

    if use_cache:
        rec = jcache.fetch_or_cache_reader(u, _fetch_live, engine=primary_name)
        content = str(rec.get("content") or "") if rec else ""
    else:
        live_rec = _fetch_live(u)
        content = str(live_rec.get("content") or "") if live_rec else ""

    if not content:
        return ""
    return _apply_browse_web_postprocess(content, query)

