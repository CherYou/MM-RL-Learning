"""Multimodal content rendering: ``<mm_content>`` markers → markdown artefacts.

The draft section agents are encouraged (via prompt) to embed inline
placeholders of the form

    <mm_content type="timeline" description="LLM development timeline 2017-2026" />

at appropriate spots in section bodies. This module:

  - parses those placeholders out of a section body,
  - **routes** each one to the most appropriate **backend**:
        ``python``    → fenced ```python``` block (matplotlib / optional networkx),
        ``image_api`` → external image-gen API (nano-banana / DALL-E / SDXL),
  - renders the artefact via an LLM call (or, for ``image_api``, an LLM call
    that produces a text prompt + an external image-gen API call),
  - replaces the placeholder with the rendered fragment in-place,
  - bounds concurrency and per-section count to control cost.

A user can pin a backend on the marker:

    <mm_content type="comparison" backend="python" description="..." />

If ``backend`` is missing the LLM router (``CONFIG.mm_router_enabled``)
chooses one. Routing falls back to ``CONFIG.mm_default_backend`` when
disabled or when the LLM call fails.
"""

from __future__ import annotations
from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)

import ast
import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from openai import OpenAI

from seer.prompts.visit_summary import VISIT_SUMMARY_PROMPT
from seer.utils.llm import (
    chat_completions_create,
    chat_completions_create_sync,
    log_llm_response,
    openai_client_kwargs,
)

from seer.core.config import CONFIG
from seer.schemas.outline import Outline, OutlineLeaf
from seer.retrieval.paper_db import PaperDB
from seer.prompts.mm import (
    MM_ROUTER_SYSTEM_PROMPT,
    SUPPORTED_BACKENDS,
    SUPPORTED_MM_TYPES,
    get_mm_user_prompt,
    get_router_user_prompt,
)
from seer.prompts.mm_review import (
    MM_FIGURE_REVIEW_SYSTEM_PROMPT,
    get_mm_figure_review_user_prompt,
)


logger = logging.getLogger("survey_mm")
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Marker parsing
# ---------------------------------------------------------------------------

# Matches <mm_content type="..." description="..." backend="..." /> and the
# paired form <mm_content type="..." ...>...</mm_content>. Attribute order
# is flexible; keys are case-insensitive. The attribute region allows quoted
# values containing ``>`` (common when descriptions contain arrows like
# ``query -> retrieve``); only an unquoted ``>`` closes the tag.
_MM_RE = re.compile(
    r"""<mm_content\b
        (?P<attrs>(?:"[^"]*"|'[^']*'|[^"'>])*?)
        \s*(?:/\s*>|>(?P<inner>.*?)</mm_content>)
    """,
    re.IGNORECASE | re.DOTALL | re.VERBOSE,
)
_ATTR_RE = re.compile(
    r"""(?P<key>[A-Za-z_][\w\-]*)\s*=\s*(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)')"""
)


@dataclass
class MMMarker:
    raw: str           # the literal substring matched in the source
    start: int         # offset in the original text
    end: int           # exclusive end offset
    type: str          # normalised type (lower-case)
    description: str   # raw description string (may be empty)
    backend: str = ""  # author-pinned backend (lower-case); "" means "let router decide"
    extra: dict = field(default_factory=dict)


def find_mm_markers(text: str) -> list[MMMarker]:
    """Return every ``<mm_content>`` marker in ``text``."""
    out: list[MMMarker] = []
    for m in _MM_RE.finditer(text):
        attrs = m.group("attrs") or ""
        kv: dict[str, str] = {}
        for am in _ATTR_RE.finditer(attrs):
            kv[am.group("key").lower()] = am.group("dq") or am.group("sq") or ""
        mm_type = (kv.get("type") or "diagram").strip().lower()
        description = (kv.get("description") or kv.get("desc") or "").strip()
        backend = (kv.get("backend") or kv.get("tool") or "").strip().lower()
        if backend and backend not in SUPPORTED_BACKENDS:
            # Unknown backend → ignore the hint so the router decides.
            backend = ""
        if not description and m.group("inner"):
            description = m.group("inner").strip()
        # Capture any other attributes (e.g. caption, alt) for downstream.
        extras = {k: v for k, v in kv.items()
                  if k not in {"type", "description", "desc", "backend", "tool"}}
        out.append(MMMarker(
            raw=m.group(0),
            start=m.start(),
            end=m.end(),
            type=mm_type,
            description=description,
            backend=backend,
            extra=extras,
        ))
    return out


def strip_mm_markers(text: str) -> str:
    """Remove multimodal markers without invoking a renderer."""
    markers = find_mm_markers(text)
    if not markers:
        return text
    parts: list[str] = []
    last = 0
    for marker in markers:
        parts.append(text[last:marker.start])
        last = marker.end
    parts.append(text[last:])
    return re.sub(r"\n{3,}", "\n\n", "".join(parts))


def collect_outline_mm_markers(outline: Outline) -> list[tuple[OutlineLeaf, list[MMMarker]]]:
    """Scan every leaf's brief for mm markers (used for run-meta reporting)."""
    out: list[tuple[OutlineLeaf, list[MMMarker]]] = []
    for leaf in outline.leaves():
        markers = find_mm_markers(leaf.brief or "")
        if markers:
            out.append((leaf, markers))
    return out


# ---------------------------------------------------------------------------
# Backend routing
# ---------------------------------------------------------------------------

# Deterministic fallback mapping (when router is disabled or LLM call fails).
DEFAULT_TYPE_TO_BACKEND: dict[str, str] = {
    "timeline": "python",
    "mindmap": "python",
    "flowchart": "python",
    "architecture": "python",
    "comparison": "python",
    "diagram": "python",
}


def _allowed_backends() -> list[str]:
    raw = (CONFIG.mm_allowed_backends or "").split(",")
    out: list[str] = []
    seen: set[str] = set()
    for tok in raw:
        b = tok.strip().lower()
        if b in SUPPORTED_BACKENDS and b not in seen:
            seen.add(b)
            out.append(b)
    if not out:
        out = ["python"]
    return out


def _filter_allowed(backend: str, allowed: list[str]) -> str:
    """Return ``backend`` iff allowed; otherwise fall back to default → first allowed."""
    if backend in allowed:
        return backend
    default = (CONFIG.mm_default_backend or "python").strip().lower()
    if default in allowed:
        return default
    return allowed[0]


def _strip_json_fence(s: str) -> str:
    s = s.strip()
    m = re.match(r"^```(?:json)?\s*\n?(?P<body>.+?)\n?```\s*$", s, flags=re.DOTALL)
    return m.group("body").strip() if m else s


async def _route_via_llm(
    client,
    model: str,
    *,
    marker: MMMarker,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    allowed: list[str],
) -> tuple[str, str]:
    """Return ``(backend, rationale)``. Falls back gracefully on LLM failure."""
    user = get_router_user_prompt(
        mm_type=marker.type,
        description=marker.description,
        leaf_path=leaf_path,
        leaf_brief=leaf_brief,
        papers_context=papers_context,
        section_content_summary=section_content_summary,
        allowed_backends=allowed,
        hint_backend=marker.backend or "",
    )
    try:
        resp = await chat_completions_create(
            client, model=model,
            messages=[
                {"role": "system", "content": MM_ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=CONFIG.mm_router_temperature,
            max_tokens=CONFIG.mm_router_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        logger.warning(f"[MM] router LLM failed ({marker.type}/{marker.description[:60]}): {e}")
        return _filter_allowed(
            DEFAULT_TYPE_TO_BACKEND.get(marker.type, "python"), allowed
        ), "router fallback (llm error)"
    log_llm_response("survey_mm", resp, text_preview=120)
    raw = (resp.choices[0].message.content or "").strip()
    raw = _strip_json_fence(raw)
    try:
        obj = json.loads(raw)
        bk = (obj.get("backend") or "").strip().lower()
        rationale = (obj.get("rationale") or "").strip()
    except Exception:
        # Last-ditch regex parse: look for a quoted backend value.
        m = re.search(r'"backend"\s*:\s*"([^"]+)"', raw)
        bk = m.group(1).strip().lower() if m else ""
        rationale = "router parsed via regex fallback"
    if bk not in SUPPORTED_BACKENDS:
        bk = DEFAULT_TYPE_TO_BACKEND.get(marker.type, "python")
        rationale = rationale or "router output unparseable"
    return _filter_allowed(bk, allowed), rationale


async def route_marker(
    client,
    model: str,
    *,
    marker: MMMarker,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
) -> tuple[str, str]:
    """Decide the backend for ``marker``. Returns ``(backend, rationale)``."""
    allowed = _allowed_backends()

    # ``image_api`` only available when actually configured.
    from seer.tools.images import is_available as _img_available
    if not _img_available() and "image_api" in allowed:
        allowed = [b for b in allowed if b != "image_api"]
    if not allowed:
        allowed = ["python"]

    # 1. Author pinned a backend.
    if marker.backend:
        if marker.backend in allowed:
            return marker.backend, "author-pinned backend"
        # Pinned but disallowed → fallback.
        return _filter_allowed(marker.backend, allowed), "author-pinned but disallowed; fallback"

    # 2. Router disabled → deterministic mapping.
    if not CONFIG.mm_router_enabled:
        return (
            _filter_allowed(DEFAULT_TYPE_TO_BACKEND.get(marker.type, "python"), allowed),
            "router disabled; deterministic mapping",
        )

    # 3. Ask the router.
    return await _route_via_llm(
        client, model,
        marker=marker,
        leaf_path=leaf_path,
        leaf_brief=leaf_brief,
        papers_context=papers_context,
        section_content_summary=section_content_summary,
        allowed=allowed,
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _papers_context_for_leaf(
    leaf: OutlineLeaf,
    db: PaperDB,
    max_papers: int = 14,
) -> str:
    """Build a short context string the renderer can pull entities/dates from."""
    lines: list[str] = []
    for pid in leaf.paper_ids[:max_papers]:
        p = db.get(pid)
        if p is None:
            continue
        title = (p.title or "").replace("\n", " ").strip()
        year = p.year or ""
        tldr = (p.tldr or (p.abstract or "")[:160]).replace("\n", " ").strip()
        lines.append(f"- {title}" + (f" ({year})" if year else "") +
                     (f" — {tldr[:160]}" if tldr else ""))
    if not lines:
        return ""
    return "\n".join(lines)


def _parse_summary_json(raw: str) -> str:
    cleaned = (raw or "").strip()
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


async def _summarize_leaf_content(
    body: str,
    *,
    query: str,
) -> str:
    api_base = (os.getenv("PAPER_SEARCH_OPENAI_API_BASE") or "").strip()
    api_key = (os.getenv("PAPER_SEARCH_OPENAI_API_KEY") or "").strip()
    model_name = (os.getenv("PAPER_SEARCH_SUMMARY_MODEL_NAME") or "").strip()
    max_chars_raw = (os.getenv("VISIT_SUMMARY_MAX_INPUT_CHARS") or "").strip()
    try:
        max_chars = int(max_chars_raw) if max_chars_raw else 24000
    except ValueError:
        max_chars = 24000

    content = (body or "").strip()
    if not content or not (api_base and model_name):
        return ""

    user_content = VISIT_SUMMARY_PROMPT.format(
        query=(query or "").strip() or "Summarize the section content relevant to this multimodal artefact.",
        paper_content=content[:max_chars] if len(content) > max_chars else content,
    )

    def _sync_call() -> str:
        client = OpenAI(**openai_client_kwargs(
            api_key=api_key or None,
            base_url=api_base,
        ))
        resp = chat_completions_create_sync(
            client,
            model=model_name,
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
        log_llm_response("survey_mm_section_summary", resp, text_preview=180)
        raw = (resp.choices[0].message.content or "").strip()
        if not raw:
            return ""
        return _parse_summary_json(raw)

    try:
        return await asyncio.to_thread(_sync_call)
    except Exception as e:
        logger.warning("[MM] section summary failed for query=%r: %s", query[:80], e)
        return ""


_GENERIC_FENCE_RE = re.compile(
    r"^(?P<fence>`{3,})\s*\n(?P<body>.+?)\n(?P=fence)\s*$",
    re.DOTALL,
)
_TYPED_FENCE_RE = re.compile(
    r"^(?P<fence>`{3,})(?P<lang>[A-Za-z_][\w+-]*)\s*\n(?P<body>.+?)\n(?P=fence)\s*$",
    re.DOTALL,
)
_LEADING_FENCE_LINE_RE = re.compile(r"^`{3,}(?:[A-Za-z_][\w+-]*)?\s*$")
_TRAILING_FENCE_LINE_RE = re.compile(r"^`{3,}\s*$")


def _strip_outer_fence(text: str) -> str:
    """Strip an outer ```...``` wrapper that has no language tag."""
    s = text.strip()
    m = _GENERIC_FENCE_RE.match(s)
    if m:
        return m.group("body").strip()
    return s


def _ensure_fenced(text: str, lang: str) -> str:
    """Return a fenced code block in language ``lang``. If ``text`` already
    has a typed fence we keep it; if it has a generic fence we replace; else
    we wrap."""
    s = text.strip()
    m = _TYPED_FENCE_RE.match(s)
    if m:
        return s
    m = _GENERIC_FENCE_RE.match(s)
    if m:
        body = m.group("body").strip()
        return f"```{lang}\n{body}\n```"
    return f"```{lang}\n{s}\n```"


def _extract_fenced_body(text: str) -> str:
    """Return the code/body inside a fenced block, or a best-effort body.

    This is tolerant to malformed LLM output such as:
    - four-backtick fences,
    - a leading fence without a closing fence,
    - a trailing fence with the wrong length.
    """
    s = text.strip()
    m = _TYPED_FENCE_RE.match(s)
    if m:
        return m.group("body").strip()
    m = _GENERIC_FENCE_RE.match(s)
    if m:
        return m.group("body").strip()
    lines = s.splitlines()
    if lines and _LEADING_FENCE_LINE_RE.match(lines[0].strip()):
        lines = lines[1:]
    if lines and _TRAILING_FENCE_LINE_RE.match(lines[-1].strip()):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _normalize_fenced(text: str, lang: str) -> str:
    """Normalize arbitrary or malformed fenced output into ```lang ... ```."""
    body = _extract_fenced_body(text)
    return f"```{lang}\n{body.strip()}\n```"


def _safe_slug(text: str, default: str = "mm") -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return s[:48] or default


def _artifact_stem(backend: str, leaf_path: str, mm_type: str, description: str) -> str:
    digest = hashlib.sha1(
        f"{backend}|{leaf_path}|{mm_type}|{description}".encode("utf-8")
    ).hexdigest()[:10]
    return f"{backend}-{_safe_slug(mm_type)}-{digest}"


def _relative_asset_path(out_dir: Optional[Path], asset_path: Path) -> str:
    """Return a markdown-friendly relative path whenever possible."""
    asset_path = asset_path.resolve()
    if out_dir is not None:
        try:
            return asset_path.relative_to(out_dir.resolve().parent).as_posix()
        except Exception:
            pass
    return asset_path.as_posix()


def _should_run_mm_review() -> bool:
    if not CONFIG.mm_review_enabled:
        return False
    return bool((CONFIG.mm_review_api_url or "").strip() and (CONFIG.mm_review_model or "").strip())


def _resolve_local_image_path(out_dir: Optional[Path], path_or_url: str) -> Optional[Path]:
    raw = (path_or_url or "").strip()
    if not raw or re.match(r"^https?://", raw, flags=re.IGNORECASE):
        return None
    p = Path(raw)
    if p.is_absolute():
        return p if p.exists() else None
    if out_dir is not None:
        candidate = (out_dir.resolve().parent / raw).resolve()
        if candidate.exists():
            return candidate
        candidate = (out_dir.resolve() / raw).resolve()
        if candidate.exists():
            return candidate
    candidate = Path.cwd() / raw
    return candidate.resolve() if candidate.exists() else None


def _json_code_block(text: str) -> str:
    return json.dumps(text, ensure_ascii=False, indent=2)


def _review_reasons_blob(review: dict) -> str:
    parts: list[str] = []
    for key in (
        "instruction_following",
        "clarity_completeness",
        "visual_quality",
        "layout",
        "scholarly_style",
    ):
        item = review.get(key)
        if not isinstance(item, dict):
            continue
        score = item.get("score")
        reason = str(item.get("reason") or "").strip()
        if reason:
            parts.append(f"- {key}: {score}/10 — {reason}")
    return "\n".join(parts)


def _extract_json_obj(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    if text.startswith("```json"):
        text = text[7:]
    elif text.startswith("```"):
        text = text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        try:
            obj = json.loads(text[start:end + 1])
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


async def _review_generated_image(
    image_path: Path,
    *,
    info_text: str,
) -> dict:
    if not _should_run_mm_review() or not image_path.exists():
        return {}

    suffix = image_path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix == "jpg" else suffix
    image_bytes = image_path.read_bytes()
    image_url = f"data:image/{mime};base64,{base64.b64encode(image_bytes).decode('utf-8')}"
    user_text = get_mm_figure_review_user_prompt(info_text)

    def _sync_call() -> dict:
        client = OpenAI(**openai_client_kwargs(
            api_key=(CONFIG.mm_review_api_key or "").strip() or None,
            base_url=(CONFIG.mm_review_api_url or "").strip(),
        ))
        resp = chat_completions_create_sync(
            client,
            model=(CONFIG.mm_review_model or "").strip(),
            messages=[
                {"role": "system", "content": MM_FIGURE_REVIEW_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_url}},
                        {"type": "text", "text": user_text},
                    ],
                },
            ],
        )
        log_llm_response("survey_mm_review", resp, text_preview=220)
        raw = (resp.choices[0].message.content or "").strip()
        return _extract_json_obj(raw)

    try:
        review = await asyncio.wait_for(
            asyncio.to_thread(_sync_call),
            timeout=float(CONFIG.mm_review_timeout),
        )
    except asyncio.TimeoutError:
        logger.warning("[MM] image review timed out for %s", image_path.name)
        return {}
    except Exception as e:
        logger.warning("[MM] image review failed for %s: %s", image_path.name, e)
        return {}

    total = review.get("total_score")
    if not isinstance(total, int):
        try:
            total = int(total)
        except Exception:
            total = 0
    review["total_score"] = total
    return review


def _build_generation_info(
    *,
    leaf_path: str,
    mm_type: str,
    description: str,
    backend: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    generation_payload: dict,
) -> str:
    info = {
        "leaf": leaf_path,
        "type": mm_type,
        "description": description,
        "backend": backend,
        "leaf_brief": leaf_brief,
        "papers_context": papers_context,
        "section_content_summary": section_content_summary,
        "generation_payload": generation_payload,
    }
    return _json_code_block(info)


async def _run_subprocess(
    *argv: str,
    cwd: Path,
    timeout: float,
    env: Optional[dict[str, str]] = None,
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        raise
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


def _latest_artifact(work_dir: Path, suffixes: tuple[str, ...]) -> Optional[Path]:
    candidates = [p for p in work_dir.rglob("*") if p.is_file() and p.suffix.lower() in suffixes]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


async def _render_python_figure(
    code: str,
    *,
    leaf_path: str,
    mm_type: str,
    description: str,
    out_dir: Optional[Path],
    timeout: float,
) -> tuple[str, dict]:
    if out_dir is None:
        return (
            _placeholder("python output dir unavailable", mm_type, description),
            {"fallback": "python output dir unavailable"},
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _artifact_stem("python", leaf_path, mm_type, description)
    work_dir = out_dir / f".{stem}-tmp"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    source_path = out_dir / f"{stem}.py"
    source_path.write_text(code.strip() + "\n", encoding="utf-8")

    # Force a headless matplotlib backend, configure CJK-capable fonts when
    # available, and neutralize blocking show() calls. The generated script may
    # re-import pyplot; rcParams survive that import.
    runner = (
        "import os\n"
        "os.environ.setdefault('MPLBACKEND', 'Agg')\n"
        "try:\n"
        "    import matplotlib\n"
        "    matplotlib.use('Agg')\n"
        "    import matplotlib.pyplot as plt\n"
        "    from matplotlib import font_manager as _fm\n"
        "    _cjk_keywords = ('noto sans cjk', 'noto serif cjk', 'source han sans', 'source han serif', 'wenquanyi', 'simhei', 'microsoft yahei', 'pingfang', 'heiti', 'songti', 'stheiti', 'arial unicode ms')\n"
        "    _chosen = []\n"
        "    try:\n"
        "        for _font in _fm.fontManager.ttflist:\n"
        "            _name = (_font.name or '').lower()\n"
        "            if any(_kw in _name for _kw in _cjk_keywords):\n"
        "                _chosen.append(_font.name)\n"
        "                break\n"
        "    except Exception:\n"
        "        pass\n"
        "    plt.rcParams['font.family'] = 'sans-serif'\n"
        "    plt.rcParams['font.sans-serif'] = _chosen + ['Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei', 'SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']\n"
        "    plt.rcParams['axes.unicode_minus'] = False\n"
        "    plt.show = lambda *args, **kwargs: None\n"
        "except Exception:\n"
        "    pass\n\n"
        f"{code.strip()}\n"
    )
    runner_path = work_dir / "render.py"
    runner_path.write_text(runner, encoding="utf-8")

    env = dict(os.environ)
    env.setdefault("MPLBACKEND", "Agg")
    try:
        rc, stdout, stderr = await _run_subprocess(
            sys.executable, str(runner_path.name),
            cwd=work_dir, timeout=timeout, env=env,
        )
    except asyncio.TimeoutError:
        shutil.rmtree(work_dir, ignore_errors=True)
        return (
            _placeholder("python render timed out", mm_type, description),
            {"code_path": _relative_asset_path(out_dir, source_path), "fallback": "python render timed out"},
        )

    produced = _latest_artifact(work_dir, (".png", ".jpg", ".jpeg", ".svg", ".webp"))
    if rc != 0 or produced is None:
        shutil.rmtree(work_dir, ignore_errors=True)
        detail = (stderr or stdout).strip()[:400]
        return (
            _placeholder("python render failed", mm_type, description),
            {
                "code_path": _relative_asset_path(out_dir, source_path),
                "fallback": "python render failed",
                "runtime_error": detail,
            },
        )

    final_path = out_dir / f"{stem}{produced.suffix.lower()}"
    shutil.move(str(produced), str(final_path))
    shutil.rmtree(work_dir, ignore_errors=True)
    rel_img = _relative_asset_path(out_dir, final_path)
    alt = (description or mm_type).replace("\n", " ").strip()
    return (
        f"\n\n![{alt}]({rel_img})\n\n",
        {
            "code_path": _relative_asset_path(out_dir, source_path),
            "image_path": rel_img,
            "image_abs_path": str(final_path),
        },
    )


def _placeholder(text: str, type_label: str, description: str) -> str:
    """Return empty markdown fragment when render fails so debug placeholders never leak into published prose."""
    return ""


_ORPHANED_FIGURE_LEADIN_EN_RE = re.compile(
    r"^(?:The\s+)?(?:following\s+)?(?:figure|diagram|flowchart|chart|schematic|illustration|visual|plot|timeline|mindmap)"
    r"(?:\s+(?:below|above|here|following))?\b[^\n]{0,220}[.:]\s*$",
    flags=re.I,
)
_ORPHANED_FIGURE_LEADIN_ZH_RE = re.compile(
    r"^(?:如下|下|以下)?(?:图|流程图|架构图|示意图|对比图|时间线)[^\n]{0,120}[：:。]\s*$"
)


def _strip_orphaned_figure_leadin(prefix: str) -> str:
    """If an omitted visual marker is immediately preceded by a standalone short
    lead-in line like 'The figure below illustrates ...', drop that orphan line
    so prose does not point to a missing figure."""
    if not prefix or not prefix.strip():
        return prefix
    trailing_ws = prefix[len(prefix.rstrip()):]
    trimmed = prefix.rstrip()
    # Split off the last paragraph; only drop if it is a single standalone lead-in sentence
    # with no citations or substantive multi-sentence argument.
    sep_idx = trimmed.rfind("\n\n")
    last_para = trimmed[sep_idx + 2:] if sep_idx >= 0 else trimmed
    cand = last_para.strip()
    if (
        "\n" not in cand
        and "[" not in cand
        and (
            _ORPHANED_FIGURE_LEADIN_EN_RE.match(cand)
            or _ORPHANED_FIGURE_LEADIN_ZH_RE.match(cand)
        )
    ):
        before = trimmed[:sep_idx] if sep_idx >= 0 else ""
        return (before.rstrip() + "\n\n") if before.strip() else ""
    return trimmed + trailing_ws


def _validate_python_code(code: str) -> str:
    """Return an error string when the generated python looks unusable."""
    src = (code or "").strip()
    if not src:
        return "empty python output"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        msg = e.msg or "syntax error"
        if e.lineno:
            return f"{msg} at line {e.lineno}"
        return msg

    forbidden = {"graphviz", "pygraphviz", "pydot", "pydotplus"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = (alias.name or "").split(".", 1)[0]
                if root in forbidden:
                    return (
                        f"unsupported import '{alias.name}'; use matplotlib "
                        "patches/arrows or networkx layouts instead"
                    )
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in forbidden:
                return (
                    f"unsupported import from '{node.module}'; use matplotlib "
                    "patches/arrows or networkx layouts instead"
                )
    if "graphviz_layout" in src:
        return "unsupported graphviz_layout; use networkx.spring_layout or manual matplotlib positions"
    return ""


async def _llm_render_block(
    client,
    model: str,
    *,
    backend: str,
    mm_type: str,
    description: str,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    retry_feedback: str = "",
) -> str:
    """Single LLM call -> raw backend output for a code-rendered backend."""
    resolved_type, system_prompt, user = get_mm_user_prompt(
        backend=backend,
        mm_type=mm_type,
        description=description,
        leaf_path=leaf_path,
        leaf_brief=leaf_brief,
        papers_context=papers_context,
        section_content_summary=section_content_summary,
    )
    if retry_feedback.strip():
        user += (
            "\n\n## Retry feedback\n"
            "The previous attempt was unusable. Regenerate the FULL artifact from scratch.\n"
            f"- Failure signal: {retry_feedback.strip()}\n"
            "- Do not truncate the output.\n"
            "- For python, output one complete runnable script only.\n"
            "- Do not import graphviz, pygraphviz, pydot, or use graphviz_layout; draw diagrams with matplotlib patches/arrows.\n"
            "- If labels include Chinese/CJK text, configure matplotlib fonts with font_manager and keep text short.\n"
        )
    try:
        resp = await chat_completions_create(
            client, model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
            temperature=CONFIG.mm_temperature,
            max_tokens=CONFIG.mm_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        logger.warning(f"[MM] {backend} render failed for type={mm_type}: {e}")
        return "" if backend == "python" else _placeholder(f"{backend} unavailable", resolved_type, description)
    log_llm_response("survey_mm", resp, text_preview=120)
    raw = (resp.choices[0].message.content or "").strip()
    if not raw:
        return "" if backend == "python" else _placeholder(f"{backend} empty response", resolved_type, description)
    if backend == "python":
        rendered = _normalize_fenced(_strip_outer_fence(raw), "python")
        return rendered.strip()
    return "\n\n" + raw.strip() + "\n\n"


async def _llm_image_prompt(
    client,
    model: str,
    *,
    mm_type: str,
    description: str,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    retry_feedback: str = "",
) -> str:
    """One LLM call → English image-generation prompt (~30–80 words)."""
    _, system_prompt, user = get_mm_user_prompt(
        backend="image_api",
        mm_type=mm_type,
        description=description,
        leaf_path=leaf_path,
        leaf_brief=leaf_brief,
        papers_context=papers_context,
        section_content_summary=section_content_summary,
    )
    if retry_feedback.strip():
        user += (
            "\n\n## Retry feedback\n"
            "The previous generated image was judged low-quality by a strict scientific-figure reviewer.\n"
            f"- Failure signal: {retry_feedback.strip()}\n"
            "- Rewrite the image prompt from scratch.\n"
            "- Make the diagram more concrete, structured, and publication-style.\n"
            "- Keep it compact and use the full canvas effectively.\n"
        )
    try:
        resp = await chat_completions_create(
            client, model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user},
            ],
            temperature=CONFIG.mm_temperature,
            max_tokens=CONFIG.mm_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        logger.warning(f"[MM] image-prompt LLM failed: {e}")
        return ""
    log_llm_response("survey_mm", resp, text_preview=120)
    text = (resp.choices[0].message.content or "").strip()
    text = re.sub(r"^```.*?\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    text = text.strip(' "\n')
    return text


async def _render_via_image_api(
    client,
    model: str,
    *,
    mm_type: str,
    description: str,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    out_dir: Optional[Path],
) -> tuple[str, dict]:
    """Image-API render. Returns ``(markdown_fragment, extra_record_fields)``.

    On any failure → placeholder fragment and ``extra["fallback"] = "..."``.
    """
    from seer.tools.images import generate_image, is_available
    if not is_available():
        return (_placeholder("image_api unconfigured", mm_type, description),
                {"image_prompt": "", "image_path": "", "fallback": "unconfigured"})
    attempts = max(1, 1 + int(CONFIG.mm_review_max_regen))
    threshold = max(0, int(CONFIG.mm_review_threshold))
    retry_feedback = ""
    last_prompt = ""
    last_path = ""
    last_review: dict = {}

    for attempt in range(1, attempts + 1):
        prompt = await _llm_image_prompt(
            client, model,
            mm_type=mm_type, description=description,
            leaf_path=leaf_path, leaf_brief=leaf_brief,
            papers_context=papers_context,
            section_content_summary=section_content_summary,
            retry_feedback=retry_feedback,
        )
        last_prompt = prompt
        if not prompt:
            return (_placeholder("image_api prompt-gen failed", mm_type, description),
                    {"image_prompt": "", "image_path": "", "fallback": "prompt-gen failed"})
        path_or_url = await generate_image(prompt, out_dir=out_dir)
        last_path = path_or_url or ""
        if not path_or_url:
            retry_feedback = "The image API call returned no image."
            continue

        local_image = _resolve_local_image_path(out_dir, path_or_url)
        generation_info = _build_generation_info(
            leaf_path=leaf_path,
            mm_type=mm_type,
            description=description,
            backend="image_api",
            leaf_brief=leaf_brief,
            papers_context=papers_context,
            section_content_summary=section_content_summary,
            generation_payload={"image_prompt": prompt},
        )
        review = await _review_generated_image(local_image, info_text=generation_info) if local_image else {}
        last_review = review or {}
        total_score = int((review or {}).get("total_score") or 0)
        if not review or total_score >= threshold:
            alt = (description or mm_type).replace("\n", " ").strip()
            fragment = f"\n\n![{alt}]({path_or_url})\n\n"
            extra = {
                "image_prompt": prompt,
                "image_path": path_or_url,
                "review_total_score": total_score,
                "review_result": review,
            }
            if attempt > 1:
                extra["generation_attempts"] = attempt
            return fragment, extra

        retry_feedback = (
            f"MLLM review score={total_score}/{threshold} threshold not met.\n"
            f"{_review_reasons_blob(review)}"
        )
        logger.warning(
            "[MM] image_api review low score for %s (attempt %d/%d): %d",
            leaf_path,
            attempt,
            attempts,
            total_score,
        )

    return (
        _placeholder("image_api review failed", mm_type, description),
        {
            "image_prompt": last_prompt,
            "image_path": last_path,
            "fallback": f"review score below threshold {threshold}",
            "review_total_score": int((last_review or {}).get("total_score") or 0),
            "review_result": last_review,
            "generation_attempts": attempts,
        },
    )


def _deterministic_python_fallback_code(mm_type: str, description: str) -> str:
    """Small no-dependency matplotlib fallback used after LLM code failures."""
    desc = (description or mm_type or "Survey figure").strip()
    parts = [p.strip() for p in re.split(r"\s*(?:→|->|=>|;|,)\s*", desc) if p.strip()]
    if len(parts) < 3:
        parts = ["Input / Context", desc, "Output / Implication"]
    parts = parts[:5]
    title = desc[:120]
    return f"""import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

labels = {json.dumps(parts, ensure_ascii=False)}
title = {json.dumps(title, ensure_ascii=False)}
fig, ax = plt.subplots(figsize=(10, 3.8))
ax.set_axis_off()
colors = ['#dbeafe', '#dcfce7', '#fef3c7', '#ede9fe', '#fee2e2']

def wrap_label(text, width=18):
    if any(ord(ch) > 127 for ch in text):
        return '\\n'.join(text[i:i+10] for i in range(0, len(text), 10))
    return '\\n'.join(textwrap.wrap(text, width=width)) or text

n = len(labels)
box_w = 0.78 / max(n, 1)
for i, label in enumerate(labels):
    x = 0.08 + i * (0.84 / max(n, 1))
    y = 0.42
    box = FancyBboxPatch(
        (x, y), box_w, 0.26,
        boxstyle='round,pad=0.025,rounding_size=0.02',
        linewidth=1.4,
        edgecolor='#334155',
        facecolor=colors[i % len(colors)],
    )
    ax.add_patch(box)
    ax.text(x + box_w / 2, y + 0.13, wrap_label(label), ha='center', va='center', fontsize=10)
    if i < n - 1:
        ax.add_patch(FancyArrowPatch(
            (x + box_w + 0.01, y + 0.13),
            (x + 0.84 / max(n, 1) - 0.01, y + 0.13),
            arrowstyle='-|>', mutation_scale=13,
            linewidth=1.2, color='#475569',
        ))
ax.text(0.5, 0.84, wrap_label(title, width=55), ha='center', va='center', fontsize=12, weight='bold')
ax.text(0.5, 0.18, 'Schematic fallback rendering', ha='center', va='center', fontsize=8, color='#64748b')
plt.tight_layout()
plt.savefig('./figure.png', dpi=150, bbox_inches='tight')
plt.show()
"""


async def _render_python_with_retries(
    client,
    model: str,
    *,
    marker: MMMarker,
    leaf: OutlineLeaf,
    papers_context: str,
    section_content_summary: str,
    image_out_dir: Optional[Path],
    max_attempts: int = 3,
) -> tuple[str, dict]:
    last_text = _placeholder("python generation failed", marker.type, marker.description)
    last_extra: dict = {"fallback": "python generation failed"}
    retry_feedback = ""
    attempts = max(max(1, max_attempts), 1 + int(CONFIG.mm_review_max_regen))
    threshold = max(0, int(CONFIG.mm_review_threshold))

    for attempt in range(1, attempts + 1):
        raw = await _llm_render_block(
            client, model,
            backend="python",
            mm_type=marker.type,
            description=marker.description,
            leaf_path=leaf.path,
            leaf_brief=leaf.brief or "",
            papers_context=papers_context,
            section_content_summary=section_content_summary,
            retry_feedback=retry_feedback,
        )
        code = _extract_fenced_body(raw)
        code_error = _validate_python_code(code)
        if code_error:
            last_text = _placeholder("python render failed", marker.type, marker.description)
            last_extra = {
                "fallback": "python code invalid",
                "runtime_error": code_error,
            }
            retry_feedback = f"Generated python was incomplete/invalid: {code_error}"
            logger.warning(
                "[MM] python code invalid for %s (attempt %d/%d): %s",
                leaf.path,
                attempt,
                attempts,
                code_error,
            )
            continue

        rendered, extra = await _render_python_figure(
            code,
            leaf_path=leaf.path,
            mm_type=marker.type,
            description=marker.description,
            out_dir=image_out_dir,
            timeout=float(CONFIG.mm_image_api_timeout),
        )
        if not extra.get("fallback"):
            image_path = _resolve_local_image_path(image_out_dir, str(extra.get("image_path") or ""))
            generation_info = _build_generation_info(
                leaf_path=leaf.path,
                mm_type=marker.type,
                description=marker.description,
                backend="python",
                leaf_brief=leaf.brief or "",
                papers_context=papers_context,
                section_content_summary=section_content_summary,
                generation_payload={
                    "generated_python_code": code,
                    "image_path": extra.get("image_path") or "",
                },
            )
            review = await _review_generated_image(image_path, info_text=generation_info) if image_path else {}
            total_score = int((review or {}).get("total_score") or 0)
            extra["review_total_score"] = total_score
            extra["review_result"] = review
            if not review or total_score >= threshold:
                if attempt > 1:
                    extra["generation_attempts"] = attempt
                return rendered, extra
            last_text = rendered
            last_extra = extra
            retry_feedback = (
                f"MLLM review score={total_score}/{threshold} threshold not met.\n"
                f"{_review_reasons_blob(review)}"
            )
            logger.warning(
                "[MM] python figure review low score for %s (attempt %d/%d): %d",
                leaf.path,
                attempt,
                attempts,
                total_score,
            )
            continue

        last_text = rendered
        last_extra = extra
        retry_feedback = (
            f"Previous python script failed at execution/render stage: "
            f"{extra.get('runtime_error') or extra.get('fallback') or 'unknown error'}"
        )
        logger.warning(
            "[MM] python render retry for %s (attempt %d/%d): %s",
            leaf.path,
            attempt,
            attempts,
            extra.get("runtime_error") or extra.get("fallback") or "unknown error",
        )

    fallback_code = _deterministic_python_fallback_code(marker.type, marker.description)
    fallback_text, fallback_extra = await _render_python_figure(
        fallback_code,
        leaf_path=leaf.path,
        mm_type=marker.type,
        description=marker.description,
        out_dir=image_out_dir,
        timeout=float(CONFIG.mm_image_api_timeout),
    )
    if not fallback_extra.get("fallback"):
        fallback_extra["fallback_backend"] = "deterministic_matplotlib"
        fallback_extra["previous_failure"] = dict(last_extra)
        fallback_extra["generation_attempts"] = attempts
        return fallback_text, fallback_extra

    last_extra = dict(last_extra)
    if not last_extra.get("fallback") and int(last_extra.get("review_total_score") or 0) < threshold:
        last_extra["fallback"] = f"review score below threshold {threshold}"
    last_extra["generation_attempts"] = attempts
    last_extra["fallback_attempt"] = fallback_extra
    return last_text, last_extra


async def _render_marker_with_backend(
    client,
    model: str,
    *,
    backend: str,
    marker: MMMarker,
    leaf: OutlineLeaf,
    papers_context: str,
    section_content_summary: str,
    image_out_dir: Optional[Path],
) -> tuple[str, dict]:
    extra: dict = {}
    if backend == "image_api":
        return await _render_via_image_api(
            client, model,
            mm_type=marker.type,
            description=marker.description,
            leaf_path=leaf.path,
            leaf_brief=leaf.brief or "",
            papers_context=papers_context,
            section_content_summary=section_content_summary,
            out_dir=image_out_dir,
        )

    if backend == "python":
        return await _render_python_with_retries(
            client,
            model,
            marker=marker,
            leaf=leaf,
            papers_context=papers_context,
            section_content_summary=section_content_summary,
            image_out_dir=image_out_dir,
        )
    raw = await _llm_render_block(
        client, model,
        backend=backend,
        mm_type=marker.type,
        description=marker.description,
        leaf_path=leaf.path,
        leaf_brief=leaf.brief or "",
        papers_context=papers_context,
        section_content_summary=section_content_summary,
    )
    return raw, extra


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def expand_mm_markers(
    body: str,
    *,
    leaf: OutlineLeaf,
    db: PaperDB,
    client,
    model: str,
    semaphore: asyncio.Semaphore,
    max_per_section: int,
    image_out_dir: Optional[Path] = None,
) -> tuple[str, list[dict]]:
    """Expand every ``<mm_content>`` marker found in ``body``.

    Returns the new body and a list of per-marker render records (for logging).
    Markers beyond ``max_per_section`` are kept but replaced with a short
    italic placeholder so the report still reads cleanly.
    """
    markers = find_mm_markers(body)
    if not markers:
        return body, []

    papers_context = _papers_context_for_leaf(leaf, db)
    rendered: list[Optional[str]] = [None] * len(markers)
    records: list[dict] = []
    summary_cache: dict[str, str] = {}

    async def _one(idx: int, marker: MMMarker, render: bool) -> None:
        if not render:
            rendered[idx] = ""
            records.append({
                "leaf": leaf.path, "type": marker.type,
                "description": marker.description, "rendered": False,
                "backend": marker.backend or "", "skip_reason": "per-section cap",
                "papers_context": papers_context,
            })
            return

        async with semaphore:
            summary_key = marker.description.strip() or marker.type
            section_content_summary = summary_cache.get(summary_key, "")
            if summary_key not in summary_cache:
                section_content_summary = await _summarize_leaf_content(
                    body,
                    query=marker.description or marker.type,
                )
                summary_cache[summary_key] = section_content_summary
            backend, rationale = await route_marker(
                client, model,
                marker=marker,
                leaf_path=leaf.path,
                leaf_brief=leaf.brief or "",
                papers_context=papers_context,
                section_content_summary=section_content_summary,
            )

            extra: dict = {}
            text, extra = await _render_marker_with_backend(
                client, model,
                backend=backend,
                marker=marker,
                leaf=leaf,
                papers_context=papers_context,
                section_content_summary=section_content_summary,
                image_out_dir=image_out_dir,
            )
            # If the chosen backend failed, fall back once to the default backend.
            if extra.get("fallback"):
                fallback_backend = _filter_allowed(
                    (CONFIG.mm_default_backend or "python").strip().lower(),
                    _allowed_backends(),
                )
                if fallback_backend and fallback_backend != backend:
                    fallback_text, fallback_extra = await _render_marker_with_backend(
                        client, model,
                        backend=fallback_backend,
                        marker=marker,
                        leaf=leaf,
                        papers_context=papers_context,
                        section_content_summary=section_content_summary,
                        image_out_dir=image_out_dir,
                    )
                    if not fallback_extra.get("fallback"):
                        text = fallback_text
                        extra["fallback_backend"] = fallback_backend
                        extra.update({
                            k: v for k, v in fallback_extra.items()
                            if k not in {"fallback", "runtime_error"}
                        })
                        extra.pop("fallback", None)
                        extra.pop("runtime_error", None)
                        backend = fallback_backend

        failed_final = bool(extra.get("fallback")) or not (text or "").strip()
        if failed_final:
            text = ""
        rendered[idx] = text
        rec = {
            "leaf": leaf.path,
            "type": marker.type,
            "description": marker.description,
            "rendered": not failed_final,
            "backend": backend,
            "router_rationale": rationale,
            "author_pinned_backend": marker.backend or "",
            "papers_context": papers_context,
            "section_content_summary": section_content_summary,
            "chars": len(text),
        }
        rec.update(extra)
        records.append(rec)

    coroutines: list = []
    for idx, marker in enumerate(markers):
        render_it = idx < max_per_section
        coroutines.append(_one(idx, marker, render_it))
    await asyncio.gather(*coroutines)

    parts: list[str] = []
    last = 0
    for marker, txt in zip(markers, rendered):
        segment = body[last: marker.start]
        if not (txt or "").strip():
            segment = _strip_orphaned_figure_leadin(segment)
        parts.append(segment)
        parts.append(txt or "")
        last = marker.end
    parts.append(body[last:])
    merged = "".join(parts)
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged, records
