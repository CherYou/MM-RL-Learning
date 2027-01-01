from __future__ import annotations

import asyncio
import json
import os
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional runtime dependency
    tiktoken = None  # type: ignore[assignment]

try:
    from seer.core import env as env_loader  # noqa: F401
    from seer.utils.browsing import (
        browse_excerpt,
        query_excerpt_enabled,
        arxiv_id_from_target,
        clean_direct_browse_target,
        find_paper_by_target,
        format_search_results_brief,
        normalize_browse_target,
        paper_from_direct_browse_target,
    )
    from seer.core.config import CONFIG as PHASE3_CONFIG
    from seer.pipeline.citations import (
        extract_citation_groups,
        find_uncited_material_claims,
        has_substantive_citation_evidence,
        lightweight_finalize_gate,
    )
    from seer.schemas.outline import Outline, OutlineLeaf, format_outline_context
    from seer.retrieval.paper_db import Paper, PaperDB
    from seer.core.settings import DRAFT_CONFIG, OUTLINE_CONFIG
    from seer.prompts.draft_leaf import (
        build_draft_leaf_fallback_user_prompt,
        build_draft_leaf_system_prompt,
        build_draft_leaf_user_prompt,
        build_draft_tool_definitions,
    )
    from seer.prompts.draft_post import (
        format_checklist_ctx,
        is_conclusion_leaf,
        is_introduction_leaf,
    )
    from seer.utils.llm import (
        chat_completions_create,
        extract_tool_calls_from_message,
        get_citation_judge_client,
        get_markdown_client,
        log_llm_response,
        parse_tool_args,
    )
    from seer.retrieval import search as search_tools
except ImportError:
    from seer.core import env as env_loader  # type: ignore # noqa: F401
    from seer.utils.browsing import (  # type: ignore
        browse_excerpt,
        query_excerpt_enabled,
        arxiv_id_from_target,
        clean_direct_browse_target,
        find_paper_by_target,
        format_search_results_brief,
        normalize_browse_target,
        paper_from_direct_browse_target,
    )
    from seer.core.config import CONFIG as PHASE3_CONFIG  # type: ignore
    from seer.pipeline.citations import (  # type: ignore
        extract_citation_groups,
        find_uncited_material_claims,
        has_substantive_citation_evidence,
        lightweight_finalize_gate,
    )
    from seer.schemas.outline import Outline, OutlineLeaf, format_outline_context  # type: ignore
    from seer.retrieval.paper_db import Paper, PaperDB  # type: ignore
    from seer.core.settings import DRAFT_CONFIG, OUTLINE_CONFIG  # type: ignore
    from seer.prompts.draft_leaf import (  # type: ignore
        build_draft_leaf_fallback_user_prompt,
        build_draft_leaf_system_prompt,
        build_draft_leaf_user_prompt,
        build_draft_tool_definitions,
    )
    from seer.prompts.draft_post import (  # type: ignore
        format_checklist_ctx,
        is_conclusion_leaf,
        is_introduction_leaf,
    )
    from seer.utils.llm import (  # type: ignore
        chat_completions_create,
        extract_tool_calls_from_message,
        get_citation_judge_client,
        get_markdown_client,
        log_llm_response,
        parse_tool_args,
    )
    from seer.retrieval import search as search_tools  # type: ignore


logger = logging.getLogger("survey_draft_leaf_agent")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


WRITE_LEAF_MIN_CHARS = 120
CHAT_MESSAGE_OVERHEAD_TOKENS = 4
BROWSE_EVIDENCE_MAX_CHARS = 1800
BROWSE_EVIDENCE_MAX_BULLETS = 7
SUBMISSION_EVIDENCE_PER_PAPER_MAX_CHARS = 1200
SUBMISSION_EVIDENCE_FULL_TEXT_MAX_CHARS = 1800
SUBMISSION_EVIDENCE_MAX_PAPERS = 80

# Display / truncation constants
PAPER_SUMMARY_MAX_CHARS = 260
BROWSE_BULLET_MAX_CHARS = 320
BROWSE_BULLET_TRUNCATE_LEN = 317
BROWSE_FALLBACK_MAX_CHARS = 320
# Query-ranked browse view stored in the leaf evidence ledger (replayed by
# prepare_submission_evidence) instead of the raw text (up to ~58k chars).
BROWSE_LEDGER_EXCERPT_MAX_CHARS = 4000
BROWSE_TOOL_EXCERPT_HEAD_CHARS = 300
TOOL_RESULT_PREVIEW_MAX_CHARS = 900
# Cached PaperDB.full_text at least this long is reused without re-browsing.
# Shorter texts are usually metadata fallbacks (title/TLDR/abstract only).
BROWSE_REUSE_MIN_CHARS = int(os.getenv("SURVEY_DRAFT_BROWSE_REUSE_MIN_CHARS", "1500"))
_CITATION_JUDGE_CLIENT_MODEL: tuple[Any, str] | None = None


def _citation_validation_enabled() -> bool:
    return bool(getattr(PHASE3_CONFIG, "citation_validation_enabled", True))


def _shared_citation_judge_client() -> tuple[Any, str]:
    global _CITATION_JUDGE_CLIENT_MODEL
    if _CITATION_JUDGE_CLIENT_MODEL is None:
        _CITATION_JUDGE_CLIENT_MODEL = get_citation_judge_client()
    return _CITATION_JUDGE_CLIENT_MODEL


class DraftLeafValidationError(RuntimeError):
    """Raised when no publishable, citation-grounded leaf body remains."""


@dataclass
class DraftLeafAgentResult:
    leaf: OutlineLeaf
    body: str
    paper_ids: list[str]
    local_ref_map: dict[str, int] = field(default_factory=dict)
    critique: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    trace_path: str = ""
    stop_reason: str = ""


@dataclass(frozen=True)
class RetainedEvidenceRecord:
    """Immutable leaf-local copy of one complete search or browse payload."""

    sequence: int
    round_index: int | str
    tool_name: str
    tool_call_id: str
    arguments_json: str
    content: str
    candidate_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "round_index": self.round_index,
            "tool_name": self.tool_name,
            "tool_call_id": self.tool_call_id,
            "arguments_json": self.arguments_json,
            "content": self.content,
            "candidate_ids": list(self.candidate_ids),
        }


def _dedupe_ids(paper_ids: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for pid in paper_ids:
        value = str(pid or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _compact_ws(text: str) -> str:
    return " ".join((text or "").split())


def _evidence_bullets_from_content(content: str) -> list[str]:
    text = re.sub(r"^\s*\[Query-focused summary\]\s*", "", content or "", flags=re.I)
    chunks = [
        part.strip(" -•\t")
        for part in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z0-9])", text)
        if part.strip()
    ]
    bullets: list[str] = []
    used = 0
    for chunk in chunks:
        bullet = _compact_ws(chunk)
        if not bullet:
            continue
        if len(bullet) > BROWSE_BULLET_MAX_CHARS:
            bullet = bullet[:BROWSE_BULLET_TRUNCATE_LEN].rstrip() + "..."
        added = len(bullet) + 4
        if bullets and (used + added > BROWSE_EVIDENCE_MAX_CHARS or len(bullets) >= BROWSE_EVIDENCE_MAX_BULLETS):
            break
        bullets.append(bullet)
        used += added
    if not bullets and content:
        bullets.append(_compact_ws(content)[:BROWSE_FALLBACK_MAX_CHARS])
    return bullets


def _browse_ledger_view(content: str, focus: str) -> str:
    """Query-ranked evidence retained in the ledger; raw text stays in PaperDB."""
    if not query_excerpt_enabled():
        return content
    return browse_excerpt(content, focus, max_chars=BROWSE_LEDGER_EXCERPT_MAX_CHARS)


def _format_browse_evidence_result(prefix: str, paper_id: str, content: str, focus: str = "") -> str:
    view = content
    if focus and query_excerpt_enabled():
        view = browse_excerpt(
            content,
            focus,
            max_chars=BROWSE_EVIDENCE_MAX_CHARS + 600,
            head_chars=BROWSE_TOOL_EXCERPT_HEAD_CHARS,
        )
        view = "\n".join(
            line for line in view.splitlines() if not re.match(r"^\[(?:Opening|Passage \d|Query-ranked)", line)
        )
    bullets = _evidence_bullets_from_content(view)
    lines = [
        f"{prefix} {paper_id}.",
        "Evidence retained in the leaf-local append-only ledger for submission grounding.",
    ]
    for bullet in bullets:
        lines.append(f"- {bullet}")
    if len(_compact_ws(content)) > sum(len(b) for b in bullets) + 400:
        lines.append("[stored externally] Additional browse text is available in PaperDB.full_text.")
    return "\n".join(lines)


def _retain_tool_evidence(
    records: list[RetainedEvidenceRecord],
    *,
    round_index: int | str,
    tool_name: str,
    tool_call_id: str,
    arguments: dict[str, Any],
    content: str,
    candidate_ids: Iterable[str],
) -> None:
    """Append evidence without retaining mutable message or argument objects."""
    records.append(
        RetainedEvidenceRecord(
            sequence=len(records) + 1,
            round_index=round_index,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            arguments_json=_compact_json(arguments),
            content=str(content or ""),
            candidate_ids=tuple(_dedupe_ids(candidate_ids)),
        )
    )


def _make_local_ref_map(paper_ids: list[str]) -> dict[str, int]:
    return {pid: idx for idx, pid in enumerate(_dedupe_ids(paper_ids), 1)}


def _extract_local_ref_numbers(text: str) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for match in re.finditer(r"\bL(\d+)\b", text or ""):
        number = int(match.group(1))
        if number in seen:
            continue
        seen.add(number)
        out.append(number)
    return out


def rewrite_local_citations_to_global(body: str, local_ref_map: dict[str, int], global_ref_map: dict[str, dict]) -> str:
    local_to_global: dict[int, int] = {}
    for pid, local_num in local_ref_map.items():
        info = global_ref_map.get(pid) or {}
        try:
            local_to_global[int(local_num)] = int(info.get("num"))
        except (TypeError, ValueError):
            continue

    def _replace_block(match: re.Match) -> str:
        inner = match.group(1)
        if not re.search(r"\bL\d+\b", inner):
            return match.group(0)

        def _replace_one(local_match: re.Match) -> str:
            local_num = int(local_match.group(1))
            global_num = local_to_global.get(local_num)
            return str(global_num) if global_num is not None else local_match.group(0)

        return "[" + re.sub(r"\bL(\d+)\b", _replace_one, inner) + "]"

    return re.sub(r"\[([^\]]*\bL\d+\b[^\]]*)\]", _replace_block, body or "")


def selected_papers_from_local_citations(
    body: str,
    local_ref_map: dict[str, int],
    *,
    fallback_all: bool = True,
) -> list[str]:
    number_to_pid = {number: pid for pid, number in local_ref_map.items()}
    selected: list[str] = []
    seen: set[str] = set()
    for number in _extract_local_ref_numbers(body):
        pid = number_to_pid.get(number)
        if pid and pid not in seen:
            selected.append(pid)
            seen.add(pid)
    if selected or not fallback_all:
        return selected
    return list(local_ref_map.keys())


def _strip_duplicate_heading(content: str, leaf: OutlineLeaf) -> str:
    lines = (content or "").split("\n")
    first_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip():
            first_idx = idx
            break
    if first_idx is None:
        return content or ""
    first_line = lines[first_idx].strip()
    heading_text = re.sub(r"^#+\s*", "", first_line).strip()
    for title in (leaf.heading, leaf.h2, leaf.h1):
        if title and heading_text.lower() == title.lower():
            return "\n".join(lines[first_idx + 1 :]).lstrip("\n")
    return content or ""


def _has_local_citation(text: str) -> bool:
    return bool(re.search(r"\[[^\]]*\bL\d+\b[^\]]*\]", text or ""))


def _mm_content_count(text: str) -> int:
    return len(re.findall(r"<mm_content\b[^>]*(?:/>|>.*?</mm_content>)", text or "", flags=re.IGNORECASE | re.DOTALL))


def _is_abnormal_body(
    body: str,
    *,
    leaf: OutlineLeaf | None = None,
    relax_soft_gates: bool = False,
) -> str:
    cleaned = (body or "").strip()
    if not cleaned:
        return "empty output"
    substantive = re.sub(r"[\W_]+", "", cleaned, flags=re.UNICODE)
    if not substantive:
        return "non-substantive output"
    if len(cleaned) < WRITE_LEAF_MIN_CHARS:
        return f"too short ({len(cleaned)} chars < {WRITE_LEAF_MIN_CHARS})"
    mm_count = _mm_content_count(cleaned)
    min_mm = max(0, int(getattr(PHASE3_CONFIG, "mm_min_per_section", 0) or 0))
    max_mm = max(min_mm, int(getattr(PHASE3_CONFIG, "mm_max_per_section", 1) or 1))
    if getattr(PHASE3_CONFIG, "mm_render_enabled", True):
        if mm_count < min_mm:
            return f"expected at least {min_mm} <mm_content ... /> marker(s), found {mm_count}"
        if mm_count > max_mm:
            return f"expected at most {max_mm} <mm_content ... /> marker(s), found {mm_count}"
    if not _citation_validation_enabled():
        return ""
    is_concl = leaf is not None and is_conclusion_leaf(leaf.path)
    if not _has_local_citation(cleaned) and not is_concl:
        return "no local citations like [L1]"
    if relax_soft_gates:
        return ""
    max_sources = max(
        0, int(getattr(PHASE3_CONFIG, "citation_max_sources_per_claim", 0) or 0)
    )
    citation_problems: list[str] = []
    if max_sources:
        for group in extract_citation_groups(cleaned, local=True):
            if len(group.citation_numbers) > max_sources:
                citation_problems.append(
                    f"citation group {group.group_id} has {len(group.citation_numbers)} "
                    f"sources; maximum is {max_sources}; split the claim into atomic sentences"
                )
    if not is_concl:
        for claim in find_uncited_material_claims(cleaned, local=True, limit=12):
            citation_problems.append(
                "high-risk factual claim lacks an adjacent citation: " + claim[:240]
            )
    if citation_problems:
        return (
            f"deterministic citation validation found {len(citation_problems)} "
            "problem(s); repair all of them in one pass:\n- "
            + "\n- ".join(citation_problems)
        )
    return ""


def _min_required_cited_papers(leaf: OutlineLeaf, db: PaperDB) -> int:
    if is_introduction_leaf(leaf.path):
        required = max(
            0, int(getattr(PHASE3_CONFIG, "introduction_min_cited_papers", 20) or 0)
        )
        return min(required, len(db))
    return 0


def _check_min_cited_papers(
    *,
    leaf: OutlineLeaf,
    db: PaperDB,
    body: str,
    candidate_ids: list[str],
) -> str:
    if not _citation_validation_enabled():
        return ""
    required = _min_required_cited_papers(leaf, db)
    if required <= 0:
        return ""
    cited = selected_papers_from_local_citations(body, _make_local_ref_map(candidate_ids), fallback_all=False)
    if len(cited) >= required:
        return ""
    return (
        f"Introduction requires at least {required} distinct cited papers in the body; "
        f"found {len(cited)}. Search/browse/select stronger sources and cite them with [L#]."
    )


def _write_trace(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("[DraftLeafAgent] failed to write trace %s: %s", path, exc)



def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return _jsonable(model_dump(mode="json"))
        except TypeError:
            return _jsonable(model_dump())
        except Exception:
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _jsonable(to_dict())
        except Exception:
            pass
    return str(value)


def _compact_json(value: Any) -> str:
    try:
        return json.dumps(_jsonable(value), ensure_ascii=False, separators=(",", ":"))
    except Exception:
        return str(value)


def _tiktoken_encoder(model: str) -> Any | None:
    if tiktoken is None:
        return None
    candidates = [model]
    lowered = model.lower()
    if "gpt-4" in lowered:
        candidates.append("gpt-4")
    if "gpt-3.5" in lowered:
        candidates.append("gpt-3.5-turbo")
    for candidate in candidates:
        try:
            return tiktoken.encoding_for_model(candidate)
        except Exception:
            continue
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _count_tokens_with_encoder(value: Any, encoder: Any | None) -> int:
    if encoder is None:
        return 0
    try:
        text = value if isinstance(value, str) else _compact_json(value)
        return len(encoder.encode(text))
    except Exception:
        return 0


def _message_to_token_record(message: Any, encoder: Any | None) -> dict[str, Any]:
    payload = _jsonable(message)
    role = payload.get("role", "") if isinstance(payload, dict) else ""
    content = payload.get("content", "") if isinstance(payload, dict) else ""
    tool_calls = payload.get("tool_calls", None) if isinstance(payload, dict) else None
    content_tokens = _count_tokens_with_encoder(content or "", encoder)
    tool_call_tokens = _count_tokens_with_encoder(tool_calls, encoder) if tool_calls else 0
    total = content_tokens + tool_call_tokens + CHAT_MESSAGE_OVERHEAD_TOKENS
    return {
        "role": role,
        "content_tokens": content_tokens,
        "tool_call_tokens": tool_call_tokens,
        "total_tokens": total,
        "chars": len(str(content or "")),
    }


def _estimate_chat_request_tokens(
    *,
    model: str,
    messages: list[Any],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    encoder = _tiktoken_encoder(model)
    if encoder is None:
        return {
            "available": False,
            "reason": "tiktoken is not installed or no usable encoding was found",
            "model": model,
        }
    message_records = [_message_to_token_record(message, encoder) for message in messages]
    tools_tokens = _count_tokens_with_encoder(tools or [], encoder) if tools else 0
    by_role: dict[str, int] = {}
    for record in message_records:
        role = str(record.get("role") or "unknown")
        by_role[role] = by_role.get(role, 0) + int(record.get("total_tokens") or 0)
    message_tokens = sum(int(record.get("total_tokens") or 0) for record in message_records)
    return {
        "available": True,
        "model": model,
        "encoding_note": "tiktoken estimate; non-OpenAI-compatible model tokenizers may differ",
        "messages_tokens": message_tokens,
        "tools_tokens": tools_tokens,
        "total_input_tokens_est": message_tokens + tools_tokens,
        "message_count": len(message_records),
        "by_role": by_role,
        "messages_tail": message_records[-5:],
    }


def _usage_to_dict(response: Any) -> dict[str, Any]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    value = _jsonable(usage)
    return value if isinstance(value, dict) else {"raw": value}


def _first_int_at_path(payload: dict[str, Any], *path: str) -> int:
    current: Any = payload
    for key in path:
        if not isinstance(current, dict):
            return 0
        current = current.get(key)
    try:
        return int(current or 0)
    except (TypeError, ValueError):
        return 0


def _extract_response_token_usage(response: Any) -> dict[str, Any]:
    usage = _usage_to_dict(response)
    prompt_tokens = _first_int_at_path(usage, "prompt_tokens") or _first_int_at_path(usage, "input_tokens")
    completion_tokens = _first_int_at_path(usage, "completion_tokens") or _first_int_at_path(usage, "output_tokens")
    total_tokens = _first_int_at_path(usage, "total_tokens") or prompt_tokens + completion_tokens
    cached_tokens = (
        _first_int_at_path(usage, "prompt_tokens_details", "cached_tokens")
        or _first_int_at_path(usage, "input_token_details", "cached_tokens")
        or _first_int_at_path(usage, "input_tokens_details", "cached_tokens")
    )
    cache_creation_tokens = (
        _first_int_at_path(usage, "cache_creation_input_tokens")
        or _first_int_at_path(usage, "input_token_details", "cache_creation_input_tokens")
        or _first_int_at_path(usage, "input_tokens_details", "cache_creation_input_tokens")
    )
    cache_read_tokens = (
        _first_int_at_path(usage, "cache_read_input_tokens")
        or _first_int_at_path(usage, "input_token_details", "cache_read_input_tokens")
        or _first_int_at_path(usage, "input_tokens_details", "cache_read_input_tokens")
    )
    effective_cached_tokens = cached_tokens or cache_read_tokens
    cache_hit_rate = (effective_cached_tokens / prompt_tokens) if prompt_tokens > 0 else 0.0
    return {
        "available": bool(usage),
        "raw": usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_creation_tokens,
        "cache_read_input_tokens": cache_read_tokens,
        "cache_hit_rate": cache_hit_rate,
    }


def _new_token_totals() -> dict[str, Any]:
    return {
        "request_input_tokens_est": 0,
        "request_tools_tokens_est": 0,
        "response_prompt_tokens": 0,
        "response_completion_tokens": 0,
        "response_total_tokens": 0,
        "response_cached_tokens": 0,
        "response_cache_creation_input_tokens": 0,
        "response_cache_read_input_tokens": 0,
        "rounds_with_usage": 0,
    }


def _accumulate_token_totals(
    totals: dict[str, Any],
    *,
    request_estimate: dict[str, Any],
    response_usage: dict[str, Any],
) -> None:
    if request_estimate.get("available"):
        totals["request_input_tokens_est"] += int(request_estimate.get("total_input_tokens_est") or 0)
        totals["request_tools_tokens_est"] += int(request_estimate.get("tools_tokens") or 0)
    if response_usage.get("available"):
        totals["rounds_with_usage"] += 1
        totals["response_prompt_tokens"] += int(response_usage.get("prompt_tokens") or 0)
        totals["response_completion_tokens"] += int(response_usage.get("completion_tokens") or 0)
        totals["response_total_tokens"] += int(response_usage.get("total_tokens") or 0)
        totals["response_cached_tokens"] += int(response_usage.get("cached_tokens") or 0)
        totals["response_cache_creation_input_tokens"] += int(response_usage.get("cache_creation_input_tokens") or 0)
        totals["response_cache_read_input_tokens"] += int(response_usage.get("cache_read_input_tokens") or 0)





DRAFT_LEAF_TOOL_DEFINITIONS = build_draft_tool_definitions()


def refresh_draft_tool_definitions() -> None:
    """Rebuild draft tool definitions after runtime OUTLINE_CONFIG changes."""
    global DRAFT_LEAF_TOOL_DEFINITIONS
    DRAFT_LEAF_TOOL_DEFINITIONS = build_draft_tool_definitions()



def _tool_definition_name(tool: dict[str, Any]) -> str:
    return str((tool.get("function") or {}).get("name") or "")


def _select_draft_round_tools(
    *,
    round_idx: int,
    max_rounds: int,
    evidence_revision: int,
    prepared_evidence_revision: int | None,
    latest_body: str,
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
) -> tuple[list[dict[str, Any]], str, bool]:
    total_rounds = max(1, int(max_rounds))
    closeout_rounds = min(
        total_rounds,
        max(0, int(DRAFT_CONFIG.closeout_rounds)),
    )
    remaining_rounds = total_rounds - round_idx + 1
    if closeout_rounds == 0 or remaining_rounds > closeout_rounds:
        if DRAFT_CONFIG.external_evidence_enabled:
            return DRAFT_LEAF_TOOL_DEFINITIONS, "auto", False
        frozen_tools = [
            tool
            for tool in DRAFT_LEAF_TOOL_DEFINITIONS
            if _tool_definition_name(tool)
            not in {"deepxiv_search", "web_search", "browse"}
        ]
        return frozen_tools, "auto", False

    if latest_body and (pending_critique or not has_critiqued_latest_draft):
        required_name = "self_critique"
    elif prepared_evidence_revision != evidence_revision:
        required_name = "prepare_submission_evidence"
    elif not latest_body:
        required_name = "submit_section_draft"
    else:
        required_name = "finalize_section"

    tools = [
        tool
        for tool in DRAFT_LEAF_TOOL_DEFINITIONS
        if _tool_definition_name(tool) == required_name
    ]
    return tools, "required", True


def _effective_leaf_word_bounds(outline: Outline | None = None) -> tuple[int, int]:
    """Query-aware per-leaf length budget W_l (Paper Eq. 5)."""
    cfg_min = max(350, int(PHASE3_CONFIG.section_min_words or 900))
    cfg_max = max(cfg_min + 100, int(PHASE3_CONFIG.section_max_words or 1400))
    target_doc = int(getattr(PHASE3_CONFIG, "target_doc_words", 0) or 0)
    if target_doc <= 0 or outline is None:
        return cfg_min, cfg_max
    framing = max(0, int(getattr(PHASE3_CONFIG, "framing_words", 2000) or 0))
    n_leaves = max(1, len(outline.leaves()))
    per_leaf = max(350, min(cfg_max, (target_doc - framing) // n_leaves))
    eff_min = max(350, min(cfg_min, int(per_leaf * 0.80)))
    eff_max = max(eff_min + 200, min(cfg_max, int(per_leaf * 1.15)))
    return eff_min, eff_max


def _build_system_prompt(
    extra_system_prompt: str = "",
    question: str = "",
    *,
    outline: Outline | None = None,
) -> str:
    max_sources = max(
        0, int(getattr(PHASE3_CONFIG, "citation_max_sources_per_claim", 0) or 0)
    )
    citation_constraint = (
        f"Hard citation rule: each sentence-level claim may cite at most {max_sources} "
        "source(s). Split compound claims into separately cited atomic sentences."
        if max_sources
        else ""
    )
    combined_extra = "\n\n".join(
        part for part in (extra_system_prompt.strip(), citation_constraint) if part
    )
    eff_min, eff_max = _effective_leaf_word_bounds(outline)
    return build_draft_leaf_system_prompt(
        min_words=eff_min,
        max_words=eff_max,
        extra_system_prompt=combined_extra,
        question=question,
    )


def _format_candidate_list(db: PaperDB, paper_ids: list[str]) -> str:
    lines: list[str] = []
    for pid in _dedupe_ids(paper_ids):
        paper = db.get(pid)
        if paper is None:
            continue
        title = (paper.title or pid).replace("\n", " ").strip()
        year = f" ({paper.year})" if paper.year else ""
        if paper.full_text and has_substantive_citation_evidence(paper):
            status = " [browsed]"
        elif has_substantive_citation_evidence(paper):
            status = " [abstract-ready]"
        else:
            status = ""
        lines.append(f"- `{pid}`{year}{status} — {title[:PAPER_SUMMARY_MAX_CHARS]}")
    return "\n".join(lines) or "(no candidate papers available)"


def _paper_submission_evidence(paper: Paper) -> str:
    if not has_substantive_citation_evidence(paper):
        return ""
    if not PHASE3_CONFIG.task_context_enabled:
        return str(paper.full_text or paper.tldr or paper.abstract or "").strip()
    if paper.full_text:
        bullets = _evidence_bullets_from_content(paper.full_text)
        evidence = "\n".join(f"- {bullet}" for bullet in bullets)
        return evidence[:SUBMISSION_EVIDENCE_FULL_TEXT_MAX_CHARS]
    evidence = _compact_ws(paper.tldr or paper.abstract or "")
    return evidence[:SUBMISSION_EVIDENCE_PER_PAPER_MAX_CHARS]


def _build_submission_evidence_context(
    *,
    db: PaperDB,
    candidate_ids: list[str],
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_revision: int | None,
) -> str:
    """Render evidence deltas, or replay full evidence for the context ablation."""
    current_revision = len(retained_evidence)
    if not PHASE3_CONFIG.task_context_enabled:
        # Do not change the real prepared revision: submit validation still
        # enforces the same prepare/submit protocol in both conditions.
        prepared_revision = None
    start = 0 if prepared_revision is None else max(0, min(prepared_revision, current_revision))
    delta = retained_evidence[start:]

    if prepared_revision is None:
        paper_ids = _dedupe_ids(candidate_ids)
    else:
        paper_ids = _dedupe_ids(
            paper_id
            for record in delta
            for paper_id in record.candidate_ids
        )

    lines = [
        "## Submission Evidence Context",
        f"Evidence revision: {current_revision}; previously prepared revision: "
        + ("none" if prepared_revision is None else str(prepared_revision)),
        "Use this evidence only for claims it directly entails. Search results are discovery leads; "
        "for precise claims, prefer browsed source text or substantive abstract/TLDR evidence.",
        "Do not extend a source beyond its stated scope, conditions, population/dataset, metric, "
        "baseline, qualifiers, causality, certainty, numbers, or comparisons.",
        "For grouped citations, every source must independently and credibly support the "
        "same exact adjacent claim. "
        "If sources support different clauses, split the claim and cite each clause locally.",
    ]

    if delta:
        lines.append("\n### Retained search/browse events (append-only delta)")
        for record in delta:
            ids = ", ".join(record.candidate_ids) or "none"
            lines.extend(
                [
                    f'<retained_evidence sequence="{record.sequence}" tool="{record.tool_name}" '
                    f'round="{record.round_index}">',
                    f"arguments: {record.arguments_json}",
                    f"candidate_ids: {ids}",
                    record.content or "(tool returned no substantive content)",
                    "</retained_evidence>",
                ]
            )
    elif prepared_revision is not None:
        lines.append(
            "\nNo new search/browse events were added. All earlier prepared evidence remains "
            "available in the immutable message prefix."
        )

    source_blocks = 0
    if paper_ids:
        lines.append("\n### Source-separated paper evidence")
    for paper_id in paper_ids[:SUBMISSION_EVIDENCE_MAX_PAPERS]:
        paper = db.get(paper_id)
        if paper is None:
            continue
        evidence = _paper_submission_evidence(paper)
        if not evidence:
            continue
        source_blocks += 1
        metadata = " | ".join(
            part
            for part in (
                paper.title.strip(),
                f"year={paper.year}" if paper.year else "",
                f"source={paper.source}" if paper.source else "",
                "browsed=yes" if paper.full_text else "browsed=no",
            )
            if part
        )
        lines.extend(
            [
                f'<source_evidence paper_id="{paper_id}">',
                metadata or paper_id,
                evidence,
                "</source_evidence>",
            ]
        )
    if paper_ids and not source_blocks:
        lines.append(
            "(No substantive abstract, TLDR, or browsed text was available for the new paper IDs. "
            "Do not make evidence-dependent claims from titles alone.)"
        )

    return "\n".join(lines).strip()


def _append_submit_request_context(
    messages: list[Any],
    *,
    instruction: str,
    db: PaperDB,
    candidate_ids: list[str],
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_revision: int | None,
) -> list[Any]:
    """Persist a dynamic submit tail before requesting the next continuation."""
    evidence_context = _build_submission_evidence_context(
        db=db,
        candidate_ids=candidate_ids,
        retained_evidence=retained_evidence,
        prepared_revision=prepared_revision,
    )
    messages.append(
        {
            "role": "user",
            "content": f"{instruction.strip()}\n\n{evidence_context}",
        }
    )
    return list(messages)


def _build_user_prompt(
    *,
    question: str,
    outline: Outline,
    leaf: OutlineLeaf,
    db: PaperDB,
    checklist: list[str] | None,
    primary_host: dict[str, str] | None,
) -> str:
    seed_ids = _dedupe_ids(pid for pid in leaf.paper_ids if db.get(pid) is not None)
    host_lines: list[str] = []
    for pid in seed_ids:
        owner = (primary_host or {}).get(pid, "")
        if owner:
            host_lines.append(f"- {pid}: primary host = {owner}")
    host_block = "\n".join(host_lines) or "(no primary-host constraints supplied)"
    eff_min, eff_max = _effective_leaf_word_bounds(outline)
    return build_draft_leaf_user_prompt(
        question=question,
        leaf_path=leaf.path,
        leaf_brief=leaf.brief or "(no brief provided)",
        h1=leaf.h1,
        h2=leaf.h2,
        h3=leaf.h3 or "",
        outline_ctx=format_outline_context(outline, leaf),
        checklist_ctx=format_checklist_ctx(checklist or [], leaf.checklist_ids),
        candidate_list=_format_candidate_list(db, seed_ids),
        primary_host_block=host_block,
        db_overview=db.overview(max_n=DRAFT_CONFIG.db_overview_max_n),
        min_words=eff_min,
        max_words=eff_max,
        max_rounds=DRAFT_CONFIG.max_rounds,
    )


def _valid_selected_ids(
    db: PaperDB,
    selected: Iterable[str],
    fallback: Iterable[str],
    *,
    allow_empty: bool = False,
) -> list[str]:
    selected_ids = _dedupe_ids(selected)
    valid = [pid for pid in selected_ids if db.get(pid) is not None]
    if valid:
        return valid
    fallback_valid = [pid for pid in _dedupe_ids(fallback) if db.get(pid) is not None]
    if fallback_valid:
        return fallback_valid
    return [] if allow_empty else []


def _append_candidates(candidate_ids: list[str], new_ids: Iterable[str], *, limit: int = 80) -> list[str]:
    return _dedupe_ids([*candidate_ids, *list(new_ids)])[:limit]


def _looks_like_citation_token(token: str) -> bool:
    """Heuristic: does this token look like a citation attempt?"""
    if not token:
        return False
    if token.startswith("arxiv:") or token.startswith("url:"):
        return True
    if token.startswith("http://") or token.startswith("https://"):
        return True
    if re.fullmatch(r"L\d+", token):
        return True
    return False


def _extract_paper_id_citations(body: str, candidate_ids: list[str]) -> list[str]:
    """Extract candidate paper_ids cited in the body, preserving first-seen order."""
    candidate_set = set(_dedupe_ids(candidate_ids))
    found: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"\[([^\]]+)\]", body or ""):
        inner = match.group(1)
        for token in re.split(r"[,;]", inner):
            token = token.strip().strip("`")
            if token in candidate_set and token not in seen:
                found.append(token)
                seen.add(token)
    return found


def _rewrite_paper_id_citations_to_local(
    body: str,
    local_ref_map: dict[str, int],
) -> tuple[str, list[str]]:
    """Rewrite paper_id citations like [arxiv:...] into [L#] citations.

    Returns the rewritten body and the ordered list of cited paper_ids.
    """
    if not body:
        return body, []
    cited: list[str] = []
    number_to_pid = {num: pid for pid, num in local_ref_map.items()}

    def _replace_group(match: re.Match) -> str:
        inner = match.group(1)
        parts = [p.strip().strip("`") for p in re.split(r"[,;]", inner)]
        mapped: list[str] = []
        has_valid = False
        for part in parts:
            if part in local_ref_map:
                mapped.append(f"[L{local_ref_map[part]}]")
                if part not in cited:
                    cited.append(part)
                has_valid = True
            else:
                local_match = re.fullmatch(r"L(\d+)", part)
                if local_match:
                    num = int(local_match.group(1))
                    pid = number_to_pid.get(num)
                    if pid is not None:
                        mapped.append(f"[L{num}]")
                        if pid not in cited:
                            cited.append(pid)
                        has_valid = True
        if not has_valid:
            return match.group(0)
        return "".join(mapped)

    rewritten = re.sub(r"\[([^\]]+)\]", _replace_group, body)
    return rewritten, cited


def _validate_paper_id_citations(
    body: str,
    candidate_ids: list[str],
    local_ref_map: dict[str, int] | None = None,
) -> tuple[list[str], list[str]]:
    """Validate bracketed citation tokens.

    Returns (valid_paper_ids, invalid_tokens). Only tokens that look like
    citation attempts are flagged as invalid; plain text inside brackets
    (e.g. markdown link text) is ignored. Local [L#] citations are accepted
    if they exist in the supplied local_ref_map.
    """
    candidate_set = set(_dedupe_ids(candidate_ids))
    number_to_pid = {num: pid for pid, num in (local_ref_map or {}).items()}
    valid: list[str] = []
    invalid: list[str] = []
    seen_valid: set[str] = set()
    seen_invalid: set[str] = set()
    for match in re.finditer(r"\[([^\]]+)\]", body or ""):
        inner = match.group(1)
        for token in re.split(r"[,;]", inner):
            token = token.strip().strip("`")
            if not token:
                continue
            if token in candidate_set:
                if token not in seen_valid:
                    valid.append(token)
                    seen_valid.add(token)
                continue
            local_match = re.fullmatch(r"L(\d+)", token)
            if local_match:
                pid = number_to_pid.get(int(local_match.group(1)))
                if pid is not None:
                    if pid not in seen_valid:
                        valid.append(pid)
                        seen_valid.add(pid)
                    continue
            if not _looks_like_citation_token(token):
                continue
            if token not in seen_invalid:
                invalid.append(token)
                seen_invalid.add(token)
    return valid, invalid if _citation_validation_enabled() else []


def _paper_ids_without_substantive_evidence(
    db: PaperDB,
    paper_ids: Iterable[str],
) -> list[str]:
    if not _citation_validation_enabled():
        return []
    missing: list[str] = []
    for paper_id in _dedupe_ids(paper_ids):
        paper = db.get(paper_id)
        if paper is None or not has_substantive_citation_evidence(paper):
            missing.append(paper_id)
    return missing


def _validate_local_submission_body(
    raw_body: str,
    *,
    db: PaperDB,
    leaf: OutlineLeaf,
    candidate_ids: list[str],
    relax_soft_gates: bool = False,
) -> tuple[str, list[str], str]:
    """Apply the submit hard gates to a tool-free recovery draft."""
    body = _strip_duplicate_heading(str(raw_body or "").strip(), leaf)
    local_ref_map = _make_local_ref_map(candidate_ids)
    _valid_pids, invalid_tokens = _validate_paper_id_citations(
        body,
        candidate_ids,
        local_ref_map=local_ref_map,
    )
    if invalid_tokens:
        return (
            "",
            [],
            f"Invalid citation token(s): {invalid_tokens[:10]}. Use only exact retained paper_ids.",
        )

    rewritten_body, cited_pids = _rewrite_paper_id_citations_to_local(
        body,
        local_ref_map,
    )
    if not relax_soft_gates:
        missing_evidence_ids = _paper_ids_without_substantive_evidence(db, cited_pids)
        if missing_evidence_ids:
            return (
                "",
                [],
                "Citation source(s) lack substantive retained evidence: "
                f"{missing_evidence_ids[:10]}.",
            )
    abnormal = _is_abnormal_body(
        rewritten_body,
        leaf=leaf,
        relax_soft_gates=relax_soft_gates,
    )
    if abnormal:
        return "", [], abnormal
    if not relax_soft_gates:
        min_cited_problem = _check_min_cited_papers(
            leaf=leaf,
            db=db,
            body=rewritten_body,
            candidate_ids=candidate_ids,
        )
        if min_cited_problem:
            return "", [], min_cited_problem
    return rewritten_body, cited_pids, ""


async def _exec_tool_call(
    tc: Any,
    *,
    db: PaperDB,
    db_lock: asyncio.Lock,
    leaf: OutlineLeaf,
    question: str,
    client: Any,
    model: str,
    candidate_ids: list[str],
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
    retained_evidence: list[RetainedEvidenceRecord] | None = None,
    prepared_evidence_revision: int | None = None,
    latest_body: str = "",
    latest_selected_ids: list[str] | None = None,
) -> tuple[str, str, str, list[str], dict[str, Any] | None]:
    name = tc.function.name
    args = parse_tool_args(tc.function.arguments)
    result_str = ""
    new_candidate_ids: list[str] = []
    event: dict[str, Any] | None = None

    if pending_critique and name != "self_critique":
        return (
            tc.id,
            name,
            (
                f"[{name} rejected] You owe self_critique on the latest accepted draft "
                "before searching, browsing, submitting, or finalizing."
            ),
            new_candidate_ids,
            event,
        )

    if name == "deepxiv_search":
        query = str(args.get("query") or "").strip()
        if not query:
            result_str = "Query must be non-empty."
        else:
            num = int(args.get("num") or 8)
            source = str(args.get("source") or "arxiv")
            try:
                raw = await asyncio.to_thread(search_tools.deepxiv_search_raw, query, num, source)
            except Exception as exc:
                raw = []
                result_str = f"deepxiv_search failed: {exc}"
            else:
                papers = [search_tools.dict_to_paper(item) for item in raw if item.get("title")]
                async with db_lock:
                    added = db.bulk_add(papers)
                all_ids = [paper.paper_id for paper in papers if paper.paper_id]
                new_candidate_ids = _dedupe_ids(all_ids)
                result_str = format_search_results_brief(raw, show_header=True)
                if raw:
                    event = {
                        "kind": "evidence_observed",
                        "content": _compact_json(raw),
                    }
                if added:
                    result_str += f"\n\n[db] Added {len(added)} new papers."

    elif name == "web_search":
        query = str(args.get("query") or "").strip()
        if not query:
            result_str = "Query must be non-empty."
        else:
            top_k = int(args.get("top_k") or 6)
            try:
                raw = await asyncio.to_thread(search_tools.web_search_raw, query, top_k)
            except Exception as exc:
                raw = []
                result_str = f"web_search failed: {exc}"
            else:
                papers = [search_tools.dict_to_paper(item) for item in raw if item.get("title")]
                async with db_lock:
                    added = db.bulk_add(papers)
                all_ids = [paper.paper_id for paper in papers if paper.paper_id]
                new_candidate_ids = _dedupe_ids(all_ids)
                result_str = format_search_results_brief(raw, show_header=True)
                if raw:
                    event = {
                        "kind": "evidence_observed",
                        "content": _compact_json(raw),
                    }
                if added:
                    result_str += f"\n\n[db] Added {len(added)} new papers."

    elif name == "browse":
        target = str(args.get("target") or "").strip()
        focus = str(args.get("query") or "").strip() or f"{question} {leaf.path}"
        if not target:
            result_str = "Browse target must be non-empty."
        else:
            target_paper = find_paper_by_target(db, target)
            if target_paper is not None:
                browse_target = normalize_browse_target(target_paper, target)
                cached_text = str(target_paper.full_text or "")
                if len(cached_text.strip()) >= BROWSE_REUSE_MIN_CHARS:
                    # Shared PaperDB already holds substantive browse text from
                    # the outline stage or a sibling leaf: reuse it instead of
                    # paying for another fetch (and summary) of the same paper.
                    content = ""
                else:
                    try:
                        content = await asyncio.to_thread(search_tools.browse, browse_target, focus)
                    except Exception as exc:
                        content = ""
                        result_str = f"browse failed: {exc}"
                reused_local_text = not content and bool(target_paper.full_text)
                if reused_local_text:
                    content = str(target_paper.full_text)
                if content:
                    async with db_lock:
                        db.update_full_text(target_paper.paper_id, content)
                    new_candidate_ids = [target_paper.paper_id]
                    event = {
                        "kind": "evidence_observed",
                        "content": _browse_ledger_view(content, focus),
                    }
                    result_str = _format_browse_evidence_result("[browse] Reused cached" if reused_local_text else "[browse] Updated", target_paper.paper_id, content, focus)
                elif not result_str:
                    result_str = "Browse returned no content."
            else:
                browse_target = clean_direct_browse_target(target)
                try:
                    content = await asyncio.to_thread(search_tools.browse, browse_target, focus)
                except Exception as exc:
                    content = ""
                    result_str = f"browse failed: {exc}"
                if content:
                    direct_paper = paper_from_direct_browse_target(target, content)
                    if direct_paper is not None:
                        existing = db.get(direct_paper.paper_id)
                        async with db_lock:
                            if existing is None:
                                db.add(direct_paper)
                            else:
                                db.update_full_text(existing.paper_id, content)
                        new_candidate_ids = [direct_paper.paper_id]
                        event = {
                            "kind": "evidence_observed",
                            "content": _browse_ledger_view(content, focus),
                        }
                        result_str = _format_browse_evidence_result("[browse] Direct target accepted as", direct_paper.paper_id, content, focus)
                    else:
                        event = {
                            "kind": "evidence_observed",
                            "content": _browse_ledger_view(content, focus),
                        }
                        result_str = _format_browse_evidence_result("[browse] Direct target returned unindexed evidence for", browse_target, content, focus)
                elif not result_str:
                    result_str = "Browse returned no content for this target."

    elif name == "prepare_submission_evidence":
        records = retained_evidence or []
        revision = len(records)
        evidence_context = _build_submission_evidence_context(
            db=db,
            candidate_ids=candidate_ids,
            retained_evidence=records,
            prepared_revision=prepared_evidence_revision,
        )
        event = {
            "kind": "evidence_prepared",
            "revision": revision,
        }
        result_str = (
            f"[prepare_submission_evidence accepted] Evidence revision {revision} is now "
            "available for drafting. Submit only claims directly supported by this context.\n\n"
            + evidence_context
            + "\n\nIn your next assistant turn, you may call submit_section_draft. "
            "Do not emit prepare and submit in one assistant response. If you search "
            "or browse again, prepare_submission_evidence must be called again and its "
            "result inspected before submitting."
        )

    elif name == "submit_section_draft":
        current_evidence_revision = len(retained_evidence or [])
        if (
            _citation_validation_enabled()
            and retained_evidence is not None
            and prepared_evidence_revision != current_evidence_revision
        ):
            result_str = (
                "[submit_section_draft rejected] Submission evidence is not prepared for "
                f"the current revision (prepared={prepared_evidence_revision}, "
                f"current={current_evidence_revision}). Call prepare_submission_evidence, "
                "check every material claim against the returned source-separated evidence, "
                "then submit in the next assistant turn."
            )
            return tc.id, name, result_str, new_candidate_ids, event
        raw_body = _strip_duplicate_heading(str(args.get("content_md") or "").strip(), leaf)
        local_ref_map = _make_local_ref_map(candidate_ids)
        valid_pids, invalid_tokens = _validate_paper_id_citations(
            raw_body, candidate_ids, local_ref_map=local_ref_map
        )
        if invalid_tokens:
            result_str = (
                f"[submit_section_draft rejected] Invalid citation token(s): {invalid_tokens[:10]}. "
                "Cite only with exact paper_ids from the candidate list or sources you have "
                "discovered and inspected through search/browse."
            )
        else:
            rewritten_body, cited_pids = _rewrite_paper_id_citations_to_local(
                raw_body, local_ref_map
            )
            missing_evidence_ids = _paper_ids_without_substantive_evidence(
                db, cited_pids
            )
            if missing_evidence_ids:
                result_str = (
                    "[submit_section_draft rejected] Citation source(s) have only "
                    "title/ID metadata and no substantive retained evidence: "
                    f"{missing_evidence_ids[:10]}. Browse them, replace them with "
                    "supported sources, or remove the claims."
                )
            elif abnormal := _is_abnormal_body(rewritten_body, leaf=leaf):
                result_str = f"[submit_section_draft rejected] {abnormal}. Revise with valid paper_id citations."
            else:
                min_cited_problem = _check_min_cited_papers(
                    leaf=leaf, db=db, body=rewritten_body, candidate_ids=candidate_ids
                )
                if min_cited_problem:
                    result_str = f"[submit_section_draft rejected] {min_cited_problem}"
                else:
                    selected_from_args = _dedupe_ids(args.get("selected_paper_ids") or [])
                    selected = _valid_selected_ids(
                        db,
                        selected_from_args or cited_pids,
                        cited_pids,
                        allow_empty=is_conclusion_leaf(leaf.path) and not cited_pids,
                    )
                    mapping_lines = [
                        f"- `{pid}` -> [L{local_ref_map[pid]}]"
                        for pid in cited_pids
                        if pid in local_ref_map
                    ]
                    mapping_note = (
                        "\n".join(mapping_lines)
                        if mapping_lines
                        else "(no paper_id citations to map)"
                    )
                    event = {
                        "kind": "draft_accepted",
                        "body": rewritten_body,
                        "selected_paper_ids": selected,
                        "coverage_note": str(args.get("coverage_note") or ""),
                    }
                    result_str = (
                        "[submit_section_draft accepted] Draft passed basic checks.\n"
                        "Citation mapping:\n" + mapping_note +
                        "\nYou MUST now call self_critique before any other action."
                    )

    elif name == "self_critique":
        verdict = str(args.get("verdict") or "").strip()
        if verdict not in {"ready_to_finalize", "needs_revision"}:
            result_str = "[self_critique rejected] verdict must be ready_to_finalize or needs_revision."
        else:
            event = {"kind": "critique", "verdict": verdict, "payload": args}
            if verdict == "ready_to_finalize":
                result_str = (
                    "[self_critique recorded] verdict=ready_to_finalize. "
                    "You may now call finalize_section({}) without re-emitting content_md."
                )
            else:
                result_str = "[self_critique recorded] verdict=needs_revision. Search/browse and submit a revised draft."

    elif name == "finalize_section":
        if not has_critiqued_latest_draft:
            result_str = (
                "[finalize_section rejected] You must submit a draft and emit self_critique "
                "on that latest draft before finalizing."
            )
        elif (
            _citation_validation_enabled()
            and retained_evidence is not None
            and prepared_evidence_revision != len(retained_evidence)
        ):
            result_str = (
                "[finalize_section rejected] New search/browse evidence was retained after "
                "the last prepare_submission_evidence call. Prepare the current evidence "
                "revision, re-check claim-level support, and submit/critique the grounded "
                "draft before finalizing."
            )
        else:
            supplied_body = str(args.get("content_md") or "").strip()
            raw_body = _strip_duplicate_heading(supplied_body or latest_body, leaf)
            local_ref_map = _make_local_ref_map(candidate_ids)
            valid_pids, invalid_tokens = _validate_paper_id_citations(
                raw_body, candidate_ids, local_ref_map=local_ref_map
            )
            if invalid_tokens:
                result_str = (
                    f"[finalize_section rejected] Invalid citation token(s): {invalid_tokens[:10]}. "
                    "Cite only with exact paper_ids from the candidate list or sources you have "
                    "discovered and inspected through search/browse."
                )
            else:
                rewritten_body, cited_pids = _rewrite_paper_id_citations_to_local(
                    raw_body, local_ref_map
                )
                missing_evidence_ids = _paper_ids_without_substantive_evidence(
                    db, cited_pids
                )
                if missing_evidence_ids:
                    result_str = (
                        "[finalize_section rejected] Citation source(s) lack "
                        "substantive retained evidence: "
                        f"{missing_evidence_ids[:10]}. Browse stronger sources, "
                        "narrow/remove the claims, then submit and critique again."
                    )
                elif abnormal := _is_abnormal_body(rewritten_body, leaf=leaf):
                    result_str = f"[finalize_section rejected] {abnormal}. Revise before finalizing."
                else:
                    min_cited_problem = _check_min_cited_papers(
                        leaf=leaf, db=db, body=rewritten_body, candidate_ids=candidate_ids
                    )
                    if min_cited_problem:
                        result_str = f"[finalize_section rejected] {min_cited_problem}"
                    else:
                        selected_from_args = _dedupe_ids(
                            args.get("selected_paper_ids") or latest_selected_ids or []
                        )
                        selected = _valid_selected_ids(
                            db,
                            selected_from_args or cited_pids,
                            cited_pids,
                            allow_empty=is_conclusion_leaf(leaf.path) and not cited_pids,
                        )
                        mapping_lines = [
                            f"- `{pid}` -> [L{local_ref_map[pid]}]"
                            for pid in cited_pids
                            if pid in local_ref_map
                        ]
                        mapping_note = (
                            "\n".join(mapping_lines)
                            if mapping_lines
                            else "(no paper_id citations to map)"
                        )
                        gate_result = {
                            "passed": True,
                            "status": "disabled",
                            "feedback": "",
                        }
                        if PHASE3_CONFIG.citation_finalize_gate_enabled:
                            try:
                                judge_client, judge_model = _shared_citation_judge_client()
                                gate_result = await lightweight_finalize_gate(
                                    client=judge_client,
                                    model=judge_model,
                                    body=rewritten_body,
                                    local_ref_map=local_ref_map,
                                    db=db,
                                )
                            except Exception as exc:
                                gate_result = {
                                    "passed": False,
                                    "status": "judge_unavailable",
                                    "error": str(exc),
                                    "feedback": (
                                        "Citation gate unavailable; strict "
                                        "finalization is blocked."
                                    ),
                                }

                        if not gate_result.get("passed", False):
                            if gate_result.get("status") == "judge_unavailable":
                                result_str = (
                                    "[finalize_section rejected] Citation grounding "
                                    "judge unavailable. Keep the draft unchanged and "
                                    "retry finalization."
                                    + chr(10)
                                    + str(gate_result.get("feedback") or "")
                                )
                            else:
                                result_str = (
                                    "[finalize_section rejected] Citation grounding "
                                    "gate found unsupported or partially supported "
                                    "claim-source pairs. Revise, browse stronger "
                                    "evidence, split compound claims, or remove "
                                    "unsupported details."
                                    + chr(10)
                                    + str(gate_result.get("feedback") or "")
                                )
                        else:
                            event = {
                                "kind": "finalize_accepted",
                                "body": rewritten_body,
                                "selected_paper_ids": selected,
                                "final_note": str(args.get("final_note") or ""),
                                "citation_gate": gate_result,
                            }
                            gate_note = (
                                chr(10)
                                + "Citation gate warning: "
                                + str(gate_result.get("feedback") or "")
                                if gate_result.get("status") == "judge_unavailable"
                                else ""
                            )
                            result_str = (
                                "[finalize_section accepted] Section locked."
                                + chr(10)
                                + "Citation mapping:"
                                + chr(10)
                                + mapping_note
                                + gate_note
                            )

    else:
        result_str = f"Unknown tool: {name}"

    if name in {"deepxiv_search", "web_search"} and not new_candidate_ids:
        query = str(args.get("query") or "").strip()
        if query:
            top_k = max(1, int(args.get("top_k") or args.get("num") or 6))
            local_papers = await asyncio.to_thread(db.search, query, top_k)
            if local_papers:
                new_candidate_ids = [paper.paper_id for paper in local_papers]
                raw = []
                for paper in local_papers:
                    record = paper.to_dict()
                    record.pop("full_text", None)
                    record["retrieval_origin"] = "existing_local_paper_db"
                    raw.append(record)
                result_str = ("[local PaperDB fallback] External search returned no usable papers; "
                              "these are existing source records.\n" + format_search_results_brief(raw, show_header=True))
                event = {"kind": "evidence_observed", "origin": "existing_local_paper_db", "content": _compact_json(raw)}

    if (
        not PHASE3_CONFIG.task_context_enabled
        and event is not None
        and event.get("kind") == "evidence_observed"
    ):
        # Bypass compact search listings and browse bullets. Keep the full
        # event in both the chat history and the unchanged external ledger.
        result_str = (
            f"[{name}] candidate_ids: {', '.join(new_candidate_ids) or 'none'}\n"
            + str(event.get("content") or "")
        )

    return tc.id, name, result_str, new_candidate_ids, event


async def _run_forced_submit_text_round(
    *,
    client: Any,
    model: str,
    messages: list[Any],
    db: PaperDB,
    leaf: OutlineLeaf,
    question: str,
    candidate_ids: list[str],
    db_lock: asyncio.Lock,
    candidate_list: str,
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_evidence_revision: int | None,
    recovery_reason: str = "",
    latest_body_to_repair: str = "",
) -> tuple[str, list[str], dict[str, Any], bool]:
    if recovery_reason:
        opening = (
            "The citation-grounding gate rejected specific claim-source pairs in "
            "the latest draft. Preserve supported sentences and citations; modify "
            "only claims identified by the validator. For each rejected claim, "
            "narrow it to what the cited evidence explicitly supports or remove the "
            "claim. Do not add new factual claims. The validator block is private "
            "control data: never quote, paraphrase, mention, or copy it into the "
            "section.\n\n"
            "<validator_feedback>\n"
            f"{recovery_reason}\n"
            "</validator_feedback>\n\n"
            "<draft_to_repair>\n"
            f"{latest_body_to_repair}\n"
            "</draft_to_repair>"
        )
        round_name = "forced_grounding_repair"
    else:
        opening = (
            "The previous forced submit attempt did not produce a valid "
            "submit_section_draft call."
        )
        round_name = "forced_submit_text"

    force_prompt = f"""{opening}

Tool calling is disabled for this recovery request. Do not emit XML tool calls, JSON tool calls, function calls, search requests, or browse requests.
Output only the Markdown body for this section. Include exactly one <mm_content type="..." backend="..." description="..." /> marker at a natural location. Cite with exact paper_ids from the candidate list below, e.g. `[arxiv:2002.05610]` or `[url:...]`. The system will map them to local [L#] citations. Do not include a heading line or reference list.

Survey question: {question}
Section: {leaf.path}
Brief:
{leaf.brief or "(no brief provided)"}

Candidate papers:
{candidate_list}
"""
    request_messages = _append_submit_request_context(
        messages,
        instruction=force_prompt,
        db=db,
        candidate_ids=candidate_ids,
        retained_evidence=retained_evidence,
        prepared_revision=prepared_evidence_revision,
    )
    request_token_estimate = _estimate_chat_request_tokens(
        model=model,
        messages=request_messages,
        tools=DRAFT_LEAF_TOOL_DEFINITIONS,
    )
    response = await chat_completions_create(
        client,
        model=model,
        messages=request_messages,
        tools=DRAFT_LEAF_TOOL_DEFINITIONS,
        tool_choice="none",
        temperature=0,
        max_tokens=min(DRAFT_CONFIG.max_tokens, 81920),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    response_token_usage = _extract_response_token_usage(response)
    log_llm_response(f"draft_leaf_{round_name}", response, text_preview=200)
    choice = response.choices[0]
    message = choice.message
    assistant_text = (getattr(message, "content", None) or "").strip()
    tool_calls = list(getattr(message, "tool_calls", None) or [])
    turn_details: dict[str, Any] = {
        "round": round_name,
        "assistant_text": assistant_text,
        "finish_reason": getattr(choice, "finish_reason", ""),
        "candidate_ids_before": list(candidate_ids),
        "tool_calls": [],
        "token_usage": {
            "request_estimate": request_token_estimate,
            "response": response_token_usage,
        },
    }

    if tool_calls:
        messages.append(message)
        for tc in tool_calls:
            name = tc.function.name
            parsed_args = parse_tool_args(tc.function.arguments)
            result_str = (
                f"[forced_submit_text ignored] Tool {name} was emitted even though tools are disabled. "
                "This recovery request requires plain Markdown body text only."
            )
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "new_candidate_ids": [],
                    "candidate_count": len(candidate_ids),
                    "db_size": len(db),
                }
            )
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["result_preview"] = "rejected: model emitted tool calls during tool-free forced submit"
        return "", [], turn_details, False

    messages.append(message)
    raw_body = _strip_duplicate_heading(assistant_text, leaf)
    local_ref_map = _make_local_ref_map(candidate_ids)
    valid_pids, invalid_tokens = _validate_paper_id_citations(
        raw_body, candidate_ids, local_ref_map=local_ref_map
    )
    if invalid_tokens:
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["result_preview"] = (
            f"[forced_submit_text rejected] Invalid citation token(s): {invalid_tokens[:10]}."
        )
        return "", [], turn_details, False

    rewritten_body, cited_pids = _rewrite_paper_id_citations_to_local(
        raw_body, local_ref_map
    )
    missing_evidence_ids = _paper_ids_without_substantive_evidence(db, cited_pids)
    if missing_evidence_ids:
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["result_preview"] = (
            "[forced_submit_text rejected] Citation source(s) lack substantive "
            f"retained evidence: {missing_evidence_ids[:10]}."
        )
        return "", [], turn_details, False
    abnormal = _is_abnormal_body(rewritten_body, leaf=leaf)
    if abnormal:
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["result_preview"] = f"[forced_submit_text rejected] {abnormal}."
        return "", [], turn_details, False

    min_cited_problem = _check_min_cited_papers(
        leaf=leaf,
        db=db,
        body=rewritten_body,
        candidate_ids=candidate_ids,
    )
    if min_cited_problem:
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["result_preview"] = f"[forced_submit_text rejected] {min_cited_problem}"
        return "", [], turn_details, False

    selected_ids = _valid_selected_ids(
        db,
        cited_pids,
        cited_pids,
        allow_empty=is_conclusion_leaf(leaf.path) and not cited_pids,
    )
    turn_details["candidate_ids_after"] = list(candidate_ids)
    turn_details["result_preview"] = "[forced_submit_text accepted] Plain-text draft passed basic checks."
    return rewritten_body, selected_ids, turn_details, True


async def _run_forced_submit_round(
    *,
    client: Any,
    model: str,
    messages: list[Any],
    db: PaperDB,
    leaf: OutlineLeaf,
    question: str,
    candidate_ids: list[str],
    db_lock: asyncio.Lock,
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_evidence_revision: int | None,
) -> tuple[str, list[str], dict[str, Any], bool]:
    candidate_list = _format_candidate_list(db, candidate_ids)
    force_prompt = f"""Maximum draft rounds have been reached for this leaf, but no accepted draft exists yet.

You are not allowed to search, browse, self-critique, or finalize in this round.
Use exactly one tool call: submit_section_draft.
Use exactly one tool call: submit_section_draft.
Use exactly one tool call: submit_section_draft.
Write the best possible section body now using only the candidate papers below. Include exactly one <mm_content type="..." backend="..." description="..." /> marker at a natural location. Cite with exact paper_ids, e.g. `[arxiv:2002.05610]` or `[url:...]`. The system will map them to local [L#] citations. Do not include a heading line or reference list.

Section: {leaf.path}
Brief:
{leaf.brief or "(no brief provided)"}

Candidate papers:
{candidate_list}
"""
    forced_tools = DRAFT_LEAF_TOOL_DEFINITIONS
    request_messages = _append_submit_request_context(
        messages,
        instruction=force_prompt,
        db=db,
        candidate_ids=candidate_ids,
        retained_evidence=retained_evidence,
        prepared_revision=prepared_evidence_revision,
    )
    prepared_for_request = len(retained_evidence)
    request_token_estimate = _estimate_chat_request_tokens(
        model=model,
        messages=request_messages,
        tools=forced_tools,
    )
    response = await chat_completions_create(
        client,
        model=model,
        messages=request_messages,
        tools=forced_tools,
        tool_choice="auto",
        temperature=0,
        max_tokens=min(DRAFT_CONFIG.max_tokens, 81920),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    response_token_usage = _extract_response_token_usage(response)
    log_llm_response("draft_leaf_forced_submit", response, text_preview=200)
    choice = response.choices[0]
    message = choice.message
    tool_calls = extract_tool_calls_from_message(message)
    assistant_text = (message.content or "").strip()
    messages.append(message)

    latest_body = ""
    selected_ids: list[str] = []
    accepted = False
    turn_details: dict[str, Any] = {
        "round": "forced_submit",
        "assistant_text": (message.content or assistant_text or "").strip(),
        "finish_reason": getattr(choice, "finish_reason", ""),
        "candidate_ids_before": list(candidate_ids),
        "tool_calls": [],
        "token_usage": {
            "request_estimate": request_token_estimate,
            "response": response_token_usage,
        },
    }
    for tc in tool_calls:
        name = tc.function.name
        parsed_args = parse_tool_args(tc.function.arguments)
        if name != "submit_section_draft":
            result_str = (
                f"[forced_submit ignored] Tool {name} is not allowed in the forced submit round. "
                "Only submit_section_draft may be called here."
            )
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "new_candidate_ids": [],
                    "candidate_count": len(candidate_ids),
                    "db_size": len(db),
                }
            )
            continue
        if accepted:
            result_str = "[forced_submit ignored] A section draft was already accepted in this forced submit round."
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "new_candidate_ids": [],
                    "candidate_count": len(candidate_ids),
                    "db_size": len(db),
                }
            )
            continue
        tc_id, tool_name, result_str, _new_ids, event = await _exec_tool_call(
            tc,
            db=db,
            db_lock=db_lock,
            leaf=leaf,
            question=question,
            client=client,
            model=model,
            candidate_ids=candidate_ids,
            pending_critique=False,
            has_critiqued_latest_draft=False,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_for_request,
            latest_body=latest_body,
            latest_selected_ids=selected_ids,
        )
        messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_str})
        turn_details["tool_calls"].append(
            {
                "name": tool_name,
                "arguments": parsed_args,
                "result_preview": result_str[:900],
                "new_candidate_ids": [],
                "candidate_count": len(candidate_ids),
                "db_size": len(db),
            }
        )
        if event and event.get("kind") == "draft_accepted":
            latest_body = str(event.get("body") or "")
            selected_ids = _valid_selected_ids(
                db,
                event.get("selected_paper_ids") or [],
                selected_papers_from_local_citations(latest_body, _make_local_ref_map(candidate_ids), fallback_all=False),
                allow_empty=is_conclusion_leaf(leaf.path),
            )
            accepted = bool(latest_body)
    if not accepted:
        text_body, text_selected_ids, text_turn, text_accepted = await _run_forced_submit_text_round(
            client=client,
            model=model,
            messages=messages,
            db=db,
            leaf=leaf,
            question=question,
            candidate_ids=candidate_ids,
            db_lock=db_lock,
            candidate_list=candidate_list,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_for_request,
            latest_body_to_repair=latest_body,
        )
        turn_details.setdefault("extra_rounds", []).append(text_turn)
        turn_details.setdefault("extra_token_usages", []).append(text_turn.get("token_usage", {}))
        if text_accepted:
            latest_body = text_body
            selected_ids = text_selected_ids
            accepted = True

    turn_details["candidate_ids_after"] = list(candidate_ids)
    return latest_body, selected_ids, turn_details, accepted


async def _run_forced_finalize_round(
    *,
    client: Any,
    model: str,
    messages: list[Any],
    db: PaperDB,
    leaf: OutlineLeaf,
    question: str,
    candidate_ids: list[str],
    latest_body: str,
    latest_selected_ids: list[str],
    has_critiqued_latest_draft: bool,
    db_lock: asyncio.Lock,
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_evidence_revision: int | None,
) -> tuple[str, list[str], dict[str, Any], dict[str, Any], bool]:
    force_prompt = f"""Maximum draft rounds have been reached for this leaf.

You are not allowed to search, browse, or submit a new section draft now.
Use the available finalization tools concisely:
1. If the latest draft has not been critiqued, call self_critique with verdict=ready_to_finalize unless there is a fatal citation/scope problem.
2. Call finalize_section({{}}) OMITTING content_md to lock the latest accepted draft directly without re-typing (provide content_md only if fixing a fatal citation error).

Section: {leaf.path}
"""
    forced_tools = DRAFT_LEAF_TOOL_DEFINITIONS
    request_messages = list(messages) + [{"role": "user", "content": force_prompt}]
    prepared_for_request = len(retained_evidence)
    request_token_estimate = _estimate_chat_request_tokens(
        model=model,
        messages=request_messages,
        tools=forced_tools,
    )
    response = await chat_completions_create(
        client,
        model=model,
        messages=request_messages,
        tools=forced_tools,
        tool_choice="auto",
        temperature=0,
        max_tokens=min(DRAFT_CONFIG.max_tokens, 8192),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    response_token_usage = _extract_response_token_usage(response)
    log_llm_response("draft_leaf_forced_finalize", response, text_preview=200)
    choice = response.choices[0]
    message = choice.message
    tool_calls = extract_tool_calls_from_message(message)
    assistant_text = (message.content or "").strip()
    messages.append(message)

    latest_critique: dict[str, Any] = {}
    finalized = False
    forced_pending_critique = not has_critiqued_latest_draft
    forced_has_critique = has_critiqued_latest_draft
    selected_ids = list(latest_selected_ids)
    grounding_rejection_feedback = ""
    turn_details: dict[str, Any] = {
        "round": "forced_finalize",
        "assistant_text": (message.content or assistant_text or "").strip(),
        "finish_reason": getattr(choice, "finish_reason", ""),
        "candidate_ids_before": list(candidate_ids),
        "tool_calls": [],
        "token_usage": {
            "request_estimate": request_token_estimate,
            "response": response_token_usage,
        },
    }
    for tc in tool_calls:
        name = tc.function.name
        parsed_args = parse_tool_args(tc.function.arguments)
        if name not in {"self_critique", "finalize_section"}:
            result_str = (
                f"[forced_finalize ignored] Tool {name} is not allowed in the forced finalize round. "
                "Only self_critique and finalize_section may be called here."
            )
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result_str})
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "new_candidate_ids": [],
                    "candidate_count": len(candidate_ids),
                    "db_size": len(db),
                }
            )
            continue
        tc_id, tool_name, result_str, _new_ids, event = await _exec_tool_call(
            tc,
            db=db,
            db_lock=db_lock,
            leaf=leaf,
            question=question,
            client=client,
            model=model,
            candidate_ids=candidate_ids,
            pending_critique=forced_pending_critique,
            has_critiqued_latest_draft=forced_has_critique,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_for_request,
            latest_body=latest_body,
            latest_selected_ids=selected_ids,
        )
        messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_str})
        turn_details["tool_calls"].append(
            {
                "name": tool_name,
                "arguments": parsed_args,
                "result_preview": result_str[:900],
                "new_candidate_ids": [],
                "candidate_count": len(candidate_ids),
                "db_size": len(db),
            }
        )
        if (
            tool_name == "finalize_section"
            and "Citation grounding gate found unsupported" in result_str
        ):
            grounding_rejection_feedback = result_str
        if (
            tool_name == "finalize_section"
            and "Citation grounding judge unavailable" in result_str
        ):
            turn_details["citation_judge_unavailable"] = {
                "status": "judge_unavailable",
                "feedback": result_str,
            }
        if event is None:
            continue
        if event.get("kind") == "critique":
            latest_critique = dict(event.get("payload") or {})
            forced_pending_critique = False
            forced_has_critique = True
        elif event.get("kind") == "finalize_accepted":
            latest_body = str(event.get("body") or latest_body)
            selected_ids = _valid_selected_ids(
                db,
                event.get("selected_paper_ids") or [],
                selected_papers_from_local_citations(latest_body, _make_local_ref_map(candidate_ids), fallback_all=False),
                allow_empty=is_conclusion_leaf(leaf.path),
            )
            finalized = True

    if (
        not finalized
        and not grounding_rejection_feedback
        and PHASE3_CONFIG.citation_finalize_gate_enabled
    ):
        try:
            judge_client, judge_model = _shared_citation_judge_client()
            local_gate = await lightweight_finalize_gate(
                client=judge_client,
                model=judge_model,
                body=latest_body,
                local_ref_map=_make_local_ref_map(candidate_ids),
                db=db,
            )
        except Exception as exc:
            local_gate = {
                "passed": False,
                "status": "judge_unavailable",
                "error": str(exc),
                "feedback": (
                    "Citation gate unavailable for forced local finalization; "
                    "strict finalization is blocked."
                ),
            }
        turn_details["forced_local_citation_gate"] = local_gate
        if not local_gate.get("passed", False):
            if local_gate.get("status") == "judge_unavailable":
                turn_details["citation_judge_unavailable"] = local_gate
            else:
                turn_details.pop("citation_judge_unavailable", None)
                grounding_rejection_feedback = (
                    "[forced local finalize rejected] Citation grounding gate found "
                    "unsupported or partially supported claim-source pairs.\n"
                    + str(local_gate.get("feedback") or "")
                )
        else:
            turn_details.pop("citation_judge_unavailable", None)

    if not finalized and grounding_rejection_feedback:
        max_repair_attempts = max(
            1,
            int(
                getattr(
                    PHASE3_CONFIG,
                    "citation_finalize_repair_max_attempts",
                    1,
                )
                or 1
            ),
        )
        current_feedback = grounding_rejection_feedback
        current_body = latest_body
        locally_valid_body = latest_body
        locally_valid_selected = list(selected_ids)
        last_repair_gate: dict[str, Any] = {
            "passed": False,
            "status": "repair_not_attempted",
            "feedback": grounding_rejection_feedback,
        }
        repair_attempts_performed = 0

        for repair_attempt in range(1, max_repair_attempts + 1):
            repair_attempts_performed = repair_attempt
            logger.info(
                "[DraftLeafAgent] citation grounding repair attempt %d/%d for %s",
                repair_attempt,
                max_repair_attempts,
                leaf.path,
            )
            repair_body, repair_selected, repair_turn, repair_accepted = (
                await _run_forced_submit_text_round(
                    client=client,
                    model=model,
                    messages=messages,
                    db=db,
                    leaf=leaf,
                    question=question,
                    candidate_ids=candidate_ids,
                    db_lock=db_lock,
                    candidate_list=_format_candidate_list(db, candidate_ids),
                    retained_evidence=retained_evidence,
                    prepared_evidence_revision=prepared_for_request,
                    recovery_reason=current_feedback,
                    latest_body_to_repair=current_body,
                )
            )
            repair_turn["attempt_index"] = repair_attempt
            repair_turn["attempt_limit"] = max_repair_attempts
            turn_details.setdefault("extra_rounds", []).append(repair_turn)
            turn_details.setdefault("extra_token_usages", []).append(
                repair_turn.get("token_usage", {})
            )

            repair_gate: dict[str, Any] = {
                "passed": False,
                "status": "repair_not_accepted",
                "feedback": repair_turn.get("result_preview", ""),
            }
            if repair_accepted:
                if PHASE3_CONFIG.citation_finalize_gate_enabled:
                    try:
                        judge_client, judge_model = _shared_citation_judge_client()
                        repair_gate = await lightweight_finalize_gate(
                            client=judge_client,
                            model=judge_model,
                            body=repair_body,
                            local_ref_map=_make_local_ref_map(candidate_ids),
                            db=db,
                        )
                    except Exception as exc:
                        repair_gate = {
                            "passed": False,
                            "status": "judge_unavailable",
                            "error": str(exc),
                            "feedback": (
                                "Citation gate unavailable after grounding repair; "
                                "strict finalization is blocked."
                            ),
                        }
                else:
                    repair_gate = {
                        "passed": True,
                        "status": "disabled",
                        "feedback": "",
                    }
            repair_turn["citation_gate"] = repair_gate
            last_repair_gate = repair_gate

            if repair_gate.get("status") == "judge_unavailable":
                turn_details["citation_judge_unavailable"] = repair_gate
                logger.error(
                    "[DraftLeafAgent] citation judge unavailable after repair "
                    "attempt %d for %s; preserving the candidate and stopping "
                    "content repair",
                    repair_attempt,
                    leaf.path,
                )
                break

            if repair_accepted and repair_gate.get("passed", False):
                latest_body = repair_body
                selected_ids = repair_selected
                finalized = True
                turn_details["grounding_repair_accepted"] = True
                turn_details["grounding_repair_attempts"] = repair_attempt
                break

            logger.warning(
                "[DraftLeafAgent] citation grounding repair attempt %d/%d rejected "
                "for %s: %s",
                repair_attempt,
                max_repair_attempts,
                leaf.path,
                str(
                    repair_gate.get("feedback")
                    or repair_turn.get("result_preview")
                    or repair_gate.get("status")
                    or "unknown rejection"
                )[:1000],
            )

            if repair_accepted:
                current_body = repair_body
                locally_valid_body = repair_body
                locally_valid_selected = list(repair_selected)
            current_feedback = str(
                repair_gate.get("feedback")
                or repair_turn.get("result_preview")
                or current_feedback
            )

        if not finalized:
            turn_details["grounding_repair_attempts"] = repair_attempts_performed
            turn_details["grounding_rejection_feedback"] = str(
                last_repair_gate.get("feedback") or current_feedback
            )
            if getattr(
                PHASE3_CONFIG,
                "citation_preserve_local_fallback_on_grounding_failure",
                False,
            ):
                latest_body = locally_valid_body
                selected_ids = locally_valid_selected
                finalized = True
                turn_details["citation_grounding_preserved_local_fallback"] = True
                turn_details["citation_grounding_gate_passed"] = False
            else:
                latest_body = ""
                selected_ids = []
                turn_details["citation_grounding_rejected"] = True

    if not finalized and turn_details.get("citation_judge_unavailable"):
        unavailable = turn_details["citation_judge_unavailable"]
        turn_details["grounding_rejection_feedback"] = str(
            unavailable.get("feedback") or "Citation grounding judge unavailable."
        )
        if getattr(
            PHASE3_CONFIG,
            "citation_preserve_local_fallback_on_grounding_failure",
            False,
        ) and latest_body:
            finalized = True
            turn_details["citation_grounding_preserved_local_fallback"] = True
            turn_details["citation_grounding_gate_passed"] = False
        else:
            latest_body = ""
            selected_ids = []
            turn_details["citation_grounding_rejected"] = True

    if not latest_critique:
        latest_critique = {
            "verdict": "ready_to_finalize",
            "readability": "Forced finalization after maximum draft rounds; using latest available draft.",
            "criticality": "No extra search or browse allowed after the round budget was exhausted.",
            "comprehensiveness": "Relies on the current candidate paper_ids and accepted/fallback draft.",
            "structure": "Preserve latest draft structure with minimal changes.",
            "citation_quality": "Validated by existing local citation checks where applicable.",
            "next_actions": "Finalize the latest draft now.",
            "forced": True,
        }
    if not finalized and not turn_details.get("citation_grounding_rejected"):
        cited = selected_papers_from_local_citations(latest_body, _make_local_ref_map(candidate_ids), fallback_all=False)
        selected_ids = _valid_selected_ids(
            db,
            selected_ids,
            cited,
            allow_empty=is_conclusion_leaf(leaf.path) and not cited,
        )
        turn_details["forced_local_finalize"] = True
    turn_details["candidate_ids_after"] = list(candidate_ids)
    return latest_body, selected_ids, latest_critique, turn_details, finalized


@dataclass
class _DraftReactLoopResult:
    messages: list[Any]
    candidate_ids: list[str]
    history: list[dict[str, Any]]
    retained_evidence: list[RetainedEvidenceRecord]
    prepared_evidence_revision: int | None
    latest_body: str
    latest_selected_ids: list[str]
    latest_critique: dict[str, Any]
    pending_critique: bool
    has_critiqued_latest_draft: bool
    draft_count: int
    critique_count: int
    stop_reason: str
    token_totals: dict[str, Any]


@dataclass
class _FailedTraceResumeState:
    candidate_ids: list[str]
    history: list[dict[str, Any]]
    retained_evidence: list[RetainedEvidenceRecord]
    token_totals: dict[str, Any]
    latest_critique: dict[str, Any]
    candidate_body: str
    validation_error: str
    validated_body: str = ""
    validated_selected_ids: list[str] = field(default_factory=list)


def _candidate_body_from_turn(turn: dict[str, Any]) -> str:
    """Return the newest full body emitted during a submit attempt."""
    events = [turn]
    extras = turn.get("extra_rounds")
    if isinstance(extras, list):
        events.extend(event for event in extras if isinstance(event, dict))
    for event in reversed(events):
        assistant_text = event.get("assistant_text")
        if isinstance(assistant_text, str) and len(assistant_text.strip()) >= WRITE_LEAF_MIN_CHARS:
            return assistant_text.strip()
        tool_calls = event.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tool_call in reversed(tool_calls):
            if not isinstance(tool_call, dict):
                continue
            arguments = tool_call.get("arguments")
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if not isinstance(arguments, dict):
                continue
            body = arguments.get("content_md")
            if isinstance(body, str) and len(body.strip()) >= WRITE_LEAF_MIN_CHARS:
                return body.strip()
    return ""


def _latest_candidate_body(history: list[dict[str, Any]]) -> str:
    for turn in reversed(history):
        if not isinstance(turn, dict):
            continue
        body = _candidate_body_from_turn(turn)
        if body:
            return body
    return ""


def _trace_matches_initial_papers(payload: dict[str, Any], leaf: OutlineLeaf) -> bool:
    """Ensure a checkpoint belongs to the same leaf & compatible paper pool.

    Accepts exact pool equality, unordered set equality, subset matches (when
    resuming against either the pre-seed outline or a post-draft outline whose
    leaf.paper_ids were narrowed to selected citations), selected_paper_ids
    matches, and seeded-pool overlaps where re-seeding only shifted tail
    candidates while keeping the core seed papers. Rejects checkpoints whose
    leaf brief changed or whose pool is disjoint from the current leaf pool.
    """
    trace_leaf = payload.get("leaf") or {}
    trace_brief = str(trace_leaf.get("brief") or "").strip()
    leaf_brief = str(getattr(leaf, "brief", "") or "").strip()
    if trace_brief and leaf_brief and trace_brief != leaf_brief:
        return False

    ids = trace_leaf.get("initial_paper_ids")
    if ids is None:
        history = payload.get("history") or []
        ids = history[0].get("candidate_ids_before") if history and isinstance(history[0], dict) else None
    # Older artifacts without this metadata retain their legacy compatibility.
    if ids is None:
        return True
    if not isinstance(ids, list):
        return False

    current = list(leaf.paper_ids)
    if ids == current:
        return True
    if not current:
        return True
    ids_set = set(ids)
    cur_set = set(current)
    if ids_set == cur_set or cur_set.issubset(ids_set) or ids_set.issubset(cur_set):
        return True
    selected = payload.get("selected_paper_ids")
    if isinstance(selected, list) and (selected == current or set(selected) == cur_set):
        return True
    overlap = len(ids_set & cur_set)
    min_required = min(3, len(ids_set), len(cur_set))
    return overlap >= min_required and min_required > 0


def _load_failed_trace_resume_state(
    trace_path: Path | None,
    *,
    leaf: OutlineLeaf,
    db: PaperDB,
    model: str,
) -> _FailedTraceResumeState | None:
    """Load only a compatible strict-fallback failure checkpoint."""
    if (
        not getattr(PHASE3_CONFIG, "draft_resume_failed_traces", False)
        or trace_path is None
        or not trace_path.is_file()
    ):
        return None
    try:
        payload = json.loads(trace_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("kind") != "draft_leaf_agent_trace"
        or payload.get("task_context_enabled", True) != PHASE3_CONFIG.task_context_enabled
        or payload.get("deepseek_thinking", "default") != PHASE3_CONFIG.deepseek_thinking
        or payload.get("status") != "error"
        or payload.get("stop_reason")
        not in {
            "fallback_validation_failed",
            "forced_finalize_citation_grounding_rejected",
        }
    ):
        return None
    trace_leaf = payload.get("leaf")
    if not isinstance(trace_leaf, dict) or trace_leaf.get("path") != leaf.path:
        return None
    if not _trace_matches_initial_papers(payload, leaf):
        return None
    trace_model = str(payload.get("model") or "")
    if trace_model and trace_model != model:
        return None

    raw_history = payload.get("history")
    if not isinstance(raw_history, list) or not all(isinstance(turn, dict) for turn in raw_history):
        return None
    history = list(raw_history)
    candidate_body = _latest_candidate_body(history)
    if not candidate_body:
        return None

    candidate_ids: list[str] = []
    for turn in reversed(history):
        raw_ids = turn.get("candidate_ids_after") or turn.get("candidate_ids_before")
        if isinstance(raw_ids, list):
            if not all(isinstance(pid, str) and db.get(pid) is not None for pid in raw_ids):
                return None
            candidate_ids = _dedupe_ids(raw_ids)
            if candidate_ids:
                break
    if not candidate_ids:
        return None

    raw_records = payload.get("retained_evidence")
    if not isinstance(raw_records, list):
        return None
    retained_evidence: list[RetainedEvidenceRecord] = []
    try:
        for raw in raw_records:
            if not isinstance(raw, dict):
                return None
            raw_ids = raw.get("candidate_ids") or []
            if not isinstance(raw_ids, list):
                return None
            retained_evidence.append(
                RetainedEvidenceRecord(
                    sequence=int(raw["sequence"]),
                    round_index=raw.get("round_index", "resume"),
                    tool_name=str(raw.get("tool_name") or ""),
                    tool_call_id=str(raw.get("tool_call_id") or ""),
                    arguments_json=str(raw.get("arguments_json") or "{}"),
                    content=str(raw.get("content") or ""),
                    candidate_ids=tuple(pid for pid in raw_ids if isinstance(pid, str)),
                )
            )
    except (KeyError, TypeError, ValueError):
        return None
    if not retained_evidence:
        return None

    token_totals = _new_token_totals()
    raw_totals = payload.get("token_usage_summary")
    if isinstance(raw_totals, dict):
        for key in token_totals:
            try:
                token_totals[key] = int(raw_totals.get(key) or 0)
            except (TypeError, ValueError):
                token_totals[key] = 0
    critique = payload.get("critique")
    validated_body, validated_selected_ids, validation_error = _validate_local_submission_body(
        candidate_body,
        db=db,
        leaf=leaf,
        candidate_ids=candidate_ids,
    )
    return _FailedTraceResumeState(
        candidate_ids=candidate_ids,
        history=history,
        retained_evidence=retained_evidence,
        token_totals=token_totals,
        latest_critique=critique if isinstance(critique, dict) else {},
        candidate_body=candidate_body,
        validation_error=validation_error or "Re-audit and repair the recovered candidate.",
        validated_body=validated_body,
        validated_selected_ids=validated_selected_ids,
    )


DRAFT_HISTORY_KEEP_RECENT_TOOL_MSGS = int(os.getenv("SURVEY_DRAFT_HISTORY_KEEP_RECENT_TOOL_MSGS", "4"))
DRAFT_HISTORY_COMPACTION_BLOCK = int(os.getenv("SURVEY_HISTORY_COMPACTION_BLOCK", "4"))
DRAFT_HISTORY_COMPACT_MIN_CHARS = int(os.getenv("SURVEY_DRAFT_HISTORY_COMPACT_MIN_CHARS", "1200"))
_COMPACTABLE_DRAFT_TOOLS = {"deepxiv_search", "web_search", "browse"}


def _tool_call_names(message: Any) -> dict[str, str]:
    if isinstance(message, dict):
        calls = message.get("tool_calls") or []
    else:
        calls = getattr(message, "tool_calls", None) or []
    names: dict[str, str] = {}
    for call in calls:
        if isinstance(call, dict):
            call_id = str(call.get("id") or "")
            name = str((call.get("function") or {}).get("name") or "")
        else:
            call_id = str(getattr(call, "id", "") or "")
            name = str(getattr(getattr(call, "function", None), "name", "") or "")
        if call_id:
            names[call_id] = name
    return names


def _compact_draft_history_messages(messages: list[Any]) -> list[Any]:
    """Shrink old search/browse tool outputs in the request copy only.

    Evidence from those tools is already kept in the append-only retained
    evidence ledger and re-injected by prepare_submission_evidence, so older
    raw outputs do not need to be resent on every round. Compaction happens in
    fixed blocks so the request prefix stays byte-identical between rounds
    (prompt-cache friendly). ``messages`` itself is never modified, so traces
    and fallbacks still see the full history.
    """
    names: dict[str, str] = {}
    for message in messages:
        names.update(_tool_call_names(message))
    tool_indices = [
        idx
        for idx, msg in enumerate(messages)
        if isinstance(msg, dict)
        and msg.get("role") == "tool"
        and names.get(str(msg.get("tool_call_id") or "")) in _COMPACTABLE_DRAFT_TOOLS
    ]
    block = max(1, DRAFT_HISTORY_COMPACTION_BLOCK)
    old_count = max(0, len(tool_indices) - max(0, DRAFT_HISTORY_KEEP_RECENT_TOOL_MSGS))
    old_count = (old_count // block) * block
    cutoff = set(tool_indices[:old_count])
    if not cutoff:
        return list(messages)
    compacted: list[Any] = []
    for idx, msg in enumerate(messages):
        content = str(msg.get("content") or "") if isinstance(msg, dict) else ""
        if idx in cutoff and len(content) > DRAFT_HISTORY_COMPACT_MIN_CHARS:
            short = dict(msg)
            short["content"] = (
                content[:600].rstrip()
                + "\n...[older tool output compacted; evidence retained in the leaf ledger "
                "and PaperDB, use prepare_submission_evidence to view it]"
            )
            compacted.append(short)
        else:
            compacted.append(msg)
    return compacted


async def _run_draft_react_loop(
    *,
    messages: list[Any],
    candidate_ids: list[str],
    history: list[dict[str, Any]],
    retained_evidence: list[RetainedEvidenceRecord],
    prepared_evidence_revision: int | None,
    latest_body: str,
    latest_selected_ids: list[str],
    latest_critique: dict[str, Any],
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
    draft_count: int,
    critique_count: int,
    stop_reason: str,
    token_totals: dict[str, Any],
    db: PaperDB,
    db_guard: asyncio.Lock,
    client: Any,
    model: str,
    leaf: OutlineLeaf,
    question: str,
) -> _DraftReactLoopResult:
    """Run the main ReAct drafting loop for a single leaf."""
    max_rounds = max(1, DRAFT_CONFIG.max_rounds)
    for round_idx in range(1, max_rounds + 1):
        round_tools, round_tool_choice, closeout_mode = _select_draft_round_tools(
            round_idx=round_idx,
            max_rounds=max_rounds,
            evidence_revision=len(retained_evidence),
            prepared_evidence_revision=prepared_evidence_revision,
            latest_body=latest_body,
            pending_critique=pending_critique,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
        )
        request_messages = _compact_draft_history_messages(messages)
        request_token_estimate = _estimate_chat_request_tokens(
            model=model,
            messages=request_messages,
            tools=round_tools,
        )
        response = await chat_completions_create(
            client,
            model=model,
            messages=request_messages,
            tools=round_tools,
            tool_choice=round_tool_choice,
            temperature=DRAFT_CONFIG.temperature,
            max_tokens=DRAFT_CONFIG.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        response_token_usage = _extract_response_token_usage(response)
        _accumulate_token_totals(
            token_totals,
            request_estimate=request_token_estimate,
            response_usage=response_token_usage,
        )
        log_llm_response("draft_leaf_agent", response, text_preview=200)
        choice = response.choices[0]
        message = choice.message
        tool_calls = extract_tool_calls_from_message(message)
        assistant_text = (message.content or "").strip()
        messages.append(message)

        if not tool_calls:
            if closeout_mode:
                required_name = _tool_definition_name(round_tools[0])
                nudge = (
                    "No tool call emitted during reserved closeout. "
                    f"Call {required_name} now."
                )
            elif pending_critique:
                nudge = "No tool call emitted. You owe self_critique on the latest draft now."
            else:
                nudge = (
                    "No tool call emitted. Continue the required ReAct workflow: "
                    "search/browse, prepare_submission_evidence, submit_section_draft, "
                    "self_critique, finalize_section."
                )
            messages.append({"role": "user", "content": nudge})
            history.append(
                {
                    "round": round_idx,
                    "action": "nudge",
                    "assistant_text": assistant_text,
                    "content": nudge,
                    "candidate_ids": list(candidate_ids),
                    "token_usage": {
                        "request_estimate": request_token_estimate,
                        "response": response_token_usage,
                    },
                }
            )
            continue

        turn_details: dict[str, Any] = {
            "round": round_idx,
            "assistant_text": assistant_text,
            "finish_reason": getattr(choice, "finish_reason", ""),
            "closeout_mode": closeout_mode,
            "available_tools": [_tool_definition_name(tool) for tool in round_tools],
            "tool_choice": round_tool_choice,
            "candidate_ids_before": list(candidate_ids),
            "evidence_revision_before": len(retained_evidence),
            "prepared_evidence_revision_before": prepared_evidence_revision,
            "tool_calls": [],
            "token_usage": {
                "request_estimate": request_token_estimate,
                "response": response_token_usage,
            },
        }
        finalize_event: dict[str, Any] | None = None
        prepared_revision_for_turn = prepared_evidence_revision
        prepared_revision_after_turn = prepared_evidence_revision
        for tc in tool_calls:
            parsed_args = parse_tool_args(tc.function.arguments)
            tc_id, name, result_str, new_ids, event = await _exec_tool_call(
                tc,
                db=db,
                db_lock=db_guard,
                leaf=leaf,
                question=question,
                client=client,
                model=model,
                candidate_ids=candidate_ids,
                pending_critique=pending_critique,
                has_critiqued_latest_draft=has_critiqued_latest_draft,
                retained_evidence=retained_evidence,
                # All calls in this batch were generated before any tool result
                # in the batch was visible to the model. A prepare call can only
                # authorize submission on a later LLM turn.
                prepared_evidence_revision=prepared_revision_for_turn,
                latest_body=latest_body,
                latest_selected_ids=latest_selected_ids,
            )
            if new_ids:
                candidate_ids = _append_candidates(candidate_ids, new_ids)
            if event is not None and event.get("kind") == "evidence_observed":
                _retain_tool_evidence(
                    retained_evidence,
                    round_index=round_idx,
                    tool_name=name,
                    tool_call_id=tc_id,
                    arguments=parsed_args,
                    content=str(event.get("content") or ""),
                    candidate_ids=new_ids,
                )
            tool_message = {"role": "tool", "tool_call_id": tc_id, "content": result_str}
            messages.append(tool_message)
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "new_candidate_ids": list(new_ids),
                    "candidate_count": len(candidate_ids),
                    "db_size": len(db),
                }
            )
            if event is None:
                continue
            if event.get("kind") == "evidence_prepared":
                prepared_revision_after_turn = int(event.get("revision") or 0)
            elif event.get("kind") == "draft_accepted":
                draft_count += 1
                disable_sc = os.getenv("SURVEY_DISABLE_SELF_CRITIQUE", "0").strip().lower() in {"1", "true", "yes", "on"}
                pending_critique = not disable_sc
                has_critiqued_latest_draft = disable_sc
                latest_body = str(event.get("body") or "")
                latest_selected_ids = _valid_selected_ids(
                    db,
                    event.get("selected_paper_ids") or [],
                    candidate_ids,
                    allow_empty=is_conclusion_leaf(leaf.path),
                )
                candidate_ids = _append_candidates(candidate_ids, latest_selected_ids)
            elif event.get("kind") == "critique":
                critique_count += 1
                pending_critique = False
                has_critiqued_latest_draft = True
                latest_critique = dict(event.get("payload") or {})
            elif event.get("kind") == "finalize_accepted":
                finalize_event = event
        prepared_evidence_revision = prepared_revision_after_turn
        turn_details["candidate_ids_after"] = list(candidate_ids)
        turn_details["evidence_revision_after"] = len(retained_evidence)
        turn_details["prepared_evidence_revision_after"] = prepared_evidence_revision
        history.append(turn_details)

        if finalize_event is not None:
            latest_body = str(finalize_event.get("body") or latest_body)
            finalize_cited = selected_papers_from_local_citations(latest_body, _make_local_ref_map(candidate_ids), fallback_all=False)
            latest_selected_ids = _valid_selected_ids(
                db,
                finalize_event.get("selected_paper_ids") or [],
                finalize_cited,
                allow_empty=is_conclusion_leaf(leaf.path) and not finalize_cited,
            )
            stop_reason = "finalize_section_accepted"
            break

    return _DraftReactLoopResult(
        messages=messages,
        candidate_ids=candidate_ids,
        history=history,
        retained_evidence=retained_evidence,
        prepared_evidence_revision=prepared_evidence_revision,
        latest_body=latest_body,
        latest_selected_ids=latest_selected_ids,
        latest_critique=latest_critique,
        pending_critique=pending_critique,
        has_critiqued_latest_draft=has_critiqued_latest_draft,
        draft_count=draft_count,
        critique_count=critique_count,
        stop_reason=stop_reason,
        token_totals=token_totals,
    )


def _build_leaf_result(
    *,
    leaf: OutlineLeaf,
    question: str,
    latest_body: str,
    latest_selected_ids: list[str],
    candidate_ids: list[str],
    latest_critique: dict[str, Any],
    history: list[dict[str, Any]],
    retained_evidence: list[RetainedEvidenceRecord],
    token_totals: dict[str, Any],
    fallback_token_usage: dict[str, Any],
    stop_reason: str,
    trace_path: Path | None,
    model: str,
    t0: float,
    db: PaperDB,
) -> DraftLeafAgentResult:
    """Compute final citation map, write the trace, and return the leaf result."""
    cited_for_final = selected_papers_from_local_citations(latest_body, _make_local_ref_map(candidate_ids), fallback_all=False)
    selected_ids = _valid_selected_ids(
        db,
        latest_selected_ids,
        cited_for_final,
        allow_empty=is_conclusion_leaf(leaf.path) and not cited_for_final,
    )
    if not selected_ids and not is_conclusion_leaf(leaf.path):
        selected_ids = [pid for pid in candidate_ids if db.get(pid) is not None]
    # If the latest draft was written against the wider candidate pool, preserve
    # the exact local citation numbers from that pool. Re-numbering here would
    # make a body citation such as [L7] point at the wrong paper during the
    # later global-reference remap.
    candidate_local_ref_map = _make_local_ref_map(candidate_ids)
    cited_from_candidates = selected_papers_from_local_citations(latest_body, candidate_local_ref_map, fallback_all=False)
    if cited_from_candidates:
        selected_ids = _dedupe_ids([*cited_from_candidates, *selected_ids])
    local_ref_map = {
        pid: candidate_local_ref_map[pid]
        for pid in selected_ids
        if pid in candidate_local_ref_map
    }
    missing_ref_ids = [pid for pid in selected_ids if pid not in local_ref_map]
    if missing_ref_ids:
        next_num = max(local_ref_map.values(), default=0) + 1
        for pid in missing_ref_ids:
            local_ref_map[pid] = next_num
            next_num += 1

    trace_payload = {
        "kind": "draft_leaf_agent_trace",
        "task_context_enabled": PHASE3_CONFIG.task_context_enabled,
        "deepseek_thinking": PHASE3_CONFIG.deepseek_thinking,
        "task_context_policy": (
            "compact-tools-and-evidence-deltas"
            if PHASE3_CONFIG.task_context_enabled
            else "full-tools-and-full-evidence-replay"
        ),
        "model": model,
        "question": question,
        "leaf": {
            "path": leaf.path,
            "h1": leaf.h1,
            "h2": leaf.h2,
            "h3": leaf.h3,
            "brief": leaf.brief,
            "initial_paper_ids": list(leaf.paper_ids),
        },
        "selected_paper_ids": list(selected_ids),
        "local_ref_map": dict(local_ref_map),
        "critique": latest_critique,
        "history": history,
        "retained_evidence": [record.to_dict() for record in retained_evidence],
        "token_usage_summary": token_totals,
        "fallback_token_usage": fallback_token_usage,
        "final": latest_body,
        "stop_reason": stop_reason,
        "elapsed_sec": time.time() - t0,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    if DRAFT_CONFIG.trace_write_enabled:
        _write_trace(trace_path, trace_payload)

    return DraftLeafAgentResult(
        leaf=leaf,
        body=latest_body,
        paper_ids=selected_ids,
        local_ref_map=local_ref_map,
        critique=latest_critique,
        history=history,
        trace_path=str(trace_path or ""),
        stop_reason=stop_reason,
    )


async def run_draft_leaf_agent(
    *,
    question: str,
    outline: Outline,
    leaf: OutlineLeaf,
    db: PaperDB,
    checklist: list[str] | None = None,
    primary_host: dict[str, str] | None = None,
    trace_path: Path | None = None,
    client: Any | None = None,
    model: str = "",
    extra_system_prompt: str = "",
    db_lock: asyncio.Lock | None = None,
) -> DraftLeafAgentResult:
    if client is None or not model:
        client, model = get_markdown_client()
    db_guard = db_lock or asyncio.Lock()

    messages: list[Any] = [
        {
            "role": "system",
            "content": _build_system_prompt(extra_system_prompt, question, outline=outline),
        },
        {
            "role": "user",
            "content": _build_user_prompt(
                question=question,
                outline=outline,
                leaf=leaf,
                db=db,
                checklist=checklist,
                primary_host=primary_host,
            ),
        },
    ]
    candidate_ids = _dedupe_ids(pid for pid in leaf.paper_ids if db.get(pid) is not None)
    # Seed the local pool from DB retrieval so sparse historical outlines still
    # have citable material before the first tool call.
    if len(candidate_ids) < max(2, PHASE3_CONFIG.section_papers_full_detail):
        query = " ".join(part for part in (question, leaf.h1, leaf.h2, leaf.h3, leaf.brief) if part)
        candidate_ids = _append_candidates(
            candidate_ids,
            [paper.paper_id for paper in db.search(query, PHASE3_CONFIG.section_papers_full_detail * 2)],
        )

    history: list[dict[str, Any]] = []
    retained_evidence: list[RetainedEvidenceRecord] = []
    prepared_evidence_revision: int | None = None
    latest_body = ""
    latest_selected_ids: list[str] = []
    latest_critique: dict[str, Any] = {}
    pending_critique = False
    has_critiqued_latest_draft = False
    draft_count = 0
    critique_count = 0
    stop_reason = "max_rounds_exhausted"
    token_totals = _new_token_totals()
    fallback_token_usage: dict[str, Any] = {}
    fallback_candidate_body = ""
    fallback_validation_error = ""
    t0 = time.time()

    resume_state = _load_failed_trace_resume_state(
        trace_path,
        leaf=leaf,
        db=db,
        model=model,
    )
    if resume_state is not None:
        candidate_ids = resume_state.candidate_ids
        history = resume_state.history
        retained_evidence = resume_state.retained_evidence
        token_totals = resume_state.token_totals
        latest_critique = resume_state.latest_critique
        fallback_candidate_body = resume_state.candidate_body
        fallback_validation_error = resume_state.validation_error
        # These fresh messages do not yet contain the recovered evidence. The
        # first fallback request appends the full packet; later requests append
        # only control data so the prefix remains cacheable.
        prepared_evidence_revision = None
        if resume_state.validated_body:
            latest_body = resume_state.validated_body
            latest_selected_ids = resume_state.validated_selected_ids
            stop_reason = "fallback_one_shot"
        logger.info(
            "[DraftLeafAgent] resuming failed fallback trace for %s with %d "
            "evidence records; skipping %d completed ReAct rounds",
            leaf.path,
            len(retained_evidence),
            len(history),
        )
    else:
        loop_result = await _run_draft_react_loop(
            messages=messages,
            candidate_ids=candidate_ids,
            history=history,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_evidence_revision,
            latest_body=latest_body,
            latest_selected_ids=latest_selected_ids,
            latest_critique=latest_critique,
            pending_critique=pending_critique,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
            draft_count=draft_count,
            critique_count=critique_count,
            stop_reason=stop_reason,
            token_totals=token_totals,
            db=db,
            db_guard=db_guard,
            client=client,
            model=model,
            leaf=leaf,
            question=question,
        )
        messages = loop_result.messages
        candidate_ids = loop_result.candidate_ids
        history = loop_result.history
        retained_evidence = loop_result.retained_evidence
        prepared_evidence_revision = loop_result.prepared_evidence_revision
        latest_body = loop_result.latest_body
        latest_selected_ids = loop_result.latest_selected_ids
        latest_critique = loop_result.latest_critique
        pending_critique = loop_result.pending_critique
        has_critiqued_latest_draft = loop_result.has_critiqued_latest_draft
        draft_count = loop_result.draft_count
        critique_count = loop_result.critique_count
        stop_reason = loop_result.stop_reason
        token_totals = loop_result.token_totals

    if not latest_body and resume_state is None:
        forced_submit_body, forced_submit_selected, forced_submit_turn, forced_submit_accepted = await _run_forced_submit_round(
            client=client,
            model=model,
            messages=messages,
            db=db,
            leaf=leaf,
            question=question,
            candidate_ids=candidate_ids,
            db_lock=db_guard,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_evidence_revision,
        )
        prepared_evidence_revision = len(retained_evidence)
        _accumulate_token_totals(
            token_totals,
            request_estimate=forced_submit_turn.get("token_usage", {}).get("request_estimate", {}),
            response_usage=forced_submit_turn.get("token_usage", {}).get("response", {}),
        )
        for extra_usage in forced_submit_turn.get("extra_token_usages", []):
            _accumulate_token_totals(
                token_totals,
                request_estimate=extra_usage.get("request_estimate", {}),
                response_usage=extra_usage.get("response", {}),
            )
        history.append(forced_submit_turn)
        if forced_submit_accepted:
            latest_body = forced_submit_body
            latest_selected_ids = forced_submit_selected
            stop_reason = "forced_submit_section_accepted"
        else:
            fallback_candidate_body = _candidate_body_from_turn(forced_submit_turn)
            if fallback_candidate_body:
                _body, _cited, fallback_validation_error = _validate_local_submission_body(
                    fallback_candidate_body,
                    db=db,
                    leaf=leaf,
                    candidate_ids=candidate_ids,
                )

    if not latest_body:
        logger.warning("[DraftLeafAgent] forced submit failed for %s; falling back to one-shot writer before forced finalization", leaf.path)
        latest_body, fallback_token_usage = await _fallback_one_shot_write(
            client=client,
            model=model,
            question=question,
            outline=outline,
            leaf=leaf,
            db=db,
            candidate_ids=candidate_ids,
            checklist=checklist,
            extra_system_prompt=extra_system_prompt,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_evidence_revision,
            messages=messages,
            initial_body_to_repair=fallback_candidate_body,
            initial_validation_error=fallback_validation_error,
        )
        prepared_evidence_revision = len(retained_evidence)
        _accumulate_token_totals(
            token_totals,
            request_estimate=fallback_token_usage.get("request_estimate", {}),
            response_usage=fallback_token_usage.get("response", {}),
        )
        for extra_usage in fallback_token_usage.get("extra_token_usages", []):
            _accumulate_token_totals(
                token_totals,
                request_estimate=extra_usage.get("request_estimate", {}),
                response_usage=extra_usage.get("response", {}),
            )
        if latest_body:
            latest_selected_ids = selected_papers_from_local_citations(
                latest_body,
                _make_local_ref_map(candidate_ids),
                fallback_all=False,
            )
            stop_reason = "fallback_one_shot"
        else:
            stop_reason = "fallback_validation_failed"

    if latest_body and stop_reason in {"max_rounds_exhausted", "fallback_one_shot", "forced_submit_section_accepted"}:
        forced_body, forced_selected, forced_critique, forced_turn, finalized_by_tool = await _run_forced_finalize_round(
            client=client,
            model=model,
            messages=messages,
            db=db,
            leaf=leaf,
            question=question,
            candidate_ids=candidate_ids,
            latest_body=latest_body,
            latest_selected_ids=latest_selected_ids,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
            db_lock=db_guard,
            retained_evidence=retained_evidence,
            prepared_evidence_revision=prepared_evidence_revision,
        )
        _accumulate_token_totals(
            token_totals,
            request_estimate=forced_turn.get("token_usage", {}).get("request_estimate", {}),
            response_usage=forced_turn.get("token_usage", {}).get("response", {}),
        )
        for extra_usage in forced_turn.get("extra_token_usages", []):
            _accumulate_token_totals(
                token_totals,
                request_estimate=extra_usage.get("request_estimate", {}),
                response_usage=extra_usage.get("response", {}),
            )
        history.append(forced_turn)
        latest_body = forced_body
        latest_selected_ids = (
            forced_selected or latest_selected_ids if forced_body else []
        )
        latest_critique = forced_critique or latest_critique
        if forced_turn.get("grounding_repair_accepted"):
            stop_reason = "forced_grounding_repair_accepted"
        elif forced_turn.get("citation_grounding_preserved_local_fallback"):
            stop_reason = "forced_finalize_preserved_local_fallback"
        elif forced_turn.get("citation_grounding_rejected"):
            stop_reason = "forced_finalize_citation_grounding_rejected"
        elif finalized_by_tool:
            stop_reason = "forced_finalize_section_accepted"
        else:
            stop_reason = "forced_local_finalize_after_max_rounds"
    elif stop_reason == "max_rounds_exhausted":
        stop_reason = "promoted_latest_accepted_draft"

    result = _build_leaf_result(
        leaf=leaf,
        question=question,
        latest_body=latest_body,
        latest_selected_ids=latest_selected_ids,
        candidate_ids=candidate_ids,
        latest_critique=latest_critique,
        history=history,
        retained_evidence=retained_evidence,
        token_totals=token_totals,
        fallback_token_usage=fallback_token_usage,
        stop_reason=stop_reason,
        trace_path=trace_path,
        model=model,
        t0=t0,
        db=db,
    )
    if not result.body.strip():
        raise DraftLeafValidationError(
            f"Draft leaf {leaf.path!r} has no valid citation-grounded body "
            f"after stop_reason={stop_reason!r}"
        )
    return result


async def _fallback_one_shot_write(
    *,
    client: Any,
    model: str,
    question: str,
    outline: Outline,
    leaf: OutlineLeaf,
    db: PaperDB,
    candidate_ids: list[str],
    checklist: list[str] | None,
    extra_system_prompt: str = "",
    retained_evidence: list[RetainedEvidenceRecord] | None = None,
    prepared_evidence_revision: int | None = None,
    messages: list[Any] | None = None,
    initial_body_to_repair: str = "",
    initial_validation_error: str = "",
) -> tuple[str, dict[str, Any]]:
    if not candidate_ids:
        query = " ".join(part for part in (question, leaf.h1, leaf.h2, leaf.h3, leaf.brief) if part)
        candidate_ids = [paper.paper_id for paper in db.search(query, PHASE3_CONFIG.section_papers_full_detail * 2)]
    candidate_list = _format_candidate_list(db, candidate_ids)

    checklist_ctx = format_checklist_ctx(checklist or [], leaf.checklist_ids)
    fallback_user = build_draft_leaf_fallback_user_prompt(
        question=question,
        leaf_path=leaf.path,
        leaf_brief=leaf.brief or "(no brief provided)",
        outline_ctx=format_outline_context(outline, leaf),
        checklist_ctx=checklist_ctx,
        candidate_list=candidate_list,
    )
    if messages is None:
        canonical_messages: list[Any] = [
            {
                "role": "system",
                "content": _build_system_prompt(extra_system_prompt, question),
            },
            {"role": "user", "content": fallback_user},
        ]
    else:
        canonical_messages = messages
        canonical_messages.append({"role": "user", "content": fallback_user})
    retained_records = retained_evidence or []
    if initial_body_to_repair.strip():
        instruction = (
            "Repair the complete recovered Markdown draft below in one pass. Preserve "
            "supported prose and its structure; do not introduce new factual claims. "
            "The XML blocks are private control data: never quote, paraphrase, mention, "
            "or copy them into the report. Fix every listed problem, then re-audit every "
            "material claim against the retained evidence. Output only the complete "
            "corrected Markdown body without tool calls.\n"
            "<validator_feedback>\n"
            f"{initial_validation_error or 'Re-audit all claims and citations.'}\n"
            "</validator_feedback>\n"
            "<draft_to_repair>\n"
            f"{initial_body_to_repair.strip()}\n"
            "</draft_to_repair>"
        )
    else:
        instruction = (
            "Write the fallback draft only after checking each material claim against "
            "the retained source-separated evidence below. Do not overclaim, and do not "
            "use grouped citations unless every source independently supports the same "
            "exact adjacent claim. Output plain Markdown only; do not call tools."
        )
    prepared_for_request = prepared_evidence_revision
    usage_records: list[dict[str, Any]] = []
    attempt_records: list[dict[str, Any]] = []
    last_validation_error = ""

    max_attempts = max(
        1, int(getattr(PHASE3_CONFIG, "citation_fallback_max_attempts", 2) or 2)
    )
    for attempt in range(max_attempts):
        request_messages = _append_submit_request_context(
            canonical_messages,
            instruction=instruction,
            db=db,
            candidate_ids=candidate_ids,
            retained_evidence=retained_records,
            prepared_revision=prepared_for_request,
        )
        request_token_estimate = _estimate_chat_request_tokens(
            model=model,
            messages=request_messages,
            tools=DRAFT_LEAF_TOOL_DEFINITIONS,
        )
        response = await chat_completions_create(
            client,
            model=model,
            messages=request_messages,
            tools=DRAFT_LEAF_TOOL_DEFINITIONS,
            tool_choice="none",
            temperature=PHASE3_CONFIG.section_temperature,
            max_tokens=PHASE3_CONFIG.section_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        response_token_usage = _extract_response_token_usage(response)
        usage_records.append(
            {
                "request_estimate": request_token_estimate,
                "response": response_token_usage,
            }
        )
        phase = "draft_leaf_fallback" if attempt == 0 else "draft_leaf_fallback_repair"
        log_llm_response(phase, response, text_preview=200)
        response_message = response.choices[0].message
        tool_calls = extract_tool_calls_from_message(response_message)
        canonical_messages.append(response_message)

        if tool_calls:
            last_validation_error = (
                "The tool-free fallback emitted tool calls instead of a Markdown body."
            )
            attempt_records.append(
                {
                    "attempt_index": attempt + 1,
                    "validation_error": last_validation_error,
                    "body": response_message.content or "",
                }
            )
            for tc in tool_calls:
                canonical_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": (
                            f"[fallback ignored] Tool {tc.function.name} is disabled; "
                            "return a plain Markdown section body."
                        ),
                    }
                )
        else:
            rewritten_body, _cited_pids, last_validation_error = (
                _validate_local_submission_body(
                    response_message.content or "",
                    db=db,
                    leaf=leaf,
                    candidate_ids=candidate_ids,
                )
            )
            attempt_records.append(
                {
                    "attempt_index": attempt + 1,
                    "validation_error": last_validation_error,
                    "body": response_message.content or "",
                }
            )
            if not last_validation_error:
                usage_payload = dict(usage_records[0])
                if len(usage_records) > 1:
                    usage_payload["extra_token_usages"] = usage_records[1:]
                usage_payload["attempts"] = attempt_records
                return rewritten_body, usage_payload

        logger.warning(
            "[DraftLeafAgent] fallback draft for %s rejected by submit gates: %s",
            leaf.path,
            last_validation_error,
        )
        if attempt < max_attempts - 1:
            instruction = (
                "Rewrite the complete Markdown section so it passes the deterministic "
                "submit checks. The XML block below is private validator control data, "
                "not report content: never quote, paraphrase, mention, or copy any part "
                "of it into the section.\n"
                "<validator_feedback>\n"
                f"{last_validation_error}\n"
                "</validator_feedback>\n"
                "Use only the retained evidence already present in the immutable "
                "prefix. Re-audit every factual claim and citation. Remove or narrowly "
                "rewrite any claim that the evidence does not support. Do not add an "
                "uncited synthesis or conclusion claim. Begin directly with report "
                "prose and output only the corrected Markdown body without tool calls."
            )
            prepared_for_request = len(retained_records)

    usage_payload = dict(usage_records[0]) if usage_records else {}
    if len(usage_records) > 1:
        usage_payload["extra_token_usages"] = usage_records[1:]
    usage_payload["attempts"] = attempt_records
    usage_payload["validation_error"] = last_validation_error

    # Last-resort structural save: when all strict repair rounds failed ONLY on
    # soft heuristic gates (e.g., 1-2 uncited framing sentences in Introduction/
    # Conclusion or thin-metadata sources) while every cited paper ID is valid,
    # preserve the draft so downstream Phase 4 selective citation-grounding can
    # audit and repair it rather than leaving a missing section in the survey.
    soft_candidates = [
        str(rec.get("body") or "") for rec in reversed(attempt_records)
    ]
    if initial_body_to_repair.strip():
        soft_candidates.append(initial_body_to_repair)
    for cand in soft_candidates:
        if not cand.strip():
            continue
        soft_body, _soft_cited, soft_err = _validate_local_submission_body(
            cand,
            db=db,
            leaf=leaf,
            candidate_ids=candidate_ids,
            relax_soft_gates=True,
        )
        if not soft_err and soft_body:
            logger.warning(
                "[DraftLeafAgent] preserving soft-validated fallback draft for %s "
                "(strict error=%s) for downstream citation-grounding repair",
                leaf.path,
                last_validation_error[:200],
            )
            usage_payload["soft_recovered"] = True
            return soft_body, usage_payload

    return "", usage_payload
