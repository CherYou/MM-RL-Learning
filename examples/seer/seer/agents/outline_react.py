from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import re
import time
import uuid

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

try:
    from seer.core import env as env_loader  # noqa: F401
    from seer.utils.browsing import (
        BROWSE_RESULT_MAX_CHARS,
        arxiv_id_from_target,
        browse_excerpt,
        clean_direct_browse_target,
        find_paper_by_target,
        format_search_results_brief,
        normalize_browse_target,
        paper_from_direct_browse_target,
    )
    from seer.core.settings import OUTLINE_CONFIG as CONFIG
    from seer.prompts.outline import (
        build_outline_tool_definitions,
        build_outline_user_prompt,
        get_outline_system_prompt,
    )
    from seer.schemas.outline import OutlineAgentRun, OutlineNode, OutlinePaperRef, OutlineSubtopic
except ImportError:
    from seer.core import env as env_loader  # type: ignore # noqa: F401
    from seer.utils.browsing import (  # type: ignore
        BROWSE_RESULT_MAX_CHARS,
        arxiv_id_from_target,
        browse_excerpt,
        clean_direct_browse_target,
        find_paper_by_target,
        format_search_results_brief,
        normalize_browse_target,
        paper_from_direct_browse_target,
    )
    from seer.core.settings import OUTLINE_CONFIG as CONFIG  # type: ignore
    from seer.prompts.outline import (  # type: ignore
        build_outline_tool_definitions,
        build_outline_user_prompt,
        get_outline_system_prompt,
    )
    from seer.schemas.outline import OutlineAgentRun, OutlineNode, OutlinePaperRef, OutlineSubtopic  # type: ignore

from seer.retrieval.paper_db import Paper, PaperDB
from seer.prompts.language import resolve_output_language
from seer.retrieval import search as search_tools
from seer.utils.llm import (
    chat_completions_create,
    extract_tool_calls_from_message,
    get_eval_client,
    get_outline_client,
    log_llm_response,
    parse_tool_args,
)


logger = logging.getLogger("survey_auto_outline_agent")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

OUTLINE_TOOL_DEFINITIONS = build_outline_tool_definitions(
    enable_deepxiv_search=CONFIG.enable_deepxiv_search,
    deepxiv_top_k=CONFIG.deepxiv_top_k,
    web_top_k=CONFIG.web_top_k,
)


def refresh_outline_tool_definitions() -> None:
    """Rebuild outline tool definitions after runtime OUTLINE_CONFIG changes."""
    global OUTLINE_TOOL_DEFINITIONS
    OUTLINE_TOOL_DEFINITIONS = build_outline_tool_definitions(
        enable_deepxiv_search=CONFIG.enable_deepxiv_search,
        deepxiv_top_k=CONFIG.deepxiv_top_k,
        web_top_k=CONFIG.web_top_k,
    )


def _outline_tools_named(*names: str) -> list[dict[str, Any]]:
    allowed = set(names)
    return [
        tool
        for tool in OUTLINE_TOOL_DEFINITIONS
        if str(tool.get("function", {}).get("name") or "") in allowed
    ]


OUTLINE_STATIC_TOOLS_FOR_CACHE = os.getenv("SURVEY_OUTLINE_STATIC_TOOLS", "1").strip().lower() in {
    "1", "true", "yes", "on"
}


def _outline_tools_for_round(
    *,
    round_idx: int,
    max_rounds: int,
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
    has_latest_draft: bool,
) -> list[dict[str, Any]]:
    """Expose tools for the current round while preserving prefix KV-cache when enabled."""
    if OUTLINE_STATIC_TOOLS_FOR_CACHE:
        return OUTLINE_TOOL_DEFINITIONS
    if pending_critique:
        return _outline_tools_named("self_critique")
    closure_start = max(1, max_rounds - 2)
    if round_idx >= closure_start:
        if has_latest_draft and has_critiqued_latest_draft:
            return _outline_tools_named("finalize_outline")
        return _outline_tools_named("submit_outline_draft")
    return OUTLINE_TOOL_DEFINITIONS


def _outline_tool_choice_for_round(
    *,
    round_idx: int,
    max_rounds: int,
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
    has_latest_draft: bool,
) -> Any:
    """Enforce workflow state-machine transitions via tool_choice without mutating tool schemas."""
    if pending_critique:
        return {"type": "function", "function": {"name": "self_critique"}}
    closure_start = max(1, max_rounds - 2)
    if round_idx >= closure_start:
        if has_latest_draft and has_critiqued_latest_draft:
            return {"type": "function", "function": {"name": "finalize_outline"}}
        if not has_latest_draft:
            return {"type": "function", "function": {"name": "submit_outline_draft"}}
    return "auto"


_SURVEY_LIKE_RE = re.compile(
    r"\b(survey|review|overview|taxonomy|tutorial|systematic)\b",
    re.IGNORECASE,
)
_COMMON_SECTION_RE = re.compile(
    r"\b(background|preliminar|resource|dataset|benchmark|model|framework|evaluation|challenge|limitation|future|opportunit|open problem)\b",
    re.IGNORECASE,
)

# Titles that correspond to the auto-injected common survey framing chapters.
# When auto-injection is disabled, these are explicitly allowed at the root level.
_FRAMING_H1_TITLES: frozenset[str] = frozenset(
    {
        "introduction",
        "foundations and scope",
        "data resources and evaluation",
        "challenges and future directions",
        "conclusion",
    }
)
_ALLOWED_GRANULARITIES = {"broad", "section-ready", "too-narrow"}

# Display / truncation constants (formerly magic numbers)
SLUG_MAX_LEN = 80
MAX_WEAK_ITEMS_DISPLAY = 4
ENTRY_PREVIEW_MAX_CHARS = 120
TOOL_RESULT_PREVIEW_MAX_CHARS = 800
HISTORY_COMPACTION_BLOCK = int(os.getenv("SURVEY_HISTORY_COMPACTION_BLOCK", "4"))


def _slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return s[:SLUG_MAX_LEN] or "topic"


def _normalize_title(text: str) -> str:
    return re.sub(r"[\W_]+", " ", (text or "").lower(), flags=re.UNICODE).strip()


def _title_tokens(text: str) -> set[str]:
    normalized = _normalize_title(text)
    tokens = {tok for tok in normalized.split() if len(tok) > 2}
    # Whitespace tokenization is insufficient for Chinese, Japanese, and
    # Korean headings. Character bigrams preserve useful local concepts while
    # keeping the existing Latin-token behavior for English titles.
    for run in re.findall(
        r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+",
        normalized,
    ):
        tokens.update(run[index : index + 2] for index in range(len(run) - 1))
    return tokens


def _coerce_expected_child_axes(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]


def _coerce_candidate_axes(value: Any) -> list[dict[str, str]]:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.startswith("["):
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError:
                value = []
        elif stripped:
            value = [stripped]
    if not isinstance(value, list):
        return []
    axes: list[dict[str, str]] = []
    for item in value:
        if isinstance(item, str):
            axis = item.strip()
            if axis:
                axes.append({"axis": axis})
            continue
        if not isinstance(item, dict):
            continue
        axis = str(item.get("axis") or item.get("name") or item.get("taxonomy_axis") or "").strip()
        if not axis:
            continue
        axes.append(
            {
                "axis": axis,
                "evidence_fit": str(item.get("evidence_fit") or item.get("fit") or item.get("rationale") or "").strip(),
                "weakness": str(item.get("weakness") or item.get("rejected_reason") or item.get("limitation") or "").strip(),
                "decision": str(item.get("decision") or item.get("verdict") or "").strip(),
            }
        )
    return axes


def _axis_matches(selected: str, candidate: str) -> bool:
    selected_normalized = _normalize_title(selected).replace(" ", "")
    candidate_normalized = _normalize_title(candidate).replace(" ", "")
    if selected_normalized and candidate_normalized and (
        selected_normalized in candidate_normalized
        or candidate_normalized in selected_normalized
    ):
        return True
    selected_terms = _title_tokens(selected)
    candidate_terms = _title_tokens(candidate)
    if not selected_terms or not candidate_terms:
        return False
    return len(selected_terms & candidate_terms) / max(1, min(len(selected_terms), len(candidate_terms))) >= 0.5


def _validate_axis_comparison(value: Any, taxonomy_axis: str) -> tuple[list[dict[str, str]], list[str]]:
    axes = _coerce_candidate_axes(value)
    problems: list[str] = []
    if len(axes) < 2:
        problems.append(
            "candidate_axes must compare at least two plausible taxonomy axes before submitting a draft. "
            "Include the chosen axis and at least one rejected alternative."
        )
        return axes, problems
    if not any(_axis_matches(taxonomy_axis, item.get("axis", "")) for item in axes):
        problems.append(
            "candidate_axes must include the submitted taxonomy_axis or a clearly matching variant."
        )
    weak_items = [item.get("axis", "") for item in axes if not item.get("evidence_fit") and not item.get("weakness")]
    if weak_items:
        problems.append(
            "Every candidate axis must include evidence_fit and/or weakness so the axis choice is auditable; missing for: "
            + ", ".join(weak_items[:4])
        )
    return axes, problems


def _concept_key(text: str) -> str:
    return (
        re.sub(r"[\W_]+", "_", (text or "").lower(), flags=re.UNICODE).strip("_")
        or "concept"
    )


def _year_int(value: Any) -> int:
    try:
        return int(str(value or "").strip()[:4])
    except (TypeError, ValueError):
        return 0


def _is_survey_like_paper(paper: Paper | None) -> bool:
    if paper is None:
        return False
    text = " ".join(part for part in (paper.title, paper.tldr, paper.abstract) if part)
    return bool(_SURVEY_LIKE_RE.search(text))


def _is_common_section_title(title: str) -> bool:
    return bool(_COMMON_SECTION_RE.search(title or ""))


def _pairwise_title_overlap(a: str, b: str) -> float:
    ta = _title_tokens(a)
    tb = _title_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, min(len(ta), len(tb)))


def _paper_to_ref(paper: Paper) -> OutlinePaperRef:
    return OutlinePaperRef(
        paper_id=paper.paper_id,
        title=paper.title,
        authors=paper.authors,
        year=paper.year,
        url=paper.url,
        arxiv_id=paper.arxiv_id,
        source=paper.source,
        abstract=paper.abstract,
        tldr=paper.tldr,
        full_text=paper.full_text,
        browsed=bool(paper.full_text),
    )


def _evidence_thresholds(strict_evidence: bool) -> dict[str, int]:
    min_academic = (
        CONFIG.min_academic_papers_per_subtopic if CONFIG.enable_deepxiv_search else 0
    )
    non_leaf_min_academic = (
        CONFIG.non_leaf_min_academic_papers_per_subtopic if CONFIG.enable_deepxiv_search else 0
    )
    if strict_evidence:
        return {
            "min_papers": CONFIG.min_papers_per_subtopic,
            "min_recent": CONFIG.min_recent_papers_per_subtopic,
            "min_academic": min_academic,
            "min_browsed": CONFIG.min_browsed_papers_per_subtopic,
            "min_total_browses": CONFIG.min_total_browses,
        }
    return {
        "min_papers": CONFIG.non_leaf_min_papers_per_subtopic,
        "min_recent": CONFIG.non_leaf_min_recent_papers_per_subtopic,
        "min_academic": non_leaf_min_academic,
        "min_browsed": CONFIG.non_leaf_min_browsed_papers_per_subtopic,
        "min_total_browses": CONFIG.non_leaf_min_total_browses,
    }


def _build_state_block(
    db: PaperDB,
    round_idx: int,
    strict_evidence: bool,
    *,
    focus_query: str = "",
    local_paper_ids: set[str] | None = None,
) -> str:
    thresholds = _evidence_thresholds(strict_evidence=strict_evidence)
    mode = "leaf evidence mode" if strict_evidence else "taxonomy mode"
    recent_cutoff = datetime.now().year - CONFIG.recent_year_window + 1
    all_papers = db.all()
    browsed_count = sum(1 for paper in all_papers if paper.full_text)
    max_n = max(8, CONFIG.db_overview_max_n)

    # Task-scoped literature view over shared PaperDB: show node-local discoveries
    # plus top BM25/hybrid matches for this node's path rather than dumping all global papers.
    selected: list[Paper] = []
    seen_ids: set[str] = set()
    if local_paper_ids:
        for pid in local_paper_ids:
            p = db.get(pid)
            if p is not None and p.paper_id not in seen_ids:
                selected.append(p)
                seen_ids.add(p.paper_id)
                if len(selected) >= max_n:
                    break
    if len(selected) < max_n and focus_query.strip():
        for p in db.search(focus_query, max_n):
            if p.paper_id not in seen_ids:
                selected.append(p)
                seen_ids.add(p.paper_id)
                if len(selected) >= max_n:
                    break
    if len(selected) < max_n:
        for p in all_papers:
            if p.paper_id not in seen_ids:
                selected.append(p)
                seen_ids.add(p.paper_id)
                if len(selected) >= max_n:
                    break

    if not selected:
        scoped_view = "[Scoped PaperDB view: empty]"
    else:
        view_lines = [
            f"[Scoped PaperDB view: showing {len(selected)}/{len(all_papers)} shared papers relevant to current node]"
        ]
        for p in selected:
            tldr = (p.tldr or (p.abstract or "")[:150]).replace("\n", " ").strip()
            year = f" ({p.year})" if p.year else ""
            browsed = " [browsed]" if p.full_text else ""
            view_lines.append(f"  - [{p.paper_id}] {p.title}{year}{browsed} — {tldr[:180]}")
        scoped_view = "\n".join(view_lines)

    lines = [
        f"[Round {round_idx}] Shared DB papers={len(all_papers)}, browsed={browsed_count}, recent-cutoff>={recent_cutoff}, mode={mode}",
        "Validation targets:",
        f"- subtopics: {CONFIG.min_subtopics}-{CONFIG.max_subtopics}",
        f"- papers per subtopic: >= {thresholds['min_papers']}",
        f"- recent papers per subtopic: >= {thresholds['min_recent']}",
        f"- academic papers per subtopic: >= {thresholds['min_academic']}",
        f"- browsed papers per subtopic: >= {thresholds['min_browsed']}",
        f"- total browses: >= {thresholds['min_total_browses']}",
        f"- max paper reuse per level: <= {CONFIG.max_paper_reuse_per_level}",
        "",
        scoped_view,
    ]
    return "\n".join(lines)


def _coerce_outline_entries(raw_entries: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Normalize model-emitted outline entries without crashing the run.

    Models occasionally emit malformed tool arguments such as a JSON-encoded
    string, a single object, or a wrapper object instead of the requested
    list[object]. Return validation problems so the agent can retry.
    """
    problems: list[str] = []
    value = raw_entries

    if value is None:
        return [], ["entries must be a JSON array of entry objects; got missing/null."]

    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return [], ["entries must be a JSON array of entry objects; got an empty string."]
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return [], [
                "entries must be a JSON array of objects, not a plain string. "
                "Call submit_outline_draft/finalize_outline again with entries=[{title, rationale, expand, expand_reason, expected_child_axes, granularity}, ...]."
            ]

    if isinstance(value, dict):
        nested = value.get("entries")
        if isinstance(nested, list):
            value = nested
        else:
            return [], [
                "entries must be a JSON array of entry objects; got a single object. "
                "Use entries=[{...}, {...}] rather than entries={...}."
            ]

    if not isinstance(value, list):
        return [], [f"entries must be a JSON array of entry objects; got {type(value).__name__}."]

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(value, 1):
        if isinstance(item, str):
            stripped = item.strip()
            if stripped.startswith("{"):
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError:
                    pass
        if not isinstance(item, dict):
            preview = str(item).replace("\n", " ")[:ENTRY_PREVIEW_MAX_CHARS]
            problems.append(
                f"entries[{idx}] must be an object with title/rationale/expand fields; "
                f"got {type(item).__name__}: {preview!r}."
            )
            continue
        normalized_item = dict(item)
        granularity = str(normalized_item.get("granularity") or "").strip()
        if granularity in {"section-ready", "too-narrow"}:
            normalized_item["expand"] = False
            normalized_item["expected_child_axes"] = []
        elif normalized_item.get("expand") is False:
            normalized_item["expected_child_axes"] = []
        entries.append(normalized_item)

    if problems:
        problems.append(
            "Resubmit the tool call with entries as a proper JSON array of objects, not strings or markdown."
        )
    return entries, problems


def _validate_outline_shape(
    entries: list[dict[str, Any]],
    *,
    taxonomy_axis: str = "",
) -> tuple[list[OutlineSubtopic], list[str]]:
    """Cheap, paper-free checks shared by draft and final submissions.

    Validates subtopic count, common-chapter words, duplicate / overlapping
    titles, and title non-emptiness. No reliance on paper_ids.
    """
    problems: list[str] = []
    subtopics: list[OutlineSubtopic] = []

    entries, entry_shape_problems = _coerce_outline_entries(entries)
    problems.extend(entry_shape_problems)

    if not taxonomy_axis.strip():
        problems.append("taxonomy_axis is required and must name a single classification dimension.")

    if len(entries) < CONFIG.min_subtopics or len(entries) > CONFIG.max_subtopics:
        problems.append(
            f"Subtopic count must be between {CONFIG.min_subtopics} and {CONFIG.max_subtopics}; got {len(entries)}."
        )

    normalized_titles: list[str] = []
    for entry in entries:
        title = str(entry.get("title") or "").strip()
        rationale = str(entry.get("rationale") or "").strip()
        expand = entry.get("expand")
        expand_reason = str(entry.get("expand_reason") or "").strip()
        expected_child_axes = _coerce_expected_child_axes(entry.get("expected_child_axes"))
        granularity = str(entry.get("granularity") or "").strip()
        if not title:
            problems.append("Each entry must contain a non-empty title.")
            continue
        if not rationale:
            problems.append(f"Entry '{title}' must include a non-empty rationale.")
        if not isinstance(expand, bool):
            problems.append(f"Entry '{title}' must include boolean field expand.")
            expand = False
        if not expand_reason:
            problems.append(f"Entry '{title}' must include non-empty expand_reason.")
        if granularity not in _ALLOWED_GRANULARITIES:
            problems.append(
                f"Entry '{title}' must set granularity to one of {sorted(_ALLOWED_GRANULARITIES)}."
            )
        if isinstance(expand, bool) and expand and granularity != "broad":
            problems.append(
                f"Entry '{title}' sets expand=true but granularity='{granularity}'. Only broad nodes may expand."
            )
        if isinstance(expand, bool) and not expand and expected_child_axes:
            problems.append(
                f"Entry '{title}' sets expand=false but still provides expected_child_axes; keep it empty when not expanding."
            )
        if isinstance(expand, bool) and expand and not expected_child_axes:
            problems.append(
                f"Entry '{title}' sets expand=true but expected_child_axes is empty."
            )
        if CONFIG.inject_common_sections and _is_common_section_title(title):
            problems.append(
                f"Title '{title}' is a common chapter/resource/challenge section, which is out of scope for this phase."
            )
        norm_title = _normalize_title(title)
        if norm_title in normalized_titles:
            problems.append(f"Duplicate title detected: '{title}'.")
        normalized_titles.append(norm_title)
        subtopics.append(
            OutlineSubtopic(
                title=title,
                rationale=rationale,
                concept_key=_concept_key(title),
                inode_id=f"inode_{uuid.uuid4().hex[:12]}",
                expand=bool(expand),
                expand_reason=expand_reason,
                expected_child_axes=expected_child_axes,
                granularity=granularity or "section-ready",
                papers=[],
            )
        )

    titles = [subtopic.title for subtopic in subtopics]
    for idx, left in enumerate(titles):
        for right in titles[idx + 1 :]:
            overlap = _pairwise_title_overlap(left, right)
            if overlap >= 0.8:
                problems.append(
                    f"Titles '{left}' and '{right}' overlap too much; refine them into independent categories."
                )

    return subtopics, problems


def _validate_outline_final(
    entries: list[dict[str, Any]],
    db: PaperDB,
    *,
    taxonomy_axis: str = "",
    strict_evidence: bool = True,
) -> tuple[list[OutlineSubtopic], list[str]]:
    """Final-round validation: shape checks plus level-wide evidence floor.

    Per-entry paper sufficiency is no longer enforced (entries no longer
    carry paper_ids). Instead we require the level's PaperDB to meet a
    minimum size and browsed-count so that downstream post-processing has
    enough material to bind citations to titles.
    """
    subtopics, problems = _validate_outline_shape(entries, taxonomy_axis=taxonomy_axis)
    thresholds = _evidence_thresholds(strict_evidence=strict_evidence)

    total_browses = sum(1 for paper in db.all() if paper.full_text)
    if total_browses < thresholds["min_total_browses"]:
        problems.append(
            f"Only {total_browses} papers were browsed; need at least {thresholds['min_total_browses']} "
            "before finalizing this level."
        )

    if strict_evidence:
        min_db = max(
            CONFIG.min_subtopics * max(1, CONFIG.non_leaf_min_papers_per_subtopic),
            len(entries) * 2,
        )
        if len(db) < min_db:
            problems.append(
                f"PaperDB has only {len(db)} papers; need at least {min_db} for post-processing "
                f"to bind citations to {len(entries)} titles."
            )

    return subtopics, problems


def _paper_to_search_dict(p: Paper) -> dict[str, Any]:
    return {
        "paper_id": p.paper_id,
        "title": p.title,
        "arxiv_id": p.arxiv_id,
        "url": p.url,
        "year": p.year,
        "authors": p.authors,
        "tldr": p.tldr,
        "abstract": p.abstract,
        "source": p.source or ("arxiv" if p.arxiv_id else "web"),
    }


def _offline_paper_db_only() -> bool:
    return os.getenv("SURVEY_OFFLINE_PAPER_DB_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


async def _exec_tool_call(
    tc: Any,
    db: PaperDB,
    topic: str,
    *,
    strict_evidence: bool = True,
    pending_critique: bool = False,
    has_critiqued_latest_draft: bool = False,
    latest_draft_entries: list[dict[str, Any]] | None = None,
    latest_draft_axis: str = "",
    latest_draft_coverage: str = "",
    latest_candidate_axes: list[dict[str, str]] | None = None,
    db_lock: asyncio.Lock | None = None,
) -> tuple[
    str,
    str,
    str,
    list[dict[str, Any]],
    tuple[str, str] | None,
    dict[str, Any] | None,
]:
    """Execute one tool call.

    Returns (tool_call_id, name, result_str, raw_search_results, browse_update,
    outline_event). ``outline_event`` is:
      - {"kind": "draft_accepted", "subtopics": [...], "taxonomy_axis": str,
         "coverage_note": str, "entries": [...]}
      - {"kind": "critique", "verdict": "ready_to_finalize" | "needs_revision",
         "payload": {...}}
      - {"kind": "finalize_accepted", "subtopics": [...], "taxonomy_axis": str,
         "coverage_note": str, "entries": [...]}
      - None for non-outline tools or rejected submissions.
    """
    name = tc.function.name
    parsed_args = parse_tool_args(tc.function.arguments)
    raw_results: list[dict[str, Any]] = []
    browse_update: tuple[str, str] | None = None
    outline_event: dict[str, Any] | None = None
    result_str = ""

    if not isinstance(parsed_args, dict):
        return (
            tc.id,
            name,
            f"[{name} rejected] Tool arguments must be a JSON object; "
            f"got {type(parsed_args).__name__}. Resubmit with an object matching the schema.",
            raw_results,
            browse_update,
            outline_event,
        )
    args = parsed_args

    if name == "deepxiv_search":
        query = str(args.get("query") or "").strip()
        if not query:
            return tc.id, name, "Query must be non-empty.", raw_results, browse_update, outline_event
        num = int(args.get("num") or CONFIG.deepxiv_top_k)
        if _offline_paper_db_only() and len(db) > 0:
            local_hits = db.search(query, top_k=num)
            raw_results = [_paper_to_search_dict(p) for p in local_hits]
            result_str = "[shared PaperDB search]\n" + format_search_results_brief(
                raw_results, flag_survey_like=True
            )
            return tc.id, name, result_str, raw_results, browse_update, outline_event
        if not CONFIG.enable_deepxiv_search:
            return (
                tc.id,
                name,
                "deepxiv_search is temporarily unavailable in web-only mode. Use web_search instead.",
                raw_results,
                browse_update,
                outline_event,
            )
        source = str(args.get("source") or "arxiv")
        try:
            raw_results = await asyncio.to_thread(search_tools.deepxiv_search_raw, query, num, source)
            if not raw_results and len(db) > 0:
                raw_results = [_paper_to_search_dict(p) for p in db.search(query, top_k=num)]
            result_str = format_search_results_brief(raw_results, flag_survey_like=True)
        except Exception as exc:
            if len(db) > 0:
                raw_results = [_paper_to_search_dict(p) for p in db.search(query, top_k=num)]
                result_str = "[shared PaperDB fallback]\n" + format_search_results_brief(
                    raw_results, flag_survey_like=True
                )
            else:
                raw_results = []
                result_str = f"deepxiv_search failed: {exc}"

    elif name == "web_search":
        query = str(args.get("query") or "").strip()
        if not query:
            return tc.id, name, "Query must be non-empty.", raw_results, browse_update, outline_event
        top_k = int(args.get("top_k") or CONFIG.web_top_k)
        if _offline_paper_db_only() and len(db) > 0:
            local_hits = db.search(query, top_k=top_k)
            raw_results = [_paper_to_search_dict(p) for p in local_hits]
            result_str = "[shared PaperDB search]\n" + format_search_results_brief(
                raw_results, flag_survey_like=True
            )
        else:
            try:
                raw_results = await asyncio.to_thread(search_tools.web_search_raw, query, top_k)
                if not raw_results and len(db) > 0:
                    raw_results = [_paper_to_search_dict(p) for p in db.search(query, top_k=top_k)]
                result_str = format_search_results_brief(raw_results, flag_survey_like=True)
            except Exception as exc:
                if len(db) > 0:
                    raw_results = [_paper_to_search_dict(p) for p in db.search(query, top_k=top_k)]
                    result_str = "[shared PaperDB fallback]\n" + format_search_results_brief(
                        raw_results, flag_survey_like=True
                    )
                else:
                    raw_results = []
                    result_str = f"web_search failed: {exc}"

    elif name == "browse":
        target = str(args.get("target") or "").strip()
        focus = str(args.get("query") or "").strip() or topic
        target_paper = find_paper_by_target(db, target)
        if target_paper is not None:
            if target_paper.full_text:
                # Reuse validated evidence already cached in shared PaperDB!
                result_str = (
                    f"[browse cached from shared memory: {target_paper.paper_id}]\n"
                    + browse_excerpt(target_paper.full_text, focus)
                )
            elif _offline_paper_db_only():
                fallback_body = "\n".join(
                    part
                    for part in (
                        f"Title: {target_paper.title} ({target_paper.year})",
                        f"TLDR: {target_paper.tldr}" if target_paper.tldr else "",
                        f"Abstract: {target_paper.abstract}" if target_paper.abstract else "",
                    )
                    if part
                ).strip()
                result_str = (
                    f"[browse from local PaperDB record: {target_paper.paper_id}]\n"
                    + (fallback_body or "Metadata record verified.")[:BROWSE_RESULT_MAX_CHARS]
                )
                browse_update = (target_paper.paper_id, fallback_body or target_paper.title)
            else:
                browse_target = normalize_browse_target(target_paper, target)
                try:
                    content = await asyncio.to_thread(search_tools.browse, browse_target, focus)
                except Exception as exc:
                    fallback_body = "\n".join(
                        part
                        for part in (
                            f"Title: {target_paper.title} ({target_paper.year})",
                            f"TLDR: {target_paper.tldr}" if target_paper.tldr else "",
                            f"Abstract: {target_paper.abstract}" if target_paper.abstract else "",
                        )
                        if part
                    ).strip()
                    if fallback_body:
                        result_str = (
                            f"[browse fallback from local PaperDB: {target_paper.paper_id}]\n"
                            + fallback_body[:BROWSE_RESULT_MAX_CHARS]
                        )
                        browse_update = (target_paper.paper_id, fallback_body)
                    else:
                        content = ""
                        result_str = f"browse failed: {exc}"
                else:
                    result_str = browse_excerpt(content, focus) or "Content not available."
                    browse_update = (target_paper.paper_id, content or "")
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
                    if db_lock is not None:
                        async with db_lock:
                            existing = db.get(direct_paper.paper_id)
                            if existing is None:
                                db.add(direct_paper)
                            else:
                                db.update_full_text(existing.paper_id, content)
                    else:
                        existing = db.get(direct_paper.paper_id)
                        if existing is None:
                            db.add(direct_paper)
                        else:
                            db.update_full_text(existing.paper_id, content)
                    browse_update = (direct_paper.paper_id, content)
                    result_str = (
                        f"[browse] Direct target accepted as {direct_paper.paper_id}.\n"
                        + browse_excerpt(content, focus)
                    )
                else:
                    result_str = browse_excerpt(content, focus)
            elif not result_str:
                result_str = (
                    "Browse returned no content for target '" + target + "'. "
                    "Use a valid http(s) URL, arxiv id, or paper_id."
                )

    elif name == "submit_outline_draft":
        if pending_critique:
            result_str = (
                "[submit_outline_draft rejected] You owe a self_critique on the previous draft "
                "before submitting a new one. Call self_critique first, then revise."
            )
        else:
            entries = args.get("entries")
            taxonomy_axis = str(args.get("taxonomy_axis") or "").strip()
            coverage_note = str(args.get("coverage_note") or "").strip()
            candidate_axes, axis_problems = _validate_axis_comparison(args.get("candidate_axes"), taxonomy_axis)
            normalized_entries, entry_shape_problems = _coerce_outline_entries(entries)
            if entry_shape_problems:
                subtopics, problems = [], entry_shape_problems
            else:
                subtopics, problems = _validate_outline_shape(normalized_entries, taxonomy_axis=taxonomy_axis)
            problems.extend(axis_problems)
            if problems:
                result_str = "[submit_outline_draft rejected]\n" + "\n".join(f"- {item}" for item in problems)
            else:
                outline_event = {
                    "kind": "draft_accepted",
                    "subtopics": subtopics,
                    "taxonomy_axis": taxonomy_axis,
                    "coverage_note": coverage_note,
                    "entries": normalized_entries,
                    "candidate_axes": candidate_axes,
                }
                titles_preview = ", ".join(s.title for s in subtopics)
                disable_sc = os.getenv("SURVEY_DISABLE_SELF_CRITIQUE", "0").strip().lower() in {"1", "true", "yes", "on"}
                if disable_sc:
                    result_str = (
                        "[submit_outline_draft accepted] Draft passed shape checks. "
                        "Self-critique gate is disabled for ablation; call finalize_outline({}) to lock this draft. "
                        f"Draft titles: {titles_preview}. axis: {taxonomy_axis or '(unset)'}."
                    )
                else:
                    result_str = (
                        "[submit_outline_draft accepted] Draft passed shape checks. "
                        "You MUST now call self_critique on this draft before any other action. "
                        f"Draft titles: {titles_preview}. axis: {taxonomy_axis or '(unset)'}."
                    )

    elif name == "self_critique":
        verdict = str(args.get("verdict") or "").strip()
        if verdict not in {"ready_to_finalize", "needs_revision"}:
            result_str = (
                "[self_critique rejected] verdict must be 'ready_to_finalize' or 'needs_revision'."
            )
        else:
            outline_event = {"kind": "critique", "verdict": verdict, "payload": args}
            if verdict == "ready_to_finalize":
                if CONFIG.auto_finalize_on_ready_critique and latest_draft_entries:
                    auto_subs, auto_problems = _validate_outline_final(
                        latest_draft_entries,
                        db,
                        taxonomy_axis=latest_draft_axis,
                        strict_evidence=strict_evidence,
                    )
                    if not auto_problems:
                        outline_event = {
                            "kind": "critique_and_auto_finalize",
                            "verdict": verdict,
                            "payload": args,
                            "subtopics": auto_subs,
                            "taxonomy_axis": latest_draft_axis,
                            "coverage_note": latest_draft_coverage,
                            "entries": list(latest_draft_entries),
                            "candidate_axes": list(latest_candidate_axes or []),
                        }
                        result_str = (
                            "[self_critique recorded] verdict=ready_to_finalize. "
                            "Draft meets all final shape and evidence requirements; auto-locked for this level."
                        )
                    else:
                        result_str = (
                            "[self_critique recorded] verdict=ready_to_finalize, "
                            "but final evidence floors are not yet met:\n"
                            + "\n".join(f"- {p}" for p in auto_problems)
                            + "\nSatisfy these evidence requirements (e.g., browse/search), then submit or call finalize_outline."
                        )
                else:
                    result_str = (
                        "[self_critique recorded] verdict=ready_to_finalize. "
                        "You may now call finalize_outline({}) without re-emitting entries."
                    )
            else:
                result_str = (
                    "[self_critique recorded] verdict=needs_revision. "
                    "Search / browse / revise then submit a new submit_outline_draft."
                )

    elif name == "finalize_outline":
        if not has_critiqued_latest_draft:
            result_str = (
                "[finalize_outline rejected] You must submit a draft AND emit a self_critique "
                "on that draft before finalizing. Run submit_outline_draft -> self_critique first."
            )
        else:
            raw_entries = args.get("entries")
            use_latest = raw_entries is None or (isinstance(raw_entries, list) and len(raw_entries) == 0)
            entries = list(latest_draft_entries or []) if use_latest else raw_entries
            taxonomy_axis = str(args.get("taxonomy_axis") or latest_draft_axis or "").strip()
            coverage_note = str(args.get("coverage_note") or latest_draft_coverage or "").strip()
            candidate_axes = (
                _coerce_candidate_axes(args.get("candidate_axes"))
                or list(latest_candidate_axes or [])
            )
            normalized_entries, entry_shape_problems = _coerce_outline_entries(entries)
            if entry_shape_problems:
                subtopics, problems = [], entry_shape_problems
            else:
                subtopics, problems = _validate_outline_final(
                    normalized_entries,
                    db,
                    taxonomy_axis=taxonomy_axis,
                    strict_evidence=strict_evidence,
                )
            if problems:
                result_str = "[finalize_outline rejected]\n" + "\n".join(f"- {item}" for item in problems)
            else:
                outline_event = {
                    "kind": "finalize_accepted",
                    "subtopics": subtopics,
                    "taxonomy_axis": taxonomy_axis,
                    "coverage_note": coverage_note,
                    "entries": normalized_entries,
                    "candidate_axes": candidate_axes,
                }
                result_str = "[finalize_outline accepted] Taxonomy locked for this level."

    else:
        result_str = f"Unknown tool: {name}"

    return tc.id, name, result_str, raw_results, browse_update, outline_event


def _write_trace(
    out_dir: Path,
    topic: str,
    level: int,
    path: list[str],
    history: list[dict[str, Any]],
    result: dict[str, Any],
    model: str,
    elapsed: float,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / f"outline-trace-l{level}-{_slugify(topic)}-{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
    payload = {
        "topic": topic,
        "level": level,
        "path": list(path),
        "model": model,
        "elapsed_sec": elapsed,
        "history": history,
        "result": result,
    }
    trace_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return trace_path


_MEMORY_FALLBACK_TITLES = [
    ("Parametric and In-Context Memory", ["parametric", "context", "in-context", "prompt", "working"]),
    ("Retrieval-Augmented Long-Term Memory", ["retrieval", "retrieve", "rag", "vector", "long-term"]),
    ("Episodic Experience Memory", ["episodic", "experience", "trajectory", "episode", "reflection"]),
    ("Semantic Knowledge Memory", ["semantic", "knowledge", "fact", "entity", "knowledge graph"]),
    ("Reflective and Self-Improving Memory", ["reflect", "reflection", "self-improving", "learning", "feedback"]),
    ("Shared Multi-Agent Memory", ["multi-agent", "shared", "collaborative", "collective", "communication"]),
]


def _paper_score_for_title(paper: Paper, title: str, keywords: list[str]) -> int:
    haystack = " ".join(
        part for part in (paper.title, paper.tldr, paper.abstract) if part
    ).lower()
    title_terms = _title_tokens(title)
    score = sum(2 for term in title_terms if term in haystack)
    score += sum(3 for kw in keywords if kw.lower() in haystack)
    if paper.source != "web":
        score += 1
    if paper.full_text:
        score += 1
    return score


def _select_papers_for_title(
    title: str,
    db: PaperDB,
    *,
    keywords: Optional[list[str]] = None,
    preferred_ids: Optional[list[str]] = None,
    max_papers: int = 4,
) -> list[Paper]:
    papers: list[Paper] = []
    seen: set[str] = set()
    for pid in preferred_ids or []:
        paper = db.get(pid)
        if paper is None or paper.paper_id in seen:
            continue
        if _is_survey_like_paper(paper):
            continue
        papers.append(paper)
        seen.add(paper.paper_id)
    ranked = sorted(
        db.all(),
        key=lambda paper: _paper_score_for_title(paper, title, keywords or []),
        reverse=True,
    )
    for paper in ranked:
        if len(papers) >= max_papers:
            break
        if paper.paper_id in seen:
            continue
        if _is_survey_like_paper(paper):
            continue
        if _paper_score_for_title(paper, title, keywords or []) <= 0 and papers:
            continue
        papers.append(paper)
        seen.add(paper.paper_id)
    return papers[:max_papers]


def _coerce_subtopics_from_entries(
    entries: list[dict[str, Any]],
    db: PaperDB,
) -> list[OutlineSubtopic]:
    subtopics: list[OutlineSubtopic] = []
    seen_titles: set[str] = set()
    for entry in entries:
        title = str(entry.get("title") or "").strip()
        if not title or (CONFIG.inject_common_sections and _is_common_section_title(title)):
            continue
        norm_title = _normalize_title(title)
        if norm_title in seen_titles:
            continue
        seen_titles.add(norm_title)
        paper_ids = [str(pid).strip() for pid in entry.get("paper_ids") or [] if str(pid).strip()]
        papers = _select_papers_for_title(title, db, preferred_ids=paper_ids)
        subtopics.append(
            OutlineSubtopic(
                title=title,
                rationale=str(entry.get("rationale") or "").strip()
                or "Recovered from the agent's last submitted taxonomy draft.",
                concept_key=_concept_key(title),
                inode_id=f"inode_{uuid.uuid4().hex[:12]}",
                expand=bool(entry.get("expand", False)),
                expand_reason=str(entry.get("expand_reason") or "").strip()
                or "Recovered from the agent's last submitted taxonomy draft.",
                expected_child_axes=_coerce_expected_child_axes(entry.get("expected_child_axes")),
                granularity=str(entry.get("granularity") or "section-ready").strip() or "section-ready",
                papers=[_paper_to_ref(paper) for paper in papers],
            )
        )
    return subtopics


def _fallback_outline_from_db(
    topic: str,
    db: PaperDB,
    *,
    last_entries: Optional[list[dict[str, Any]]] = None,
    nested: bool = False,
) -> list[OutlineSubtopic]:
    recovered = _coerce_subtopics_from_entries(last_entries or [], db)
    if len(recovered) >= CONFIG.min_subtopics:
        return recovered[: CONFIG.max_subtopics]

    topic_norm = _normalize_title(topic)
    output_language = resolve_output_language("auto", topic)
    if "memory" in topic_norm and not nested:
        candidates = _MEMORY_FALLBACK_TITLES
    elif output_language == "zh":
        root_candidates = [
            ("核心方法体系", ["method", "algorithm", "model", "approach"]),
            ("系统架构设计", ["architecture", "system", "framework", "agent"]),
            ("学习与自适应机制", ["learning", "adaptation", "feedback", "training"]),
            ("面向任务的应用", ["task", "application", "benchmark", "domain"]),
        ]
        candidates = (
            [
                (
                    f"{topic}的理论基础与问题边界",
                    ["foundation", "definition", "scope", "theory"],
                ),
                (
                    f"{topic}的方法分类与实现机制",
                    ["method", "algorithm", "model", "mechanism"],
                ),
                (
                    f"{topic}的证据评估与横向比较",
                    ["evaluation", "benchmark", "comparison", "evidence"],
                ),
                (
                    f"{topic}的局限约束与实践路径",
                    ["limitation", "constraint", "deployment", "practice"],
                ),
            ]
            if nested
            else root_candidates
        )
    else:
        root_candidates = [
            ("Core Method Families", ["method", "algorithm", "model", "approach"]),
            ("System Architectures", ["architecture", "system", "framework", "agent"]),
            ("Learning and Adaptation Mechanisms", ["learning", "adaptation", "feedback", "training"]),
            ("Task-Oriented Applications", ["task", "application", "benchmark", "domain"]),
        ]
        candidates = (
            [
                (
                    f"Foundations and Problem Boundaries of {topic}",
                    ["foundation", "definition", "scope", "theory"],
                ),
                (
                    f"Method Families and Mechanisms of {topic}",
                    ["method", "algorithm", "model", "mechanism"],
                ),
                (
                    f"Evidence and Comparative Evaluation of {topic}",
                    ["evaluation", "benchmark", "comparison", "evidence"],
                ),
                (
                    f"Constraints and Practice Pathways for {topic}",
                    ["limitation", "constraint", "deployment", "practice"],
                ),
            ]
            if nested
            else root_candidates
        )

    existing = {_normalize_title(subtopic.title) for subtopic in recovered}
    for title, keywords in candidates:
        if len(recovered) >= CONFIG.max_subtopics:
            break
        if _normalize_title(title) in existing:
            continue
        papers = _select_papers_for_title(title, db, keywords=keywords)
        fallback_rationale = (
            "根据已积累的检索结果生成的后备分类节点；后续章节写作应进一步补充并核验论文证据。"
            if output_language == "zh"
            else (
                "Fallback taxonomy node synthesized from accumulated search results; "
                "leaf recursion should densify and verify the paper evidence."
            )
        )
        fallback_expand_reason = (
            "代理未能为该分支完成通过校验的递归决策，因此后备节点默认不再展开。"
            if output_language == "zh"
            else (
                "Fallback node defaults to no further expansion because the agent did not "
                "finish a validated recursion decision for this branch."
            )
        )
        recovered.append(
            OutlineSubtopic(
                title=title,
                rationale=fallback_rationale,
                concept_key=_concept_key(title),
                inode_id=f"inode_{uuid.uuid4().hex[:12]}",
                expand=False,
                expand_reason=fallback_expand_reason,
                expected_child_axes=[],
                granularity="section-ready",
                layout_status="fallback",
                papers=[_paper_to_ref(paper) for paper in papers],
            )
        )
    return recovered[: CONFIG.max_subtopics]


def _bind_papers_to_subtopics(
    subtopics: list[OutlineSubtopic],
    db: PaperDB,
) -> list[OutlineSubtopic]:
    """Bind local search evidence to finalized subtopics for downstream drafting."""
    normalized: list[OutlineSubtopic] = []
    for sub in subtopics:
        query = " ".join(part for part in (sub.title, sub.rationale) if part).strip()
        paper_limit = max(1, CONFIG.min_papers_per_subtopic)
        hits = db.search(query or sub.title, paper_limit)
        if not hits:
            hits = db.all()[:paper_limit]
        papers = [_paper_to_ref(paper) for paper in hits]
        normalized.append(
            OutlineSubtopic(
                title=sub.title,
                rationale=sub.rationale,
                concept_key=sub.concept_key,
                inode_id=sub.inode_id,
                layout_status=sub.layout_status,
                is_reference=sub.is_reference,
                reference_inode=sub.reference_inode,
                reference_path=list(sub.reference_path),
                expand=sub.expand,
                expand_reason=sub.expand_reason,
                expected_child_axes=list(sub.expected_child_axes),
                granularity=sub.granularity,
                recursion_action=sub.recursion_action,
                recursion_trigger=sub.recursion_trigger,
                recursion_reason=sub.recursion_reason,
                papers=papers,
                child=sub.child,
            )
        )
    return normalized


_EVIDENCE_STOPWORDS = frozenset({
    "and", "or", "the", "of", "in", "for", "on", "to", "with", "from", "by",
    "as", "an", "a", "its", "their", "based", "using", "via", "into", "over",
    "between", "versus", "vs", "trials", "studies", "study", "methods",
    "method", "models", "model", "systems", "system", "approaches", "approach",
    "analysis", "control", "design", "evaluation", "overview", "foundations",
    "scope", "challenges", "future", "directions", "applications", "techniques",
    "framework", "frameworks", "strategies", "strategy", "within", "against",
    "other", "new", "high", "large", "multi", "end",
})


def _extract_evidence_terms(text: str) -> list[str]:
    """Extract distinctive ASCII words and CJK bigrams for evidence-density checks."""
    raw = text or ""
    ascii_terms = [
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", raw.lower())
        if tok not in _EVIDENCE_STOPWORDS
    ]
    cjk_terms = [
        run[i : i + 2]
        for run in re.findall(r"[\u4e00-\u9fff]{2,}", raw)
        for i in range(len(run) - 1)
    ]
    return list(dict.fromkeys(ascii_terms + cjk_terms))


def _evidence_term_matches(term: str, blob: str) -> bool:
    if not term:
        return False
    if term in blob:
        return True
    if term.isascii():
        if len(term) >= 6 and term[:5] in blob:
            return True
        if len(term) >= 4 and term.endswith("s") and term[:-1] in blob:
            return True
    return False


def _required_evidence_to_expand(child_level: int) -> int:
    base = int(getattr(CONFIG, "min_evidence_papers_to_expand", 0) or 0)
    if base <= 0:
        return 0
    if child_level >= 3:
        deep = int(getattr(CONFIG, "min_evidence_papers_to_expand_deep", base) or base)
        return max(base, deep)
    return base


def _should_apply_evidence_density_guard(
    shared_db: Optional[PaperDB],
    *,
    child_level: int,
) -> bool:
    if shared_db is None or len(shared_db) == 0:
        return False
    if _required_evidence_to_expand(child_level) <= 0:
        return False
    offline_only = (
        str(os.getenv("SURVEY_OFFLINE_PAPER_DB_ONLY", "0")).strip().lower()
        in {"1", "true", "yes", "on"}
    )
    min_db = max(1, int(getattr(CONFIG, "evidence_density_guard_min_db_size", 20) or 20))
    return offline_only or child_level >= 3 or len(shared_db) >= min_db


def _count_subtopic_evidence_papers(
    subtopic: OutlineSubtopic,
    db: Optional[PaperDB],
    *,
    root_topic: str = "",
) -> Optional[int]:
    """Count distinct in-domain papers in ``db`` that directly support ``subtopic``.

    Requires matching both the root-topic domain anchor (when present) and at
    least ``min(2, len(title_terms))`` distinctive terms from ``subtopic.title``
    so generic rationale words or off-domain analogies cannot inflate density.
    """
    if db is None or len(db) == 0:
        return None
    root_terms = _extract_evidence_terms(root_topic)
    title_terms = _extract_evidence_terms(subtopic.title)
    rationale_terms = [
        t for t in _extract_evidence_terms(subtopic.rationale) if t not in set(title_terms)
    ]
    query = " ".join(part for part in (subtopic.title, subtopic.rationale) if part).strip()
    top_k = max(120, _required_evidence_to_expand(3) * 8)
    hits = db.search(query or subtopic.title, top_k)
    candidates: list[Paper] = list(hits)
    seen_ids = {p.paper_id for p in candidates if p.paper_id}
    for ref in subtopic.papers:
        if ref.paper_id and ref.paper_id not in seen_ids:
            found = db.get(ref.paper_id)
            if found is not None:
                candidates.append(found)
                seen_ids.add(found.paper_id)

    strong = 0
    for paper in candidates:
        blob = f"{paper.title} {paper.tldr} {paper.abstract}".lower()
        root_ok = (not root_terms) or any(
            _evidence_term_matches(term, blob) for term in root_terms
        )
        if not root_ok:
            continue
        if title_terms:
            title_hits = sum(
                1 for term in title_terms if _evidence_term_matches(term, blob)
            )
            if title_hits >= min(2, len(title_terms)):
                strong += 1
        elif rationale_terms:
            rat_hits = sum(
                1 for term in rationale_terms if _evidence_term_matches(term, blob)
            )
            if rat_hits >= min(2, len(rationale_terms)):
                strong += 1
        else:
            strong += 1
    return strong


def _decide_recurse_subtopic(
    subtopic: OutlineSubtopic,
    *,
    child_level: int,
    min_depth: int,
    max_depth: int,
    evidence_count: Optional[int] = None,
    min_evidence_papers: Optional[int] = None,
) -> dict[str, Any]:
    if child_level > max_depth:
        return {
            "recurse": False,
            "action": "stop",
            "trigger": "max_depth_reached",
            "reason": (
                f"Stopped because child_level={child_level} exceeds max_depth={max_depth}; "
                "the global recursion cap forbids deeper expansion."
            ),
        }
    if child_level <= min_depth:
        return {
            "recurse": True,
            "action": "recurse",
            "trigger": "min_depth_forced",
            "reason": (
                f"Recursed because child_level={child_level} is still within enforced "
                f"min_depth={min_depth}; this branch is pushed downward even if the agent "
                "would otherwise stop."
            ),
        }
    if subtopic.expand and subtopic.granularity == "broad":
        if (
            evidence_count is not None
            and min_evidence_papers is not None
            and min_evidence_papers > 0
            and evidence_count < min_evidence_papers
        ):
            return {
                "recurse": False,
                "action": "stop",
                "trigger": "agent_stop_sparse_evidence",
                "reason": (
                    "Stopped because in-domain supporting evidence in PaperDB is too sparse "
                    f"for recursive expansion ({evidence_count} < {min_evidence_papers} papers "
                    f"at child_level={child_level}); keeping as a consolidated terminal leaf "
                    "avoids over-fragmentation and off-topic analogies."
                ),
            }
        axes = ", ".join(subtopic.expected_child_axes) or "unspecified child axes"
        return {
            "recurse": True,
            "action": "recurse",
            "trigger": "agent_expand_broad",
            "reason": (
                "Recursed because the agent marked this node as expand=true with "
                f"granularity='broad'. Expected child axes: {axes}. "
                f"Agent rationale: {subtopic.expand_reason or 'no expand_reason provided.'}"
            ),
        }
    if not subtopic.expand:
        return {
            "recurse": False,
            "action": "stop",
            "trigger": "agent_stop_expand_false",
            "reason": (
                "Stopped because the agent explicitly set expand=false. "
                f"Agent rationale: {subtopic.expand_reason or 'no expand_reason provided.'}"
            ),
        }
    return {
        "recurse": False,
        "action": "stop",
        "trigger": "agent_stop_not_broad",
        "reason": (
            "Stopped because the node is not broad enough for further recursion "
            f"(granularity='{subtopic.granularity}'). Agent rationale: "
            f"{subtopic.expand_reason or 'no expand_reason provided.'}"
        ),
    }


def _collect_recursion_review(node: OutlineNode) -> list[dict[str, Any]]:
    review: list[dict[str, Any]] = []
    for subtopic in node.subtopics:
        review.append(
            {
                "path": list(node.path) + [subtopic.title],
                "title": subtopic.title,
                "granularity": subtopic.granularity,
                "expand": subtopic.expand,
                "layout_status": subtopic.layout_status,
                "recursion_action": subtopic.recursion_action,
                "recursion_trigger": subtopic.recursion_trigger,
                "recursion_reason": subtopic.recursion_reason,
            }
        )
        if subtopic.child is not None:
            review.extend(_collect_recursion_review(subtopic.child))
    return review


def _collect_node_concepts(node: OutlineNode) -> dict[str, dict[str, Any]]:
    concepts: dict[str, dict[str, Any]] = {}
    for subtopic in node.subtopics:
        path = list(node.path) + [subtopic.title]
        concepts[subtopic.concept_key] = {
            "concept_key": subtopic.concept_key,
            "inode_id": subtopic.inode_id,
            "owner_path": path,
            "title": subtopic.title,
            "is_reference": subtopic.is_reference,
            "reference_inode": subtopic.reference_inode,
        }
        if subtopic.child is not None:
            concepts.update(subtopic.child.concept_table)
    return concepts


@dataclass
class _TreeBudgetLedger:
    """Atomic global leaf & planning-call budgeter (Paper Eq. 2-3, Algorithm 1)."""

    max_total_leaves: int = 30
    max_planning_calls: int = 10
    reserved_leaves: int = 0
    planning_calls: int = 0

    def try_reserve(self, delta_leaves: int) -> bool:
        delta = max(0, int(delta_leaves))
        if self.max_planning_calls > 0 and self.planning_calls + 1 > self.max_planning_calls:
            return False
        if self.max_total_leaves > 0 and self.reserved_leaves + delta > self.max_total_leaves:
            return False
        self.planning_calls += 1
        self.reserved_leaves += delta
        return True

    def reconcile(self, reserved_delta: int, actual_delta: int) -> None:
        self.reserved_leaves = max(
            0,
            self.reserved_leaves - max(0, int(reserved_delta)) + max(0, int(actual_delta)),
        )

    def release(self, reserved_delta: int) -> None:
        self.reserved_leaves = max(0, self.reserved_leaves - max(0, int(reserved_delta)))


async def _repair_moved_nodes_after_resolution(
    node: OutlineNode,
    *,
    root_topic: str,
    current_topic_background: str,
    min_target_depth: int,
    target_depth: int,
    out_dir: Optional[Path],
    shared_db: Optional[PaperDB] = None,
    db_lock: Optional[asyncio.Lock] = None,
    budget_ledger: Optional[_TreeBudgetLedger] = None,
) -> None:
    expanded_once: set[str] = set()
    est_delta = max(1, CONFIG.min_subtopics - 1)

    async def _walk(current_node: OutlineNode) -> None:
        for subtopic in current_node.subtopics:
            if subtopic.is_reference:
                continue
            child_path = list(current_node.path) + [subtopic.title]
            if (
                subtopic.layout_status == "needs_expansion"
                and subtopic.child is None
                and len(child_path) <= target_depth
                and subtopic.inode_id not in expanded_once
            ):
                child_lvl = len(child_path)
                if _should_apply_evidence_density_guard(shared_db, child_level=child_lvl):
                    req_ev = _required_evidence_to_expand(child_lvl)
                    ev_cnt = _count_subtopic_evidence_papers(
                        subtopic, shared_db, root_topic=root_topic
                    )
                    if ev_cnt is not None and req_ev > 0 and ev_cnt < req_ev:
                        subtopic.layout_status = "moved"
                        subtopic.recursion_action = "stop"
                        subtopic.recursion_trigger = "agent_stop_sparse_evidence"
                        subtopic.recursion_reason = (
                            "Skipped post-move re-expansion because in-domain supporting "
                            f"evidence is too sparse ({ev_cnt} < {req_ev} papers at depth={child_lvl})."
                        )
                        continue
                if budget_ledger is not None and not budget_ledger.try_reserve(est_delta):
                    subtopic.layout_status = "moved"
                    subtopic.recursion_action = "stop"
                    subtopic.recursion_trigger = "global_leaf_budget_cap"
                    subtopic.recursion_reason = (
                        f"Skipped post-move re-expansion under global budget "
                        f"(B_leaf={budget_ledger.max_total_leaves}, B_plan={budget_ledger.max_planning_calls})."
                    )
                    continue
                expanded_once.add(subtopic.inode_id)
                child_parent_context = (
                    f"Root topic: {root_topic}\n"
                    f"Ancestor path: {' > '.join(current_node.path)}\n"
                    f"Current level topic: {current_node.topic or current_topic_background}\n"
                    f"Parent topic: {subtopic.title}\n"
                    f"Parent topic explanation: {subtopic.rationale}"
                )
                try:
                    child_node = await build_outline_tree(
                        subtopic.title,
                        min_depth=min_target_depth,
                        max_depth=target_depth,
                        out_dir=out_dir,
                        parent_context=child_parent_context,
                        path=child_path,
                        shared_db=shared_db,
                        db_lock=db_lock,
                        budget_ledger=budget_ledger,
                        _is_root_call=False,
                    )
                    if child_node.subtopics:
                        subtopic.child = child_node
                        if budget_ledger is not None:
                            budget_ledger.reconcile(est_delta, max(0, len(child_node.subtopics) - 1))
                    else:
                        if budget_ledger is not None:
                            budget_ledger.release(est_delta)
                except Exception as exc:
                    if budget_ledger is not None:
                        budget_ledger.release(est_delta)
                    print(f"[OutlineTree] post-move re-expansion rollback for '{subtopic.title}': {exc}")
                subtopic.layout_status = "moved"
                if subtopic.child is not None:
                    node.edit_script.append(
                        {
                            "op": "post_move_expand",
                            "node_inode": subtopic.inode_id,
                            "title": subtopic.title,
                            "parent_path": list(current_node.path),
                            "expanded_children_count": len(subtopic.child.subtopics),
                            "preserve_subtree": True,
                            "reason": (
                                f"Expanded moved broad node '{subtopic.title}' once at updated depth={len(child_path)}."
                            ),
                        }
                    )
            if subtopic.child is not None:
                await _walk(subtopic.child)

    await _walk(node)


def _merge_paper_refs(primary: OutlineSubtopic, secondary: OutlineSubtopic) -> int:
    """Merge paper provenance from secondary into primary without duplicates."""
    existing_ids = {p.paper_id for p in primary.papers if p.paper_id}
    added = 0
    for paper in secondary.papers:
        if paper.paper_id and paper.paper_id not in existing_ids:
            primary.papers.append(paper)
            existing_ids.add(paper.paper_id)
            added += 1
    return added


def _subtopic_richness(subtopic: OutlineSubtopic) -> tuple[int, int, int]:
    return (
        len(subtopic.child.subtopics) if subtopic.child is not None else 0,
        len(subtopic.expected_child_axes),
        len(subtopic.rationale or ""),
    )


def _make_reference(
    subtopic: OutlineSubtopic,
    *,
    owner: OutlineSubtopic,
    owner_path: list[str],
    trigger: str,
    reason: str,
) -> None:
    subtopic.is_reference = True
    subtopic.reference_inode = owner.inode_id
    subtopic.reference_path = list(owner_path)
    subtopic.expand = False
    subtopic.expected_child_axes = []
    subtopic.granularity = "section-ready"
    subtopic.layout_status = "reference"
    subtopic.recursion_action = "stop"
    subtopic.recursion_trigger = trigger
    subtopic.recursion_reason = reason
    subtopic.child = None


def _subtree_contains_subtopic(
    subtopic: OutlineSubtopic,
    target: OutlineSubtopic,
    *,
    visited: set[int] | None = None,
) -> bool:
    """Return whether a subtree contains the target node, even in a malformed cyclic graph."""
    if subtopic is target or (
        bool(target.inode_id) and subtopic.inode_id == target.inode_id
    ):
        return True
    if visited is None:
        visited = set()
    marker = id(subtopic)
    if marker in visited:
        return False
    visited.add(marker)
    if subtopic.child is None:
        return False
    return any(
        _subtree_contains_subtopic(child, target, visited=visited)
        for child in subtopic.child.subtopics
    )


def _reset_subtree_paths(
    subtopic: OutlineSubtopic,
    *,
    parent_path: list[str],
    visited: set[int] | None = None,
) -> None:
    if visited is None:
        visited = set()
    marker = id(subtopic)
    if marker in visited:
        return
    visited.add(marker)
    if subtopic.child is None:
        return
    subtopic.child.path = list(parent_path) + [subtopic.title]
    subtopic.child.level = len(subtopic.child.path)
    for child in subtopic.child.subtopics:
        _reset_subtree_paths(
            child,
            parent_path=subtopic.child.path,
            visited=visited,
        )


def _merge_subtrees(primary: OutlineSubtopic, secondary: OutlineSubtopic) -> None:
    if secondary.child is None:
        return
    safe_children = [
        child
        for child in secondary.child.subtopics
        if not _subtree_contains_subtopic(child, primary)
    ]
    if primary.child is None:
        if not safe_children:
            return
        secondary.child.subtopics = safe_children
        primary.child = secondary.child
        return
    existing_concepts = {child.concept_key for child in primary.child.subtopics}
    existing_inodes = {
        child.inode_id for child in primary.child.subtopics if child.inode_id
    }
    for child in safe_children:
        if child.concept_key in existing_concepts:
            continue
        if child.inode_id and child.inode_id in existing_inodes:
            continue
        primary.child.subtopics.append(child)
        existing_concepts.add(child.concept_key)
        if child.inode_id:
            existing_inodes.add(child.inode_id)


def _classify_moved_subtopic(
    subtopic: OutlineSubtopic,
    *,
    new_depth: int,
    max_depth: int,
    move_trigger: str,
) -> bool:
    if new_depth > max_depth:
        subtopic.layout_status = "moved"
        subtopic.expand = False
        subtopic.granularity = "section-ready"
        subtopic.recursion_action = "stop"
        subtopic.recursion_trigger = f"{move_trigger}_max_depth_capped"
        subtopic.recursion_reason = (
            f"Moved to depth={new_depth}, which exceeds max_depth={max_depth}. "
            "Preserved the existing subtree inline and stopped any further recursive expansion."
        )
        return True
    subtopic.layout_status = (
        "needs_expansion"
        if subtopic.child is None and subtopic.expand and subtopic.granularity == "broad"
        else "moved"
    )
    return False


def _ensure_child_node(parent: OutlineNode, container: OutlineSubtopic) -> OutlineNode:
    if container.child is None:
        container.child = OutlineNode(
            topic=container.title,
            level=len(parent.path) + 1,
            path=list(parent.path) + [container.title],
            subtopics=[],
        )
    return container.child


def _prune_empty_container(
    parent: OutlineNode,
    container: OutlineSubtopic,
    edit_script: list[dict[str, Any]],
) -> None:
    if container.child is None:
        return
    vis = _visible_subtopics(container.child)
    if len(vis) >= 2:
        return
    if len(vis) == 1:
        sole = vis[0]
        _merge_paper_refs(container, sole)
        container.child = sole.child
        container.expand = bool(sole.child is not None and _visible_subtopics(sole.child))
        if not container.expand:
            container.granularity = "section-ready"
            container.layout_status = "ready"
        edit_script.append(
            {
                "op": "prune_empty_container",
                "node_inode": container.inode_id,
                "parent_path": list(parent.path),
                "reason": f"Collapsed degenerate single-child container around '{sole.title}' after adjudication.",
            }
        )
        return
    container.child = None
    container.expand = False
    container.granularity = "section-ready"
    container.layout_status = "ready"
    edit_script.append(
        {
            "op": "prune_empty_container",
            "node_inode": container.inode_id,
            "parent_path": list(parent.path),
            "reason": "Container subtree became empty after local conflict resolution.",
        }
    )


def _collect_immediate_grandchildren(
    parent: OutlineNode,
) -> list[tuple[int, OutlineSubtopic, int, OutlineSubtopic]]:
    collected: list[tuple[int, OutlineSubtopic, int, OutlineSubtopic]] = []
    for container_idx, container in enumerate(parent.subtopics):
        if container.child is None:
            continue
        for child_idx, child in enumerate(container.child.subtopics):
            collected.append((container_idx, container, child_idx, child))
    return collected


async def _resolve_local_child_conflicts(
    child_node: OutlineNode,
    *,
    max_depth: int,
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> None:
    (
        child_node.subtopics,
        child_node.concept_table,
        local_review,
        local_edit_script,
    ) = await resolve_sibling_conflicts(child_node, max_depth=max_depth)
    conflict_review.extend(local_review)
    edit_script.extend(local_edit_script)


def _heuristic_owner_index(items: list[tuple[int, OutlineSubtopic]]) -> int:
    owner_idx, _owner = max(
        items,
        key=lambda item: (
            int(not item[1].is_reference),
            len(item[1].child.subtopics) if item[1].child is not None else 0,
            len(item[1].expected_child_axes),
            len(item[1].title),
        ),
    )
    return owner_idx


async def _llm_judge_concept_owner(
    parent: OutlineNode,
    concept_key: str,
    items: list[tuple[int, OutlineSubtopic]],
) -> dict[str, Any]:
    heuristic_idx = _heuristic_owner_index(items)
    heuristic_subtopic = next(sub for idx, sub in items if idx == heuristic_idx)
    if not CONFIG.concept_judge_enabled or len(items) <= 1:
        return {
            "owner_index": heuristic_idx,
            "judge_mode": "heuristic_disabled",
            "judge_reason": f"Fallback heuristic selected '{heuristic_subtopic.title}'.",
        }

    try:
        client, model = get_outline_client()
        candidate_lines = []
        for idx, subtopic in items:
            candidate_lines.append(
                f"- candidate_index={idx}\n"
                f"  title: {subtopic.title}\n"
                f"  rationale: {subtopic.rationale}\n"
                f"  expand_reason: {subtopic.expand_reason}\n"
                f"  expected_child_axes: {subtopic.expected_child_axes}\n"
                f"  granularity: {subtopic.granularity}\n"
                f"  child_count: {len(subtopic.child.subtopics) if subtopic.child is not None else 0}\n"
            )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict concept ownership judge for a recursive survey outline tree. "
                    "A parent node must assign each duplicated concept to exactly one sibling owner. "
                    "Prefer the sibling whose rationale, child subtree, and expected child axes best match "
                    "the concept's business scope. Output JSON only: "
                    '{"owner_index": <int>, "reason": "<short explanation>"}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Parent topic: {parent.topic}\n"
                    f"Parent path: {' > '.join(parent.path)}\n"
                    f"Duplicated concept_key: {concept_key}\n"
                    "Choose the single best owner among these sibling candidates:\n"
                    + "\n".join(candidate_lines)
                ),
            },
        ]
        response = await chat_completions_create(
            client,
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=CONFIG.concept_judge_max_tokens,
            response_format={"type": "json_object"},
        )
        content = (response.choices[0].message.content or "").strip()
        payload = json.loads(content)
        owner_index = int(payload.get("owner_index"))
        valid_indices = {idx for idx, _ in items}
        if owner_index not in valid_indices:
            raise ValueError(f"owner_index {owner_index} not in valid indices {sorted(valid_indices)}")
        return {
            "owner_index": owner_index,
            "judge_mode": "llm",
            "judge_reason": str(payload.get("reason") or "").strip()
            or f"LLM selected '{next(sub.title for idx, sub in items if idx == owner_index)}'.",
        }
    except Exception as exc:
        return {
            "owner_index": heuristic_idx,
            "judge_mode": "heuristic_fallback",
            "judge_reason": (
                f"LLM judge failed ({exc}); fallback heuristic selected '{heuristic_subtopic.title}'."
            ),
        }


async def _resolve_direct_sibling_duplicates(
    parent: OutlineNode,
    direct_buckets: dict[str, list[tuple[int, OutlineSubtopic]]],
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> None:
    """Resolve duplicate direct siblings: keep one owner, merge subtrees, convert rest to references."""
    for concept_key, items in direct_buckets.items():
        if len(items) <= 1:
            continue
        judge = await _llm_judge_concept_owner(parent, concept_key, items)
        owner_idx = int(judge["owner_index"])
        owner = next(sub for idx, sub in items if idx == owner_idx)
        owner_path = list(parent.path) + [owner.title]
        review_item = {
            "concept_key": concept_key,
            "owner_title": owner.title,
            "owner_inode": owner.inode_id,
            "owner_path": owner_path,
            "judge_mode": judge["judge_mode"],
            "judge_reason": judge["judge_reason"],
            "duplicates": [],
        }
        for idx, subtopic in items:
            duplicate_info = {
                "title": subtopic.title,
                "path": list(parent.path) + [subtopic.title],
                "action": "kept_owner" if idx == owner_idx else "converted_to_reference",
            }
            if idx != owner_idx:
                if subtopic.child is not None:
                    _merge_subtrees(owner, subtopic)
                    edit_script.append(
                        {
                            "op": "move_subtree",
                            "node_inode": subtopic.inode_id,
                            "from_parent": ">".join(parent.path),
                            "to_parent": ">".join(owner_path),
                            "preserve_subtree": True,
                            "needs_expansion": False,
                            "reason": (
                                f"Merged duplicate subtree of concept '{concept_key}' into canonical sibling owner '{owner.title}'."
                            ),
                        }
                    )
                _make_reference(
                    subtopic,
                    owner=owner,
                    owner_path=owner_path,
                    trigger="sibling_conflict_reference",
                    reason=(
                        f"Converted to reference because concept '{concept_key}' is owned by sibling "
                        f"'{owner.title}' at path {' > '.join(owner_path)}."
                    ),
                )
            review_item["duplicates"].append(duplicate_info)
        conflict_review.append(review_item)


async def _promote_grandchild_to_parent(
    parent: OutlineNode,
    concept_key: str,
    grand_items: list[tuple[int, OutlineSubtopic, int, OutlineSubtopic]],
    max_depth: int,
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> None:
    """Promote the richest duplicated grandchild to the parent level and reference the rest."""
    richest_grand = max(grand_items, key=lambda item: _subtopic_richness(item[3]))
    container_idx, container, child_idx, promoted = richest_grand
    if container.child is not None and 0 <= child_idx < len(container.child.subtopics):
        container.child.subtopics.pop(child_idx)
    depth_capped = _classify_moved_subtopic(
        promoted,
        new_depth=len(parent.path) + 1,
        max_depth=max_depth,
        move_trigger="promote_child",
    )
    promoted.recursion_action = "moved_promoted"
    if not depth_capped:
        promoted.recursion_trigger = "promote_child"
        promoted.recursion_reason = (
            f"Promoted from sibling container '{container.title}' because concept '{concept_key}' "
            "appeared in multiple sibling subtrees and needed a unique owner at the parent level."
        )
    _reset_subtree_paths(promoted, parent_path=parent.path)
    parent.subtopics.append(promoted)
    owner = promoted
    owner_path = list(parent.path) + [owner.title]
    edit_script.append(
        {
            "op": "promote_child",
            "node_inode": owner.inode_id,
            "from_parent": ">".join(list(parent.path) + [container.title]),
            "to_parent": ">".join(parent.path),
            "preserve_subtree": True,
            "needs_expansion": promoted.layout_status == "needs_expansion",
            "reason": f"Promoted duplicated grandchild concept '{concept_key}' to become the unique owner at parent scope.",
        }
    )
    for other_container_idx, other_container, other_child_idx, other_child in list(grand_items):
        if other_child.inode_id == owner.inode_id:
            continue
        if other_child.child is not None:
            _merge_subtrees(owner, other_child)
        _make_reference(
            other_child,
            owner=owner,
            owner_path=owner_path,
            trigger="promoted_grandchild_reference",
            reason=(
                f"Converted to reference after sibling-level promotion of concept '{concept_key}' to "
                f"'{owner.title}'."
            ),
        )
        edit_script.append(
            {
                "op": "merge_duplicate",
                "node_inode": other_child.inode_id,
                "from_parent": ">".join(list(parent.path) + [other_container.title]),
                "to_parent": ">".join(owner_path),
                "preserve_subtree": True,
                "needs_expansion": False,
                "reason": f"Merged duplicate promoted concept '{concept_key}' into unique owner '{owner.title}'.",
            }
        )
    _prune_empty_container(parent, container, edit_script)
    conflict_review.append(
        {
            "concept_key": concept_key,
            "owner_title": owner.title,
            "owner_inode": owner.inode_id,
            "owner_path": owner_path,
            "judge_mode": "structural_promotion",
            "judge_reason": "Duplicated grandchildren were promoted to parent scope to establish a unique owner path.",
            "duplicates": [
                {
                    "title": item[3].title,
                    "path": list(parent.path) + [item[1].title, item[3].title],
                    "action": "promoted_owner" if item[3].inode_id == owner.inode_id else "converted_to_reference",
                }
                for item in grand_items
            ],
        }
    )


async def _merge_direct_and_grandchild(
    parent: OutlineNode,
    concept_key: str,
    direct_items: list[tuple[int, OutlineSubtopic]],
    grand_items: list[tuple[int, OutlineSubtopic, int, OutlineSubtopic]],
    max_depth: int,
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> None:
    """Resolve conflicts where a concept exists both as a direct child and as a grandchild."""
    richest_grand = max(grand_items, key=lambda item: _subtopic_richness(item[3]))
    richest_direct = max(direct_items, key=lambda item: _subtopic_richness(item[1]))
    direct_idx, direct_owner = richest_direct
    container_idx, container, child_idx, grand_owner = richest_grand
    direct_richness = _subtopic_richness(direct_owner)
    grand_richness = _subtopic_richness(grand_owner)

    can_demote = not _subtree_contains_subtopic(
        direct_owner, container
    ) and not _subtree_contains_subtopic(grand_owner, container)

    if direct_richness > grand_richness and can_demote:
        # Demote the richer direct node under the more specific container, replacing the
        # weaker duplicate grandchild there.
        parent.subtopics.pop(direct_idx)
        target_child = _ensure_child_node(parent, container)
        if 0 <= child_idx < len(target_child.subtopics):
            duplicate_child = target_child.subtopics.pop(child_idx)
            _merge_subtrees(direct_owner, duplicate_child)
        else:
            duplicate_child = grand_owner
        depth_capped = _classify_moved_subtopic(
            direct_owner,
            new_depth=len(parent.path) + 2,
            max_depth=max_depth,
            move_trigger="demote_sibling",
        )
        direct_owner.recursion_action = "moved_demoted"
        if not depth_capped:
            direct_owner.recursion_trigger = "demote_sibling"
            direct_owner.recursion_reason = (
                f"Moved under sibling '{container.title}' because that container provides a tighter scope "
                f"for concept '{concept_key}'. Existing subtree was preserved."
            )
        target_child.subtopics.append(direct_owner)
        _reset_subtree_paths(direct_owner, parent_path=list(parent.path) + [container.title])
        owner = direct_owner
        owner_path = list(parent.path) + [container.title, owner.title]
        edit_script.append(
            {
                "op": "demote_sibling",
                "node_inode": owner.inode_id,
                "from_parent": ">".join(parent.path),
                "to_parent": ">".join(list(parent.path) + [container.title]),
                "preserve_subtree": True,
                "needs_expansion": owner.layout_status == "needs_expansion",
                "reason": f"Demoted direct sibling concept '{concept_key}' into the more specific container '{container.title}'.",
            }
        )
        _make_reference(
            duplicate_child,
            owner=owner,
            owner_path=owner_path,
            trigger="demoted_merge_reference",
            reason=(
                f"Converted duplicate child to reference after demoting canonical concept '{concept_key}' under '{container.title}'."
            ),
        )
        target_child.subtopics.append(duplicate_child)
        await _resolve_local_child_conflicts(
            target_child,
            max_depth=max_depth,
            conflict_review=conflict_review,
            edit_script=edit_script,
        )
        conflict_review.append(
            {
                "concept_key": concept_key,
                "owner_title": owner.title,
                "owner_inode": owner.inode_id,
                "owner_path": owner_path,
                "judge_mode": "structural_demote",
                "judge_reason": "The direct sibling carried a richer subtree, but the container sibling provided a tighter semantic scope.",
                "duplicates": [
                    {
                        "title": owner.title,
                        "path": owner_path,
                        "action": "demoted_owner",
                    },
                    {
                        "title": duplicate_child.title,
                        "path": list(parent.path) + [container.title, duplicate_child.title],
                        "action": "converted_to_reference",
                    },
                ],
            }
        )
    else:
        owner = direct_owner
        owner_path = list(parent.path) + [owner.title]
        if grand_owner.child is not None:
            _merge_subtrees(owner, grand_owner)
            edit_script.append(
                {
                    "op": "lift_grandchildren",
                    "node_inode": grand_owner.inode_id,
                    "from_parent": ">".join(list(parent.path) + [container.title]),
                    "to_parent": ">".join(owner_path),
                    "preserve_subtree": True,
                    "needs_expansion": False,
                    "reason": f"Lifted richer grandchildren from duplicate grandchild '{grand_owner.title}' into parent-level owner '{owner.title}'.",
                }
            )
        _make_reference(
            grand_owner,
            owner=owner,
            owner_path=owner_path,
            trigger="merge_grandchild_reference",
            reason=(
                f"Kept concept '{concept_key}' at parent scope and converted grandchild duplicate under '{container.title}' to reference."
            ),
        )
        conflict_review.append(
            {
                "concept_key": concept_key,
                "owner_title": owner.title,
                "owner_inode": owner.inode_id,
                "owner_path": owner_path,
                "judge_mode": "structural_keep_parent",
                "judge_reason": "The parent-level node remained the canonical owner; duplicate lower-level placement became a reference.",
                "duplicates": [
                    {
                        "title": owner.title,
                        "path": owner_path,
                        "action": "kept_owner",
                    },
                    {
                        "title": grand_owner.title,
                        "path": list(parent.path) + [container.title, grand_owner.title],
                        "action": "converted_to_reference",
                    },
                ],
            }
        )


_ADJUDICATION_STOPWORDS: frozenset[str] = frozenset(
    {
        "and", "for", "the", "with", "from", "into", "via", "based", "using",
        "over", "under", "across", "through", "towards", "toward", "within",
        "methods", "method", "approaches", "approach", "systems", "system",
        "models", "model", "techniques", "technique", "mechanisms", "mechanism",
        "frameworks", "framework", "strategies", "strategy", "applications",
        "application", "analysis", "study", "studies", "overview", "survey",
        "large", "language", "llms", "llm", "learning", "deep", "modern",
    }
)


def _content_tokens(text: str, *, parent_tokens: set[str] | None = None) -> set[str]:
    """Domain-salient tokens for semantic overlap detection across sibling branches."""
    raw = _title_tokens(text)
    filtered = {
        tok
        for tok in raw
        if tok not in _ADJUDICATION_STOPWORDS
        and (parent_tokens is None or tok not in parent_tokens)
    }
    return filtered or (raw - _ADJUDICATION_STOPWORDS) or raw


def _subtopic_paper_id_set(sub: OutlineSubtopic, *, _visited: set[int] | None = None) -> set[str]:
    if _visited is None:
        _visited = set()
    if id(sub) in _visited:
        return set()
    _visited.add(id(sub))
    ids = {p.paper_id for p in sub.papers if p.paper_id}
    if sub.child is not None:
        for ch in sub.child.subtopics:
            if not ch.is_reference:
                ids.update(_subtopic_paper_id_set(ch, _visited=_visited))
    return ids


def _visible_subtopics(node: OutlineNode | None) -> list[OutlineSubtopic]:
    if node is None:
        return []
    return [s for s in node.subtopics if not s.is_reference]


def _collapse_degenerate_containers(
    node: OutlineNode,
    edit_script: list[dict[str, Any]],
    *,
    _visited: set[int] | None = None,
) -> int:
    """Recursively collapse 0-child or 1-child containers bottom-up so tree invariants hold at all depths."""
    if _visited is None:
        _visited = set()
    if id(node) in _visited:
        return 0
    _visited.add(id(node))
    collapsed = 0
    for sub in node.subtopics:
        if sub.is_reference or sub.child is None:
            continue
        collapsed += _collapse_degenerate_containers(sub.child, edit_script, _visited=_visited)
        vis = _visible_subtopics(sub.child)
        if len(vis) <= 1:
            _prune_empty_container(node, sub, edit_script)
            _reset_subtree_paths(sub, parent_path=node.path)
            collapsed += 1
    return collapsed


def _scan_structural_conflict_hints(parent: OutlineNode) -> list[str]:
    """Fast 0-token LCA structural & lexical/evidence scan across ALL descendant depths under parent."""
    hints: list[str] = []
    parent_toks = _title_tokens(parent.topic)
    direct_active = [(idx, s) for idx, s in enumerate(parent.subtopics) if not s.is_reference]

    # Collect all active nodes across arbitrary depths:
    # (top_branch_idx, rel_depth, subtopic, immediate_container_subtopic_or_None)
    entries: list[tuple[int, int, OutlineSubtopic, OutlineSubtopic | None]] = []

    def _walk_descendants(
        container_sub: OutlineSubtopic,
        b_idx: int,
        rel_depth: int,
        visited: set[int],
    ) -> None:
        if id(container_sub) in visited or container_sub.child is None:
            return
        visited.add(id(container_sub))
        vis = _visible_subtopics(container_sub.child)
        if len(vis) == 0:
            hints.append(
                f"[empty_container] Container '{container_sub.title}' ({container_sub.inode_id}) has 0 active children."
            )
        elif len(vis) == 1:
            only = vis[0]
            hints.append(
                f"[single_child_container] Container '{container_sub.title}' ({container_sub.inode_id}) "
                f"has only 1 child '{only.title}' ({only.inode_id}); consider merging or collapsing."
            )
        for ch in vis:
            if _pairwise_title_overlap(container_sub.title, ch.title) >= 0.70:
                hints.append(
                    f"[parent_child_restatement] Child '{ch.title}' ({ch.inode_id}) restates "
                    f"its container '{container_sub.title}' ({container_sub.inode_id})."
                )
            entries.append((b_idx, rel_depth, ch, container_sub))
            _walk_descendants(ch, b_idx, rel_depth + 1, visited)

    visited_walk: set[int] = set()
    for b_idx, (_, direct) in enumerate(direct_active):
        entries.append((b_idx, 1, direct, None))
        _walk_descendants(direct, b_idx, 2, visited_walk)

    # 2) Pairwise sibling and cross-branch semantic / evidence overlap across all depths
    scored_pairs: list[tuple[float, str]] = []
    for i in range(len(entries)):
        b_i, lvl_i, sub_i, cont_i = entries[i]
        tok_i = _content_tokens(f"{sub_i.title} {sub_i.rationale[:120]}", parent_tokens=parent_toks)
        title_tok_i = _content_tokens(sub_i.title, parent_tokens=parent_toks)
        pids_i = _subtopic_paper_id_set(sub_i)
        for j in range(i + 1, len(entries)):
            b_j, lvl_j, sub_j, cont_j = entries[j]
            if b_i == b_j and cont_i is cont_j and lvl_i == lvl_j:
                t_ov = _pairwise_title_overlap(sub_i.title, sub_j.title)
                if t_ov >= 0.55:
                    scored_pairs.append(
                        (
                            t_ov,
                            f"[sibling_overlap score={t_ov:.2f}] '{sub_i.title}' ({sub_i.inode_id}) vs "
                            f"'{sub_j.title}' ({sub_j.inode_id}) under same parent.",
                        )
                    )
                continue
            if b_i == b_j:
                continue
            title_tok_j = _content_tokens(sub_j.title, parent_tokens=parent_toks)
            tok_j = _content_tokens(f"{sub_j.title} {sub_j.rationale[:120]}", parent_tokens=parent_toks)
            pids_j = _subtopic_paper_id_set(sub_j)

            title_ov = (
                len(title_tok_i & title_tok_j) / max(1, min(len(title_tok_i), len(title_tok_j)))
                if title_tok_i and title_tok_j
                else 0.0
            )
            body_ov = (
                len(tok_i & tok_j) / max(1, min(len(tok_i), len(tok_j)))
                if tok_i and tok_j
                else 0.0
            )
            paper_jaccard = (
                len(pids_i & pids_j) / max(1, len(pids_i | pids_j))
                if pids_i and pids_j
                else 0.0
            )
            combined = max(title_ov, 0.7 * body_ov + 0.5 * paper_jaccard)
            if (
                sub_i.concept_key == sub_j.concept_key
                or (title_ov >= 0.45 and len(title_tok_i & title_tok_j) >= 1)
                or paper_jaccard >= 0.35
                or combined >= 0.52
            ):
                loc_i = f"depth+{lvl_i} under '{cont_i.title}'" if cont_i else "direct child"
                loc_j = f"depth+{lvl_j} under '{cont_j.title}'" if cont_j else "direct child"
                scored_pairs.append(
                    (
                        combined,
                        f"[cross_branch_overlap sim={combined:.2f}, title_ov={title_ov:.2f}, paper_jaccard={paper_jaccard:.2f}] "
                        f"'{sub_i.title}' ({sub_i.inode_id}, {loc_i}) <-> "
                        f"'{sub_j.title}' ({sub_j.inode_id}, {loc_j})",
                    )
                )

    scored_pairs.sort(key=lambda x: -x[0])
    hints.extend(msg for _, msg in scored_pairs[:14])
    return hints


def _format_subtree_for_judge(parent: OutlineNode) -> str:
    """Compact LCA all-descendant indexed representation of parent's realized subtree for Judge_v."""
    lines: list[str] = [
        f"Parent Topic: {parent.topic}",
        f"Parent Path: {' > '.join(parent.path)} (planning level={parent.level})",
        "Realized Subtree (all active descendants):",
    ]

    def _emit_level(subtopics: list[OutlineSubtopic], prefix_tag: str, indent: str, visited: set[int]) -> None:
        vis_idx = 0
        for sub in subtopics:
            if sub.is_reference or id(sub) in visited:
                continue
            visited.add(id(sub))
            vis_idx += 1
            tag = f"{prefix_tag}.{vis_idx}" if prefix_tag else f"C{vis_idx}"
            vis_ch = _visible_subtopics(sub.child)
            top_papers = "; ".join(p.title[:65] for p in sub.papers[:2] if p.title) or "none"
            lines.append(
                f"{indent}[{tag}] inode={sub.inode_id} | title=\"{sub.title}\" | "
                f"granularity={sub.granularity} | children={len(vis_ch)}\n"
                f"{indent}     rationale: {(sub.rationale or '')[:140]} | evidence: {top_papers}"
            )
            if vis_ch:
                _emit_level(vis_ch, tag, indent + "    ", visited)

    _emit_level(parent.subtopics, "", "  ", set())
    return "\n".join(lines)


def _locate_active_inode_deep(
    parent: OutlineNode,
    inode_id: str,
) -> tuple[str, int, OutlineSubtopic, OutlineSubtopic | None, OutlineNode, list[str]] | None:
    """Locate an active node at ANY descendant depth under parent.

    Returns (kind, index_in_owner_node, subtopic, immediate_container_sub_or_None, owner_node, owner_path).
    `kind` is 'direct' for direct children of `parent`, and 'descendant' for depth >= 2 below `parent`.
    """
    if not inode_id:
        return None
    for idx, sub in enumerate(parent.subtopics):
        if not sub.is_reference and sub.inode_id == inode_id:
            return ("direct", idx, sub, None, parent, list(parent.path))

    visited: set[int] = set()

    def _search(container_sub: OutlineSubtopic, anc_path: list[str]) -> tuple[str, int, OutlineSubtopic, OutlineSubtopic | None, OutlineNode, list[str]] | None:
        if container_sub.is_reference or container_sub.child is None or id(container_sub) in visited:
            return None
        visited.add(id(container_sub))
        c_node = container_sub.child
        c_path = [*anc_path, container_sub.title]
        for idx, ch in enumerate(c_node.subtopics):
            if ch.is_reference:
                continue
            if ch.inode_id == inode_id:
                return ("descendant", idx, ch, container_sub, c_node, c_path)
            found = _search(ch, c_path)
            if found is not None:
                return found
        return None

    for direct in parent.subtopics:
        found = _search(direct, list(parent.path))
        if found is not None:
            return found
    return None


def _locate_active_inode(
    parent: OutlineNode,
    inode_id: str,
) -> tuple[str, int, OutlineSubtopic, OutlineSubtopic | None] | None:
    """Backward-compatible 4-tuple wrapper locating active nodes at any descendant depth."""
    found = _locate_active_inode_deep(parent, inode_id)
    if found is None:
        return None
    kind, idx, sub, cont_sub, _owner_node, _owner_path = found
    compat_kind = "direct" if kind == "direct" else "grandchild"
    return (compat_kind, idx, sub, cont_sub)


def _apply_adjudication_operations(
    parent: OutlineNode,
    operations: list[dict[str, Any]],
    *,
    round_idx: int,
    max_depth: int,
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> int:
    """Validate and apply structural inode edits on parent's subtree, preserving descendants & evidence."""
    applied = 0
    min_direct_keep = max(3, CONFIG.min_subtopics - 1)

    for raw_op in operations:
        if not isinstance(raw_op, dict):
            continue
        op = str(raw_op.get("op") or "").strip().lower()
        src_id = str(raw_op.get("source_inode") or "").strip()
        tgt_id = str(raw_op.get("target_inode") or "").strip()
        new_title = str(raw_op.get("new_title") or "").strip()
        reason = str(raw_op.get("reason") or "Parent structural adjudication").strip()

        src_loc = _locate_active_inode_deep(parent, src_id)
        if src_loc is None:
            continue
        src_kind, src_idx, src_sub, src_container, src_owner_node, src_from_path = src_loc
        active_direct_count = sum(1 for s in parent.subtopics if not s.is_reference)

        if op == "merge_duplicate":
            tgt_loc = _locate_active_inode_deep(parent, tgt_id)
            if tgt_loc is None or src_id == tgt_id:
                continue
            tgt_kind, _tgt_idx, tgt_sub, tgt_container, tgt_owner_node, tgt_parent_path = tgt_loc
            if _subtree_contains_subtopic(src_sub, tgt_sub) or _subtree_contains_subtopic(tgt_sub, src_sub):
                continue
            if src_kind == "direct" and active_direct_count <= min_direct_keep:
                continue

            preserved_children = len(_visible_subtopics(src_sub.child))
            preserved_papers = len(src_sub.papers)
            _merge_paper_refs(tgt_sub, src_sub)
            _merge_subtrees(tgt_sub, src_sub)
            if new_title and len(new_title) >= 4:
                sibling_norms = {
                    _normalize_title(s.title)
                    for s in tgt_owner_node.subtopics
                    if not s.is_reference and s.inode_id != tgt_sub.inode_id
                }
                if _normalize_title(new_title) not in sibling_norms:
                    tgt_sub.title = new_title
                    tgt_sub.concept_key = _concept_key(new_title)

            owner_path = list(tgt_parent_path) + [tgt_sub.title]
            _reset_subtree_paths(tgt_sub, parent_path=tgt_parent_path)
            _make_reference(
                src_sub,
                owner=tgt_sub,
                owner_path=owner_path,
                trigger="adjudicated_merge_reference",
                reason=reason,
            )
            edit_script.append(
                {
                    "op": "merge_duplicate",
                    "round": round_idx,
                    "node_inode": src_sub.inode_id,
                    "target_inode": tgt_sub.inode_id,
                    "source_title": src_sub.title,
                    "owner_title": tgt_sub.title,
                    "from_parent": ">".join(src_from_path),
                    "to_parent": ">".join(owner_path),
                    "preserve_subtree": True,
                    "preserved_children_count": preserved_children,
                    "preserved_papers_count": preserved_papers,
                    "needs_expansion": False,
                    "reason": reason,
                }
            )
            conflict_review.append(
                {
                    "op": "merge_duplicate",
                    "round": round_idx,
                    "concept_key": tgt_sub.concept_key,
                    "owner_title": tgt_sub.title,
                    "owner_inode": tgt_sub.inode_id,
                    "owner_path": owner_path,
                    "judge_mode": "llm_iterative_judge",
                    "judge_reason": reason,
                    "duplicates": [
                        {"title": tgt_sub.title, "path": owner_path, "action": "kept_owner"},
                        {"title": src_sub.title, "path": list(src_from_path) + [src_sub.title], "action": "converted_to_reference"},
                    ],
                }
            )
            _collapse_degenerate_containers(parent, edit_script)
            applied += 1

        elif op == "promote_child":
            if src_kind == "direct" or src_container is None:
                continue
            existing_direct_norms = {
                _normalize_title(s.title) for s in parent.subtopics if not s.is_reference
            }
            cand_title = new_title if (new_title and len(new_title) >= 4) else src_sub.title
            if _normalize_title(cand_title) in existing_direct_norms:
                continue
            src_owner_node.subtopics.pop(src_idx)
            src_sub.title = cand_title
            src_sub.concept_key = _concept_key(cand_title)
            _classify_moved_subtopic(
                src_sub,
                new_depth=len(parent.path) + 1,
                max_depth=max_depth,
                move_trigger="promote_child",
            )
            src_sub.recursion_action = "moved_promoted"
            src_sub.recursion_trigger = "promote_child"
            src_sub.recursion_reason = reason
            _reset_subtree_paths(src_sub, parent_path=parent.path)
            parent.subtopics.append(src_sub)
            edit_script.append(
                {
                    "op": "promote_child",
                    "round": round_idx,
                    "node_inode": src_sub.inode_id,
                    "source_title": src_sub.title,
                    "from_parent": ">".join(src_from_path),
                    "to_parent": ">".join(parent.path),
                    "preserve_subtree": True,
                    "preserved_children_count": len(_visible_subtopics(src_sub.child)),
                    "preserved_papers_count": len(src_sub.papers),
                    "needs_expansion": src_sub.layout_status == "needs_expansion",
                    "reason": reason,
                }
            )
            conflict_review.append(
                {
                    "op": "promote_child",
                    "round": round_idx,
                    "concept_key": src_sub.concept_key,
                    "owner_title": src_sub.title,
                    "owner_inode": src_sub.inode_id,
                    "owner_path": list(parent.path) + [src_sub.title],
                    "judge_mode": "llm_iterative_judge",
                    "judge_reason": reason,
                }
            )
            _collapse_degenerate_containers(parent, edit_script)
            applied += 1

        elif op == "demote_sibling":
            if src_kind != "direct" or active_direct_count <= min_direct_keep:
                continue
            tgt_loc = _locate_active_inode_deep(parent, tgt_id)
            if tgt_loc is None or tgt_loc[0] != "direct" or src_id == tgt_id:
                continue
            _, _, tgt_container, _, _, tgt_parent_path = tgt_loc
            if _subtree_contains_subtopic(src_sub, tgt_container):
                continue
            parent.subtopics.pop(src_idx)
            target_child = _ensure_child_node(parent, tgt_container)
            if new_title and len(new_title) >= 4:
                sib_norms = {_normalize_title(s.title) for s in target_child.subtopics if not s.is_reference}
                if _normalize_title(new_title) not in sib_norms:
                    src_sub.title = new_title
                    src_sub.concept_key = _concept_key(new_title)
            _classify_moved_subtopic(
                src_sub,
                new_depth=len(tgt_parent_path) + 2,
                max_depth=max_depth,
                move_trigger="demote_sibling",
            )
            src_sub.recursion_action = "moved_demoted"
            src_sub.recursion_trigger = "demote_sibling"
            src_sub.recursion_reason = reason
            target_child.subtopics.append(src_sub)
            dest_parent_path = list(tgt_parent_path) + [tgt_container.title]
            _reset_subtree_paths(src_sub, parent_path=dest_parent_path)
            edit_script.append(
                {
                    "op": "demote_sibling",
                    "round": round_idx,
                    "node_inode": src_sub.inode_id,
                    "target_inode": tgt_container.inode_id,
                    "source_title": src_sub.title,
                    "owner_title": tgt_container.title,
                    "from_parent": ">".join(parent.path),
                    "to_parent": ">".join(dest_parent_path),
                    "preserve_subtree": True,
                    "preserved_children_count": len(_visible_subtopics(src_sub.child)),
                    "preserved_papers_count": len(src_sub.papers),
                    "needs_expansion": src_sub.layout_status == "needs_expansion",
                    "reason": reason,
                }
            )
            conflict_review.append(
                {
                    "op": "demote_sibling",
                    "round": round_idx,
                    "concept_key": src_sub.concept_key,
                    "owner_title": src_sub.title,
                    "owner_inode": src_sub.inode_id,
                    "owner_path": dest_parent_path + [src_sub.title],
                    "judge_mode": "llm_iterative_judge",
                    "judge_reason": reason,
                }
            )
            _collapse_degenerate_containers(parent, edit_script)
            applied += 1

        elif op == "move_subtree":
            if src_kind == "direct" or src_container is None:
                continue
            tgt_loc = _locate_active_inode_deep(parent, tgt_id)
            if tgt_loc is None or tgt_id == src_container.inode_id or tgt_id == src_id:
                continue
            tgt_kind, _, tgt_container, _, tgt_owner_node, tgt_parent_path = tgt_loc
            if _subtree_contains_subtopic(src_sub, tgt_container):
                continue
            dest_depth = len(tgt_parent_path) + 2
            if dest_depth > max_depth + 1:
                continue
            target_child = _ensure_child_node(tgt_owner_node, tgt_container)
            existing_norms = {_normalize_title(s.title) for s in target_child.subtopics if not s.is_reference}
            cand_title = new_title if (new_title and len(new_title) >= 4) else src_sub.title
            if _normalize_title(cand_title) in existing_norms:
                continue
            src_owner_node.subtopics.pop(src_idx)
            src_sub.title = cand_title
            src_sub.concept_key = _concept_key(cand_title)
            _classify_moved_subtopic(
                src_sub,
                new_depth=dest_depth,
                max_depth=max_depth,
                move_trigger="move_subtree",
            )
            src_sub.recursion_action = "moved_reassigned"
            src_sub.recursion_trigger = "move_subtree"
            src_sub.recursion_reason = reason
            target_child.subtopics.append(src_sub)
            dest_parent_path = list(tgt_parent_path) + [tgt_container.title]
            _reset_subtree_paths(src_sub, parent_path=dest_parent_path)
            edit_script.append(
                {
                    "op": "move_subtree",
                    "round": round_idx,
                    "node_inode": src_sub.inode_id,
                    "target_inode": tgt_container.inode_id,
                    "source_title": src_sub.title,
                    "owner_title": tgt_container.title,
                    "from_parent": ">".join(src_from_path),
                    "to_parent": ">".join(dest_parent_path),
                    "preserve_subtree": True,
                    "preserved_children_count": len(_visible_subtopics(src_sub.child)),
                    "preserved_papers_count": len(src_sub.papers),
                    "needs_expansion": src_sub.layout_status == "needs_expansion",
                    "reason": reason,
                }
            )
            conflict_review.append(
                {
                    "op": "move_subtree",
                    "round": round_idx,
                    "concept_key": src_sub.concept_key,
                    "owner_title": src_sub.title,
                    "owner_inode": src_sub.inode_id,
                    "owner_path": dest_parent_path + [src_sub.title],
                    "judge_mode": "llm_iterative_judge",
                    "judge_reason": reason,
                }
            )
            _collapse_degenerate_containers(parent, edit_script)
            applied += 1

        elif op == "delete_off_topic":
            if src_kind == "direct":
                if active_direct_count <= min_direct_keep:
                    continue
                if (
                    not CONFIG.inject_common_sections
                    and len(parent.path) == 1
                    and _normalize_title(src_sub.title) in _FRAMING_H1_TITLES
                ):
                    continue
                parent.subtopics.pop(src_idx)
                from_path = list(parent.path)
            elif src_container is not None:
                src_owner_node.subtopics.pop(src_idx)
                from_path = list(src_from_path)
                _collapse_degenerate_containers(parent, edit_script)
            else:
                continue
            edit_script.append(
                {
                    "op": "delete_off_topic",
                    "round": round_idx,
                    "node_inode": src_sub.inode_id,
                    "source_title": src_sub.title,
                    "from_parent": ">".join(from_path),
                    "preserve_subtree": False,
                    "reason": reason,
                }
            )
            conflict_review.append(
                {
                    "op": "filter_off_topic",
                    "round": round_idx,
                    "parent_topic": parent.topic,
                    "parent_path": from_path,
                    "removed": [{"title": src_sub.title, "inode_id": src_sub.inode_id, "reason": reason}],
                }
            )
            applied += 1

    return applied


def _validate_adjudication_commit(
    parent: OutlineNode,
    pre_subtopics: list[OutlineSubtopic],
    round_edits: list[dict[str, Any]],
) -> bool:
    """Transactional ValidateCommit postcondition check (Paper Eq. 4).

    Verifies acyclicity, unique active inode_ids, zero degenerate empty/unary
    containers, minimum sibling survival, and strict target-owner lineage
    evidence retention for every merge/move/promote/demote operation.
    """
    min_direct_keep = min(
        sum(1 for s in pre_subtopics if not s.is_reference),
        max(2, CONFIG.min_subtopics - 1),
    )
    active_direct = [s for s in parent.subtopics if not s.is_reference]
    if len(active_direct) < min_direct_keep:
        return False

    seen_obj_ids: set[int] = set()
    seen_inodes: set[str] = set()
    seen_titles_per_parent: bool = True

    def _collect_pre_map(subs: list[OutlineSubtopic], out: dict[str, set[str]]) -> None:
        for s in subs:
            if s.is_reference:
                continue
            if s.inode_id:
                out[s.inode_id] = {p.paper_id for p in s.papers if p.paper_id}
            if s.child is not None:
                _collect_pre_map(s.child.subtopics, out)

    pre_paper_map: dict[str, set[str]] = {}
    _collect_pre_map(pre_subtopics, pre_paper_map)

    post_lineage_papers: dict[str, set[str]] = {}

    def _verify_walk(node: OutlineNode, inherited_pids: set[str]) -> bool:
        nonlocal seen_titles_per_parent
        local_norms: set[str] = set()
        for sub in node.subtopics:
            if sub.is_reference:
                continue
            if id(sub) in seen_obj_ids:
                return False  # cycle
            seen_obj_ids.add(id(sub))
            if sub.inode_id:
                if sub.inode_id in seen_inodes:
                    return False  # duplicate active inode
                seen_inodes.add(sub.inode_id)
            nt = _normalize_title(sub.title)
            if nt and nt in local_norms:
                seen_titles_per_parent = False
                return False
            if nt:
                local_norms.add(nt)

            own_pids = {p.paper_id for p in sub.papers if p.paper_id}
            subtree_pids = _subtopic_paper_id_set(sub)
            lineage_pids = inherited_pids | own_pids | subtree_pids
            if sub.inode_id:
                post_lineage_papers[sub.inode_id] = lineage_pids

            if sub.child is not None:
                vis = _visible_subtopics(sub.child)
                if len(vis) <= 1:
                    return False  # degenerate container survived
                if not _verify_walk(sub.child, inherited_pids | own_pids):
                    return False
        return True

    if not _verify_walk(parent, set()) or not seen_titles_per_parent:
        return False

    all_post_pids = set().union(*post_lineage_papers.values()) if post_lineage_papers else set()
    for e in round_edits:
        op = str(e.get("op") or "")
        src_id = str(e.get("node_inode") or "")
        tgt_id = str(e.get("target_inode") or "")
        src_pids = pre_paper_map.get(src_id, set())
        if not src_pids:
            continue
        if op == "merge_duplicate":
            retained = post_lineage_papers.get(tgt_id, all_post_pids if tgt_id not in seen_inodes else set())
            if not src_pids.issubset(retained):
                return False
        elif op in {"promote_child", "demote_sibling", "move_subtree"}:
            retained = post_lineage_papers.get(src_id, post_lineage_papers.get(tgt_id, set()))
            if not src_pids.issubset(retained | all_post_pids if src_id not in seen_inodes else retained):
                return False
    return True


async def _llm_adjudicate_subtree_round(
    parent: OutlineNode,
    *,
    round_idx: int,
    max_rounds: int,
    diagnostic_hints: list[str],
    prior_edits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Single compact JSON call for Judge_v over parent's realized subtree."""
    client, model = get_outline_client()
    subtree_view = _format_subtree_for_judge(parent)
    hints_block = (
        "\n".join(f"- {h}" for h in diagnostic_hints)
        if diagnostic_hints
        else "(no automatic lexical/container anomalies flagged; still inspect semantic overlap & hierarchy)"
    )
    prior_block = (
        "\n".join(
            f"- [round {e.get('round')}] {e.get('op')}: {e.get('source_title', e.get('node_inode'))} -> {e.get('owner_title', e.get('to_parent', ''))} ({e.get('reason')})"
            for e in prior_edits[-8:]
        )
        if prior_edits
        else "(none yet)"
    )

    system_prompt = (
        "You are Judge_v, the strict bottom-up structural adjudicator in a recursive survey outline tree. "
        "All child recursive agents under the current parent have returned their realized subtrees. "
        "Your task is to inspect all realized descendants ([Ci], [Ci.j], [Ci.j.k], ...) and resolve "
        "genuine cross-branch semantic redundancy, misplaced topics, abstraction/hierarchy mismatches, "
        "and off-topic drift WITHOUT regenerating subtrees.\n\n"
        "Allowed structural inode operations:\n"
        "1. merge_duplicate: Two nodes (across sibling branches, direct-vs-grandchild, or siblings) cover "
        "substantially overlapping concepts/mechanisms. Merge source_inode into canonical target_inode "
        "(preserving both subtrees & paper evidence). Optional new_title refines target_inode's heading.\n"
        "2. promote_child: A grandchild (source_inode) cuts across multiple sibling containers or sits at "
        "the abstraction level of direct children. Promote source_inode to become a direct child of Parent.\n"
        "3. demote_sibling: A narrow direct child (source_inode) is conceptually a subcategory of a broader "
        "direct sibling container (target_inode). Move source_inode under target_inode.\n"
        "4. move_subtree: A grandchild (source_inode) belongs taxonomically under a different direct sibling "
        "container (target_inode). Move source_inode from its current container into target_inode.\n"
        "5. delete_off_topic: Remove a genuinely off-topic or vacuous node (source_inode).\n\n"
        "Rules:\n"
        "- Use exact inode strings from the Realized Subtree listing.\n"
        "- Apply edits ONLY when there is a real semantic overlap, cross-cutting duplicate, misplaced child, "
        "hierarchy mismatch, or off-topic drift. Do NOT invent cosmetic churn.\n"
        "- If all sibling and cross-branch scopes are already mutually exclusive, well-placed, and "
        "abstraction-consistent, return verdict=\"clean\" and operations=[].\n"
        "Return strict JSON only:\n"
        "{\"verdict\": \"clean\" | \"apply_edits\", \"diagnosis\": \"<1-2 sentences>\", \"operations\": ["
        "{\"op\": \"...\", \"source_inode\": \"...\", \"target_inode\": \"...\", \"new_title\": \"\", \"reason\": \"...\"}]}"
    )
    user_prompt = (
        f"Adjudication Round: {round_idx}/{max_rounds}\n\n"
        f"{subtree_view}\n\n"
        f"Automated Structural & Overlap Signals:\n{hints_block}\n\n"
        f"Edits Already Applied in Earlier Rounds:\n{prior_block}\n\n"
        "Evaluate the realized subtree now and output JSON."
    )
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    response = await chat_completions_create(
        client,
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=CONFIG.adjudication_max_tokens,
        response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    log_llm_response(f"auto_outline_judge_l{parent.level}_r{round_idx}", response)
    raw = (response.choices[0].message.content or "").strip()
    if not raw:
        # Some DeepSeek gateways emit empty content when json_object is combined with disabled thinking;
        # retry once without constrained response_format and parse JSON directly.
        response = await chat_completions_create(
            client,
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max(CONFIG.adjudication_max_tokens, 6144),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response(f"auto_outline_judge_l{parent.level}_r{round_idx}_retry", response)
        raw = (response.choices[0].message.content or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.DOTALL).strip()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        payload = json.loads(m.group(0)) if m else {"verdict": "clean", "diagnosis": "parse fallback", "operations": []}
    if not isinstance(payload, dict):
        return {"verdict": "clean", "diagnosis": "non-dict response", "operations": []}
    return payload


async def _deterministic_fallback_adjudication(
    parent: OutlineNode,
    *,
    max_depth: int,
    conflict_review: list[dict[str, Any]],
    edit_script: list[dict[str, Any]],
) -> None:
    """Offline/fallback deterministic structural resolution over exact and high-overlap concepts."""
    direct_buckets: dict[str, list[tuple[int, OutlineSubtopic]]] = {}
    for idx, subtopic in enumerate(parent.subtopics):
        if not subtopic.is_reference:
            direct_buckets.setdefault(subtopic.concept_key, []).append((idx, subtopic))
    await _resolve_direct_sibling_duplicates(parent, direct_buckets, conflict_review, edit_script)

    grandchild_buckets: dict[str, list[tuple[int, OutlineSubtopic, int, OutlineSubtopic]]] = {}
    for container_idx, container, child_idx, child in _collect_immediate_grandchildren(parent):
        if child.is_reference:
            continue
        grandchild_buckets.setdefault(child.concept_key, []).append(
            (container_idx, container, child_idx, child)
        )

    for concept_key, grand_items in grandchild_buckets.items():
        direct_items = [
            (idx, sub)
            for idx, sub in enumerate(parent.subtopics)
            if sub.concept_key == concept_key and not sub.is_reference
        ]
        if len(grand_items) <= 1 and not direct_items:
            continue
        if grand_items and not direct_items and len(grand_items) > 1:
            await _promote_grandchild_to_parent(
                parent, concept_key, grand_items, max_depth, conflict_review, edit_script
            )
        elif grand_items and direct_items:
            await _merge_direct_and_grandchild(
                parent, concept_key, direct_items, grand_items, max_depth, conflict_review, edit_script
            )

    # Also deterministically resolve high-similarity semantic duplicates across sibling branches
    parent_toks = _title_tokens(parent.topic)
    grandchildren = [
        (c_idx, cont, g_idx, ch)
        for c_idx, cont, g_idx, ch in _collect_immediate_grandchildren(parent)
        if not ch.is_reference and not cont.is_reference
    ]
    fallback_ops: list[dict[str, Any]] = []
    used_inodes: set[str] = set()
    for i in range(len(grandchildren)):
        c_i, cont_i, _, ch_i = grandchildren[i]
        if ch_i.inode_id in used_inodes:
            continue
        tok_i = _content_tokens(ch_i.title, parent_tokens=parent_toks)
        pids_i = _subtopic_paper_id_set(ch_i)
        for j in range(i + 1, len(grandchildren)):
            c_j, cont_j, _, ch_j = grandchildren[j]
            if c_i == c_j or ch_j.inode_id in used_inodes:
                continue
            tok_j = _content_tokens(ch_j.title, parent_tokens=parent_toks)
            pids_j = _subtopic_paper_id_set(ch_j)
            t_ov = len(tok_i & tok_j) / max(1, min(len(tok_i), len(tok_j))) if tok_i and tok_j else 0.0
            p_jac = len(pids_i & pids_j) / max(1, len(pids_i | pids_j)) if pids_i and pids_j else 0.0
            if (t_ov >= 0.65 and len(tok_i & tok_j) >= 2) or p_jac >= 0.50:
                owner, dup = (
                    (ch_i, ch_j)
                    if _subtopic_richness(ch_i) >= _subtopic_richness(ch_j)
                    else (ch_j, ch_i)
                )
                used_inodes.add(dup.inode_id)
                fallback_ops.append(
                    {
                        "op": "merge_duplicate",
                        "source_inode": dup.inode_id,
                        "target_inode": owner.inode_id,
                        "reason": (
                            f"Deterministic cross-branch semantic deduplication (title_overlap={t_ov:.2f}, paper_jaccard={p_jac:.2f})."
                        ),
                    }
                )
    if fallback_ops:
        _apply_adjudication_operations(
            parent,
            fallback_ops,
            round_idx=1,
            max_depth=max_depth,
            conflict_review=conflict_review,
            edit_script=edit_script,
        )


async def resolve_sibling_conflicts(
    parent: OutlineNode,
    *,
    max_depth: int,
) -> tuple[list[OutlineSubtopic], dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Iterative bottom-up parent structural adjudication (Judge_v in SEER Eq. 4)."""
    parent.pre_adjudication_tree = parent.to_nested_dict()

    if not CONFIG.strict_parent_review:
        parent.adjudication_rounds = 0
        parent.concept_table = _collect_node_concepts(parent)
        parent.conflict_review = []
        parent.edit_script = []
        return parent.subtopics, parent.concept_table, [], []

    has_realized_descendants = any(
        sub.child is not None and bool(sub.child.subtopics)
        for sub in parent.subtopics
        if not sub.is_reference
    )
    if not has_realized_descendants:
        # Terminal planning boundary: direct siblings were already validated by
        # _validate_outline_shape + self_critique, and there are no child subtrees
        # to adjudicate. Skip redundant LLM judge calls!
        conflict_review: list[dict[str, Any]] = []
        edit_script: list[dict[str, Any]] = []
        await _deterministic_fallback_adjudication(
            parent,
            max_depth=max_depth,
            conflict_review=conflict_review,
            edit_script=edit_script,
        )
        parent.adjudication_rounds = 1 if edit_script else 0
        parent.concept_table = _collect_node_concepts(parent)
        parent.conflict_review = conflict_review
        parent.edit_script = edit_script
        return parent.subtopics, parent.concept_table, conflict_review, edit_script

    conflict_review = []
    edit_script = []
    max_rounds = max(1, min(6, CONFIG.max_adjudication_rounds))
    rounds_used = 0

    for round_idx in range(1, max_rounds + 1):
        rounds_used = round_idx
        hints = _scan_structural_conflict_hints(parent)
        try:
            if not CONFIG.concept_judge_enabled:
                await _deterministic_fallback_adjudication(
                    parent,
                    max_depth=max_depth,
                    conflict_review=conflict_review,
                    edit_script=edit_script,
                )
                break
            verdict_payload = await _llm_adjudicate_subtree_round(
                parent,
                round_idx=round_idx,
                max_rounds=max_rounds,
                diagnostic_hints=hints,
                prior_edits=edit_script,
            )
            verdict = str(verdict_payload.get("verdict") or "clean").strip().lower()
            ops = verdict_payload.get("operations") or []
            if verdict == "clean" or not isinstance(ops, list) or not ops:
                break
            snap_subtopics = copy.deepcopy(parent.subtopics)
            snap_review_len = len(conflict_review)
            snap_edit_len = len(edit_script)
            applied = _apply_adjudication_operations(
                parent,
                ops,
                round_idx=round_idx,
                max_depth=max_depth,
                conflict_review=conflict_review,
                edit_script=edit_script,
            )
            if applied == 0:
                break
            _collapse_degenerate_containers(parent, edit_script)
            round_edits = edit_script[snap_edit_len:]
            if not _validate_adjudication_commit(parent, snap_subtopics, round_edits):
                logger.warning(
                    "[Judge_v] ValidateCommit rolled back invalid adjudication batch at %s (round %d).",
                    " > ".join(parent.path),
                    round_idx,
                )
                parent.subtopics = snap_subtopics
                del conflict_review[snap_review_len:]
                del edit_script[snap_edit_len:]
                break
        except Exception as exc:
            logger.warning(
                "[Judge_v] LLM adjudication round %d failed at %s (%s); running deterministic fallback.",
                round_idx,
                " > ".join(parent.path),
                exc,
            )
            await _deterministic_fallback_adjudication(
                parent,
                max_depth=max_depth,
                conflict_review=conflict_review,
                edit_script=edit_script,
            )
            _collapse_degenerate_containers(parent, edit_script)
            break

    _collapse_degenerate_containers(parent, edit_script)

    parent.adjudication_rounds = rounds_used
    concept_table = _collect_node_concepts(parent)
    for item in conflict_review:
        concept_key = str(item.get("concept_key") or "")
        if not concept_key or concept_key not in concept_table:
            continue
        owner_inode = item.get("owner_inode")
        owner_path = item.get("owner_path")
        if owner_inode:
            concept_table[concept_key]["owner_inode"] = owner_inode
        if owner_path:
            concept_table[concept_key]["owner_path"] = owner_path
    parent.concept_table = concept_table
    parent.conflict_review = conflict_review
    parent.edit_script = edit_script
    return parent.subtopics, concept_table, conflict_review, edit_script


@dataclass
class _OutlineReactLoopResult:
    final_subtopics: list[OutlineSubtopic] | None
    final_axis: str
    final_coverage: str
    stop_reason: str
    latest_candidate_axes: list[dict[str, str]]
    draft_count: int
    critique_count: int
    messages: list[Any]
    history: list[dict[str, Any]]
    pending_critique: bool
    has_critiqued_latest_draft: bool
    latest_draft_entries: list[dict[str, Any]]
    latest_draft_axis: str
    latest_draft_coverage: str


@dataclass
class _OutlineForceFinalizeResult:
    final_subtopics: list[OutlineSubtopic] | None
    final_axis: str
    final_coverage: str
    stop_reason: str
    latest_candidate_axes: list[dict[str, str]]
    draft_count: int
    critique_count: int
    messages: list[Any]
    history: list[dict[str, Any]]
    pending_critique: bool
    has_critiqued_latest_draft: bool
    latest_draft_entries: list[dict[str, Any]]
    latest_draft_axis: str
    latest_draft_coverage: str


def _compact_outline_history_messages(messages: list[Any], *, keep_recent_tool_msgs: int = 4) -> list[Any]:
    """Compress older voluminous browse/tool outputs in working context; full text stays in shared PaperDB."""
    tool_indices = [
        idx
        for idx, msg in enumerate(messages)
        if isinstance(msg, dict) and msg.get("role") == "tool"
    ]
    # Compact in fixed-size blocks so the compacted prefix only changes once
    # every ``block`` tool messages; per-round sliding compaction rewrote an
    # earlier message on every round and broke provider prompt caching.
    block = max(1, HISTORY_COMPACTION_BLOCK)
    old_count = max(0, len(tool_indices) - keep_recent_tool_msgs)
    old_count = (old_count // block) * block
    cutoff_set = set(tool_indices[:old_count])
    if not cutoff_set:
        return list(messages)
    compacted: list[Any] = []
    for idx, msg in enumerate(messages):
        if idx in cutoff_set and isinstance(msg, dict):
            content = str(msg.get("content") or "")
            if len(content) > 1000:
                short_msg = dict(msg)
                short_msg["content"] = (
                    content[:500].rstrip()
                    + "\n...[older tool output compacted; full source record retained in shared PaperDB]"
                )
                compacted.append(short_msg)
                continue
        compacted.append(msg)
    return compacted


async def _run_outline_react_loop(
    topic: str,
    level: int,
    path: list[str],
    parent_context: str,
    min_target_depth: int,
    max_target_depth: int,
    db: PaperDB,
    client: Any,
    model: str,
    *,
    db_lock: Optional[asyncio.Lock] = None,
) -> _OutlineReactLoopResult:
    """Run the main ReAct loop for outline drafting."""
    run_date = datetime.now().strftime("%Y-%m-%d")
    strict_evidence = level >= max_target_depth
    focus_query = " ".join(dict.fromkeys([topic, *(path[-2:] if path else [])]))
    local_paper_ids: set[str] = {
        p.paper_id for p in db.search(focus_query, 12) if p.paper_id
    }

    messages: list[Any] = [
        {
            "role": "system",
            "content": get_outline_system_prompt(
                run_date,
                level,
                enable_deepxiv_search=CONFIG.enable_deepxiv_search,
                min_depth=min_target_depth,
                max_depth=max_target_depth,
                inject_common_sections=CONFIG.inject_common_sections,
                output_language="auto",
                language_source_text=path[0] if path else topic,
            ),
        },
        {
            "role": "user",
            "content": build_outline_user_prompt(
                topic,
                level,
                path,
                parent_context,
                enable_deepxiv_search=CONFIG.enable_deepxiv_search,
                min_depth=min_target_depth,
                max_depth=max_target_depth,
                inject_common_sections=CONFIG.inject_common_sections,
                output_language="auto",
                language_source_text=path[0] if path else topic,
            ),
        },
    ]
    history: list[dict[str, Any]] = []
    final_subtopics: list[OutlineSubtopic] | None = None
    final_axis: str = ""
    final_coverage: str = ""
    stop_reason = "max_rounds_exhausted"

    pending_critique = False
    has_critiqued_latest_draft = False
    latest_draft_entries: list[dict[str, Any]] = []
    latest_draft_axis: str = ""
    latest_draft_coverage: str = ""
    latest_candidate_axes: list[dict[str, str]] = []
    draft_count = 0
    critique_count = 0
    consecutive_empty_turns = 0

    for round_idx in range(1, CONFIG.max_rounds + 1):
        state_lines = [
            _build_state_block(
                db,
                round_idx,
                strict_evidence,
                focus_query=focus_query,
                local_paper_ids=local_paper_ids,
            ),
            "",
            f"Depth budget: current_level={level}, min_depth={min_target_depth}, max_depth={max_target_depth}.",
            f"Workflow state: drafts={draft_count}, critiques={critique_count}, "
            f"pending_critique={pending_critique}, can_finalize={has_critiqued_latest_draft}.",
        ]
        if pending_critique:
            state_lines.append(
                "You owe a self_critique on the latest draft right now. No other tool call will be accepted."
            )
        round_messages = _compact_outline_history_messages(messages) + [
            {"role": "system", "content": "\n".join(state_lines)}
        ]
        round_tools = _outline_tools_for_round(
            round_idx=round_idx,
            max_rounds=CONFIG.max_rounds,
            pending_critique=pending_critique,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
            has_latest_draft=bool(latest_draft_entries),
        )
        round_tool_choice: Any = _outline_tool_choice_for_round(
            round_idx=round_idx,
            max_rounds=CONFIG.max_rounds,
            pending_critique=pending_critique,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
            has_latest_draft=bool(latest_draft_entries),
        )
        response = await chat_completions_create(
            client,
            model=model,
            messages=round_messages,
            tools=round_tools,
            tool_choice=round_tool_choice,
            temperature=CONFIG.search_temperature,
            max_tokens=CONFIG.search_max_tokens,
        )
        log_llm_response(f"auto_outline_l{level}", response)
        choice = response.choices[0]
        message = choice.message
        tool_calls = extract_tool_calls_from_message(message)
        assistant_text = (message.content or "").strip()

        messages.append(message)

        if not tool_calls:
            consecutive_empty_turns += 1
            if consecutive_empty_turns >= 2:
                history.append(
                    {
                        "round": round_idx,
                        "action": "early_break_consecutive_no_tool",
                        "assistant_text": assistant_text,
                    }
                )
                break
            if pending_critique:
                nudge = (
                    "No tool call emitted. You still owe a self_critique on the most recent draft. "
                    "Call self_critique now."
                )
            else:
                nudge = (
                    "No valid tool call was emitted. Continue the ReAct process: search, browse, "
                    "submit_outline_draft, self_critique, then finalize_outline when ready."
                )
            messages.append({"role": "user", "content": nudge})
            history.append(
                {
                    "round": round_idx,
                    "action": "nudge",
                    "assistant_text": assistant_text,
                    "content": nudge,
                }
            )
            continue

        consecutive_empty_turns = 0
        turn_details: dict[str, Any] = {
            "round": round_idx,
            "assistant_text": assistant_text,
            "finish_reason": getattr(choice, "finish_reason", ""),
            "tool_calls": [],
        }
        finalize_event: dict[str, Any] | None = None

        for tc in tool_calls:
            parsed_args = parse_tool_args(tc.function.arguments)
            tc_id, name, result_str, raw_results, browse_update, outline_event = await _exec_tool_call(
                tc,
                db,
                topic,
                strict_evidence=strict_evidence,
                pending_critique=pending_critique,
                has_critiqued_latest_draft=has_critiqued_latest_draft,
                latest_draft_entries=latest_draft_entries,
                latest_draft_axis=latest_draft_axis,
                latest_draft_coverage=latest_draft_coverage,
                latest_candidate_axes=latest_candidate_axes,
                db_lock=db_lock,
            )
            if raw_results:
                new_papers = [search_tools.dict_to_paper(item) for item in raw_results if item.get("title")]
                for p in new_papers:
                    if p.paper_id:
                        local_paper_ids.add(p.paper_id)
                if db_lock is not None:
                    async with db_lock:
                        db.bulk_add(new_papers)
                else:
                    db.bulk_add(new_papers)
            if browse_update is not None:
                local_paper_ids.add(browse_update[0])
                if db_lock is not None:
                    async with db_lock:
                        db.update_full_text(browse_update[0], browse_update[1])
                else:
                    db.update_full_text(browse_update[0], browse_update[1])

            messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_str})
            turn_details["tool_calls"].append(
                {
                    "name": name,
                    "arguments": parsed_args,
                    "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                    "db_size": len(db),
                }
            )

            if outline_event is None:
                continue
            kind = outline_event.get("kind")
            if kind == "draft_accepted":
                draft_count += 1
                disable_sc = os.getenv("SURVEY_DISABLE_SELF_CRITIQUE", "0").strip().lower() in {"1", "true", "yes", "on"}
                pending_critique = not disable_sc
                has_critiqued_latest_draft = disable_sc
                latest_draft_entries = list(outline_event.get("entries") or [])
                latest_draft_axis = str(outline_event.get("taxonomy_axis") or "")
                latest_draft_coverage = str(outline_event.get("coverage_note") or "")
                latest_candidate_axes = list(outline_event.get("candidate_axes") or [])
            elif kind == "critique":
                critique_count += 1
                pending_critique = False
                has_critiqued_latest_draft = True
            elif kind == "critique_and_auto_finalize":
                critique_count += 1
                pending_critique = False
                has_critiqued_latest_draft = True
                finalize_event = outline_event
            elif kind == "finalize_accepted":
                finalize_event = outline_event

        history.append(turn_details)

        if finalize_event is not None:
            final_subtopics = list(finalize_event["subtopics"])
            final_axis = str(finalize_event.get("taxonomy_axis") or "")
            final_coverage = str(finalize_event.get("coverage_note") or "")
            stop_reason = (
                "auto_finalized_after_ready_critique"
                if finalize_event.get("kind") == "critique_and_auto_finalize"
                else "finalize_outline_accepted"
            )
            break

    return _OutlineReactLoopResult(
        final_subtopics=final_subtopics,
        final_axis=final_axis,
        final_coverage=final_coverage,
        stop_reason=stop_reason,
        latest_candidate_axes=latest_candidate_axes,
        draft_count=draft_count,
        critique_count=critique_count,
        messages=messages,
        history=history,
        pending_critique=pending_critique,
        has_critiqued_latest_draft=has_critiqued_latest_draft,
        latest_draft_entries=latest_draft_entries,
        latest_draft_axis=latest_draft_axis,
        latest_draft_coverage=latest_draft_coverage,
    )


async def _force_finalize_outline(
    *,
    topic: str,
    level: int,
    db: PaperDB,
    client: Any,
    model: str,
    messages: list[Any],
    strict_evidence: bool,
    pending_critique: bool,
    has_critiqued_latest_draft: bool,
    latest_draft_entries: list[dict[str, Any]],
    latest_draft_axis: str,
    latest_draft_coverage: str,
    draft_count: int,
    critique_count: int,
    history: list[dict[str, Any]],
    min_target_depth: int,
    max_target_depth: int,
) -> _OutlineForceFinalizeResult:
    """Run a single forced-finalize LLM turn when the normal loop did not finalize."""
    final_subtopics: list[OutlineSubtopic] | None = None
    final_axis = latest_draft_axis
    final_coverage = latest_draft_coverage
    stop_reason = "forced_finalize_outline_accepted"
    latest_candidate_axes: list[dict[str, str]] = []

    if not latest_draft_entries:
        forced_tool_name = "submit_outline_draft"
        force_prompt = (
            "The search budget is exhausted. Search and browse are unavailable. "
            f"Call submit_outline_draft now with a concise 4-{CONFIG.max_subtopics}-entry "
            "taxonomy under one taxonomy_axis. Do not attach paper_ids."
        )
    elif pending_critique:
        forced_tool_name = "self_critique"
        force_prompt = (
            "The search budget is exhausted. Call self_critique now for the latest "
            "accepted outline draft."
        )
    else:
        forced_tool_name = "finalize_outline"
        force_prompt = (
            "The search budget is exhausted. Call finalize_outline now using the latest "
            "accepted and critiqued taxonomy."
        )
    forced_tools = _outline_tools_named(forced_tool_name)
    try:
        response = await chat_completions_create(
            client,
            model=model,
            messages=list(messages)
            + [
                {"role": "system", "content": _build_state_block(db, CONFIG.max_rounds + 1, strict_evidence)},
                {"role": "user", "content": force_prompt},
            ],
            tools=forced_tools,
            tool_choice={"type": "function", "function": {"name": forced_tool_name}},
            temperature=0.0,
            max_tokens=CONFIG.force_submit_max_tokens,
        )
        log_llm_response(f"auto_outline_force_l{level}", response)
        forced_message = response.choices[0].message
        forced_tool_calls = extract_tool_calls_from_message(forced_message)
        forced_assistant_text = (forced_message.content or "").strip()
        if forced_tool_calls:
            messages.append(forced_message)
            forced_round = {
                "round": len(history) + 1,
                "action": "forced_finalize_outline",
                "assistant_text": forced_assistant_text,
                "finish_reason": getattr(response.choices[0], "finish_reason", ""),
                "tool_calls": [],
            }
            for tc in forced_tool_calls:
                parsed_args = parse_tool_args(tc.function.arguments)
                tc_id, name, result_str, raw_results, browse_update, outline_event = await _exec_tool_call(
                    tc,
                    db,
                    topic,
                    strict_evidence=strict_evidence,
                    pending_critique=pending_critique,
                    has_critiqued_latest_draft=has_critiqued_latest_draft,
                    latest_draft_entries=latest_draft_entries,
                    latest_draft_axis=latest_draft_axis,
                    latest_draft_coverage=latest_draft_coverage,
                )
                if raw_results:
                    new_papers = [search_tools.dict_to_paper(item) for item in raw_results if item.get("title")]
                    db.bulk_add(new_papers)
                if browse_update is not None:
                    paper = db.get(browse_update[0])
                    if paper is not None:
                        paper.full_text = browse_update[1]

                messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_str})
                forced_round["tool_calls"].append(
                    {
                        "name": name,
                        "arguments": parsed_args,
                        "result_preview": result_str[:TOOL_RESULT_PREVIEW_MAX_CHARS],
                        "db_size": len(db),
                    }
                )
                if outline_event is None:
                    # Salvage well-formed entries from forced submit_outline_draft even if
                    # auxiliary axis-comparison metadata had a minor validation mismatch!
                    if (
                        name == "submit_outline_draft"
                        and isinstance(parsed_args, dict)
                        and parsed_args.get("entries")
                        and not latest_draft_entries
                    ):
                        norm_entries, shape_errs = _coerce_outline_entries(parsed_args.get("entries"))
                        if not shape_errs and len(norm_entries) >= CONFIG.min_subtopics:
                            latest_draft_entries = list(norm_entries)
                            latest_draft_axis = str(parsed_args.get("taxonomy_axis") or latest_draft_axis or "")
                            latest_draft_coverage = str(parsed_args.get("coverage_note") or latest_draft_coverage or "")
                    continue
                kind = outline_event.get("kind")
                if kind == "draft_accepted":
                    draft_count += 1
                    disable_sc = os.getenv("SURVEY_DISABLE_SELF_CRITIQUE", "0").strip().lower() in {"1", "true", "yes", "on"}
                    pending_critique = not disable_sc
                    has_critiqued_latest_draft = disable_sc
                    latest_draft_entries = list(outline_event.get("entries") or [])
                    latest_draft_axis = str(outline_event.get("taxonomy_axis") or "")
                    latest_draft_coverage = str(outline_event.get("coverage_note") or "")
                    latest_candidate_axes = list(outline_event.get("candidate_axes") or [])
                elif kind == "critique":
                    critique_count += 1
                    pending_critique = False
                    has_critiqued_latest_draft = True
                elif kind in {"finalize_accepted", "critique_and_auto_finalize"}:
                    final_subtopics = list(outline_event["subtopics"])
                    final_axis = str(outline_event.get("taxonomy_axis") or "")
                    final_coverage = str(outline_event.get("coverage_note") or "")
                    stop_reason = "forced_finalize_outline_accepted"
            forced_round["accepted"] = final_subtopics is not None
            history.append(forced_round)
    except Exception as exc:
        history.append(
            {
                "round": len(history) + 1,
                "action": "forced_finalize_outline_error",
                "assistant_text": "",
                "error": str(exc),
                "db_size": len(db),
            }
        )

    return _OutlineForceFinalizeResult(
        final_subtopics=final_subtopics,
        final_axis=final_axis,
        final_coverage=final_coverage,
        stop_reason=stop_reason,
        latest_candidate_axes=latest_candidate_axes,
        draft_count=draft_count,
        critique_count=critique_count,
        messages=messages,
        history=history,
        pending_critique=pending_critique,
        has_critiqued_latest_draft=has_critiqued_latest_draft,
        latest_draft_entries=latest_draft_entries,
        latest_draft_axis=latest_draft_axis,
        latest_draft_coverage=latest_draft_coverage,
    )


def _build_outline_agent_run(
    *,
    topic: str,
    level: int,
    path: list[str],
    final_subtopics: list[OutlineSubtopic],
    final_axis: str,
    final_coverage: str,
    stop_reason: str,
    latest_candidate_axes: list[dict[str, str]],
    draft_count: int,
    critique_count: int,
    history: list[dict[str, Any]],
    db: PaperDB,
    model: str,
    t0: float,
    out_dir: Optional[Path],
) -> OutlineAgentRun:
    """Bind papers, build the final node, optionally write a trace, and return the run."""
    bound_subtopics = _bind_papers_to_subtopics(final_subtopics, db)
    final_node = OutlineNode(
        topic=topic,
        level=level,
        path=path,
        subtopics=bound_subtopics,
        concept_table=_collect_node_concepts(OutlineNode(topic=topic, level=level, path=path, subtopics=bound_subtopics)),
        conflict_review=[],
    )

    trace_path = ""
    if out_dir is not None and CONFIG.trace_write_enabled:
        trace_payload = {
            "taxonomy_axis": final_axis,
            "coverage_note": final_coverage,
            "candidate_axes": latest_candidate_axes,
            "draft_count": draft_count,
            "critique_count": critique_count,
            "recursion_review": _collect_recursion_review(final_node),
            **final_node.to_dict(),
        }
        trace = _write_trace(
            out_dir=out_dir,
            topic=topic,
            level=level,
            path=path,
            history=history,
            result=trace_payload,
            model=model,
            elapsed=time.time() - t0,
        )
        trace_path = str(trace)

    return OutlineAgentRun(
        node=final_node,
        rounds_used=len(history),
        stop_reason=stop_reason,
        history=history,
        trace_path=trace_path,
    )


async def run_outline_react_agent(
    topic: str,
    *,
    level: int = 1,
    path: Optional[list[str]] = None,
    parent_context: str = "",
    out_dir: Optional[Path] = None,
    min_depth: Optional[int] = None,
    target_depth: Optional[int] = None,
    shared_db: Optional[PaperDB] = None,
    db_lock: Optional[asyncio.Lock] = None,
) -> OutlineAgentRun:
    if not topic or not topic.strip():
        raise ValueError("topic must be a non-empty string")

    path = list(path or [topic])
    db = shared_db if shared_db is not None else PaperDB(enable_dense=False)
    client, model = get_outline_client()
    min_target_depth = min_depth if min_depth is not None else CONFIG.min_depth
    max_target_depth = target_depth if target_depth is not None else CONFIG.max_depth
    strict_evidence = level >= max_target_depth
    t0 = time.time()

    loop_result = await _run_outline_react_loop(
        topic=topic,
        level=level,
        path=path,
        parent_context=parent_context,
        min_target_depth=min_target_depth,
        max_target_depth=max_target_depth,
        db=db,
        client=client,
        model=model,
        db_lock=db_lock,
    )

    final_subtopics = loop_result.final_subtopics
    final_axis = loop_result.final_axis
    final_coverage = loop_result.final_coverage
    stop_reason = loop_result.stop_reason
    latest_candidate_axes = loop_result.latest_candidate_axes
    draft_count = loop_result.draft_count
    critique_count = loop_result.critique_count
    messages = loop_result.messages
    history = loop_result.history
    pending_critique = loop_result.pending_critique
    has_critiqued_latest_draft = loop_result.has_critiqued_latest_draft
    latest_draft_entries = loop_result.latest_draft_entries
    latest_draft_axis = loop_result.latest_draft_axis
    latest_draft_coverage = loop_result.latest_draft_coverage

    if final_subtopics is None and latest_draft_entries:
        recovered = _coerce_subtopics_from_entries(latest_draft_entries, db)
        if len(recovered) >= CONFIG.min_subtopics:
            final_subtopics = recovered[: CONFIG.max_subtopics]
            final_axis = latest_draft_axis or final_axis
            final_coverage = latest_draft_coverage or final_coverage
            stop_reason = "forced_finalize_from_latest_draft"
            history.append(
                {
                    "round": len(history) + 1,
                    "action": "forced_finalize_from_latest_draft",
                    "reason": (
                        "ReAct loop did not reach finalize_outline within max_rounds; "
                        "promoted the latest accepted draft directly instead of issuing "
                        "another LLM finalize turn."
                    ),
                    "subtopics": [s.title for s in final_subtopics],
                    "taxonomy_axis": final_axis,
                    "db_size": len(db),
                }
            )

    if final_subtopics is None:
        force_result = await _force_finalize_outline(
            topic=topic,
            level=level,
            db=db,
            client=client,
            model=model,
            messages=messages,
            strict_evidence=strict_evidence,
            pending_critique=pending_critique,
            has_critiqued_latest_draft=has_critiqued_latest_draft,
            latest_draft_entries=latest_draft_entries,
            latest_draft_axis=latest_draft_axis,
            latest_draft_coverage=latest_draft_coverage,
            draft_count=draft_count,
            critique_count=critique_count,
            history=history,
            min_target_depth=min_target_depth,
            max_target_depth=max_target_depth,
        )
        final_subtopics = force_result.final_subtopics
        final_axis = force_result.final_axis
        final_coverage = force_result.final_coverage
        stop_reason = force_result.stop_reason
        latest_candidate_axes = force_result.latest_candidate_axes
        draft_count = force_result.draft_count
        critique_count = force_result.critique_count
        messages = force_result.messages
        history = force_result.history
        pending_critique = force_result.pending_critique
        has_critiqued_latest_draft = force_result.has_critiqued_latest_draft
        latest_draft_entries = force_result.latest_draft_entries
        latest_draft_axis = force_result.latest_draft_axis
        latest_draft_coverage = force_result.latest_draft_coverage

    if final_subtopics is None and latest_draft_entries:
        recovered = _coerce_subtopics_from_entries(latest_draft_entries, db)
        if len(recovered) >= CONFIG.min_subtopics:
            final_subtopics = recovered[: CONFIG.max_subtopics]
            final_axis = latest_draft_axis or final_axis
            final_coverage = latest_draft_coverage or final_coverage
            stop_reason = "forced_finalize_from_forced_draft"
            history.append(
                {
                    "round": len(history) + 1,
                    "action": "forced_finalize_from_forced_draft",
                    "reason": (
                        "Forced LLM turn produced a draft but did not reach "
                        "finalize_outline; promoted that draft directly to avoid "
                        "the global fallback taxonomy."
                    ),
                    "subtopics": [s.title for s in final_subtopics],
                    "taxonomy_axis": final_axis,
                    "db_size": len(db),
                }
            )

    if final_subtopics is None:
        fallback_subtopics = _fallback_outline_from_db(
            topic,
            db,
            last_entries=latest_draft_entries,
            nested=level > 1,
        )
        if fallback_subtopics:
            final_subtopics = fallback_subtopics
            final_axis = latest_draft_axis or "fallback (unspecified)"
            final_coverage = latest_draft_coverage or (
                "Synthesized from accumulated search results because the ReAct loop "
                "did not finalize a valid outline."
            )
            stop_reason = "fallback_outline_from_intermediate_state"
            history.append(
                {
                    "round": len(history) + 1,
                    "action": "fallback_outline",
                    "reason": (
                        "The ReAct loop did not finalize a valid outline; "
                        "recovered a taxonomy from the latest draft and PaperDB."
                    ),
                    "subtopics": [subtopic.title for subtopic in fallback_subtopics],
                    "db_size": len(db),
                }
            )
        else:
            raise RuntimeError(
                f"Outline agent failed to produce a valid outline for topic '{topic}' within {CONFIG.max_rounds} rounds."
            )

    return _build_outline_agent_run(
        topic=topic,
        level=level,
        path=path,
        final_subtopics=final_subtopics,
        final_axis=final_axis,
        final_coverage=final_coverage,
        stop_reason=stop_reason,
        latest_candidate_axes=latest_candidate_axes,
        draft_count=draft_count,
        critique_count=critique_count,
        history=history,
        db=db,
        model=model,
        t0=t0,
        out_dir=out_dir,
    )


async def build_outline_tree(
    topic: str,
    *,
    min_depth: Optional[int] = None,
    max_depth: Optional[int] = None,
    out_dir: Optional[Path] = None,
    parent_context: str = "",
    path: Optional[list[str]] = None,
    shared_db: Optional[PaperDB] = None,
    db_lock: Optional[asyncio.Lock] = None,
    budget_ledger: Optional[_TreeBudgetLedger] = None,
    _is_root_call: bool = True,
) -> OutlineNode:
    min_target_depth = min_depth if min_depth is not None else CONFIG.min_depth
    target_depth = max_depth if max_depth is not None else CONFIG.max_depth
    root_path = list(path or [topic])
    root_topic = root_path[0] if root_path else topic

    # Persistent shared literature memory M across the entire recursion tree!
    if shared_db is None:
        shared_db = PaperDB(enable_dense=False)
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            shared_db.attach_jsonl(out_dir / "papers.jsonl")
    if db_lock is None:
        db_lock = asyncio.Lock()

    try:
        run = await run_outline_react_agent(
            topic,
            level=len(root_path),
            path=root_path,
            parent_context=parent_context,
            out_dir=out_dir,
            min_depth=min_target_depth,
            target_depth=target_depth,
            shared_db=shared_db,
            db_lock=db_lock,
        )
    except Exception as exc:
        if not _is_root_call:
            print(
                f"[OutlineTree] nested planner failed for '{topic}' (level={len(root_path)}): "
                f"{exc}; rolling back to terminal leaf."
            )
            return OutlineNode(topic=topic, level=len(root_path), path=root_path, subtopics=[])
        raise
    node = run.node
    current_level = len(root_path)

    if budget_ledger is None and _is_root_call:
        budget_ledger = _TreeBudgetLedger(
            max_total_leaves=CONFIG.max_total_leaves,
            max_planning_calls=CONFIG.max_planning_calls,
            reserved_leaves=len(node.subtopics),
            planning_calls=1,
        )

    if current_level >= target_depth:
        for subtopic in node.subtopics:
            decision = _decide_recurse_subtopic(
                subtopic,
                child_level=current_level + 1,
                min_depth=min_target_depth,
                max_depth=target_depth,
            )
            subtopic.recursion_action = str(decision["action"])
            subtopic.recursion_trigger = str(decision["trigger"])
            subtopic.recursion_reason = str(decision["reason"])
        (
            node.subtopics,
            node.concept_table,
            node.conflict_review,
            node.edit_script,
        ) = await resolve_sibling_conflicts(node, max_depth=target_depth)
        if _is_root_call:
            node.tree_stats = node.compute_tree_stats()
        return node

    current_topic_background = node.topic
    child_lvl_next = current_level + 1
    apply_ev_guard = _should_apply_evidence_density_guard(
        shared_db, child_level=child_lvl_next
    )
    req_ev_next = _required_evidence_to_expand(child_lvl_next) if apply_ev_guard else 0
    evidence_counts: dict[str, Optional[int]] = {}
    decisions: list[tuple[int, OutlineSubtopic, list[str], dict[str, Any]]] = []
    for idx, subtopic in enumerate(node.subtopics):
        child_path = root_path + [subtopic.title]
        ev_cnt = (
            _count_subtopic_evidence_papers(subtopic, shared_db, root_topic=root_topic)
            if apply_ev_guard
            else None
        )
        evidence_counts[subtopic.inode_id] = ev_cnt
        decision = _decide_recurse_subtopic(
            subtopic,
            child_level=len(child_path),
            min_depth=min_target_depth,
            max_depth=target_depth,
            evidence_count=ev_cnt,
            min_evidence_papers=req_ev_next if apply_ev_guard else None,
        )
        decisions.append((idx, subtopic, child_path, decision))

    # Root safety floor: if root (level 1) has max_depth >= 2 and the agent marked 0 chapters
    # broad/expand, expand the top evidence-backed chapters so broad surveys do not collapse
    # to a flat list while narrow corpora with sparse branches avoid over-fragmentation.
    if (
        current_level == 1
        and target_depth >= 2
        and decisions
        and not any(bool(d[3]["recurse"]) for d in decisions)
    ):
        promotable = [
            item
            for item in decisions
            if not apply_ev_guard
            or (evidence_counts.get(item[1].inode_id) or 0) >= req_ev_next
        ]
        ranked_root = sorted(
            promotable,
            key=lambda item: (
                evidence_counts.get(item[1].inode_id) or 0,
                len(item[1].expected_child_axes),
                len(item[1].rationale or ""),
            ),
            reverse=True,
        )
        for idx, subtopic, _cp, dec in ranked_root[: min(3, len(ranked_root))]:
            subtopic.expand = True
            subtopic.granularity = "broad"
            dec["recurse"] = True
            dec["action"] = "recurse"
            dec["trigger"] = "root_min_hierarchy_floor"
            dec["reason"] = "Promoted top evidence-backed root chapter for hierarchical decomposition."

    # Level >= 2 branch expansion budget cap: allow adaptive uneven depth while preventing
    # runaway leaf explosion when an agent marks every subsection broad.
    if current_level >= 2 and CONFIG.max_expanded_children_per_node > 0:
        agent_expanded = [
            item
            for item in decisions
            if bool(item[3]["recurse"]) and item[3]["trigger"] == "agent_expand_broad"
        ]
        if len(agent_expanded) > CONFIG.max_expanded_children_per_node:
            ranked_sub = sorted(
                agent_expanded,
                key=lambda item: (
                    evidence_counts.get(item[1].inode_id) or len(item[1].papers),
                    len(item[1].expected_child_axes),
                    len(item[1].rationale or ""),
                ),
                reverse=True,
            )
            keep_ids = {
                item[1].inode_id
                for item in ranked_sub[: CONFIG.max_expanded_children_per_node]
            }
            for _idx, subtopic, _cp, dec in agent_expanded:
                if subtopic.inode_id not in keep_ids:
                    dec["recurse"] = False
                    dec["action"] = "stop"
                    dec["trigger"] = "agent_stop_branch_budget_cap"
                    dec["reason"] = (
                        f"Capped at max_expanded_children_per_node={CONFIG.max_expanded_children_per_node} "
                        "to keep adaptive tree expansion focused on the broadest branches."
                    )

    # Global leaf & planning budget reservation (Paper Eq. 2-3): prioritize
    # highest-coverage/broadest branches and reserve expected net leaf delta
    # atomically before launching concurrent child planners.
    est_delta = (
        max(1, (CONFIG.min_subtopics + CONFIG.max_subtopics) // 2 - 1)
        if target_depth >= 3
        else max(1, CONFIG.min_subtopics - 1)
    )
    if budget_ledger is not None:
        eligible = [item for item in decisions if bool(item[3]["recurse"])]
        ranked_eligible = sorted(
            eligible,
            key=lambda item: (
                1 if item[3]["trigger"] in ("min_depth_floor", "root_min_hierarchy_floor") else 0,
                evidence_counts.get(item[1].inode_id) or len(item[1].papers),
                len(item[1].expected_child_axes),
                len(item[1].rationale or ""),
            ),
            reverse=True,
        )
        reserved_ids: set[str] = set()
        for _idx, subtopic, _cp, dec in ranked_eligible:
            if budget_ledger.try_reserve(est_delta):
                reserved_ids.add(subtopic.inode_id)
            else:
                dec["recurse"] = False
                dec["action"] = "stop"
                dec["trigger"] = "global_leaf_budget_cap"
                dec["reason"] = (
                    f"Stopped expansion under global budget "
                    f"(B_leaf={budget_ledger.max_total_leaves}, B_plan={budget_ledger.max_planning_calls})."
                )
    else:
        reserved_ids = {item[1].inode_id for item in decisions if bool(item[3]["recurse"])}

    semaphore = asyncio.Semaphore(max(1, CONFIG.child_concurrency))

    async def _expand_child(subtopic: OutlineSubtopic, child_path: list[str]) -> OutlineNode:
        async with semaphore:
            child_parent_context = (
                f"Root topic: {root_topic}\n"
                f"Ancestor path: {' > '.join(root_path)}\n"
                f"Current level topic: {current_topic_background}\n"
                f"Parent topic: {subtopic.title}\n"
                f"Parent topic explanation: {subtopic.rationale}"
            )
            child_node = await build_outline_tree(
                subtopic.title,
                min_depth=min_target_depth,
                max_depth=target_depth,
                out_dir=out_dir,
                parent_context=child_parent_context,
                path=child_path,
                shared_db=shared_db,
                db_lock=db_lock,
                budget_ledger=budget_ledger,
                _is_root_call=False,
            )
            if budget_ledger is not None and subtopic.inode_id in reserved_ids:
                if child_node.subtopics:
                    budget_ledger.reconcile(est_delta, max(0, len(child_node.subtopics) - 1))
                else:
                    budget_ledger.release(est_delta)
            return child_node

    expand_tasks: list[tuple[OutlineSubtopic, asyncio.Task[OutlineNode]]] = []
    for _idx, subtopic, child_path, decision in decisions:
        subtopic.recursion_action = str(decision["action"])
        subtopic.recursion_trigger = str(decision["trigger"])
        subtopic.recursion_reason = str(decision["reason"])
        if bool(decision["recurse"]):
            task = asyncio.create_task(_expand_child(subtopic, child_path))
            expand_tasks.append((subtopic, task))

    if expand_tasks:
        completed_children = await asyncio.gather(*(task for _, task in expand_tasks))
        for (subtopic, _), child in zip(expand_tasks, completed_children):
            if child.subtopics:
                subtopic.child = child
            else:
                subtopic.child = None
                subtopic.recursion_action = "stop"
                subtopic.recursion_trigger = "nested_rollback_leaf"
                subtopic.recursion_reason = "Nested planner returned empty/failed; rolled back to terminal leaf."

    (
        node.subtopics,
        node.concept_table,
        node.conflict_review,
        node.edit_script,
    ) = await resolve_sibling_conflicts(node, max_depth=target_depth)
    edits_before_reexpand = len(node.edit_script)
    await _repair_moved_nodes_after_resolution(
        node,
        root_topic=root_topic,
        current_topic_background=current_topic_background,
        min_target_depth=min_target_depth,
        target_depth=target_depth,
        out_dir=out_dir,
        shared_db=shared_db,
        db_lock=db_lock,
        budget_ledger=budget_ledger,
    )
    if len(node.edit_script) > edits_before_reexpand and CONFIG.strict_parent_review:
        await _deterministic_fallback_adjudication(
            node,
            max_depth=target_depth,
            conflict_review=node.conflict_review,
            edit_script=node.edit_script,
        )
    _collapse_degenerate_containers(node, node.edit_script)
    node.concept_table = _collect_node_concepts(node)
    if _is_root_call:
        node.tree_stats = node.compute_tree_stats()
        if out_dir is not None:
            shared_db.dump_jsonl(out_dir / "papers.jsonl")
    return node
