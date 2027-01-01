"""Phase 3 — concurrent leaf writing + assembly + global reference list.

Differences from the v1 draft pipeline:

  - leaves are written in parallel with a configurable semaphore;
  - per-leaf checklist context is forwarded into the writer prompt;
  - duplicate-heading warnings are collected and surfaced as a sidecar file;
  - a *partial report* is sent to ``on_event`` after every completed leaf
    so the orchestrator can stream progress to a UI;
  - inline ``[N]`` citations are converted to ``[[N]](url)`` once a link is
    available; the global reference list is appended at the end.
"""

from __future__ import annotations
from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)

import asyncio
import argparse
import copy
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from seer.pipeline.helpers import (
    load_phase1_context,
    load_phase2_context,
    load_question_from_run_dir,
    save_phase3_artifacts,
)
from seer.pipeline.contracts import build_draft_document, build_section_id
from seer.utils.llm import (
    get_citation_judge_client,
    get_markdown_client,
    get_multimodal_client,
)
from seer.agents.draft_leaf import (
    DraftLeafAgentResult,
    DraftLeafValidationError,
    run_draft_leaf_agent,
    rewrite_local_citations_to_global,
)
from seer.pipeline.citation_repair import (
    CitationGroundingBudget,
    build_citation_audit_document_selective as build_citation_audit_document,
    ground_and_repair_leaf_selective as ground_and_repair_leaf,
)
from seer.pipeline.citation_guard import (
    compute_grounding_quality_metrics,
    evaluate_local_quality_guard,
)
from seer.pipeline.postprocess import (
    _add_hyperlinks,
    _build_reference_list,
    build_global_ref_map,
    build_valid_section_numbers,
    find_future_arxiv_ids,
    find_survey_artifacts,
    generate_title_and_abstract,
    global_polish_sections,
    polish_leaf,
    remap_section_cross_references,
    sanitize_survey_markdown,
    summarize_leaf,
)
from seer.prompts.draft_leaf import build_draft_leaf_extra_system_prompt
from seer.utils.cache import cache_get, cache_set, stable_key
from seer.prompts.draft_post import is_conclusion_leaf, is_introduction_leaf
from seer.prompts.language import resolve_output_language
from seer.pipeline.artifacts import (
    add_common_survey_sections,
    add_common_survey_sections_with_mapping,
    infer_topic,
    load_phase3_outline,
    load_seed_paper_db,
    refresh_common_section_paper_ids,
)

from seer.core.config import CONFIG
from seer.schemas.outline import Outline, OutlineLeaf
from seer.retrieval.paper_db import PaperDB
from seer.tools.multimodal import expand_mm_markers, strip_mm_markers
from seer.core.token_usage import configure_task_token_usage


logger = logging.getLogger("survey_phase3")

# A single leaf that cannot pass the submit gates (or that dies on a transport
# error) used to abort the whole topic through `raise errors[0]`, discarding
# every other drafted section -- a 116-leaf run has been lost to one leaf.
# Failed leaves are now logged, recorded in `draft-leaf-failures.json` and left
# out of the report. Set SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE=1 to restore the
# old abort-on-first-failure behaviour.
DRAFT_ABORT_ON_LEAF_FAILURE = (
    str(os.getenv("SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE", "0")).strip().lower()
    in ("1", "true", "yes", "on")
)
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)

@dataclass
class Phase3Result:
    report: str
    leaf_contents: list[tuple[OutlineLeaf, str]] = field(default_factory=list)
    quality_warnings: list[str] = field(default_factory=list)
    mm_records: list[dict] = field(default_factory=list)
    used_reference_numbers: list[int] = field(default_factory=list)
    draft_payload: dict = field(default_factory=dict)
    title: str = ""
    abstract: str = ""
    report_path: Optional[Path] = None
    draft_path: Optional[Path] = None


def _leaf_key(leaf: OutlineLeaf) -> str:
    return f"{leaf.h1}||{leaf.h2}||{leaf.h3}"

def _trace_slug(text: str, limit: int = 90) -> str:
    slug = re.sub(r"[^0-9A-Za-z_\-]+", "-", text or "").strip("-")
    return (slug[:limit].strip("-") or "section").lower()


def _section_trace_path(run_dir: Path | None, idx: int, leaf: OutlineLeaf) -> Path | None:
    if run_dir is None:
        return None
    return run_dir / "draft-traces" / f"section-{idx:03d}-{_trace_slug(leaf.path)}.json"


def _write_error_trace(path: Path | None, idx: int, leaf: OutlineLeaf, error: Exception) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {}
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(existing, dict):
                    payload = existing
            except (OSError, json.JSONDecodeError):
                pass
        if payload.get("kind") != "draft_leaf_agent_trace":
            payload = {
                "kind": "write_leaf_trace",
                "leaf": {
                    "path": leaf.path,
                    "h1": leaf.h1,
                    "h2": leaf.h2,
                    "h3": leaf.h3,
                    "brief": leaf.brief,
                    "paper_ids": list(leaf.paper_ids),
                    "paper_count": len(leaf.paper_ids),
                },
            }
        payload["status"] = "error"
        payload["section_index"] = idx
        payload["error"] = repr(error)
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _normalize_leaf_path_for_resume(leaf_path: str) -> str:
    """Strip leading hierarchical numbering from each segment of a leaf path."""
    parts = [
        _HEADING_NUM_PREFIX_RE.sub("", seg).strip().lower()
        for seg in (leaf_path or "").split(">")
        if seg.strip()
    ]
    return " > ".join(parts)


def _resolve_existing_trace_path(path: Path | None, leaf: OutlineLeaf) -> Path | None:
    """Find an existing trace file for ``leaf``, even if section-NNN indices or
    heading number prefixes shifted after common-section injection.
    """
    if path is None:
        return None
    target_norm = _normalize_leaf_path_for_resume(leaf.path)
    if path.is_file():
        try:
            direct_payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                isinstance(direct_payload, dict)
                and direct_payload.get("kind") == "draft_leaf_agent_trace"
                and isinstance(direct_payload.get("leaf"), dict)
                and direct_payload["leaf"].get("path") == leaf.path
            ):
                return path
        except (OSError, json.JSONDecodeError):
            pass
    parent = path.parent
    if not parent.is_dir():
        return None
    slug = _trace_slug(leaf.path)
    for cand in sorted(parent.glob(f"section-*-{slug}*.json")):
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("kind") == "draft_leaf_agent_trace"
            and isinstance(payload.get("leaf"), dict)
            and payload["leaf"].get("path") == leaf.path
        ):
            return cand
    # Fallback for resuming legacy pre-renumber traces whose section prefix
    # shifted (e.g. "1. Attention > 1.1 ..." -> "3. Attention > 3.1 ...").
    if target_norm:
        for cand in sorted(parent.glob("section-*.json")):
            try:
                payload = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                isinstance(payload, dict)
                and payload.get("kind") == "draft_leaf_agent_trace"
                and isinstance(payload.get("leaf"), dict)
                and _normalize_leaf_path_for_resume(str(payload["leaf"].get("path") or ""))
                == target_norm
            ):
                return cand
    return None


def _load_successful_leaf_trace(
    path: Path | None,
    *,
    leaf: OutlineLeaf,
    db: PaperDB,
    model: str,
) -> DraftLeafAgentResult | None:
    """Load a complete leaf checkpoint without accepting stale or partial output."""
    resolved = _resolve_existing_trace_path(path, leaf)
    if resolved is None:
        return None
    path = resolved
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("kind") != "draft_leaf_agent_trace":
        return None
    if payload.get("task_context_enabled", True) != CONFIG.task_context_enabled:
        return None
    if payload.get("deepseek_thinking", "default") != CONFIG.deepseek_thinking:
        return None
    if payload.get("status") == "error" or str(payload.get("stop_reason") or "").endswith(
        "citation_grounding_rejected"
    ):
        return None
    trace_leaf = payload.get("leaf")
    if not isinstance(trace_leaf, dict):
        return None
    trace_leaf_path = str(trace_leaf.get("path") or "")
    if trace_leaf_path != leaf.path and (
        _normalize_leaf_path_for_resume(trace_leaf_path)
        != _normalize_leaf_path_for_resume(leaf.path)
    ):
        return None
    from seer.agents.draft_leaf import _trace_matches_initial_papers
    if not _trace_matches_initial_papers(payload, leaf):
        return None
    trace_model = str(payload.get("model") or "")
    if trace_model and trace_model != model:
        return None

    body = payload.get("final")
    selected_ids = payload.get("selected_paper_ids")
    raw_local_ref_map = payload.get("local_ref_map")
    if not isinstance(body, str) or not body.strip():
        return None
    if not isinstance(selected_ids, list) or not isinstance(raw_local_ref_map, dict):
        return None
    paper_ids = [pid for pid in selected_ids if isinstance(pid, str)]
    if len(paper_ids) != len(selected_ids) or any(db.get(pid) is None for pid in paper_ids):
        return None
    try:
        local_ref_map = {
            str(pid): int(number) for pid, number in raw_local_ref_map.items()
        }
    except (TypeError, ValueError):
        return None
    if any(pid not in paper_ids or number < 1 for pid, number in local_ref_map.items()):
        return None
    cited_numbers = {int(number) for number in re.findall(r"\[L(\d+)\]", body)}
    if not cited_numbers.issubset(set(local_ref_map.values())):
        return None

    critique = payload.get("critique")
    history = payload.get("history")
    return DraftLeafAgentResult(
        leaf=leaf,
        body=body,
        paper_ids=paper_ids,
        local_ref_map=local_ref_map,
        critique=critique if isinstance(critique, dict) else {},
        history=history if isinstance(history, list) else [],
        trace_path=str(path),
        stop_reason=str(payload.get("stop_reason") or "resumed_successful_trace"),
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _apply_leaf_paper_ids(outline: Outline, target: OutlineLeaf, paper_ids: list[str]) -> None:
    ids = list(paper_ids)
    for h1 in outline.h1_sections:
        if h1.h1 != target.h1:
            continue
        for h2 in h1.h2_sections:
            if h2.h2 != target.h2:
                continue
            if target.h3:
                for h3 in h2.h3_sections:
                    if str(h3.get("h3") or "") == target.h3:
                        h3["paper_ids"] = ids
                        return
            else:
                h2.paper_ids = ids
                return


def _flat_draft_leaf_inputs(outline: Outline) -> list[dict[str, Any]]:
    leaf_inputs: list[dict[str, Any]] = []
    for leaf in outline.leaves():
        heading_path = [leaf.h1, leaf.h2] + ([leaf.h3] if leaf.h3 else [])
        leaf_inputs.append(
            {
                "section_id": build_section_id(heading_path),
                "heading_path": heading_path,
                "raw_heading_path": heading_path,
                "title": leaf.heading,
                "heading_level": leaf.heading_level,
                "brief": leaf.brief,
                "paper_ids": list(leaf.paper_ids),
                "checklist_ids": list(leaf.checklist_ids),
                "source": "phase_draft_leaf_agent",
                "metadata": {"leaf_path": leaf.path},
            }
        )
    return leaf_inputs


def _write_draft_input_compat(run_dir: Path, question: str, outline: Outline) -> None:
    path = run_dir / "draft_input.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}
    else:
        payload = {}
    payload.update(
        {
            "schema_version": payload.get("schema_version") or "auto-outline-draft-input-v1",
            "question": question,
            "source": "seer_phase_draft_leaf_agent",
            "outline_json": outline.to_json(),
            "leaf_inputs": _flat_draft_leaf_inputs(outline),
        }
    )
    compatibility = dict(payload.get("compatibility") or {})
    compatibility.update(
        {
            "phase3_writer": "draft_leaf_agent_react",
            "outline_json_shape": "outline_schema.Outline.from_json-compatible",
            "legacy_phase3_outputs": {
                "markdown_report": True,
                "draft_json": True,
                "survey_partial": True,
                "draft_traces": True,
            },
        }
    )
    payload["compatibility"] = compatibility
    _write_json(path, payload)


def _leaf_path_set(outline: Outline) -> set[str]:
    return {leaf.path for leaf in outline.leaves()}


def _prompt_override_for_leaf(leaf: OutlineLeaf, extra_system_prompt: str) -> str:
    if extra_system_prompt == "__auto_special__":
        return build_draft_leaf_extra_system_prompt(
            leaf.path, leaf.h1, leaf.h2, leaf.h3 or ""
        )
    if extra_system_prompt:
        return extra_system_prompt
    if is_introduction_leaf(leaf.path) or is_conclusion_leaf(leaf.path):
        return build_draft_leaf_extra_system_prompt(
            leaf.path, leaf.h1, leaf.h2, leaf.h3 or ""
        )
    return ""


async def run_draft_special_modules(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    run_dir: Path | None = None,
) -> tuple[Outline, set[str]]:
    """Add standard/common survey modules and canonically renumber the outline.

    Returns the enriched, canonically numbered outline and the set of newly
    added leaf paths. Calling this before Pass 1 core drafting ensures every
    leaf sees the final section numbering matching ``_assemble``, while still
    preserving the two-pass drafting order (core leaves first, then special
    modules).
    """
    enriched, added_paths, _path_map, _h1_shift_map = (
        add_common_survey_sections_with_mapping(outline, db)
    )
    if run_dir is not None and added_paths:
        _write_json(run_dir / "outline.with-common-sections.json", enriched.to_json())
        _write_draft_input_compat(run_dir, question, enriched)
    return enriched, added_paths


async def run_draft_leaf_agents(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    leaves: list[OutlineLeaf],
    client: Any,
    model: str,
    checklist: list[str] | None,
    primary_host: dict[str, str] | None,
    run_dir: Path | None,
    leaf_contents: dict[str, str],
    agent_results: dict[str, Any],
    on_leaf_done,
    stage_name: str = "normal_leaf",
    extra_system_prompt: str = "",
) -> None:
    semaphore = asyncio.Semaphore(max(1, CONFIG.section_concurrency))
    db_lock = asyncio.Lock()
    total = len(leaves)
    completed = 0
    trace_root = Path(run_dir).resolve() if run_dir is not None else None

    async def _one(idx: int, leaf: OutlineLeaf) -> None:
        nonlocal completed
        trace_path = _section_trace_path(trace_root, idx, leaf)
        prompt_override = _prompt_override_for_leaf(leaf, extra_system_prompt)
        async with semaphore:
            try:
                agent_result = None
                if CONFIG.draft_resume_successful_traces:
                    agent_result = _load_successful_leaf_trace(
                        trace_path,
                        leaf=leaf,
                        db=db,
                        model=model,
                    )
                if agent_result is None:
                    write_trace_path = trace_path
                    if write_trace_path is not None and write_trace_path.is_file():
                        try:
                            existing_obj = json.loads(write_trace_path.read_text(encoding="utf-8"))
                            existing_lp = (existing_obj.get("leaf") or {}).get("path") if isinstance(existing_obj, dict) else None
                            if existing_lp and existing_lp != leaf.path:
                                import hashlib as _hl
                                suffix = _hl.sha1(leaf.path.encode("utf-8")).hexdigest()[:6]
                                write_trace_path = write_trace_path.with_name(f"{write_trace_path.stem}-{suffix}.json")
                        except Exception:
                            pass
                    agent_result = await run_draft_leaf_agent(
                        question=question,
                        outline=outline,
                        leaf=leaf,
                        db=db,
                        checklist=checklist,
                        primary_host=primary_host,
                        trace_path=write_trace_path,
                        client=client,
                        model=model,
                        extra_system_prompt=prompt_override,
                        db_lock=db_lock,
                    )
                else:
                    logger.info(
                        "[Phase3] resumed validated draft trace for %s",
                        leaf.path,
                    )
                body = sanitize_survey_markdown(agent_result.body) or agent_result.body
                leaf.paper_ids = list(agent_result.paper_ids)
                _apply_leaf_paper_ids(outline, leaf, agent_result.paper_ids)
                if primary_host is not None:
                    for pid in agent_result.paper_ids:
                        primary_host.setdefault(pid, leaf.path)
                agent_results[_leaf_key(leaf)] = agent_result
            except DraftLeafValidationError as exc:
                logger.error(
                    "[Phase3] strict draft validation failed for %s: %s",
                    leaf.path,
                    exc,
                )
                _write_error_trace(trace_path, idx, leaf, exc)
                raise
            except Exception as e:
                logger.warning(f"[Phase3] draft leaf agent failed for {leaf.path}: {e}")
                _write_error_trace(trace_path, idx, leaf, e)
                raise

        body = sanitize_survey_markdown(body) or body
        leaf_contents[_leaf_key(leaf)] = body
        completed += 1
        await on_leaf_done(
            leaf=leaf,
            body=body,
            completed=completed,
            total=total,
            trace_path=trace_path,
            stage_name=stage_name,
        )

    # Let independent sections finish and checkpoint before propagating an
    # error. A failed section must never become placeholder report prose: a
    # failed leaf stays absent from `leaf_contents`, so final assembly and the
    # citation-grounding pass skip it instead of emitting a stub.
    outcomes = await asyncio.gather(
        *[_one(i, leaf) for i, leaf in enumerate(leaves, 1)],
        return_exceptions=True,
    )
    failures = [
        (leaf, outcome)
        for leaf, outcome in zip(leaves, outcomes)
        if isinstance(outcome, BaseException)
    ]
    if failures:
        logger.error(
            "[Phase3] %d/%d sections failed; successful traces are preserved",
            len(failures),
            total,
        )
        for failed_leaf, exc in failures:
            logger.error(
                "[Phase3]   failed leaf %s: %s: %s",
                failed_leaf.path,
                type(exc).__name__,
                exc,
            )
        if trace_root is not None:
            try:
                _write_json(
                    trace_root / "draft-leaf-failures.json",
                    {
                        "schema_version": "draft-leaf-failures-v1",
                        "stage": stage_name,
                        "total_leaves": total,
                        "failed_leaf_count": len(failures),
                        "failed_leaves": [
                            {
                                "leaf_path": failed_leaf.path,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:2000],
                            }
                            for failed_leaf, exc in failures
                        ],
                    },
                )
            except Exception as write_exc:  # noqa: BLE001
                logger.error("[Phase3] could not write draft-leaf-failures.json: %s", write_exc)
        # A cancellation (SIGTERM, KeyboardInterrupt) is not a section failure:
        # propagate it so shutdown stays prompt.
        for _failed_leaf, exc in failures:
            if not isinstance(exc, Exception):
                raise exc
        # Every leaf failing leaves nothing to assemble.
        if len(failures) >= total:
            raise failures[0][1]
        if DRAFT_ABORT_ON_LEAF_FAILURE:
            raise failures[0][1]
        logger.error(
            "[Phase3] continuing with %d/%d drafted sections; the failed leaves are "
            "omitted from the report (set SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE=1 to "
            "abort the topic instead)",
            total - len(failures),
            total,
        )


def run_draft_validation(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    agent_results: dict[str, Any],
    leaf_contents: dict[str, str],
    run_dir: Path | None = None,
) -> tuple[dict, dict, dict, dict]:
    ref_map, num_to_link, papers_lookup = build_global_ref_map(outline, db)
    warnings: list[str] = []
    for leaf in outline.leaves():
        missing = [pid for pid in leaf.paper_ids if db.get(pid) is None]
        if missing:
            warnings.append(f"{leaf.path}: missing papers in PaperDB: {missing[:5]}")
    for key, body in list(leaf_contents.items()):
        leaf_contents[key] = sanitize_survey_markdown(body) or body
        agent_result = agent_results.get(key)
        if agent_result is not None:
            leaf_contents[key] = rewrite_local_citations_to_global(
                body,
                getattr(agent_result, "local_ref_map", {}) or {},
                ref_map,
            )
        if re.search(r"\[L\d+\]", leaf_contents.get(key, "")):
            warnings.append(f"{key}: unresolved local citations remain after global remap")
    validation = {
        "schema_version": "draft-validation-v1",
        "question": question,
        "leaf_count": len(outline.leaves()),
        "paper_count": len(db),
        "reference_count": len(ref_map),
        "warnings": warnings,
        "agent_stop_reasons": {
            key: getattr(result, "stop_reason", "")
            for key, result in agent_results.items()
        },
    }
    if run_dir is not None:
        db.dump_jsonl(run_dir / "papers.jsonl")
        _write_json(run_dir / "outline.json", outline.to_json())
        _write_json(run_dir / "outline.with-common-sections.json", outline.to_json())
        _write_json(run_dir / "draft-validation.json", validation)
        _write_draft_input_compat(run_dir, question, outline)
    return ref_map, num_to_link, papers_lookup, validation


async def run_render(
    *,
    leaves: list[OutlineLeaf],
    leaf_contents: dict[str, str],
    db: PaperDB,
    mm_client: Any,
    mm_model: str,
    images_dir: Path | None,
) -> list[dict]:
    mm_records: list[dict] = []
    if not CONFIG.mm_render_enabled:
        for key, body in list(leaf_contents.items()):
            leaf_contents[key] = strip_mm_markers(body)
        logger.info(
            "[Phase3] multimodal rendering disabled; removed unrendered markers"
        )
        return mm_records
    mm_sem = asyncio.Semaphore(max(1, CONFIG.mm_concurrency))

    async def _expand_final(leaf: OutlineLeaf) -> None:
        key = _leaf_key(leaf)
        body = leaf_contents.get(key, "")
        if not body:
            return
        try:
            expanded, recs = await expand_mm_markers(
                body,
                leaf=leaf,
                db=db,
                client=mm_client,
                model=mm_model,
                semaphore=mm_sem,
                max_per_section=CONFIG.mm_max_per_section,
                image_out_dir=images_dir,
            )
        except Exception as e:
            logger.warning(f"[Phase3] final mm expand failed for {leaf.path}: {e}")
            return
        leaf_contents[key] = expanded
        if recs:
            mm_records.extend(recs)
            logger.info(
                f"[Phase3] final mm rendered for {leaf.path}: "
                f"{sum(1 for r in recs if r.get('rendered'))}/"
                f"{len(recs)} markers"
            )

    await asyncio.gather(*[_expand_final(leaf) for leaf in leaves])
    return mm_records


_BODY_HEADING_RE = re.compile(r"^(#{2,4})\s+", re.MULTILINE)
_HEADING_NUM_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*")
_CITATION_LINK_RE = re.compile(r"\[\[(\d+)\]\]\([^)]+\)")
_CITATION_INLINE_LINK_RE = re.compile(r"(?<!\[)\[(\d+)\]\((https?://[^)]+)\)")
_CITATION_BLOCK_RE = re.compile(r"(?<!\[)\[([0-9,\s\u2013\u2014-]+)\](?!\])")


def _strip_heading_number(title: str) -> str:
    """Drop a leading hierarchical number like ``1 `` / ``1.1 `` / ``1.1.``
    from an outline heading so we can compare H1 and H2 titles by topic."""
    return _HEADING_NUM_PREFIX_RE.sub("", title or "").strip()


def _numbered_outline_heading(title: str, numbers: tuple[int, ...]) -> str:
    clean = _strip_heading_number(title)
    prefix = ".".join(str(n) for n in numbers)
    sep = ". " if len(numbers) == 1 else " "
    return f"{prefix}{sep}{clean}" if clean else prefix


def _is_mirror_h2(h1, h2) -> bool:
    """A "mirror H2" is a single leaf-H2 whose title just repeats the H1.
    Outline schema forces every leaf to live under ``h2_sections``, so a
    conceptually single-chapter H1 (Introduction / Conclusion / similar)
    ends up with one redundant H2 like ``1.1 Introduction`` under ``1
    Introduction``. We skip that H2's heading line at render time."""
    if len(h1.h2_sections) != 1 or h2.h3_sections:
        return False
    return _strip_heading_number(h2.h2).lower() == _strip_heading_number(h1.h1).lower()


def _normalize_body_headings(body: str, parent_level: int = 4) -> str:
    """Shift Markdown headings inside a leaf body so they sit directly beneath
    ``parent_level`` without skipping hierarchy levels (e.g. ``##`` -> ``#####``)."""
    matches = list(_BODY_HEADING_RE.finditer(body))
    if not matches:
        return body
    min_level = min(len(m.group(1)) for m in matches)
    target_base = min(max(int(parent_level) + 1, 3), 6)
    delta = target_base - min_level

    def _shift(m: re.Match) -> str:
        level = len(m.group(1))
        new_level = min(max(level + delta, target_base), 6)
        return "#" * new_level + " "

    return _BODY_HEADING_RE.sub(_shift, body)


def _numbered_outline_map(outline: Outline) -> str:
    """Build a compact numbered section map matching ``_assemble`` numbering."""
    out_lines: list[str] = []
    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        out_lines.append(f"{_numbered_outline_heading(h1.h1, (h1_idx,))}")
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            if not _is_mirror_h2(h1, h2):
                out_lines.append(f"  {_numbered_outline_heading(h2.h2, (h1_idx, h2_idx))}")
            for h3_idx, h3 in enumerate(h2.h3_sections, 1):
                h3_title = h3.get("h3") or ""
                out_lines.append(f"    {_numbered_outline_heading(h3_title, (h1_idx, h2_idx, h3_idx))}")
    return "\n".join(out_lines)


def _strip_citation_hyperlinks(text: str) -> str:
    text = _CITATION_LINK_RE.sub(r"[\1]", text)
    text = _CITATION_INLINE_LINK_RE.sub(r"[\1]", text)
    return text


def _expand_citation_token(token: str) -> list[int]:
    s = token.strip()
    if not s:
        return []
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    if s.isdigit():
        return [int(s)]
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s)
    if not m:
        return []
    start = int(m.group(1))
    end = int(m.group(2))
    if end < start or end - start > 1000:
        return []
    return list(range(start, end + 1))


def _extract_used_reference_numbers(text: str) -> list[int]:
    nums: list[int] = []
    seen: set[int] = set()
    cleaned = _strip_citation_hyperlinks(text)
    for m in _CITATION_BLOCK_RE.finditer(cleaned):
        for part in m.group(1).split(","):
            for num in _expand_citation_token(part):
                if num not in seen:
                    seen.add(num)
                    nums.append(num)
    return nums


def _assemble(question: str, outline: Outline,
              leaf_contents: dict[str, str],
              title: str = "",
              abstract: str = "") -> str:
    """Walk the outline and produce the markdown body with fresh numbering."""
    header = (title or question).strip() or "Survey"
    lines: list[str] = [f"# {header}\n"]
    if abstract.strip():
        abstract_label = (
            "摘要。"
            if resolve_output_language("auto", question) == "zh"
            else "Abstract."
        )
        lines.append(f"\n**{abstract_label}** {abstract.strip()}\n")
        lines.append("\n---\n")
    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        lines.append(f"\n## {_numbered_outline_heading(h1.h1, (h1_idx,))}\n")
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            mirror = _is_mirror_h2(h1, h2)
            if not mirror:
                lines.append(f"\n### {_numbered_outline_heading(h2.h2, (h1_idx, h2_idx))}\n")
            if h2.h3_sections:
                for h3_idx, h3 in enumerate(h2.h3_sections, 1):
                    h3_title = h3.get("h3") or ""
                    lines.append(f"\n#### {_numbered_outline_heading(h3_title, (h1_idx, h2_idx, h3_idx))}\n")
                    key = f"{h1.h1}||{h2.h2}||{h3_title}"
                    body = leaf_contents.get(key, "")
                    if body:
                        lines.append(_normalize_body_headings(body, parent_level=4).strip() + "\n")
            else:
                key = f"{h1.h1}||{h2.h2}||"
                body = leaf_contents.get(key, "")
                if body:
                    lines.append(_normalize_body_headings(body, parent_level=2 if mirror else 3).strip() + "\n")
    return "\n".join(lines)


def _build_partial_report(question: str, outline: Outline,
                          leaf_contents: dict[str, str],
                          title: str = "") -> str:
    """Same shape as the final report but only includes already-written leaves."""
    header = (title or question).strip() or "Survey"
    lines: list[str] = [f"# {header}\n"]
    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        h1_emitted = False
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            mirror = _is_mirror_h2(h1, h2)
            h2_emitted = False
            if h2.h3_sections:
                for h3_idx, h3 in enumerate(h2.h3_sections, 1):
                    h3_title = h3.get('h3') or ''
                    key = f"{h1.h1}||{h2.h2}||{h3_title}"
                    body = leaf_contents.get(key, "")
                    if not body:
                        continue
                    if not h1_emitted:
                        lines.append(f"\n## {_numbered_outline_heading(h1.h1, (h1_idx,))}\n")
                        h1_emitted = True
                    if not h2_emitted and not mirror:
                        lines.append(f"\n### {_numbered_outline_heading(h2.h2, (h1_idx, h2_idx))}\n")
                        h2_emitted = True
                    lines.append(f"\n#### {_numbered_outline_heading(h3_title, (h1_idx, h2_idx, h3_idx))}\n")
                    lines.append(_normalize_body_headings(body, parent_level=4).strip() + "\n")
            else:
                key = f"{h1.h1}||{h2.h2}||"
                body = leaf_contents.get(key, "")
                if not body:
                    continue
                if not h1_emitted:
                    lines.append(f"\n## {_numbered_outline_heading(h1.h1, (h1_idx,))}\n")
                    h1_emitted = True
                if not mirror:
                    lines.append(f"\n### {_numbered_outline_heading(h2.h2, (h1_idx, h2_idx))}\n")
                lines.append(_normalize_body_headings(body, parent_level=2 if mirror else 3).strip() + "\n")
    return "\n".join(lines)


async def _emit_event(
    on_event: Optional[Callable[[dict], Any]], payload: dict
) -> None:
    """Emit an event to the caller-provided callback, awaiting it if coroutine."""
    if not callable(on_event):
        return
    try:
        r = on_event(payload)
        if asyncio.iscoroutine(r):
            await r
    except Exception:
        pass


async def _on_leaf_done(
    *,
    leaf: OutlineLeaf,
    body: str,
    completed_total: int,
    stage_completed: int,
    stage_total: int,
    total_leaves: int,
    leaf_contents: dict[str, str],
    outline: Outline,
    question: str,
    title: str,
    run_dir: Optional[Path],
    on_event: Optional[Callable[[dict], Any]],
    stage_name: str,
    trace_path: Path | None,
) -> None:
    """Update partial report, emit progress, and log a completed leaf."""
    partial = _build_partial_report(question, outline, leaf_contents, title=title)
    if run_dir is not None:
        try:
            (Path(run_dir) / "survey-partial.md").write_text(
                partial, encoding="utf-8"
            )
        except Exception:
            pass
    await _emit_event(on_event, {
        "kind": "section_done",
        "stage": stage_name,
        "leaf": leaf.path,
        "chars": len(body),
        "completed": completed_total,
        "stage_completed": stage_completed,
        "stage_total": stage_total,
        "total": total_leaves,
        "partial_report": partial,
        "trace_path": str(trace_path or ""),
    })
    logger.info(
        f"[Phase3] {completed_total}/{total_leaves} drafted ({stage_name}) — "
        f"{leaf.path} ({len(body)} chars)"
    )


async def _run_leaf_drafting(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    leaves: list[OutlineLeaf],
    client: Any,
    model: str,
    checklist: list[str] | None,
    primary_host: dict[str, str] | None,
    run_dir: Optional[Path],
    leaf_contents: dict[str, str],
    agent_results: dict[str, Any],
    on_event: Optional[Callable[[dict], Any]],
    total_leaves: int,
    completed_total_ref: list[int],
    stage_name: str = "normal_leaf",
    extra_system_prompt: str = "",
) -> None:
    """Run the leaf ReAct agents for a given set of leaves and emit progress."""
    async def _callback(
        *,
        leaf: OutlineLeaf,
        body: str,
        completed: int,
        total: int,
        trace_path: Path | None,
        stage_name: str,
    ) -> None:
        completed_total_ref[0] += 1
        await _on_leaf_done(
            leaf=leaf,
            body=body,
            completed_total=completed_total_ref[0],
            stage_completed=completed,
            stage_total=total,
            total_leaves=total_leaves,
            leaf_contents=leaf_contents,
            outline=outline,
            question=question,
            title="",
            run_dir=run_dir,
            on_event=on_event,
            stage_name=stage_name,
            trace_path=trace_path,
        )

    await run_draft_leaf_agents(
        question=question,
        outline=outline,
        db=db,
        leaves=leaves,
        client=client,
        model=model,
        checklist=checklist,
        primary_host=primary_host,
        run_dir=Path(run_dir).resolve() if run_dir is not None else None,
        leaf_contents=leaf_contents,
        agent_results=agent_results,
        on_leaf_done=_callback,
        stage_name=stage_name,
        extra_system_prompt=extra_system_prompt,
    )


async def _run_draft_special_modules_pass(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    client: Any,
    model: str,
    checklist: list[str] | None,
    primary_host: dict[str, str] | None,
    run_dir: Optional[Path],
    leaf_contents: dict[str, str],
    agent_results: dict[str, Any],
    on_event: Optional[Callable[[dict], Any]],
    completed_total_ref: list[int],
    pre_added_paths: set[str] | None = None,
) -> Outline:
    """Add (or refresh) common survey sections and draft their leaves."""
    if pre_added_paths is not None:
        special_leaf_paths = set(pre_added_paths)
        if special_leaf_paths:
            refresh_common_section_paper_ids(outline, db, special_leaf_paths)
            if run_dir is not None:
                resolved_dir = Path(run_dir).resolve()
                _write_json(
                    resolved_dir / "outline.with-common-sections.json",
                    outline.to_json(),
                )
                _write_draft_input_compat(resolved_dir, question, outline)
    else:
        outline, special_leaf_paths = await run_draft_special_modules(
            question=question,
            outline=outline,
            db=db,
            run_dir=Path(run_dir).resolve() if run_dir is not None else None,
        )
    leaves = outline.leaves()
    total_leaves = len(leaves)
    special_leaves = [leaf for leaf in leaves if leaf.path in special_leaf_paths]
    if special_leaves:
        await _run_leaf_drafting(
            question=question,
            outline=outline,
            db=db,
            leaves=special_leaves,
            client=client,
            model=model,
            checklist=checklist,
            primary_host=primary_host,
            run_dir=run_dir,
            leaf_contents=leaf_contents,
            agent_results=agent_results,
            on_event=on_event,
            total_leaves=total_leaves,
            completed_total_ref=completed_total_ref,
            stage_name="special_module",
            extra_system_prompt="__auto_special__",
        )
    return outline


def _infer_prefix_common_section_shift(outline: Outline) -> int:
    """Count leading standard prefix chapters (Introduction, Foundations/Scope)."""
    prefix_names = {
        "introduction",
        "foundations and scope",
        "background and foundations",
        "引言",
        "基础与范围",
    }
    shift = 0
    for h1 in outline.h1_sections:
        clean = _strip_heading_number(h1.h1).lower()
        if clean in prefix_names:
            shift += 1
        else:
            break
    return shift


def _repair_leaf_cross_references(
    outline: Outline,
    leaf_contents: dict[str, str],
    *,
    h1_shift_map: dict[int, int] | None = None,
) -> int:
    """Deterministically repair invalid shifted ``§X.Y`` / ``Section X.Y`` cross-references."""
    valid_sections = build_valid_section_numbers(outline)
    prefix_shift = _infer_prefix_common_section_shift(outline)
    if not h1_shift_map and prefix_shift <= 0:
        return 0
    total_remapped = 0
    for key, body in list(leaf_contents.items()):
        if not body:
            continue
        fixed, count = remap_section_cross_references(
            body,
            valid_sections=valid_sections,
            h1_shift_map=h1_shift_map,
            prefix_shift=prefix_shift,
            only_if_invalid=True,
        )
        if count > 0:
            leaf_contents[key] = fixed
            total_remapped += count
    if total_remapped:
        logger.info(
            "[Phase3] deterministically repaired %d shifted section cross-reference(s)",
            total_remapped,
        )
    return total_remapped


async def _postprocess_and_assemble_report(
    *,
    question: str,
    outline: Outline,
    db: PaperDB,
    leaf_contents: dict[str, str],
    agent_results: dict[str, Any],
    client: Any,
    model: str,
    citation_client: Any,
    citation_model: str,
    mm_client: Any,
    mm_model: str,
    checklist: list[str] | None,
    primary_host: dict[str, str] | None,
    synthesis: str,
    insights: list[str] | None,
    images_dir: Optional[Path],
    run_dir: Optional[Path],
    on_event: Optional[Callable[[dict], Any]],
    quality_warnings: list[str],
    h1_shift_map: dict[int, int] | None = None,
) -> Phase3Result:
    """Validate citations, polish, generate title/abstract, render media, and assemble."""
    _repair_leaf_cross_references(
        outline, leaf_contents, h1_shift_map=h1_shift_map
    )
    ref_map, num_to_link, papers_lookup, validation = run_draft_validation(
        question=question,
        outline=outline,
        db=db,
        agent_results=agent_results,
        leaf_contents=leaf_contents,
        run_dir=Path(run_dir).resolve() if run_dir is not None else None,
    )
    quality_warnings.extend(validation.get("warnings") or [])
    leaves = outline.leaves()
    citation_leaf_audits: list[dict[str, Any]] = []
    citation_budget = CitationGroundingBudget()
    citation_quality_guard: dict[str, Any] | None = None

    # ── Sequential polish pass — coherence + redundancy removal ─────────
    digests: list[tuple[str, str]] = []
    if CONFIG.polish_enabled:
        digests = await _polish_pass(
            client=client, model=model, question=question, title="",
            leaves=leaves, leaf_contents=leaf_contents, outline=outline,
            ref_map=ref_map, papers_lookup=papers_lookup,
            primary_host=primary_host or {},
            run_dir=Path(run_dir).resolve() if run_dir is not None else None,
            on_emit=lambda payload: _emit_event(on_event, payload),
        )
    else:
        # Polish disabled — synthesise a cheap digest from each leaf's first
        # paragraph so the abstract still has body-grounded context.
        for leaf in leaves:
            body = leaf_contents.get(_leaf_key(leaf), "").strip()
            if not body:
                continue
            head = body.split("\n\n", 1)[0].strip()
            digests.append((leaf.path, head[:600]))

    if CONFIG.global_polish_enabled:
        global_sections = [
            (leaf.path, leaf_contents.get(_leaf_key(leaf), ""))
            for leaf in leaves
            if leaf_contents.get(_leaf_key(leaf), "").strip()
        ]
        polished_sections = await global_polish_sections(
            client,
            model,
            question=question,
            sections=global_sections,
        )
        for leaf in leaves:
            key = _leaf_key(leaf)
            if leaf.path in polished_sections:
                leaf_contents[key] = (
                    sanitize_survey_markdown(polished_sections[leaf.path])
                    or polished_sections[leaf.path]
                )
    if CONFIG.citation_grounding_enabled:
        citation_quality_guard = await _citation_grounding_pass(
            client=citation_client,
            model=citation_model,
            question=question,
            leaves=leaves,
            leaf_contents=leaf_contents,
            outline=outline,
            db=db,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
            citation_leaf_audits=citation_leaf_audits,
            citation_budget=citation_budget,
            run_dir=Path(run_dir).resolve() if run_dir is not None else None,
            on_emit=lambda payload: _emit_event(on_event, payload),
        )

    if CONFIG.global_polish_enabled or CONFIG.citation_grounding_enabled:
        # Refresh digests for the final document without burning 25 extra LLM calls
        # when polish_extractive_digest is enabled.
        digests = []
        for leaf in leaves:
            body = leaf_contents.get(_leaf_key(leaf), "").strip()
            if not body:
                continue
            if CONFIG.polish_extractive_digest:
                digest = _extractive_leaf_digest(body, max_words=CONFIG.polish_summary_words)
            else:
                try:
                    digest = await summarize_leaf(
                        client,
                        model,
                        leaf,
                        body,
                        max_words=CONFIG.polish_summary_words,
                    )
                except Exception as exc:
                    logger.warning(
                        "[Phase3] post-global summary failed for %s: %s",
                        leaf.path,
                        exc,
                    )
                    digest = _extractive_leaf_digest(body, max_words=CONFIG.polish_summary_words)
            digests.append((leaf.path, digest))

    citation_audit = build_citation_audit_document(
        question=question,
        leaf_audits=citation_leaf_audits,
        budget=citation_budget,
        quality_guard=citation_quality_guard,
    )
    validation["citation_grounding"] = citation_audit.get("summary") or {}
    validation["citation_quality_guard"] = citation_quality_guard or {}
    if citation_quality_guard and citation_quality_guard.get("status") != (
        "local_guard_passed"
    ):
        quality_warnings.append(
            "citation quality guard status: "
            + str(citation_quality_guard.get("status") or "unknown")
        )
    validation["reference_count"] = len(ref_map)
    num_to_link = {
        int(info["num"]): str(info.get("link") or "")
        for info in ref_map.values()
    }
    if run_dir is not None:
        resolved_run_dir = Path(run_dir).resolve()
        _write_json(resolved_run_dir / "citation_audit.json", citation_audit)
        _write_json(
            resolved_run_dir / "citation-quality-guard.json",
            citation_quality_guard or {},
        )
        _write_json(resolved_run_dir / "draft-validation.json", validation)
        _write_json(resolved_run_dir / "outline.json", outline.to_json())
        _write_json(
            resolved_run_dir / "outline.with-common-sections.json",
            outline.to_json(),
        )
        _write_draft_input_compat(resolved_run_dir, question, outline)
        db.dump_jsonl(resolved_run_dir / "papers.jsonl")

    # Title + abstract are grounded in what was actually written — generated
    # AFTER polish using the per-leaf digests we already produced for free.
    title = ""
    abstract = ""
    try:
        title, abstract = await generate_title_and_abstract(
            client, model,
            question=question, synthesis=synthesis,
            insights=insights or [], outline=outline, digests=digests,
        )
    except Exception as e:
        logger.warning(f"[Phase3] title+abstract generation failed: {e}")
    if title:
        logger.info(f"[Phase3] Title generated: {title!r}")
    if abstract:
        logger.info(f"[Phase3] Abstract generated ({len(abstract.split())} words)")
    else:
        logger.warning("[Phase3] Abstract empty — final report will skip the "
                       "Abstract block. See abstract LLM logs for details.")

    # Hyperlinks are added AFTER polish so the polish call sees the same
    # ``[N]`` citations the writer emitted (the polish prompt instructs the
    # model to keep them verbatim — we don't want it to round-trip the
    # ``[[N]](url)`` form).
    for key, body in list(leaf_contents.items()):
        leaf_contents[key] = _add_hyperlinks(body, num_to_link)

    # Expand multimodal markers after the polish/hyperlink passes so any
    # ``<mm_content>`` placeholders that the polisher preserved or reintroduced
    # are rendered in the final report rather than leaking into markdown.
    mm_records = await run_render(
        leaves=leaves,
        leaf_contents=leaf_contents,
        db=db,
        mm_client=mm_client,
        mm_model=mm_model,
        images_dir=images_dir,
    )

    if not CONFIG.citation_grounding_enabled:
        for key, body_text in list(leaf_contents.items()):
            leaf_contents[key] = (
                sanitize_survey_markdown(body_text) or body_text
            )
    # Final deterministic cross-reference repair after polish/citation-grounding/mm
    # so no stale pre-shift section numbers (e.g. §1.1 instead of §3.1) survive.
    _repair_leaf_cross_references(
        outline, leaf_contents, h1_shift_map=h1_shift_map
    )
    body = _assemble(question, outline, leaf_contents,
                     title=title, abstract=abstract)
    if not CONFIG.citation_grounding_enabled:
        body = sanitize_survey_markdown(body) or body
    for warning in find_survey_artifacts(body):
        quality_warnings.append(warning)
    future_ids = find_future_arxiv_ids(body)
    if future_ids:
        quality_warnings.append(
            "future-dated arXiv IDs after current month: "
            + ", ".join(future_ids[:20])
            + (f" ... (+{len(future_ids) - 20})" if len(future_ids) > 20 else "")
        )
    used_reference_numbers = _extract_used_reference_numbers(body)
    refs = _build_reference_list(
        ref_map,
        papers_lookup,
        output_language="auto",
        language_source_text=question,
    )
    report = body + "\n\n" + refs + "\n"
    if not CONFIG.citation_grounding_enabled:
        report = sanitize_survey_markdown(report) or report

    await _emit_event(on_event, {"kind": "report_complete", "chars": len(report),
                 "title": title, "abstract_words": len(abstract.split()),
                 "mm_rendered": sum(1 for r in mm_records if r.get("rendered")),
                 "mm_total": len(mm_records)})

    final_leaf_contents = [(leaf, leaf_contents[_leaf_key(leaf)]) for leaf in leaves]
    draft_payload = build_draft_document(
        question=question,
        outline=outline,
        title=title,
        abstract=abstract,
        report_md=report,
        leaf_contents=final_leaf_contents,
        ref_map=ref_map,
        papers_lookup=papers_lookup,
        used_reference_numbers=used_reference_numbers,
        mm_records=mm_records,
    )

    result = Phase3Result(
        report=report,
        leaf_contents=final_leaf_contents,
        quality_warnings=quality_warnings,
        mm_records=mm_records,
        used_reference_numbers=used_reference_numbers,
        draft_payload=draft_payload,
        title=title,
        abstract=abstract,
        report_path=None,
        draft_path=None,
    )
    if run_dir is not None:
        report_path = save_phase3_artifacts(Path(run_dir).resolve(), question, result)
        result.report_path = report_path
        result.draft_path = Path(run_dir).resolve() / "draft.json"
    return result


async def run_phase3(
    question: str,
    outline: Outline,
    db: PaperDB,
    checklist: list[str] | None = None,
    on_event: Optional[Callable[[dict], Any]] = None,
    primary_host: dict[str, str] | None = None,
    synthesis: str = "",
    insights: list[str] | None = None,
    images_dir: Optional[Path] = None,
    run_dir: Optional[Path] = None,
) -> Phase3Result:
    if run_dir is not None:
        resolved_run_dir = Path(run_dir).expanduser().resolve()
        configure_task_token_usage(
            resolved_run_dir,
            task_id=resolved_run_dir.name,
            question=question,
            stage="draft",
        )
    client, model = get_markdown_client()
    citation_client, citation_model = get_citation_judge_client()
    mm_client, mm_model = get_multimodal_client()

    # Pre-inject standard/common sections and canonically renumber the outline
    # BEFORE Pass 1 core drafting so every core leaf sees exact final section
    # numbers (e.g. 3.1 instead of pre-shift 1.1). Pass 1 still drafts core
    # leaves first, and Pass 2 refreshes special-module seeds from the updated
    # PaperDB before drafting special modules.
    outline, special_leaf_paths, path_map, h1_shift_map = (
        add_common_survey_sections_with_mapping(outline, db)
    )
    if primary_host and path_map:
        primary_host = {
            pid: path_map.get(host_path, host_path)
            for pid, host_path in primary_host.items()
        }
    if run_dir is not None and special_leaf_paths:
        resolved_dir = Path(run_dir).resolve()
        _write_json(
            resolved_dir / "outline.with-common-sections.json",
            outline.to_json(),
        )
        _write_draft_input_compat(resolved_dir, question, outline)

    all_leaves = outline.leaves()
    core_leaves = [leaf for leaf in all_leaves if leaf.path not in special_leaf_paths]
    total_leaves = len(all_leaves)

    # Title is generated together with the abstract after the body is polished,
    # so partial reports use the raw question as a temporary header.
    leaf_contents: dict[str, str] = {}
    quality_warnings: list[str] = []
    agent_results: dict[str, Any] = {}
    completed_total_ref = [0]

    await _run_leaf_drafting(
        question=question,
        outline=outline,
        db=db,
        leaves=core_leaves,
        client=client,
        model=model,
        checklist=checklist,
        primary_host=primary_host,
        run_dir=run_dir,
        leaf_contents=leaf_contents,
        agent_results=agent_results,
        on_event=on_event,
        total_leaves=total_leaves,
        completed_total_ref=completed_total_ref,
        stage_name="normal_leaf",
    )

    outline = await _run_draft_special_modules_pass(
        question=question,
        outline=outline,
        db=db,
        client=client,
        model=model,
        checklist=checklist,
        primary_host=primary_host,
        run_dir=run_dir,
        leaf_contents=leaf_contents,
        agent_results=agent_results,
        on_event=on_event,
        completed_total_ref=completed_total_ref,
        pre_added_paths=special_leaf_paths,
    )

    return await _postprocess_and_assemble_report(
        question=question,
        outline=outline,
        db=db,
        leaf_contents=leaf_contents,
        agent_results=agent_results,
        client=client,
        model=model,
        citation_client=citation_client,
        citation_model=citation_model,
        mm_client=mm_client,
        mm_model=mm_model,
        checklist=checklist,
        primary_host=primary_host,
        synthesis=synthesis,
        insights=insights,
        images_dir=images_dir,
        run_dir=run_dir,
        on_event=on_event,
        quality_warnings=quality_warnings,
        h1_shift_map=h1_shift_map,
    )


async def run_phase3_from_run_dir(
    run_dir: Path,
    *,
    topic_override: str = "",
    on_event: Optional[Callable[[dict], Any]] = None,
    resume_existing: bool = False,
) -> tuple[Phase3Result, Outline, dict[str, Any], PaperDB]:
    run_dir = Path(run_dir).expanduser().resolve()
    outline, tree_payload = load_phase3_outline(run_dir)
    draft_path = run_dir / "draft.json"
    draft_payload: dict[str, Any] | None = None
    if resume_existing:
        if not draft_path.exists():
            raise FileNotFoundError(
                f"--resume-draft requires an existing {draft_path}"
            )
        loaded_draft = json.loads(draft_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_draft, dict):
            raise ValueError(f"Invalid draft payload: {draft_path}")
        draft_payload = loaded_draft
        final_outline_payload = draft_payload.get("outline_json") or {}
        if isinstance(final_outline_payload, dict) and final_outline_payload:
            resumed_outline = Outline.from_json(final_outline_payload)
            if not resumed_outline.leaves():
                raise ValueError(
                    f"Existing draft outline has no leaves: {draft_path}"
                )
            outline = resumed_outline
    question = infer_topic(run_dir, tree_payload, topic_override)
    db = load_seed_paper_db(run_dir, tree_payload)
    _write_json(run_dir / "outline.json", outline.to_json())

    synthesis, insights = load_phase1_context(run_dir)
    checklist, primary_host = load_phase2_context(run_dir)

    logger.info(f"[Phase3] Draft source: {run_dir}")
    logger.info(f"[Phase3] Topic: {question}")
    logger.info(f"[Phase3] Draft leaves: {len(outline.leaves())}")
    logger.info(f"[Phase3] Seed papers: {len(db)}")

    if not resume_existing:
        result = await run_phase3(
            question=question,
            outline=outline,
            db=db,
            checklist=checklist,
            on_event=on_event,
            primary_host=primary_host,
            synthesis=synthesis,
            insights=insights,
            images_dir=run_dir / "mm-assets",
            run_dir=run_dir,
        )
        return result, outline, tree_payload, db

    if draft_payload is None:
        raise RuntimeError("resume draft payload was not loaded")
    section_by_path: dict[str, str] = {}
    for section in draft_payload.get("sections") or []:
        if not isinstance(section, dict):
            continue
        metadata = section.get("metadata") or {}
        path = str(metadata.get("leaf_path") or "").strip()
        if not path:
            path = " > ".join(
                str(part).strip()
                for part in section.get("heading_path") or []
                if str(part).strip()
            )
        # Stored drafts contain linked citations (`[[N]](url)`), while the
        # grounding pass operates on stable numeric markers. Links are restored
        # from ref_map during final assembly.
        body = _strip_citation_hyperlinks(
            str(section.get("content_md") or "")
        )
        if path and body.strip():
            section_by_path[path] = body
    leaf_contents = {}
    missing: list[str] = []
    for leaf in outline.leaves():
        body = section_by_path.get(leaf.path, "")
        if body:
            leaf_contents[_leaf_key(leaf)] = body
        else:
            missing.append(leaf.path)
    if missing:
        raise ValueError(
            "Existing draft is missing outline leaves: "
            + ", ".join(missing[:8])
        )
    backup_path = run_dir / "draft.pre-resume.json"
    if not backup_path.exists():
        shutil.copy2(draft_path, backup_path)
    client, model = get_markdown_client()
    citation_client, citation_model = get_citation_judge_client()
    mm_client, mm_model = get_multimodal_client()
    result = await _postprocess_and_assemble_report(
        question=question,
        outline=outline,
        db=db,
        leaf_contents=leaf_contents,
        agent_results={},
        client=client,
        model=model,
        citation_client=citation_client,
        citation_model=citation_model,
        mm_client=mm_client,
        mm_model=mm_model,
        checklist=checklist,
        primary_host=primary_host,
        synthesis=synthesis,
        insights=insights,
        images_dir=run_dir / "mm-assets",
        run_dir=run_dir,
        on_event=on_event,
        quality_warnings=[],
    )
    return result, outline, tree_payload, db


def _joined_leaf_bodies(
    leaves: list[OutlineLeaf],
    leaf_contents: dict[str, str],
) -> str:
    return "\n\n".join(
        f"## {leaf.path}\n{leaf_contents.get(_leaf_key(leaf), '').strip()}"
        for leaf in leaves
        if leaf_contents.get(_leaf_key(leaf), "").strip()
    )


async def _citation_grounding_pass(
    *,
    client,
    model: str,
    question: str,
    leaves: list[OutlineLeaf],
    leaf_contents: dict[str, str],
    outline: Outline,
    db: PaperDB,
    ref_map: dict,
    papers_lookup: dict,
    citation_leaf_audits: list[dict[str, Any]],
    citation_budget: CitationGroundingBudget,
    run_dir: Path | None,
    on_emit,
) -> dict[str, Any]:
    """Ground the final polished document and enforce report-level retention."""
    for leaf in leaves:
        key = _leaf_key(leaf)
        body = leaf_contents.get(key, "")
        leaf_contents[key] = sanitize_survey_markdown(body) or body
    baseline = {
        _leaf_key(leaf): leaf_contents.get(_leaf_key(leaf), "")
        for leaf in leaves
    }
    ref_map_baseline = copy.deepcopy(ref_map)
    papers_lookup_baseline = copy.deepcopy(papers_lookup)
    leaf_paper_ids_baseline = {
        _leaf_key(leaf): list(leaf.paper_ids) for leaf in leaves
    }
    before = _joined_leaf_bodies(leaves, baseline)
    n = len(leaves)

    # Leaves are independent: ground them concurrently (bounded), then record
    # audits in document order. Reference renumbering in ``_ensure_reference``
    # is synchronous, so concurrent leaves cannot assign the same number twice.
    semaphore = asyncio.Semaphore(max(1, CONFIG.citation_grounding_concurrency))
    audits_by_index: dict[int, dict[str, Any]] = {}
    completed = 0

    async def _ground_one(i: int, leaf: OutlineLeaf) -> None:
        nonlocal completed
        key = _leaf_key(leaf)
        body = leaf_contents.get(key, "")
        if not body.strip():
            return
        async with semaphore:
            try:
                grounded, leaf_audit = await ground_and_repair_leaf(
                    client=client,
                    model=model,
                    leaf=leaf,
                    body=body,
                    db=db,
                    ref_map=ref_map,
                    papers_lookup=papers_lookup,
                    budget=citation_budget,
                )
            except Exception as exc:
                logger.warning(
                    "[Phase3] final citation grounding failed for %s: %s",
                    leaf.path,
                    exc,
                )
                grounded = body
                leaf_audit = {
                    "leaf": leaf.path,
                    "status": "error",
                    "error": str(exc),
                    "records": [],
                    "counts": {},
                }
        # Revert an individual leaf if its grounding was incomplete, preserving
        # verified repairs on all other leaves instead of discarding the entire report.
        leaf_records = leaf_audit.get("records") or []
        leaf_unresolved = sum(
            rec.get("status") in {"unresolved", "judge_failed", "budget_skipped"}
            for rec in leaf_records
        )
        if leaf_audit.get("status") != "complete" or leaf_unresolved > 0:
            grounded = baseline.get(key, body)
            leaf_audit["reverted_locally"] = True
        # Grounding verification applies to this exact text. No prose-changing
        # sanitizer or polish pass may run after this assignment.
        leaf_contents[key] = grounded
        audits_by_index[i] = leaf_audit
        completed += 1
        try:
            await on_emit(
                {
                    "kind": "section_grounded",
                    "leaf": leaf.path,
                    "chars": len(grounded),
                    "completed": completed,
                    "total": n,
                }
            )
        except Exception:
            pass

    await asyncio.gather(*[_ground_one(i, leaf) for i, leaf in enumerate(leaves, 1)])
    for i in sorted(audits_by_index):
        citation_leaf_audits.append(audits_by_index[i])
    if run_dir is not None:
        _write_json(
            run_dir / "citation_audit.json",
            build_citation_audit_document(
                question=question,
                leaf_audits=citation_leaf_audits,
                budget=citation_budget,
            ),
        )

    after = _joined_leaf_bodies(leaves, leaf_contents)
    records = [
        record
        for audit in citation_leaf_audits
        for record in audit.get("records") or []
    ]
    metrics = compute_grounding_quality_metrics(
        before=before,
        after=after,
        records=records,
    )
    guard = evaluate_local_quality_guard(metrics)
    guard["metrics"] = metrics
    guard["enforced"] = CONFIG.citation_quality_guard_enabled
    unresolved = sum(
        record.get("status") in {
            "unresolved",
            "judge_failed",
            "budget_skipped",
        }
        for record in records
    )
    failed_leaves = sum(
        audit.get("status") != "complete"
        for audit in citation_leaf_audits
    )
    guard["grounding_complete"] = (
        unresolved == 0 and failed_leaves == 0
    ) or all(
        audit.get("status") == "complete" or audit.get("reverted_locally")
        for audit in citation_leaf_audits
    )
    guard["completion_enforced"] = True
    if not guard["grounding_complete"]:
        guard["passed"] = False
        guard["failures"] = list(guard.get("failures") or [])
        incomplete_failure = "citation_grounding_incomplete"
        if incomplete_failure not in guard["failures"]:
            guard["failures"].append(incomplete_failure)
    guard["unresolved_groups"] = unresolved
    guard["failed_leaves"] = failed_leaves
    guard["output_applied"] = True
    must_revert = (
        (guard["enforced"] and not guard["passed"])
        or not guard["grounding_complete"]
    )
    if must_revert:
        leaf_contents.update(baseline)
        ref_map.clear()
        ref_map.update(ref_map_baseline)
        papers_lookup.clear()
        papers_lookup.update(papers_lookup_baseline)
        for leaf in leaves:
            leaf.paper_ids = list(
                leaf_paper_ids_baseline.get(_leaf_key(leaf), [])
            )
        guard["output_applied"] = False
        guard["status"] = (
            "rejected_incomplete_grounding"
            if not guard["grounding_complete"]
            else "reverted_by_local_guard"
        )
        guard["final_report_source"] = "original_before_grounding"
        logger.warning(
            "[Phase3] citation grounding reverted by quality guard: %s",
            ", ".join(guard["failures"]),
        )
    else:
        guard["status"] = "local_guard_passed"
        guard["final_report_source"] = "grounded"
    for audit in citation_leaf_audits:
        audit["output_applied"] = guard["output_applied"]
    return guard


def _extractive_leaf_digest(body: str, *, max_words: int = 80) -> str:
    """Zero-token extractive digest capturing lead + key analytical claims of a section."""
    cleaned = re.sub(r"\[(?:L?\d+|arxiv:[^\]]+|url:[^\]]+)\]", "", body or "")
    paragraphs = [
        p.strip()
        for p in cleaned.split("\n\n")
        if p.strip() and not p.lstrip().startswith(("#", "|", "!", "<", "```"))
    ]
    if not paragraphs:
        return (cleaned or "").strip()[:500]
    snippets = [paragraphs[0]]
    if len(paragraphs) > 1:
        snippets.append(paragraphs[-1])
    words = " ".join(snippets).split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]) + "..."


_POLISH_CACHE_VERSION = "polish-v1"


def _polish_cache_key(
    *,
    model: str,
    question: str,
    leaf: OutlineLeaf,
    draft: str,
    prior_digest: str,
    primary_host: dict[str, str],
    ref_map: dict,
    outline_map: str = "",
) -> str:
    """Key one polish call by every input that reaches the polish prompt."""
    refs = []
    for pid in sorted(set(leaf.paper_ids) | set(ref_map)):
        info = ref_map.get(pid) or {}
        refs.append([pid, info.get("num"), primary_host.get(pid, "")])
    return stable_key(
        _POLISH_CACHE_VERSION,
        model,
        CONFIG.polish_temperature,
        CONFIG.polish_max_tokens,
        question,
        leaf.path,
        outline_map,
        draft,
        prior_digest,
        refs,
    )


async def _polish_leaf_cached(
    *,
    client,
    model: str,
    question: str,
    leaf: OutlineLeaf,
    draft: str,
    prior_digest: str,
    primary_host: dict[str, str],
    ref_map: dict,
    papers_lookup: dict,
    outline_map: str = "",
) -> str:
    polish_key = _polish_cache_key(
        model=model,
        question=question,
        leaf=leaf,
        draft=draft,
        prior_digest=prior_digest,
        primary_host=primary_host,
        ref_map=ref_map,
        outline_map=outline_map,
    )
    cached_polish = cache_get("phase3_polish", polish_key)
    if isinstance(cached_polish, str) and cached_polish.strip():
        logger.info(f"[Phase3] polish cache hit for {leaf.path}")
        return cached_polish
    try:
        polished = await polish_leaf(
            client, model, question, leaf, draft,
            prior_digest=prior_digest,
            primary_host=primary_host,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
            outline_map=outline_map,
        )
    except Exception as e:
        logger.warning(f"[Phase3] polish failed for {leaf.path}: {e}; keeping draft")
        return draft
    if polished and polished.strip() and polished != draft:
        cache_set("phase3_polish", polish_key, polished)
        return polished
    return draft


async def _polish_pass_parallel(
    *,
    client,
    model: str,
    question: str,
    title: str,
    leaves: list[OutlineLeaf],
    leaf_contents: dict[str, str],
    outline: Outline,
    ref_map: dict,
    papers_lookup: dict,
    primary_host: dict[str, str],
    run_dir: Path | None,
    on_emit,
) -> list[tuple[str, str]]:
    """Polish all leaves concurrently.

    The rolling "prior sections" window is built from zero-token extractive
    digests of the *drafts* that precede each leaf, so no leaf has to wait for
    its predecessors to be polished. Every prompt input is known up front,
    which also makes each polish call cacheable across restarts.
    """
    window = max(1, CONFIG.polish_prior_window)
    n = len(leaves)
    drafts = {_leaf_key(leaf): leaf_contents.get(_leaf_key(leaf), "") for leaf in leaves}
    draft_digests: list[tuple[str, str]] = []
    jobs: list[tuple[int, OutlineLeaf, str]] = []
    for i, leaf in enumerate(leaves, 1):
        draft = drafts[_leaf_key(leaf)]
        if not draft.strip():
            continue
        prior_digest = "\n\n".join(
            f"### {path}\n{digest}".strip()
            for path, digest in draft_digests[-window:]
        )
        jobs.append((i, leaf, prior_digest))
        draft_digests.append(
            (leaf.path, _extractive_leaf_digest(draft, max_words=CONFIG.polish_summary_words))
        )

    semaphore = asyncio.Semaphore(max(1, CONFIG.polish_concurrency))
    outline_map = _numbered_outline_map(outline)
    completed = 0

    async def _one(i: int, leaf: OutlineLeaf, prior_digest: str) -> None:
        nonlocal completed
        key = _leaf_key(leaf)
        async with semaphore:
            polished = await _polish_leaf_cached(
                client=client,
                model=model,
                question=question,
                leaf=leaf,
                draft=drafts[key],
                prior_digest=prior_digest,
                primary_host=primary_host,
                ref_map=ref_map,
                papers_lookup=papers_lookup,
                outline_map=outline_map,
            )
        leaf_contents[key] = sanitize_survey_markdown(polished) or polished
        completed += 1
        try:
            await on_emit({
                "kind": "section_polished",
                "leaf": leaf.path,
                "chars": len(polished),
                "completed": completed,
                "total": n,
            })
        except Exception:
            pass

    await asyncio.gather(*[_one(i, leaf, prior) for i, leaf, prior in jobs])
    if run_dir is not None:
        try:
            partial = _build_partial_report(question, outline, leaf_contents, title=title)
            (Path(run_dir) / "survey-partial.md").write_text(partial, encoding="utf-8")
        except Exception:
            pass
    return [
        (
            leaf.path,
            _extractive_leaf_digest(
                leaf_contents[_leaf_key(leaf)], max_words=CONFIG.polish_summary_words
            ),
        )
        for _, leaf, _ in jobs
    ]


async def _polish_pass(
    *,
    client,
    model: str,
    question: str,
    title: str,
    leaves: list[OutlineLeaf],
    leaf_contents: dict[str, str],
    outline: Outline,
    ref_map: dict,
    papers_lookup: dict,
    primary_host: dict[str, str],
    run_dir: Path | None,
    on_emit,
) -> list[tuple[str, str]]:
    """Polish and summarize leaves in document order.

    Returns ``digests`` — a list of (leaf_path, digest) used both for the
    polish window and for the post-polish abstract generation.

    Mutates ``leaf_contents`` in place. Streaming events of kind
    ``section_polished`` are emitted (with the partial report) so the live
    UI / partial markdown reflects polished content as it lands.
    """
    if CONFIG.polish_parallel and CONFIG.polish_extractive_digest:
        return await _polish_pass_parallel(
            client=client,
            model=model,
            question=question,
            title=title,
            leaves=leaves,
            leaf_contents=leaf_contents,
            outline=outline,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
            primary_host=primary_host,
            run_dir=run_dir,
            on_emit=on_emit,
        )
    digests: list[tuple[str, str]] = []  # (leaf_path, digest)
    window = max(1, CONFIG.polish_prior_window)
    outline_map = _numbered_outline_map(outline)
    n = len(leaves)
    for i, leaf in enumerate(leaves, 1):
        key = _leaf_key(leaf)
        draft = leaf_contents.get(key, "")
        if not draft.strip():
            continue
        prior_digest = "\n\n".join(
            f"### {path}\n{digest}".strip()
            for path, digest in digests[-window:]
        )
        polished = draft
        if CONFIG.polish_enabled:
            polished = await _polish_leaf_cached(
                client=client,
                model=model,
                question=question,
                leaf=leaf,
                draft=draft,
                prior_digest=prior_digest,
                primary_host=primary_host,
                ref_map=ref_map,
                papers_lookup=papers_lookup,
                outline_map=outline_map,
            )

        leaf_contents[key] = sanitize_survey_markdown(polished) or polished

        # Stream the partial polished report so users see the in-progress
        # coherence pass in the UI.
        partial = _build_partial_report(question, outline, leaf_contents, title=title)
        if run_dir is not None:
            try:
                (Path(run_dir) / "survey-partial.md").write_text(
                    partial, encoding="utf-8"
                )
            except Exception:
                pass
        try:
            await on_emit({
                "kind": "section_polished",
                "leaf": leaf.path,
                "chars": len(polished),
                "completed": i,
                "total": n,
                "partial_report": partial,
            })
        except Exception:
            pass

        if CONFIG.polish_extractive_digest:
            digest = _extractive_leaf_digest(
                leaf_contents[key],
                max_words=CONFIG.polish_summary_words,
            )
        else:
            try:
                digest = await summarize_leaf(
                    client, model, leaf, polished,
                    max_words=CONFIG.polish_summary_words,
                )
            except Exception as e:
                logger.warning(
                    f"[Phase3] summarize failed for {leaf.path}: {e}"
                )
                digest = _extractive_leaf_digest(
                    leaf_contents[key],
                    max_words=CONFIG.polish_summary_words,
                )
        digests.append((leaf.path, digest))
        logger.info(
            f"[Phase3] {i}/{n} polished — "
            f"{leaf.path} ({len(polished)} chars)"
        )

    return digests


def _print_event(event: dict, partial_path: Path | None = None) -> None:
    kind = event.get("kind") or "event"
    extras: list[str] = []
    for key in ("leaf", "chars", "completed", "total", "abstract_words"):
        if key in event:
            extras.append(f"{key}={event[key]}")
    print(f"[P3/{kind}] {' '.join(extras)}".rstrip())
    if partial_path is not None and kind in {"section_done", "section_polished"}:
        partial = event.get("partial_report")
        if isinstance(partial, str):
            try:
                partial_path.write_text(partial, encoding="utf-8")
            except Exception:
                pass


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Run phase 3 (draft assembly) for an existing run directory."
    )
    parser.add_argument(
        "run_dir",
        help="Existing run directory containing outline.json and papers.jsonl.",
    )
    parser.add_argument(
        "--question",
        default="",
        help="Optional survey question/topic override.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-event progress output.",
    )
    parser.add_argument(
        "--resume-draft",
        action="store_true",
        help="Reuse sections from draft.json; run only configured post-processing.",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir).expanduser().resolve()
    question = args.question.strip() or load_question_from_run_dir(
        run_dir, fallback=run_dir.name.replace("_", " ")
    )
    if not question:
        raise ValueError("question is required; pass --question or ensure meta.json contains it")
    partial_path = run_dir / "survey-partial.md"

    on_event = None
    if not args.quiet:
        on_event = lambda e: _print_event(e, partial_path)

    result, _outline, _tree_payload, _db = asyncio.run(
        run_phase3_from_run_dir(
            run_dir,
            topic_override=question,
            on_event=on_event,
            resume_existing=args.resume_draft,
        )
    )
    print(json.dumps({
        "run_dir": str(run_dir),
        "report_path": str(result.report_path or ""),
        "draft_path": str(result.draft_path or ""),
        "title": result.title,
        "abstract_words": len(result.abstract.split()) if result.abstract else 0,
        "report_chars": len(result.report),
        "mm_total": len(result.mm_records),
        "mm_rendered": sum(1 for r in result.mm_records if r.get("rendered")),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    sys.exit(_main() or 0)
