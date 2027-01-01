"""Agent-loop variant of the outline restructure pass (ReAct style).

This is the sole supported outline-restructure implementation.
The agent now drives a single shared ``messages`` conversation across rounds,
emits OpenAI ``tool_calls``, and we feed the tool results back as
``role=tool`` messages so the model sees its own thinking across rounds.

Tools the agent can call:
    - ``browse(paper_indices, focus)``  read 1-2 papers from ``papers.jsonl``.
    - ``rewrite_outline(outline_md, rationale)``  emit a full rewritten outline.
    - ``finalize_outline(reason)``  declare the current outline good enough.

Two entry shapes are supported, same as before:
    - input is ``outline.md``: heading skeleton is extracted and padded with
      the fixed framing sections. The padded ``outline_title.md`` is written
      next to it.
    - input is another heading-only outline:
      it is used as-is, no padding.

Outputs (next to the input):
    - ``outline_title.md``                  (only when starting from outline.md)
    - ``outline_restructured_agent.md``     final restructured outline
    - ``restructure_agent_trace.json``      per-round trace
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from seer.agents.outline_restructure import (
    LEADING_H2,
    TRAILING_H2,
    build_outline_title,
    extract_headings,
    get_fixed_sections,
)
from seer.agents.outline_restructure_validation import (
    find_outline_structure_issues,
    strip_manual_heading_numbers,
)
from seer.core.settings import OUTLINE_CONFIG as CONFIG
from seer.prompts.language import resolve_output_language
from seer.prompts.outline_restructure import (
    OUTLINE_RESTRUCTURE_AGENT_SYSTEM_PROMPT,
    build_outline_restructure_final_user_prompt,
    build_outline_restructure_initial_user_prompt,
    build_outline_restructure_system_prompt,
    build_outline_restructure_progress_prompt,
)
from seer.retrieval import search as search_tools
from seer.utils.llm import (
    chat_completions_create,
    extract_tool_calls_from_message,
    get_outline_client,
    parse_tool_args,
)
from seer.utils.markdown import keep_only_headings, strip_code_fence

DEFAULT_MAX_ROUNDS = 6
MAX_BROWSES_PER_CALL = 2
BROWSE_RESULT_CHARS = 2400


_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")


# ---------------------------------------------------------------------------
# I/O helpers (kept compatible with the previous module so callers keep working)
# ---------------------------------------------------------------------------


def _looks_like_padded_outline(md_text: str, output_language: str = "auto") -> bool:
    # When auto-injection of common sections is disabled, no padding is expected.
    if not CONFIG.inject_common_sections:
        return True
    titles = {t.strip().lower() for lvl, t in extract_headings(md_text) if lvl == 2}
    leading_h2, trailing_h2 = get_fixed_sections(
        output_language,
        source_text=md_text,
    )
    leading_hits = sum(1 for h in leading_h2 if h.lower() in titles)
    trailing_hits = sum(1 for h in trailing_h2 if h.lower() in titles)
    return leading_hits >= len(leading_h2) and trailing_hits >= len(trailing_h2)


def _load_input_outline(
    input_path: Path,
    run_dir: Path,
    output_language: str = "auto",
) -> tuple[str, Path | None]:
    md_text = input_path.read_text(encoding="utf-8")
    if _looks_like_padded_outline(md_text, output_language):
        return md_text, None
    headings = extract_headings(md_text)
    if not headings:
        raise ValueError(f"No markdown headings found in {input_path}")
    padded = build_outline_title(headings, output_language=output_language)
    title_path = run_dir / "outline_title.md"
    title_path.write_text(padded, encoding="utf-8")
    print(f"[restructure-agent] Wrote heading skeleton: {title_path}")
    return padded, title_path


def _load_papers(papers_path: Path) -> list[dict[str, Any]]:
    if not papers_path.exists():
        print(
            f"[restructure-agent] Warning: papers.jsonl not found at {papers_path}; "
            "agent will run without browse evidence."
        )
        return []
    out: list[dict[str, Any]] = []
    for line in papers_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _format_paper_catalog(papers: list[dict[str, Any]]) -> str:
    if not papers:
        return "(no papers available)"
    rows = ["idx | title | url"]
    for i, p in enumerate(papers):
        title = str(p.get("title") or "").strip().replace("\n", " ")
        url = str(p.get("url") or "").strip()
        rows.append(f"{i} | {title[:160]} | {url}")
    return "\n".join(rows)


def _browse_target_for(paper: dict[str, Any]) -> str:
    arxiv_id = str(paper.get("arxiv_id") or "").strip()
    if arxiv_id:
        return arxiv_id
    url = str(paper.get("url") or "").strip()
    if url:
        return url
    return str(paper.get("paper_id") or "").strip()


_FIXED_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "Introduction": ("introduction", "引言", "导论", "绪论"),
    "Backgrounds and Foundation": (
        "backgrounds and foundation",
        "background and foundation",
        "backgrounds and foundations",
        "background and foundations",
        "背景与基础",
        "背景和基础",
    ),
    "Benchmarks and Evaluation": (
        "benchmarks and evaluation",
        "benchmark and evaluation",
        "evaluation and benchmarks",
        "基准与评估",
        "基准和评估",
    ),
    "Challenges and Future Directions": (
        "challenges and future directions",
        "challenges and future direction",
        "open challenges and future directions",
        "挑战与未来方向",
        "挑战和未来方向",
    ),
    "Conclusion": ("conclusion", "结论", "总结"),
}


def _match_fixed_section(
    text: str,
    output_language: str = "auto",
    source_text: str = "",
) -> str | None:
    norm = text.strip().lower()
    if not norm:
        return None
    leading_h2, trailing_h2 = get_fixed_sections(
        output_language,
        source_text=source_text,
    )
    target_titles = (*leading_h2, *trailing_h2)
    for index, (canonical, aliases) in enumerate(_FIXED_SECTION_ALIASES.items()):
        candidates = {canonical.lower(), *(alias.lower() for alias in aliases)}
        if norm in candidates:
            return target_titles[index]
        if norm.startswith(canonical.lower() + " ") or norm.startswith(canonical.lower() + ":"):
            return target_titles[index]
    return None


def enforce_fixed_sections(md: str, output_language: str = "auto") -> tuple[str, list[str]]:
    notes: list[str] = []
    new_lines: list[str] = []
    in_fence = False
    for line in md.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            new_lines.append(line)
            continue
        if in_fence:
            new_lines.append(line)
            continue
        stripped = line.rstrip()
        m = _HEADING_RE.match(stripped)
        if m and len(m.group(1)) == 2:
            title = m.group(2).strip()
            canonical = _match_fixed_section(
                title,
                output_language,
                source_text=md,
            )
            if canonical and title != canonical:
                notes.append(f"renamed `## {title}` -> `## {canonical}`")
                new_lines.append(f"## {canonical}")
                continue
        new_lines.append(stripped)
    return "\n".join(new_lines).rstrip() + "\n", notes


def _parse_json_blob(text: str) -> dict[str, Any] | None:
    """Best-effort: pull the first JSON object out of a model reply."""
    if not text:
        return None
    s = strip_code_fence(text)
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(s)):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                blob = s[start : i + 1]
                try:
                    return json.loads(blob)
                except json.JSONDecodeError:
                    return None
    return None


# ---------------------------------------------------------------------------
# ReAct system prompt + tool schemas
# ---------------------------------------------------------------------------


_TOOL_DEFS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "browse",
            "description": (
                "Read 1 or 2 papers from the catalog by index. Returns a "
                "compact, query-focused summary for each. Use this to ground "
                "a structural decision when you are uncertain. Do not browse "
                "the same paper twice."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_indices": {
                        "type": "array",
                        "description": (
                            "1-2 integer indices from the paper catalog "
                            "shown in the first user message."
                        ),
                        "items": {"type": "integer"},
                        "minItems": 1,
                        "maxItems": MAX_BROWSES_PER_CALL,
                    },
                    "focus": {
                        "type": "string",
                        "description": (
                            "The question the browse should answer, e.g. "
                            "'how do recent agent-memory surveys organize "
                            "temporal vs episodic memory?'"
                        ),
                    },
                },
                "required": ["paper_indices", "focus"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rewrite_outline",
            "description": (
                "Replace the working outline with a fully rewritten version. "
                "Provide ONLY Markdown headings (#, ##, ###, ####) in "
                "`outline_md`. The five fixed framing sections must remain "
                "verbatim. You MUST also describe how each middle ## "
                "in the new outline relates to the middle ## sections of the "
                "ORIGINAL input outline via the `mapping` field. This mapping "
                "is what lets downstream stages carry over per-section "
                "metadata (paper_ids, checklist_ids, brief) automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "outline_md": {
                        "type": "string",
                        "description": (
                            "The full rewritten outline. Markdown headings "
                            "only — no prose, no bullets, no commentary, no "
                            "code fence."
                        ),
                    },
                    "rationale": {
                        "type": "string",
                        "description": "1-2 sentences on what changed and why.",
                    },
                    "mapping": {
                        "type": "array",
                        "description": (
                            "One entry per MIDDLE ## section in the new "
                            "outline (do not list fixed framing "
                            "sections). Each entry uses one of these shapes:\n"
                            "  {\"new_h2\": \"<new middle ## title>\", "
                            "\"op\": \"keep\",     \"from\": [\"<original ## "
                            "title>\"]}\n"
                            "  {\"new_h2\": \"...\", \"op\": \"merge_of\",  "
                            "\"from\": [\"A\", \"B\", ...]}\n"
                            "  {\"new_h2\": \"...\", \"op\": \"split_from\","
                            " \"from\": [\"A\"]}\n"
                            "  {\"new_h2\": \"...\", \"op\": \"new\",       "
                            "\"from\": []}\n"
                            "Use \"keep\" even when you renamed the section "
                            "(synonym swap). Use \"merge_of\" / \"split_from\""
                            " for structural moves. Use \"new\" only when "
                            "there is no original counterpart at all. The "
                            "###/#### headings under an op=new section become "
                            "new JSON leaves with empty evidence IDs, which "
                            "the draft stage seeds before writing. Every "
                            "original middle ## that has no surviving home "
                            "should be reported with a single trailing "
                            "{\"dropped\": [\"X\", \"Y\"]} entry."
                        ),
                        "items": {"type": "object"},
                    },
                },
                "required": ["outline_md", "rationale", "mapping"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_outline",
            "description": (
                "Declare the current outline good enough and end the loop. "
                "Only allowed after at least one rewrite has been applied."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": (
                            "1-2 sentences on why the outline is ready."
                        ),
                    },
                },
                "required": ["reason"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Agent state + tool execution
# ---------------------------------------------------------------------------


@dataclass
class _AgentState:
    outline_md: str
    output_language: str = "auto"
    browsed: dict[int, str] = field(default_factory=dict)
    rewrites: int = 0
    browses: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    last_mapping: list[dict[str, Any]] = field(default_factory=list)
    last_rationale: str = ""


async def _exec_browse(
    args: dict[str, Any],
    papers: list[dict[str, Any]],
    state: _AgentState,
) -> tuple[str, dict[str, Any]]:
    raw_indices = args.get("paper_indices") or []
    focus = str(args.get("focus") or "").strip()
    cleaned: list[int] = []
    for raw in raw_indices[:MAX_BROWSES_PER_CALL]:
        try:
            idx = int(raw)
        except (TypeError, ValueError):
            continue
        if idx < 0 or idx >= len(papers):
            continue
        if idx in state.browsed:
            continue
        cleaned.append(idx)
    if not cleaned:
        return (
            "browse: no new valid indices to browse "
            "(empty list, out of range, or already-browsed).",
            {"requested": raw_indices, "browsed": [], "focus": focus},
        )

    async def _one(idx: int) -> dict[str, Any]:
        paper = papers[idx]
        target = _browse_target_for(paper)
        if not target:
            return {"idx": idx, "target": "", "content": "(no browse target)"}
        try:
            content = await asyncio.to_thread(search_tools.browse, target, focus or "")
        except Exception as exc:
            content = f"(browse failed: {exc})"
        content = (content or "").strip()
        if len(content) > BROWSE_RESULT_CHARS:
            content = content[:BROWSE_RESULT_CHARS] + "\n[truncated]"
        return {"idx": idx, "target": target, "content": content}

    gathered = await asyncio.gather(*[_one(i) for i in cleaned])
    parts = []
    browsed_meta = []
    for item in gathered:
        if item["content"] and not item["content"].startswith("(browse failed"):
            state.browsed[item["idx"]] = item["content"]
        title = str(papers[item["idx"]].get("title") or "").strip()
        parts.append(f"[{item['idx']}] {title}\n{item['content']}")
        browsed_meta.append(
            {"idx": item["idx"], "target": item["target"], "chars": len(item["content"])}
        )
    state.browses += 1
    return ("\n\n".join(parts), {"requested": raw_indices, "browsed": browsed_meta, "focus": focus})


def _exec_rewrite(args: dict[str, Any], state: _AgentState) -> tuple[str, dict[str, Any]]:
    raw = str(args.get("outline_md") or "")
    rationale = str(args.get("rationale") or "").strip()
    mapping_raw = args.get("mapping") or []
    if not isinstance(mapping_raw, list):
        mapping_raw = []
    cleaned = keep_only_headings(strip_code_fence(raw))
    if not cleaned.strip():
        return (
            "rewrite_outline: rejected — outline_md was empty after stripping "
            "non-heading content. Re-emit the full outline using only #, ##, "
            "###, #### headings.",
            {"applied": False, "reason": "empty after cleaning"},
        )
    if not mapping_raw:
        return (
            "rewrite_outline: rejected — mapping was empty. You MUST include "
            "a mapping array describing how each middle ## in the new outline "
            "relates to the original middle ##s (keep/merge_of/split_from/new) "
            "plus a trailing {\"dropped\": [...]} entry. Without mapping "
            "downstream stages cannot inherit paper_ids/checklist_ids.",
            {"applied": False, "reason": "empty mapping"},
        )
    enforced, notes = enforce_fixed_sections(cleaned, state.output_language)
    enforced, numbering_notes = strip_manual_heading_numbers(enforced)
    notes.extend(numbering_notes)
    structure_issues = find_outline_structure_issues(
        enforced,
        state.output_language,
        require_fixed_sections=CONFIG.inject_common_sections,
    )
    if structure_issues:
        return (
            "rewrite_outline: rejected — structural audit failed: "
            + "; ".join(structure_issues)
            + ". Rewrite the full hierarchy, remove duplicate topic ownership, "
            "and preserve every fixed section exactly once.",
            {"applied": False, "reason": "structural audit", "issues": structure_issues},
        )
    state.outline_md = enforced
    state.rewrites += 1
    state.last_mapping = [m for m in mapping_raw if isinstance(m, dict)]
    state.last_rationale = rationale
    meta = {
        "applied": True,
        "rationale": rationale,
        "mapping_entries": len(state.last_mapping),
        "fixed_section_enforced": notes,
        "outline_chars": len(enforced),
    }
    msg_lines = ["rewrite_outline: applied."]
    if notes:
        msg_lines.append("Fixed framing sections were auto-restored: " + "; ".join(notes))
    msg_lines.append(
        f"Mapping accepted with {len(state.last_mapping)} entries; "
        "downstream stages will use it to inherit paper_ids/checklist_ids."
    )
    msg_lines.append("New working outline:")
    msg_lines.append(enforced.rstrip())
    return ("\n".join(msg_lines), meta)


def _exec_finalize(
    args: dict[str, Any], state: _AgentState
) -> tuple[str, dict[str, Any], bool]:
    reason = str(args.get("reason") or "").strip()
    if state.rewrites == 0:
        return (
            "finalize_outline: rejected — at least one rewrite_outline must "
            "be applied before finalizing. Produce a rewrite first.",
            {"finalized": False, "reason": reason or "(none)"},
            False,
        )
    structure_issues = find_outline_structure_issues(
        state.outline_md,
        state.output_language,
        require_fixed_sections=CONFIG.inject_common_sections,
    )
    if structure_issues:
        return (
            "finalize_outline: rejected — unresolved structural issues: "
            + "; ".join(structure_issues),
            {"finalized": False, "reason": reason, "issues": structure_issues},
            False,
        )
    return ("finalize_outline: accepted. Loop will end.", {"finalized": True, "reason": reason}, True)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def _initial_user_message(state: _AgentState, papers: list[dict[str, Any]], max_rounds: int) -> str:
    return build_outline_restructure_initial_user_prompt(
        outline_md=state.outline_md,
        paper_catalog=_format_paper_catalog(papers),
        max_rounds=max_rounds,
        output_language=state.output_language,
    )


def _progress_nudge(state: _AgentState, round_idx: int, max_rounds: int) -> str:
    return build_outline_restructure_progress_prompt(
        round_idx=round_idx,
        max_rounds=max_rounds,
        rewrites=state.rewrites,
        browses=state.browses,
    )


def _json_default(obj: Any) -> Any:
    """Stringify OpenAI message objects when dumping the trace."""
    if hasattr(obj, "model_dump"):
        try:
            return obj.model_dump()
        except Exception:
            pass
    if hasattr(obj, "to_dict"):
        try:
            return obj.to_dict()
        except Exception:
            pass
    return str(obj)


async def _run_restructure_loop(
    client: Any,
    model: str,
    state: _AgentState,
    messages: list[Any],
    papers: list[dict[str, Any]],
    max_rounds: int,
) -> tuple[_AgentState, list[Any], bool]:
    """Run the ReAct browse/rewrite/finalize loop."""
    finalized = False
    nudge_strikes = 0
    for round_idx in range(1, max_rounds + 1):
        print(f"[restructure-agent] === round {round_idx}/{max_rounds} ===")

        # Per-round state nudge as a transient system message; the model sees
        # rewrites/browses counters and is reminded to act.
        round_messages = list(messages) + [
            {"role": "system", "content": _progress_nudge(state, round_idx, max_rounds)}
        ]

        response = await chat_completions_create(
            client,
            model=model,
            messages=round_messages,
            tools=_TOOL_DEFS,
            tool_choice="auto",
            temperature=0.6,
        )
        choice = response.choices[0]
        message = choice.message
        tool_calls = extract_tool_calls_from_message(message)
        assistant_text = (message.content or "").strip()

        messages.append(message)

        round_record: dict[str, Any] = {
            "round": round_idx,
            "assistant_text": assistant_text,
            "finish_reason": getattr(choice, "finish_reason", ""),
            "tool_calls": [],
        }

        if not tool_calls:
            nudge_strikes += 1
            nudge = (
                "No tool call emitted. You MUST call exactly one of "
                "`browse`, `rewrite_outline`, or `finalize_outline` this turn."
            )
            messages.append({"role": "user", "content": nudge})
            round_record["nudge"] = nudge
            state.history.append(round_record)
            print(f"[restructure-agent] round {round_idx} no tool call; nudging.")
            if nudge_strikes >= 2:
                print("[restructure-agent] Two nudges in a row; bailing out of loop.")
                break
            continue
        nudge_strikes = 0

        # Execute every tool call in this assistant turn (in practice the
        # system prompt asks for one). Each one becomes a `tool` message.
        for tc in tool_calls:
            name = tc.function.name
            args = parse_tool_args(tc.function.arguments)
            tc_id = tc.id

            if name == "browse":
                tool_text, meta = await _exec_browse(args, papers, state)
            elif name == "rewrite_outline":
                tool_text, meta = _exec_rewrite(args, state)
            elif name == "finalize_outline":
                tool_text, meta, finalized = _exec_finalize(args, state)
            else:
                tool_text = (
                    f"Unknown tool `{name}`. Call one of: browse, "
                    "rewrite_outline, finalize_outline."
                )
                meta = {"unknown_tool": name}

            messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_text})
            round_record["tool_calls"].append(
                {
                    "name": name,
                    "arguments": args,
                    "meta": meta,
                    "result_preview": tool_text[:800],
                }
            )

        state.history.append(round_record)
        print(
            f"[restructure-agent] round {round_idx} tools="
            f"{[tc.function.name for tc in tool_calls]} "
            f"rewrites={state.rewrites} browses={state.browses}"
        )
        if finalized:
            break

    return state, messages, finalized


async def _run_final_rewrite(
    client: Any,
    model: str,
    state: _AgentState,
) -> _AgentState:
    """Force one final rewrite outside the ReAct loop so the artifact is real."""
    reason = (
        "no rewrite happened during the ReAct loop"
        if state.rewrites == 0
        else "ReAct loop ended without finalize"
    )
    print(f"[restructure-agent] Running final rewrite pass ({reason}).")
    previous_md = state.outline_md
    final_user = build_outline_restructure_final_user_prompt(
        state.outline_md,
        output_language=state.output_language,
    )
    final_resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {
                "role": "system",
                "content": build_outline_restructure_system_prompt(
                    state.output_language,
                    source_text=state.outline_md,
                    inject_common_sections=CONFIG.inject_common_sections,
                ),
            },
            {"role": "user", "content": final_user},
        ],
        temperature=0.6,
        max_tokens=8192,
    )
    final_raw = (final_resp.choices[0].message.content or "").strip()
    # Try to parse as JSON for mapping; fall back to plain markdown.
    final_md_candidate = ""
    final_mapping: list[dict[str, Any]] = []
    from_json = _parse_json_blob(final_raw) if final_raw else None
    if from_json and isinstance(from_json, dict):
        final_md_candidate = str(from_json.get("outline_md") or "")
        mp = from_json.get("mapping")
        if isinstance(mp, list):
            final_mapping = [m for m in mp if isinstance(m, dict)]
    if not final_md_candidate.strip():
        final_md_candidate = final_raw
    if not final_mapping and state.last_mapping:
        print(
            "[restructure-agent] Final rewrite omitted mapping; "
            "keeping the latest accepted rewrite and mapping."
        )
        final_mapping = list(state.last_mapping)
        final_md_candidate = previous_md
    final_md = keep_only_headings(strip_code_fence(final_md_candidate))
    if not final_md.strip() or not final_mapping:
        print(
            "[restructure-agent] Final rewrite returned empty headings or no mapping "
            f"(raw_chars={len(final_raw)}); keeping previous validated outline unchanged."
        )
        state.history.append(
            {
                "round": "final",
                "reason": reason,
                "rewrite_raw_chars": len(final_raw),
                "rewrite_applied": False,
                "previous_md_chars": len(previous_md),
                "fallback": "kept_previous_outline",
            }
        )
        return state
    final_notes: list[str] = []
    if final_md.strip():
        final_md, final_notes = enforce_fixed_sections(final_md, state.output_language)
        final_md, numbering_notes = strip_manual_heading_numbers(final_md)
        final_notes.extend(numbering_notes)
        structure_issues = find_outline_structure_issues(
            final_md,
            state.output_language,
            require_fixed_sections=CONFIG.inject_common_sections,
        )
        if structure_issues:
            print(
                "[restructure-agent] Final outline rewrite failed structural audit ("
                + "; ".join(structure_issues)
                + "); keeping previous validated outline unchanged."
            )
            state.history.append(
                {
                    "round": "final",
                    "reason": reason,
                    "rewrite_raw_chars": len(final_raw),
                    "rewrite_applied": False,
                    "previous_md_chars": len(previous_md),
                    "fallback": "structural_audit_kept_previous",
                }
            )
            return state
        state.outline_md = final_md
        if final_mapping:
            state.last_mapping = final_mapping
    state.history.append(
        {
            "round": "final",
            "reason": reason,
            "rewrite_raw_chars": len(final_raw),
            "rewrite_applied": bool(final_md.strip()),
            "previous_md_chars": len(previous_md),
            "fixed_section_enforced": final_notes,
            "mapping_entries": len(state.last_mapping),
        }
    )
    return state


def _write_restructure_artifacts(
    run_dir: Path,
    input_path: Path,
    state: _AgentState,
    finalized: bool,
    max_rounds: int,
    papers: list[dict[str, Any]],
) -> Path:
    """Write the restructured outline, projected JSON, and trace files."""
    out_path = run_dir / "outline_restructured_agent.md"
    out_path.write_text(state.outline_md, encoding="utf-8")

    # If an original outline.json is sitting next to us, project the new
    # markdown + mapping back into a draft-ready JSON payload so downstream
    # stages (draft/latex) can pick it up automatically.
    restructured_json_path: Path | None = None
    mapping_json_path: Path | None = None
    draft_input_path: Path | None = None
    mapping_payload: dict[str, Any] | None = None
    original_outline_json_path = run_dir / "outline.json"
    if original_outline_json_path.exists() and state.last_mapping:
        try:
            original_outline_json = json.loads(
                original_outline_json_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            print(
                f"[restructure-agent] Could not parse {original_outline_json_path}: {exc}; "
                "skipping outline.json projection."
            )
            original_outline_json = None
        if isinstance(original_outline_json, dict):
            try:
                from seer.agents.outline_restructure_mapping import (
                    build_draft_input_from_outline_json,
                    build_restructured_outline_json,
                    find_restructured_projection_issues,
                )
            except ImportError:  # script-mode
                from outline_restructure_mapping import (  # type: ignore
                    build_draft_input_from_outline_json,
                    build_restructured_outline_json,
                    find_restructured_projection_issues,
                )
            restructured_json, mapping_payload = build_restructured_outline_json(
                state.outline_md, state.last_mapping, original_outline_json
            )
            projection_issues = find_restructured_projection_issues(
                restructured_json,
                mapping_payload,
            )
            mapping_payload["projection_issues"] = projection_issues
            mapping_json_path = run_dir / "outline_restructured_agent_mapping.json"
            mapping_json_path.write_text(
                json.dumps(
                    {
                        "rationale": state.last_rationale,
                        "agent_mapping": state.last_mapping,
                        **mapping_payload,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[restructure-agent] Wrote mapping: {mapping_json_path}")
            for warning in mapping_payload.get("warnings", []) or []:
                print(f"[restructure-agent] mapping warning: {warning}")
            if projection_issues:
                for stale_name in (
                    "outline_restructured_agent.json",
                    "outline_restructured_agent_draft_input.json",
                ):
                    (run_dir / stale_name).unlink(missing_ok=True)
                print(
                    "[restructure-agent] Rejected incomplete JSON projection; "
                    "draft will fall back to the original outline.json: "
                    + "; ".join(projection_issues)
                )
            else:
                restructured_json_path = run_dir / "outline_restructured_agent.json"
                restructured_json_path.write_text(
                    json.dumps(restructured_json, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                draft_input = build_draft_input_from_outline_json(restructured_json)
                draft_input_path = run_dir / "outline_restructured_agent_draft_input.json"
                draft_input_path.write_text(
                    json.dumps(draft_input, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
                print(
                    f"[restructure-agent] Wrote restructured outline.json: "
                    f"{restructured_json_path}"
                )
                print(
                    f"[restructure-agent] Wrote draft_input bundle: "
                    f"{draft_input_path}"
                )
    else:
        if not original_outline_json_path.exists():
            print(
                f"[restructure-agent] No original outline.json at {original_outline_json_path}; "
                "skipping JSON projection."
            )
        else:
            print(
                "[restructure-agent] No valid mapping was produced; skipping "
                "outline_restructured_agent.json so draft falls back to outline.json."
            )

    need_final = (not finalized) or (state.rewrites == 0)
    trace_path = run_dir / "restructure_agent_trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "input_path": str(input_path),
                "papers": len(papers),
                "max_rounds": max_rounds,
                "finalized": finalized,
                "rewrites": state.rewrites,
                "browses": state.browses,
                "ran_final_rewrite": need_final,
                "last_rationale": state.last_rationale,
                "outline_restructured_agent_json": (
                    str(restructured_json_path) if restructured_json_path else ""
                ),
                "mapping_warnings": (
                    mapping_payload.get("warnings", []) if mapping_payload else []
                ),
                "history": state.history,
            },
            ensure_ascii=False,
            indent=2,
            default=_json_default,
        ),
        encoding="utf-8",
    )
    print(f"[restructure-agent] Wrote restructured outline: {out_path}")
    print(f"[restructure-agent] Wrote trace: {trace_path}")
    return out_path


async def restructure_outline_with_agent(
    run_dir: Path,
    *,
    input_path: Path | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> Path:
    """Run the ReAct restructure loop on ``run_dir``."""
    run_dir = Path(run_dir)
    if input_path is None:
        for candidate in ("outline_title.md", "outline.md"):
            cand_path = run_dir / candidate
            if cand_path.exists():
                input_path = cand_path
                break
    if input_path is None or not Path(input_path).exists():
        raise FileNotFoundError(
            f"No input outline found under {run_dir}. Pass input_path explicitly."
        )

    input_text = Path(input_path).read_text(encoding="utf-8")
    output_language = resolve_output_language("auto", input_text)
    outline_md, _ = _load_input_outline(
        Path(input_path),
        run_dir,
        output_language=output_language,
    )
    papers = _load_papers(run_dir / "papers.jsonl")
    print(
        f"[restructure-agent] papers.jsonl entries: {len(papers)}; "
        f"max_rounds={max_rounds}"
    )

    client, model = get_outline_client()
    state = _AgentState(
        outline_md=outline_md,
        output_language=output_language,
    )

    messages: list[Any] = [
        {
                "role": "system",
                "content": build_outline_restructure_system_prompt(
                    state.output_language,
                    source_text=state.outline_md,
                    inject_common_sections=CONFIG.inject_common_sections,
                ),
            },
        {"role": "user", "content": _initial_user_message(state, papers, max_rounds)},
    ]

    state, messages, finalized = await _run_restructure_loop(
        client=client,
        model=model,
        state=state,
        messages=messages,
        papers=papers,
        max_rounds=max_rounds,
    )

    need_final = (not finalized) or (state.rewrites == 0)
    if need_final:
        state = await _run_final_rewrite(client=client, model=model, state=state)

    return _write_restructure_artifacts(
        run_dir=run_dir,
        input_path=Path(input_path),
        state=state,
        finalized=finalized,
        max_rounds=max_rounds,
        papers=papers,
    )
