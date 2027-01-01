"""Build a restructured ``outline.json`` from the agent's new markdown + mapping.

The agent loop (``outline_restructure_agent``) outputs:
  - a rewritten outline markdown skeleton (``outline_restructured_agent.md``);
  - a ``mapping`` list describing how each middle ``##`` in the new outline
    relates to the middle ``##`` sections of the ORIGINAL ``outline.json``
    (one of ``keep`` / ``merge_of`` / ``split_from`` / ``new``), plus a
    trailing ``{"dropped": [...]}`` entry.

This module consumes those two artefacts and produces:
  - a new ``outline.json``-shaped payload that downstream draft/latex stages
    can consume directly. Middle ``##`` sections inherit ``paper_ids`` /
    ``checklist_ids`` / ``brief`` from their original counterparts according
    to the mapping. ``###`` and ``####`` levels are only inherited
    positionally when the parent ``##`` is a 1-to-1 ``keep`` (since structural
    moves between sections cannot be aligned safely).
  - a normalized mapping payload that records the operation applied to every
    new section and any warnings (mapping entries referencing original names
    that do not exist, or original ``##`` sections the mapping forgot to
    account for).

Note: the original ``outline.json`` does NOT store the five fixed framing
sections (Introduction / Backgrounds and Foundation / Benchmarks and
Evaluation / Challenges and Future Directions / Conclusion) — those live only
in the markdown. So this module also only deals with middle ``##`` sections.
"""

from __future__ import annotations

import re
from typing import Any

try:
    from seer.agents.outline_restructure import LEADING_H2, TRAILING_H2, extract_headings
except ImportError:  # pragma: no cover
    from seer.agents.outline_restructure import LEADING_H2, TRAILING_H2, extract_headings


_FIXED_H2 = {
    h.strip().lower()
    for h in (
        *LEADING_H2,
        *TRAILING_H2,
        "引言",
        "背景与基础",
        "基准与评估",
        "挑战与未来方向",
        "结论",
    )
}
_NUM_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*")
_VALID_OPS = {"keep", "merge_of", "split_from", "new"}


def _strip_num_prefix(text: str) -> str:
    return _NUM_PREFIX_RE.sub("", text or "").strip()


def _normalize_title(text: str) -> str:
    """Case-fold, drop numeric prefixes, collapse whitespace for comparison."""
    return " ".join(_strip_num_prefix(text).lower().split())


def _extract_new_middle_h2_titles(new_md: str) -> list[str]:
    """Return the middle ## titles in the new outline, preserving order."""
    out: list[str] = []
    for lvl, title in extract_headings(new_md):
        if lvl != 2:
            continue
        if title.strip().lower() in _FIXED_H2:
            continue
        out.append(title.strip())
    return out


def _new_h2_sections_from_markdown(
    new_md: str,
    title: str,
) -> list[dict[str, Any]]:
    """Materialize writable H2/H3 leaves for a genuinely new H1 section.

    New sections have no inherited paper IDs, but their headings are still a
    valid writing plan. Keeping those headings in the JSON projection lets
    the draft stage seed evidence and write the new section instead of
    treating it as an empty, invalid container.
    """
    headings = extract_headings(new_md)
    target = _normalize_title(title)
    in_target = False
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for level, raw_title in headings:
        normalized = _normalize_title(raw_title)
        if level == 2:
            if in_target:
                break
            in_target = normalized == target
            continue
        if not in_target:
            continue
        clean_title = _strip_num_prefix(raw_title)
        if level == 3:
            current = {
                "h2": clean_title,
                "brief": "",
                "paper_ids": [],
                "checklist_ids": [],
                "h3_sections": [],
            }
            sections.append(current)
        elif level == 4 and current is not None:
            current["h3_sections"].append(
                {
                    "h3": clean_title,
                    "brief": "",
                    "paper_ids": [],
                    "checklist_ids": [],
                }
            )

    if not sections:
        sections.append(
            {
                "h2": _strip_num_prefix(title),
                "brief": "",
                "paper_ids": [],
                "checklist_ids": [],
                "h3_sections": [],
            }
        )
    return sections


def _index_original_middle_sections(
    original_outline_json: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(by_norm_title, ordered_entries)`` for the original middle ##."""
    by_norm: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for entry in original_outline_json.get("h1_sections") or []:
        if not isinstance(entry, dict):
            continue
        raw_title = str(entry.get("h1") or "").strip()
        if not raw_title:
            continue
        if raw_title.strip().lower() in _FIXED_H2 or _strip_num_prefix(raw_title).lower() in _FIXED_H2:
            continue
        by_norm[_normalize_title(raw_title)] = entry
        ordered.append(entry)
    return by_norm, ordered


def _resolve_from_names(
    from_names: list[Any],
    by_norm: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Translate a mapping entry's ``from`` list to original section dicts."""
    resolved: list[dict[str, Any]] = []
    unknown: list[str] = []
    for raw in from_names or []:
        name = str(raw or "").strip()
        if not name:
            continue
        key = _normalize_title(name)
        if key in by_norm:
            resolved.append(by_norm[key])
        else:
            unknown.append(name)
    return resolved, unknown


def _align_h2_sections_with_markdown(
    new_md: str,
    chapter_title: str,
    source_sections: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Project Markdown ###/#### edits under a kept/merged/split ## chapter while inheriting metadata."""
    md_sections = _new_h2_sections_from_markdown(new_md, chapter_title)
    if not md_sections:
        return [dict(x) for x in source_sections if isinstance(x, dict)]
    # If markdown had no explicit ### subsections (only fallback chapter self-leaf) and source had subsections, keep source.
    if (
        len(md_sections) == 1
        and _normalize_title(md_sections[0].get("h2", "")) == _normalize_title(chapter_title)
        and len(source_sections) > 1
    ):
        return [dict(x) for x in source_sections if isinstance(x, dict)]

    src_by_norm: dict[str, dict[str, Any]] = {}
    src_list: list[tuple[set[str], dict[str, Any]]] = []
    chapter_fallback_pids: list[str] = []
    seen_fb_pids: set[str] = set()
    for item in source_sections:
        if not isinstance(item, dict):
            continue
        for pid in item.get("paper_ids") or []:
            spid = str(pid).strip()
            if spid and spid not in seen_fb_pids:
                chapter_fallback_pids.append(spid)
                seen_fb_pids.add(spid)
        norm = _normalize_title(str(item.get("h2") or ""))
        if norm:
            src_by_norm[norm] = item
            toks = {t for t in norm.split() if len(t) > 2}
            src_list.append((toks, item))

    def _match_source(title: str) -> dict[str, Any] | None:
        norm = _normalize_title(title)
        if norm in src_by_norm:
            return src_by_norm[norm]
        toks = {t for t in norm.split() if len(t) > 2}
        if not toks:
            return None
        best_score = 0.0
        best_item: dict[str, Any] | None = None
        for s_toks, s_item in src_list:
            if not s_toks:
                continue
            ov = len(toks & s_toks) / max(1, min(len(toks), len(s_toks)))
            if ov > best_score:
                best_score = ov
                best_item = s_item
        return best_item if best_score >= 0.30 else None

    aligned: list[dict[str, Any]] = []
    for md_sec in md_sections:
        matched = _match_source(str(md_sec.get("h2") or ""))
        base_brief = str((matched or {}).get("brief") or "").strip()
        base_pids = [
            str(p)
            for p in ((matched or {}).get("paper_ids") or chapter_fallback_pids[:6])
        ]
        base_cids = [
            int(c)
            for c in ((matched or {}).get("checklist_ids") or [])
            if str(c).lstrip("-").isdigit()
        ]
        md_h3 = md_sec.get("h3_sections") or []
        src_h3 = (matched or {}).get("h3_sections") or []
        if md_h3:
            src_h3_by_norm = {
                _normalize_title(str(x.get("h3") or "")): x
                for x in src_h3
                if isinstance(x, dict)
            }
            out_h3: list[dict[str, Any]] = []
            for h3_item in md_h3:
                h3_title = str(h3_item.get("h3") or "").strip()
                h3_match = src_h3_by_norm.get(_normalize_title(h3_title))
                out_h3.append(
                    {
                        "h3": h3_title,
                        "brief": str((h3_match or {}).get("brief") or base_brief),
                        "paper_ids": [
                            str(p)
                            for p in ((h3_match or {}).get("paper_ids") or base_pids)
                        ],
                        "checklist_ids": [
                            int(c)
                            for c in ((h3_match or {}).get("checklist_ids") or base_cids)
                            if str(c).lstrip("-").isdigit()
                        ],
                    }
                )
        else:
            out_h3 = []
        aligned.append(
            {
                "h2": str(md_sec.get("h2") or "").strip(),
                "brief": base_brief,
                "paper_ids": base_pids,
                "checklist_ids": base_cids,
                "h3_sections": out_h3,
            }
        )
    return aligned
def _merge_h2_subsections(
    sources: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Dedupe-merge the ``h2_sections`` (= MD ###) of multiple original ##s.

    ``h3_sections`` (= MD ####) inside each ### are kept verbatim from
    whichever original ## supplied them first.
    """
    seen: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for src in sources:
        for h2 in src.get("h2_sections") or []:
            if not isinstance(h2, dict):
                continue
            title = str(h2.get("h2") or "").strip()
            if not title:
                continue
            key = _normalize_title(title)
            if key in seen:
                # Same ### appeared in multiple originals: union the paper_ids.
                existing = seen[key]
                pid_set = {str(p) for p in (existing.get("paper_ids") or [])}
                for pid in h2.get("paper_ids") or []:
                    pid = str(pid)
                    if pid and pid not in pid_set:
                        existing.setdefault("paper_ids", []).append(pid)
                        pid_set.add(pid)
                cl_set = {int(c) for c in (existing.get("checklist_ids") or []) if str(c).lstrip("-").isdigit()}
                for cl in h2.get("checklist_ids") or []:
                    try:
                        ic = int(cl)
                    except (TypeError, ValueError):
                        continue
                    if ic not in cl_set:
                        existing.setdefault("checklist_ids", []).append(ic)
                        cl_set.add(ic)
                continue
            seen[key] = {
                "h2": title,
                "brief": str(h2.get("brief") or "").strip(),
                "paper_ids": [str(p) for p in (h2.get("paper_ids") or [])],
                "checklist_ids": [int(c) for c in (h2.get("checklist_ids") or []) if str(c).lstrip("-").isdigit()],
                "h3_sections": [dict(x) for x in (h2.get("h3_sections") or []) if isinstance(x, dict)],
            }
            order.append(key)
    return [seen[k] for k in order]


def _union_metadata_from_sources(sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a top-level ## payload from a union of original ## sources."""
    paper_ids: list[str] = []
    pid_set: set[str] = set()
    checklist_ids: list[int] = []
    cl_set: set[int] = set()
    briefs: list[str] = []
    for src in sources:
        for pid in src.get("paper_ids") or []:
            pid = str(pid)
            if pid and pid not in pid_set:
                paper_ids.append(pid)
                pid_set.add(pid)
        for cl in src.get("checklist_ids") or []:
            try:
                ic = int(cl)
            except (TypeError, ValueError):
                continue
            if ic not in cl_set:
                checklist_ids.append(ic)
                cl_set.add(ic)
        brief = str(src.get("brief") or "").strip()
        if brief:
            briefs.append(brief)
    return {
        "brief": "\n\n".join(briefs),
        "paper_ids": paper_ids,
        "checklist_ids": checklist_ids,
    }


def build_restructured_outline_json(
    new_outline_md: str,
    mapping: list[dict[str, Any]],
    original_outline_json: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Project the agent's new outline back into an ``outline.json`` payload.

    Returns ``(outline_json, mapping_payload)`` where ``mapping_payload`` is a
    JSON-serializable record of operations + warnings worth persisting to
    ``outline_restructured_agent_mapping.json``.

    Inheritance rules:
        keep[A]              -> copy A's brief / paper_ids / checklist_ids /
                                h2_sections (= MD ###) verbatim;
        merge_of[A,B,...]    -> union of paper_ids / checklist_ids; brief
                                concatenated; ### list deduped by title;
        split_from[A]        -> copy A's metadata (each split target gets a
                                full copy of A);
        new                  -> headings from the rewritten Markdown, with no
                                inherited paper_ids/checklist_ids;
        anything else        -> empty (warned).
    """
    new_titles = _extract_new_middle_h2_titles(new_outline_md)
    by_norm, ordered = _index_original_middle_sections(original_outline_json)

    # Separate the trailing dropped entry, if present.
    op_entries: list[dict[str, Any]] = []
    declared_dropped: list[str] = []
    for entry in mapping or []:
        if not isinstance(entry, dict):
            continue
        if "dropped" in entry and isinstance(entry["dropped"], list):
            for x in entry["dropped"]:
                if isinstance(x, str) and x.strip():
                    declared_dropped.append(x.strip())
            continue
        op_entries.append(entry)

    # Index agent-provided mapping entries by normalized new ## title.
    entries_by_norm: dict[str, dict[str, Any]] = {}
    duplicate_news: list[str] = []
    for entry in op_entries:
        new_h2 = str(entry.get("new_h2") or "").strip()
        if not new_h2:
            continue
        key = _normalize_title(new_h2)
        if key in entries_by_norm:
            duplicate_news.append(new_h2)
        entries_by_norm[key] = entry

    warnings: list[str] = []
    referenced_originals: set[str] = set()
    operations: list[dict[str, Any]] = []
    new_h1_sections: list[dict[str, Any]] = []

    for new_title in new_titles:
        key = _normalize_title(new_title)
        entry = entries_by_norm.get(key)
        if entry is None:
            warnings.append(
                f"new middle ## `{new_title}` has no mapping entry; treated as `new`."
            )
            op = "new"
            from_names: list[str] = []
        else:
            op = str(entry.get("op") or "").strip().lower()
            from_names = [str(x).strip() for x in (entry.get("from") or []) if str(x).strip()]
            if op not in _VALID_OPS:
                warnings.append(
                    f"mapping entry for `{new_title}` has unknown op `{op}`; treated as `new`."
                )
                op = "new"
                from_names = []

        sources, unknown = _resolve_from_names(from_names, by_norm)
        if unknown:
            warnings.append(
                f"mapping for `{new_title}` references unknown original ##: {unknown}"
            )
        for src in sources:
            referenced_originals.add(_normalize_title(str(src.get("h1") or "")))

        operations.append({
            "new_h2": new_title,
            "op": op,
            "from": from_names,
            "from_resolved": [str(s.get("h1") or "").strip() for s in sources],
        })

        if op == "keep" and len(sources) == 1:
            src = sources[0]
            new_h1_sections.append({
                "h1": new_title,
                "brief": str(src.get("brief") or "").strip(),
                "paper_ids": [str(p) for p in (src.get("paper_ids") or [])],
                "checklist_ids": [int(c) for c in (src.get("checklist_ids") or []) if str(c).lstrip("-").isdigit()],
                "h2_sections": _align_h2_sections_with_markdown(
                    new_outline_md,
                    new_title,
                    [dict(x) for x in (src.get("h2_sections") or []) if isinstance(x, dict)],
                ),
            })
        elif op == "merge_of" and sources:
            agg = _union_metadata_from_sources(sources)
            merged_src_h2 = _merge_h2_subsections(sources)
            new_h1_sections.append({
                "h1": new_title,
                "brief": agg["brief"],
                "paper_ids": agg["paper_ids"],
                "checklist_ids": agg["checklist_ids"],
                "h2_sections": _align_h2_sections_with_markdown(
                    new_outline_md,
                    new_title,
                    merged_src_h2,
                ),
            })
        elif op == "split_from" and sources:
            src = sources[0]
            if len(sources) > 1:
                warnings.append(
                    f"split_from for `{new_title}` had {len(sources)} sources; using the first only."
                )
            new_h1_sections.append({
                "h1": new_title,
                "brief": str(src.get("brief") or "").strip(),
                "paper_ids": [str(p) for p in (src.get("paper_ids") or [])],
                "checklist_ids": [int(c) for c in (src.get("checklist_ids") or []) if str(c).lstrip("-").isdigit()],
                "h2_sections": _align_h2_sections_with_markdown(
                    new_outline_md,
                    new_title,
                    [dict(x) for x in (src.get("h2_sections") or []) if isinstance(x, dict)],
                ),
            })
        else:
            new_h2_sections = _new_h2_sections_from_markdown(new_outline_md, new_title)
            new_h1_sections.append({
                "h1": new_title,
                "brief": "",
                "paper_ids": [],
                "checklist_ids": [],
                "h2_sections": new_h2_sections,
            })

    # Sanity: every original ## should be either referenced or declared dropped.
    declared_dropped_norm = {_normalize_title(x) for x in declared_dropped}
    silently_dropped: list[str] = []
    for src in ordered:
        norm = _normalize_title(str(src.get("h1") or ""))
        if norm in referenced_originals:
            continue
        if norm in declared_dropped_norm:
            continue
        silently_dropped.append(str(src.get("h1") or "").strip())
    if silently_dropped:
        warnings.append(
            f"these original middle ## sections were neither referenced nor "
            f"explicitly dropped: {silently_dropped}"
        )

    # Sanity: declared_dropped entries that don't actually exist.
    unknown_dropped: list[str] = []
    for name in declared_dropped:
        if _normalize_title(name) not in by_norm:
            unknown_dropped.append(name)
    if unknown_dropped:
        warnings.append(
            f"`dropped` entries reference unknown original middle ##: {unknown_dropped}"
        )

    if duplicate_news:
        warnings.append(f"duplicate mapping entries for new ##: {duplicate_news}")

    outline_json = {"h1_sections": new_h1_sections}
    mapping_payload = {
        "new_middle_titles": new_titles,
        "operations": operations,
        "declared_dropped": declared_dropped,
        "silently_dropped": silently_dropped,
        "warnings": warnings,
    }
    return outline_json, mapping_payload


def find_restructured_projection_issues(
    outline_json: dict[str, Any],
    mapping_payload: dict[str, Any],
) -> list[str]:
    """Return projection defects that must force draft fallback to the original outline."""
    issues = [
        str(item)
        for item in (mapping_payload.get("warnings") or [])
        if str(item)
    ]
    h1_sections = [
        item
        for item in (outline_json.get("h1_sections") or [])
        if isinstance(item, dict)
    ]
    if not h1_sections:
        issues.append("restructured projection contains no H1 sections")
        return issues
    empty_h1 = [
        str(item.get("h1") or "").strip() or "(untitled)"
        for item in h1_sections
        if not any(
            isinstance(child, dict)
            for child in (item.get("h2_sections") or [])
        )
    ]
    if empty_h1:
        issues.append(
            "restructured projection contains H1 sections with no writable H2 leaves: "
            + repr(empty_h1)
        )
    return issues


def build_draft_input_from_outline_json(outline_json: dict[str, Any]) -> dict[str, Any]:
    """Minimal draft_input.json shape compatible with phase 3 loaders.

    Phase 3 ultimately reads either ``outline.json`` (preferred when present)
    or ``draft_input.json`` (fallback); the schema for both is the same
    ``{"h1_sections": [...]}`` we build above. This helper exists so callers
    can persist a sibling draft_input artefact when desired.
    """
    return {"h1_sections": list(outline_json.get("h1_sections") or [])}
