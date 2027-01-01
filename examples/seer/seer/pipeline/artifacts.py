"""Artifact loading helpers for seer CLI flows."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Iterator

from seer.schemas.outline import Outline, OutlineH1, OutlineH2
from seer.retrieval.paper_db import Paper, PaperDB
from seer.core.settings import OUTLINE_CONFIG as CONFIG
from seer.prompts.language import resolve_output_language


_COMMON_SECTION_INJECTION_OVERRIDE: bool | None = None
_COMMON_SECTION_INJECTION_DEFAULT = CONFIG.inject_common_sections


def set_common_section_injection_override(enabled: bool | None) -> None:
    """Override common-section injection for the current process only."""
    global _COMMON_SECTION_INJECTION_OVERRIDE
    _COMMON_SECTION_INJECTION_OVERRIDE = enabled
    object.__setattr__(
        CONFIG,
        "inject_common_sections",
        _COMMON_SECTION_INJECTION_DEFAULT if enabled is None else enabled,
    )


def common_section_injection_enabled() -> bool:
    if _COMMON_SECTION_INJECTION_OVERRIDE is not None:
        return _COMMON_SECTION_INJECTION_OVERRIDE
    return CONFIG.inject_common_sections


def read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def resolve_outline_result_dir(raw_path: str) -> Path:
    if not raw_path:
        raise ValueError("--outline-result is required when --stage draft or latex")
    source_path = Path(raw_path).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Outline result not found: {source_path}")
    return source_path if source_path.is_dir() else source_path.parent


def load_phase3_outline(run_dir: Path) -> tuple[Outline, dict[str, Any]]:
    """Load a Phase 3 outline from new or historical auto-outline artifacts.

    Preference order:
      1. ``outline_restructured_agent.json`` (produced by the restructure-agent
         stage; carries forward paper_ids/checklist_ids via the agent's
         mapping).
      2. ``outline.json``.
      3. ``draft_input.json``.
      4. ``outline_tree.json``.
    """
    tree_payload: dict[str, Any] = {}
    restructured_path = run_dir / "outline_restructured_agent.json"
    outline_path = run_dir / "outline.json"
    draft_input_path = run_dir / "draft_input.json"
    outline_tree_path = run_dir / "outline_tree.json"

    used_restructured = False
    if restructured_path.exists():
        outline_payload = read_json_object(restructured_path)
        used_restructured = True
        print(
            f"[seer] Using restructured outline JSON: {restructured_path}"
        )
    elif outline_path.exists():
        outline_payload = read_json_object(outline_path)
    elif draft_input_path.exists():
        draft_input = read_json_object(draft_input_path)
        outline_payload = dict(draft_input.get("outline_json") or {})
        if not outline_payload:
            raise ValueError(f"draft_input.json does not contain outline_json: {draft_input_path}")
    elif outline_tree_path.exists():
        tree_payload = read_json_object(outline_tree_path)
        outline_payload = survey_outline_from_tree_payload(tree_payload)
    else:
        raise FileNotFoundError(
            f"No outline.json, draft_input.json, or outline_tree.json found under {run_dir}"
        )

    outline = Outline.from_json(outline_payload)
    if not outline.leaves():
        raise ValueError(f"Outline result has no writable leaves: {run_dir}")
    # Persist a canonical outline.json snapshot when none exists yet — but
    # only when we did NOT load from the restructured payload, so we never
    # overwrite the original outline.json with the restructured one.
    if not outline_path.exists() and not used_restructured:
        outline_path.write_text(
            json.dumps(outline.to_json(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if not tree_payload and outline_tree_path.exists():
        tree_payload = read_json_object(outline_tree_path)
    return outline, tree_payload


def infer_topic(run_dir: Path, tree_payload: dict[str, Any], fallback: str = "") -> str:
    if fallback.strip():
        return fallback.strip()
    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        meta = read_json_object(meta_path)
        topic = str(meta.get("topic") or meta.get("question") or "").strip()
        if topic:
            return topic
    topic = str(tree_payload.get("topic") or "").strip()
    return topic or run_dir.name.replace("_", " ")


def load_seed_paper_db(
    run_dir: Path, tree_payload: dict[str, Any], *, enable_dense: bool = False
) -> PaperDB:
    """Build a Phase 3 PaperDB from papers.jsonl plus refs embedded in a tree."""
    papers_path = run_dir / "papers.jsonl"
    papers_path.touch(exist_ok=True)
    # Resume-only post-processing does not search the corpus. Avoid rebuilding
    # thousands of remote embeddings just to assemble references and markdown.
    db = PaperDB(enable_dense=False)
    # Append-only browse checkpoints use the final record for each paper ID.
    db.load_jsonl(papers_path)

    tree = tree_payload.get("tree") or {}
    if isinstance(tree, dict):
        for entry in _walk_tree_entries(tree):
            for paper in entry.get("papers") or []:
                if isinstance(paper, dict) and str(paper.get("paper_id") or "").strip():
                    db.add(Paper.from_dict(paper))
    db.dump_jsonl(papers_path)
    # Keep the run-local papers.jsonl attached so long draft runs checkpoint
    # newly discovered papers as leaf agents search/browse.  dump first so
    # tree-embedded papers are present before attach_jsonl reloads the file.
    db.attach_jsonl(papers_path)
    if enable_dense:
        # Merge historical records without issuing one embedding request per
        # paper, then build the configured hybrid index once in batches.
        draft_db = PaperDB(enable_dense=True)
        draft_db.attach_jsonl(papers_path)
        dense = draft_db._dense
        config = {"provider": getattr(dense, "provider_name", "Aliyun DashScope"), "dense_enabled": dense is not None,
                  "embedding_model": getattr(dense, "model", None), "dimensions": getattr(dense, "dimension", None),
                  "papers": len(draft_db), "dense_indexed_documents": len(dense) if dense is not None else 0}
        if os.getenv("SURVEY_EMBEDDING_REQUIRED", "0").lower() in ("1", "true", "yes") and (dense is None or len(dense) != len(draft_db)):
            raise RuntimeError("Required dense retrieval was not initialized for the entire local PaperDB")
        (run_dir / "retrieval_config.json").write_text(json.dumps(config, indent=2) + "\n")
        return draft_db
    return db


def survey_outline_from_tree_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert historical ``outline_tree.json`` payloads to vendored outline JSON."""
    tree = payload.get("tree") or {}
    if not isinstance(tree, dict):
        raise ValueError("outline_tree.json must contain a top-level tree object")

    h1_sections: list[dict[str, Any]] = []
    top_level = [
        entry
        for entry in tree.values()
        if isinstance(entry, dict) and not bool(entry.get("is_reference"))
    ]
    for h1_idx, h1_entry in enumerate(top_level, start=1):
        h1_title = str(h1_entry.get("title") or "").strip()
        if not h1_title:
            continue
        h1_sections.append(
            {
                "h1": _numbered_heading(f"{h1_idx}", h1_title),
                "h2_sections": _h2_sections_from_tree_entry(h1_idx, h1_entry),
            }
        )
    return {"h1_sections": h1_sections}


def _h2_sections_from_tree_entry(h1_idx: int, h1_entry: dict[str, Any]) -> list[dict[str, Any]]:
    h1_title = str(h1_entry.get("title") or "").strip()
    h2_children = _tree_children(h1_entry)
    if not h2_children:
        return [
            {
                "h2": _numbered_heading(f"{h1_idx}.1", h1_title),
                "brief": str(h1_entry.get("rationale") or ""),
                "paper_ids": _paper_ids(h1_entry),
                "checklist_ids": [],
                "h3_sections": [],
            }
        ]

    sections: list[dict[str, Any]] = []
    for h2_idx, h2_entry in enumerate(h2_children, start=1):
        h2_title = str(h2_entry.get("title") or "").strip()
        if not h2_title:
            continue
        h3_sections = [
            {
                "h3": _numbered_heading(
                    f"{h1_idx}.{h2_idx}.{h3_idx}",
                    str(h3_entry.get("title") or "").strip(),
                ),
                "brief": str(h3_entry.get("rationale") or ""),
                "paper_ids": _paper_ids(h3_entry),
                "checklist_ids": [],
            }
            for h3_idx, h3_entry in enumerate(_tree_children(h2_entry), start=1)
            if str(h3_entry.get("title") or "").strip()
        ]
        sections.append(
            {
                "h2": _numbered_heading(f"{h1_idx}.{h2_idx}", h2_title),
                "brief": str(h2_entry.get("rationale") or ""),
                "paper_ids": _paper_ids(h2_entry),
                "checklist_ids": [],
                "h3_sections": h3_sections,
            }
        )
    return sections


def _numbered_heading(prefix: str, title: str) -> str:
    heading = str(title or "").strip()
    if not heading:
        return prefix
    return f"{prefix}. {heading}" if "." not in prefix else f"{prefix} {heading}"


def _tree_children(entry: dict[str, Any]) -> list[dict[str, Any]]:
    children = entry.get("children") or {}
    if not isinstance(children, dict):
        return []
    return [
        child
        for child in children.values()
        if isinstance(child, dict) and not bool(child.get("is_reference"))
    ]


def _paper_ids(entry: dict[str, Any]) -> list[str]:
    seen: set[str] = set()
    paper_ids: list[str] = []
    for paper in entry.get("papers") or []:
        if not isinstance(paper, dict):
            continue
        paper_id = str(paper.get("paper_id") or "").strip()
        if paper_id and paper_id not in seen:
            paper_ids.append(paper_id)
            seen.add(paper_id)
    return paper_ids


def _walk_tree_entries(entries: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for entry in entries.values():
        if not isinstance(entry, dict):
            continue
        yield entry
        children = entry.get("children") or {}
        if isinstance(children, dict):
            yield from _walk_tree_entries(children)

_COMMON_SURVEY_SECTIONS = (
    {
        "h1": "Introduction",
        "h2": "Introduction",
        "position": "prefix",
        "query": "survey introduction prior surveys current landscape research gaps contributions",
        "paper_limit": 80,
        "min_papers": 20,
        "brief": (
            "Write a single, flowing Introduction for the full survey. Establish "
            "the motivation and current research landscape, compare prior surveys "
            "or partial reviews, identify concrete research gaps, position this "
            "survey's analytical lens, and summarize the survey contributions from "
            "the confirmed core chapters. Do not split the Introduction into "
            "subsections. The Introduction must cite at least 20 distinct relevant "
            "papers when enough papers are available."
        ),
    },
    {
        "h1": "Foundations and Scope",
        "h2": "Background, Definitions, and Conceptual Foundations",
        "position": "prefix",
        "query": "background foundations definitions scope survey",
        "paper_limit": 50,
        "min_papers": 8,
        "brief": (
            "Establish the survey background, core definitions, historical context, "
            "and conceptual boundaries needed before the technical taxonomy. "
            "Explain what belongs in the topic, what nearby ideas are excluded, "
            "and the terminology used by later sections."
        ),
    },
    {
        "h1": "Data Resources and Evaluation",
        "h2": "Datasets, Benchmarks, and Evaluation Protocols",
        "position": "suffix",
        "query": "datasets benchmarks evaluation metrics protocols resources",
        "paper_limit": 50,
        "min_papers": 8,
        "brief": (
            "Synthesize the data resources, benchmark suites, evaluation tasks, "
            "metrics, and protocol choices relevant to this survey. Compare what "
            "they measure, what they miss, and where results are not directly comparable."
        ),
    },
    {
        "h1": "Challenges and Future Directions",
        "h2": "Open Challenges, Limitations, and Research Opportunities",
        "position": "suffix",
        "query": "limitations challenges open problems future directions survey",
        "paper_limit": 50,
        "min_papers": 8,
        "brief": (
            "Diagnose the main limitations, unresolved tensions, deployment risks, "
            "evaluation gaps, and actionable research opportunities implied by the "
            "technical sections of this survey."
        ),
    },
    {
        "h1": "Conclusion",
        "h2": "Conclusion",
        "position": "suffix",
        "query": "survey conclusion synthesis contributions outlook",
        "paper_limit": 20,
        "min_papers": 0,
        "brief": (
            "Write a single, flowing Conclusion for the full survey. Synthesize the "
            "core chapters, restate the survey's distinctive contribution, connect "
            "the taxonomy, resources, and challenges into one closing argument, and "
            "end with a grounded outlook. Do not split the Conclusion into subsections. "
            "Citations are optional when the conclusion is synthesizing earlier chapters."
        ),
    },
)


_ZH_COMMON_SECTION_TITLES = (
    ("引言", "引言"),
    ("基础与范围", "背景、定义与概念基础"),
    ("数据资源与评估", "数据集、基准与评估协议"),
    ("挑战与未来方向", "开放挑战、局限与研究机会"),
    ("结论", "结论"),
)


_HEADING_NUM_PREFIX_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*")


def _normal_heading(text: str) -> str:
    return _HEADING_NUM_PREFIX_RE.sub("", text or "").strip().lower()


def _outline_search_context(outline: Outline) -> str:
    parts: list[str] = []
    for h1 in outline.h1_sections:
        parts.append(h1.h1)
        for h2 in h1.h2_sections:
            parts.append(h2.h2)
            for h3 in h2.h3_sections:
                parts.append(str(h3.get("h3") or ""))
    return " ".join(part for part in parts if part)[:2500]


def _seed_common_paper_ids(
    db: PaperDB,
    *,
    query: str,
    paper_limit: int,
    min_papers: int,
) -> list[str]:
    seen: set[str] = set()
    paper_ids: list[str] = []

    def _add(paper: Paper) -> None:
        paper_id = str(paper.paper_id or "").strip()
        if paper_id and paper_id not in seen:
            seen.add(paper_id)
            paper_ids.append(paper_id)

    for paper in db.search(query, paper_limit):
        _add(paper)
    target = min(max(min_papers, len(paper_ids)), paper_limit)
    if len(paper_ids) < target:
        for paper in db.all():
            _add(paper)
            if len(paper_ids) >= target:
                break
    return paper_ids[:paper_limit]


def _extract_leading_h1_number(text: str) -> int | None:
    m = re.match(r"^\s*(\d+)\b", text or "")
    return int(m.group(1)) if m else None


def _canonical_numbered_heading(title: str, numbers: tuple[int, ...]) -> str:
    clean = _HEADING_NUM_PREFIX_RE.sub("", title or "").strip()
    prefix = ".".join(str(n) for n in numbers)
    sep = ". " if len(numbers) == 1 else " "
    return f"{prefix}{sep}{clean}" if clean else prefix


def renumber_outline(
    outline: Outline,
) -> tuple[Outline, dict[str, str], dict[int, int]]:
    """Canonically renumber all H1/H2/H3 titles to match final ``_assemble`` numbering.

    Returns ``(renumbered_outline, old_leaf_path_to_new_leaf_path, old_h1_num_to_new_h1_num)``.
    """
    new_h1s: list[OutlineH1] = []
    path_map: dict[str, str] = {}
    h1_num_map: dict[int, int] = {}

    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        old_h1_num = _extract_leading_h1_number(h1.h1)
        if old_h1_num is not None and old_h1_num != h1_idx:
            h1_num_map[old_h1_num] = h1_idx
        new_h1_title = _canonical_numbered_heading(h1.h1, (h1_idx,))
        new_h2s: list[OutlineH2] = []
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            new_h2_title = _canonical_numbered_heading(h2.h2, (h1_idx, h2_idx))
            new_h3s: list[dict[str, Any]] = []
            if h2.h3_sections:
                for h3_idx, h3 in enumerate(h2.h3_sections, 1):
                    old_h3_title = str(h3.get("h3") or "")
                    new_h3_title = _canonical_numbered_heading(
                        old_h3_title, (h1_idx, h2_idx, h3_idx)
                    )
                    old_path = f"{h1.h1} > {h2.h2} > {old_h3_title}"
                    new_path = f"{new_h1_title} > {new_h2_title} > {new_h3_title}"
                    path_map[old_path] = new_path
                    updated_h3 = dict(h3)
                    updated_h3["h3"] = new_h3_title
                    new_h3s.append(updated_h3)
            else:
                old_path = f"{h1.h1} > {h2.h2}"
                new_path = f"{new_h1_title} > {new_h2_title}"
                path_map[old_path] = new_path
            new_h2s.append(
                OutlineH2(
                    h2=new_h2_title,
                    brief=h2.brief,
                    paper_ids=list(h2.paper_ids),
                    checklist_ids=list(h2.checklist_ids),
                    h3_sections=new_h3s,
                )
            )
        new_h1s.append(OutlineH1(h1=new_h1_title, h2_sections=new_h2s))
    return Outline(h1_sections=new_h1s), path_map, h1_num_map


def _common_section_spec_by_title(output_language: str) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for index, spec in enumerate(_COMMON_SURVEY_SECTIONS):
        if output_language == "zh":
            h1_title, h2_title = _ZH_COMMON_SECTION_TITLES[index]
        else:
            h1_title = str(spec["h1"])
            h2_title = str(spec["h2"])
        mapping[_normal_heading(h1_title)] = {
            **spec,
            "resolved_h1": h1_title,
            "resolved_h2": h2_title,
        }
    return mapping


def refresh_common_section_paper_ids(
    outline: Outline,
    db: PaperDB,
    target_paths: set[str] | None = None,
) -> None:
    """Re-seed paper_ids for common/special leaves using the latest PaperDB."""
    outline_context = _outline_search_context(outline)
    output_language = resolve_output_language("auto", outline_context)
    specs = _common_section_spec_by_title(output_language)
    for h1 in outline.h1_sections:
        spec = specs.get(_normal_heading(h1.h1))
        if spec is None:
            continue
        for h2 in h1.h2_sections:
            if h2.h3_sections:
                continue
            leaf_path = f"{h1.h1} > {h2.h2}"
            if target_paths is not None and leaf_path not in target_paths:
                continue
            query = " ".join(
                part
                for part in (
                    str(spec.get("query") or ""),
                    str(spec.get("resolved_h1") or ""),
                    str(spec.get("resolved_h2") or ""),
                    outline_context,
                )
                if part
            )
            h2.paper_ids = _seed_common_paper_ids(
                db,
                query=query,
                paper_limit=int(spec.get("paper_limit") or 50),
                min_papers=int(spec.get("min_papers") or 0),
            )


def add_common_survey_sections_with_mapping(
    outline: Outline, db: PaperDB
) -> tuple[Outline, set[str], dict[str, str], dict[int, int]]:
    """Add standard survey chapters once and canonically renumber the full outline.

    Returns ``(enriched_outline, added_leaf_paths, old_to_new_leaf_path, old_to_new_h1_num)``.
    """
    if not common_section_injection_enabled():
        renumbered, path_map, h1_num_map = renumber_outline(outline)
        return renumbered, set(), path_map, h1_num_map
    existing_titles = {_normal_heading(h1.h1) for h1 in outline.h1_sections}
    outline_context = _outline_search_context(outline)
    output_language = resolve_output_language("auto", outline_context)
    prefix: list[OutlineH1] = []
    suffix: list[OutlineH1] = []
    added_norm_h1s: set[str] = set()
    for index, spec in enumerate(_COMMON_SURVEY_SECTIONS):
        if output_language == "zh":
            h1_title, h2_title = _ZH_COMMON_SECTION_TITLES[index]
        else:
            h1_title = str(spec["h1"])
            h2_title = str(spec["h2"])
        norm_title = _normal_heading(h1_title)
        if norm_title in existing_titles:
            continue
        added_norm_h1s.add(norm_title)
        query = " ".join(
            part
            for part in (
                str(spec.get("query") or ""),
                h1_title,
                h2_title,
                outline_context,
            )
            if part
        )
        paper_ids = _seed_common_paper_ids(
            db,
            query=query,
            paper_limit=int(spec.get("paper_limit") or 50),
            min_papers=int(spec.get("min_papers") or 0),
        )
        section = OutlineH1(
            h1=h1_title,
            h2_sections=[
                OutlineH2(
                    h2=h2_title,
                    brief=str(spec["brief"]),
                    paper_ids=paper_ids,
                    checklist_ids=[],
                    h3_sections=[],
                )
            ],
        )
        if str(spec.get("position") or "suffix") == "prefix":
            prefix.append(section)
        else:
            suffix.append(section)

    combined = Outline(h1_sections=[*prefix, *outline.h1_sections, *suffix])
    renumbered, path_map, h1_num_map = renumber_outline(combined)
    added_leaf_paths = {
        leaf.path
        for leaf in renumbered.leaves()
        if _normal_heading(leaf.h1) in added_norm_h1s
    }
    # Preserve explicit shift map for core H1 chapters even if original H1 titles
    # had no numeric prefix (1-based original core index -> final H1 index).
    if prefix:
        prefix_len = len(prefix)
        for core_idx in range(1, len(outline.h1_sections) + 1):
            h1_num_map.setdefault(core_idx, core_idx + prefix_len)
    return renumbered, added_leaf_paths, path_map, h1_num_map


def add_common_survey_sections(outline: Outline, db: PaperDB) -> Outline:
    """Add standard survey chapters around the generated core taxonomy once."""
    enriched, _, _, _ = add_common_survey_sections_with_mapping(outline, db)
    return enriched
