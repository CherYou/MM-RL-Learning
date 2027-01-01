from __future__ import annotations

from typing import Any

from seer.pipeline.contracts import DraftLeafInput, build_section_id

try:
    from seer.schemas.outline import OutlineNode, OutlineSubtopic
    from seer.agents.draft_special import build_core_outline_anchor, build_special_module_specs
except ImportError:
    from seer.schemas.outline import OutlineNode, OutlineSubtopic  # type: ignore
    from seer.agents.draft_special import build_core_outline_anchor, build_special_module_specs  # type: ignore


def _visible_children(subtopic: OutlineSubtopic) -> list[OutlineSubtopic]:
    if subtopic.child is None:
        return []
    return [child for child in subtopic.child.subtopics if not child.is_reference]


def _numbered_heading(prefix: str, title: str) -> str:
    heading = (title or "").strip()
    if not heading:
        return prefix
    return f"{prefix}. {heading}" if "." not in prefix else f"{prefix} {heading}"


def _leaf_metadata(
    root_topic: str,
    parent_path: list[str],
    subtopic: OutlineSubtopic,
    *,
    parent_inode_id: str = "",
) -> dict[str, Any]:
    return {
        "topic": root_topic,
        "owner_path": list(parent_path),
        "concept_key": subtopic.concept_key,
        "inode_id": subtopic.inode_id,
        "parent_inode_id": parent_inode_id,
        "granularity": subtopic.granularity,
        "layout_status": subtopic.layout_status,
        "reference_inode": subtopic.reference_inode,
        "reference_path": list(subtopic.reference_path),
        "expected_child_axes": list(subtopic.expected_child_axes),
        "expand": bool(subtopic.expand),
        "expand_reason": subtopic.expand_reason,
        "recursion_action": subtopic.recursion_action,
        "recursion_trigger": subtopic.recursion_trigger,
        "recursion_reason": subtopic.recursion_reason,
    }


def build_auto_outline_leaf_inputs(node: OutlineNode) -> list[DraftLeafInput]:
    root_topic = node.topic
    leaf_inputs: list[DraftLeafInput] = []
    top_level = [subtopic for subtopic in node.subtopics if not subtopic.is_reference]

    for h1_idx, h1_subtopic in enumerate(top_level, start=1):
        render_h1 = _numbered_heading(f"{h1_idx}", h1_subtopic.title)
        h2_children = _visible_children(h1_subtopic)
        if not h2_children:
            raw_path = [h1_subtopic.title]
            heading_path = [render_h1, _numbered_heading(f"{h1_idx}.1", h1_subtopic.title)]
            leaf_inputs.append(
                DraftLeafInput(
                    section_id=build_section_id(heading_path),
                    heading_path=heading_path,
                    raw_heading_path=raw_path,
                    title=h1_subtopic.title,
                    heading_level=2,
                    brief=h1_subtopic.rationale,
                    paper_ids=[paper.paper_id for paper in h1_subtopic.papers if paper.paper_id],
                    checklist_ids=[],
                    source="seer",
                    metadata=_leaf_metadata(
                        root_topic,
                        [root_topic] + raw_path,
                        h1_subtopic,
                    ),
                )
            )
            continue

        for h2_idx, h2_subtopic in enumerate(h2_children, start=1):
            render_h2 = _numbered_heading(f"{h1_idx}.{h2_idx}", h2_subtopic.title)
            h3_children = _visible_children(h2_subtopic)
            if not h3_children:
                raw_path = [h1_subtopic.title, h2_subtopic.title]
                heading_path = [render_h1, render_h2]
                leaf_inputs.append(
                    DraftLeafInput(
                        section_id=build_section_id(heading_path),
                        heading_path=heading_path,
                        raw_heading_path=raw_path,
                        title=h2_subtopic.title,
                        heading_level=2,
                        brief=h2_subtopic.rationale,
                        paper_ids=[paper.paper_id for paper in h2_subtopic.papers if paper.paper_id],
                        checklist_ids=[],
                        source="seer",
                        metadata=_leaf_metadata(
                            root_topic,
                            [root_topic] + raw_path,
                            h2_subtopic,
                            parent_inode_id=h1_subtopic.inode_id,
                        ),
                    )
                )
                continue

            for h3_idx, h3_subtopic in enumerate(h3_children, start=1):
                render_h3 = _numbered_heading(
                    f"{h1_idx}.{h2_idx}.{h3_idx}",
                    h3_subtopic.title,
                )
                raw_path = [h1_subtopic.title, h2_subtopic.title, h3_subtopic.title]
                heading_path = [render_h1, render_h2, render_h3]
                leaf_inputs.append(
                    DraftLeafInput(
                        section_id=build_section_id(heading_path),
                        heading_path=heading_path,
                        raw_heading_path=raw_path,
                        title=h3_subtopic.title,
                        heading_level=3,
                        brief=h3_subtopic.rationale,
                        paper_ids=[paper.paper_id for paper in h3_subtopic.papers if paper.paper_id],
                        checklist_ids=[],
                        source="seer",
                        metadata=_leaf_metadata(
                            root_topic,
                            [root_topic] + raw_path,
                            h3_subtopic,
                            parent_inode_id=h2_subtopic.inode_id,
                        ),
                    )
                )
    return leaf_inputs


def build_auto_outline_draft_bundle(node: OutlineNode) -> dict[str, Any]:
    leaf_inputs = build_auto_outline_leaf_inputs(node)
    core_outline_anchor = build_core_outline_anchor(node)
    return {
        "schema_version": "auto-outline-draft-input-v1",
        "question": node.topic,
        "source": "seer",
        "outline_json": node.to_survey_outline_json(),
        "core_outline_anchor": core_outline_anchor,
        "leaf_inputs": [item.to_dict() for item in leaf_inputs],
        "special_modules": build_special_module_specs(
            node,
            core_outline_anchor=core_outline_anchor,
        ),
        "compatibility": {
            "outline_json_shape": "outline_schema.Outline.from_json-compatible",
            "writer_input_contract": {
                "leaf_inputs_field": "leaf_inputs",
                "section_id_field": "section_id",
                "heading_path_field": "heading_path",
                "special_modules_field": "special_modules",
                "core_outline_anchor_field": "core_outline_anchor",
            },
            "boundaries": {
                "paper_ids_may_be_empty_before_retrieval": True,
                "legacy_phase3_still_requires_papers_jsonl": True,
                "legacy_phase4_still_requires_markdown_report": True,
            },
        },
    }
