from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class OutlinePaperRef:
    paper_id: str
    title: str = ""
    authors: str = ""
    year: str = ""
    url: str = ""
    arxiv_id: str = ""
    source: str = ""
    abstract: str = ""
    tldr: str = ""
    full_text: str = ""
    browsed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class OutlineSubtopic:
    title: str
    rationale: str = ""
    concept_key: str = ""
    inode_id: str = ""
    layout_status: str = "clean"
    is_reference: bool = False
    reference_inode: str = ""
    reference_path: list[str] = field(default_factory=list)
    expand: bool = False
    expand_reason: str = ""
    expected_child_axes: list[str] = field(default_factory=list)
    granularity: str = "section-ready"
    recursion_action: str = ""
    recursion_trigger: str = ""
    recursion_reason: str = ""
    papers: list[OutlinePaperRef] = field(default_factory=list)
    child: "OutlineNode | None" = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "title": self.title,
            "rationale": self.rationale,
            "concept_key": self.concept_key,
            "inode_id": self.inode_id,
            "layout_status": self.layout_status,
            "is_reference": self.is_reference,
            "reference_inode": self.reference_inode,
            "reference_path": list(self.reference_path),
            "expand": self.expand,
            "expand_reason": self.expand_reason,
            "expected_child_axes": list(self.expected_child_axes),
            "granularity": self.granularity,
            "recursion_action": self.recursion_action,
            "recursion_trigger": self.recursion_trigger,
            "recursion_reason": self.recursion_reason,
            "papers": [paper.to_dict() for paper in self.papers],
            "children": self.child.to_nested_dict() if self.child else {},
        }
        if self.child is not None:
            payload["child_adjudication"] = {
                "level": self.child.level,
                "path": list(self.child.path),
                "adjudication_rounds": self.child.adjudication_rounds,
                "conflict_review": list(self.child.conflict_review),
                "edit_script": list(self.child.edit_script),
                "pre_adjudication_tree": dict(self.child.pre_adjudication_tree),
            }
        return payload


@dataclass
class OutlineNode:
    topic: str
    level: int
    path: list[str] = field(default_factory=list)
    subtopics: list[OutlineSubtopic] = field(default_factory=list)
    concept_table: dict[str, dict[str, Any]] = field(default_factory=dict)
    conflict_review: list[dict[str, Any]] = field(default_factory=list)
    edit_script: list[dict[str, Any]] = field(default_factory=list)
    adjudication_rounds: int = 0
    pre_adjudication_tree: dict[str, Any] = field(default_factory=dict)
    tree_stats: dict[str, Any] = field(default_factory=dict)

    def outline_dict(self) -> dict[str, list[dict[str, Any]]]:
        return {
            subtopic.title: [paper.to_dict() for paper in subtopic.papers]
            for subtopic in self.subtopics
        }

    def to_nested_dict(self) -> dict[str, Any]:
        return {subtopic.title: subtopic.to_dict() for subtopic in self.subtopics}

    def compute_tree_stats(self) -> dict[str, Any]:
        """Compute whole-tree recursive construction and backtracking adjudication telemetry."""
        from collections import Counter

        planning_nodes: list[OutlineNode] = []
        subtopic_depths: list[int] = []
        leaf_depths: list[int] = []
        reference_count = 0
        triggers: Counter[str] = Counter()
        ops: Counter[str] = Counter()
        judged_nodes = 0
        edited_nodes = 0
        adjudication_rounds_list: list[int] = []

        def _walk_node(node: OutlineNode, edge_depth: int) -> None:
            nonlocal reference_count, judged_nodes, edited_nodes
            planning_nodes.append(node)
            has_child_subtrees = any(s.child is not None for s in node.subtopics)
            if node.adjudication_rounds > 0 or node.edit_script or has_child_subtrees:
                if node.adjudication_rounds > 0 or node.edit_script:
                    judged_nodes += 1
                    adjudication_rounds_list.append(max(1, node.adjudication_rounds))
                if node.edit_script:
                    edited_nodes += 1
                for item in node.edit_script:
                    op_name = str(item.get("op") or "unknown")
                    ops[op_name] += 1

            for sub in node.subtopics:
                if sub.is_reference:
                    reference_count += 1
                    continue
                if sub.recursion_trigger:
                    triggers[sub.recursion_trigger] += 1
                d = edge_depth + 1
                subtopic_depths.append(d)
                vis = _visible_children(sub)
                if sub.child is not None and vis:
                    _walk_node(sub.child, d)
                else:
                    leaf_depths.append(d)

        _walk_node(self, 0)
        total_subtopics = len(subtopic_depths)
        total_triggers = sum(triggers.values())
        adaptive_triggers = sum(
            cnt
            for trig, cnt in triggers.items()
            if trig.startswith("agent_")
            or trig in {"promote_child", "demote_sibling", "move_subtree", "post_move_expand"}
        )
        depth_dist = dict(sorted(Counter(leaf_depths).items()))
        min_leaf_d = min(leaf_depths) if leaf_depths else 0
        max_leaf_d = max(leaf_depths) if leaf_depths else 0
        mean_leaf_d = (sum(leaf_depths) / len(leaf_depths)) if leaf_depths else 0.0
        mean_adj_iters = (
            sum(adjudication_rounds_list) / len(adjudication_rounds_list)
            if adjudication_rounds_list
            else 0.0
        )

        return {
            "max_planning_level": max((n.level for n in planning_nodes), default=1),
            "max_tree_edge_depth": max(subtopic_depths, default=0),
            "max_heading_level_root_is_one": max(subtopic_depths, default=0) + 1,
            "min_leaf_edge_depth": min_leaf_d,
            "max_leaf_edge_depth": max_leaf_d,
            "mean_leaf_edge_depth": round(mean_leaf_d, 3),
            "leaf_edge_depth_distribution": depth_dist,
            "has_uneven_branch_depth": len(depth_dist) > 1,
            "total_nodes_including_root": 1 + total_subtopics,
            "internal_planning_nodes": len(planning_nodes),
            "active_subtopic_nodes": total_subtopics,
            "leaf_section_nodes": len(leaf_depths),
            "reference_pointer_nodes": reference_count,
            "recursion_triggers": dict(triggers),
            "adaptive_granularity_decisions": adaptive_triggers,
            "adaptive_decision_rate": round(adaptive_triggers / max(1, total_triggers), 4),
            "judged_parent_nodes": judged_nodes,
            "parents_with_backtracking_edits": edited_nodes,
            "backtracking_parent_frequency": round(edited_nodes / max(1, judged_nodes), 4),
            "tree_triggered_backtracking": edited_nodes > 0,
            "total_adjudication_iterations": sum(adjudication_rounds_list),
            "mean_adjudication_iterations": round(mean_adj_iters, 3),
            "max_adjudication_iterations": max(adjudication_rounds_list, default=0),
            "total_structural_edits": sum(ops.values()),
            "structural_edits_by_op": dict(ops),
        }

    def to_dict(self) -> dict[str, Any]:
        stats = self.tree_stats or self.compute_tree_stats()
        return {
            "topic": self.topic,
            "level": self.level,
            "path": list(self.path),
            "outline": self.outline_dict(),
            "tree": self.to_nested_dict(),
            "concept_table": dict(self.concept_table),
            "adjudication_rounds": self.adjudication_rounds,
            "conflict_review": list(self.conflict_review),
            "edit_script": list(self.edit_script),
            "pre_adjudication_tree": dict(self.pre_adjudication_tree),
            "tree_stats": stats,
        }

    def to_survey_outline_json(self) -> dict[str, Any]:
        h1_sections: list[dict[str, Any]] = []
        top_level = [subtopic for subtopic in self.subtopics if not subtopic.is_reference]
        for h1_idx, h1_subtopic in enumerate(top_level, start=1):
            h1_sections.append(
                {
                    "h1": _numbered_heading(f"{h1_idx}", h1_subtopic.title),
                    "h2_sections": _subtopic_to_survey_h2_sections(
                        h1_subtopic,
                        prefix=f"{h1_idx}",
                    ),
                }
            )
        return {"h1_sections": h1_sections}

    def to_markdown(self) -> str:
        root_title = self.path[0] if self.path else self.topic
        lines = [f"# {root_title}", ""]
        if self.conflict_review:
            lines.append(
                f"_Auto-generated recursive outline. Local sibling conflict resolutions: {len(self.conflict_review)}._"
            )
            lines.append("")
        else:
            lines.append("_Auto-generated recursive outline._")
            lines.append("")
        for subtopic in self.subtopics:
            lines.extend(_subtopic_to_markdown_lines(subtopic, heading_level=2))
        return "\n".join(lines).rstrip() + "\n"


def _subtopic_to_markdown_lines(subtopic: OutlineSubtopic, *, heading_level: int) -> list[str]:
    heading_prefix = "#" * min(max(heading_level, 1), 6)
    lines = [f"{heading_prefix} {subtopic.title}", ""]
    if subtopic.rationale:
        lines.append(subtopic.rationale)
        lines.append("")
    lines.append(f"- Granularity: `{subtopic.granularity}`")
    lines.append(f"- Expand: `{str(subtopic.expand).lower()}`")
    if subtopic.expand_reason:
        lines.append(f"- Expand Reason: {subtopic.expand_reason}")
    if subtopic.expected_child_axes:
        lines.append(
            f"- Expected Child Axes: {', '.join(subtopic.expected_child_axes)}"
        )
    if subtopic.is_reference:
        lines.append("- Node Type: `reference`")
        if subtopic.reference_path:
            lines.append(f"- Reference Target: `{' > '.join(subtopic.reference_path)}`")
    if subtopic.recursion_trigger:
        lines.append(f"- Recursion Trigger: `{subtopic.recursion_trigger}`")
    if subtopic.recursion_reason:
        lines.append(f"- Recursion Decision: {subtopic.recursion_reason}")
    lines.append("")
    if subtopic.child is not None:
        for child in subtopic.child.subtopics:
            lines.extend(_subtopic_to_markdown_lines(child, heading_level=heading_level + 1))
    return lines


def _numbered_heading(prefix: str, title: str) -> str:
    heading = (title or "").strip()
    if not heading:
        return prefix
    return f"{prefix}. {heading}" if "." not in prefix else f"{prefix} {heading}"


def _paper_ids(subtopic: OutlineSubtopic) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for paper in subtopic.papers:
        paper_id = str(paper.paper_id or "").strip()
        if not paper_id or paper_id in seen:
            continue
        seen.add(paper_id)
        ordered.append(paper_id)
    return ordered


def _visible_children(subtopic: OutlineSubtopic) -> list[OutlineSubtopic]:
    if subtopic.child is None:
        return []
    return [child for child in subtopic.child.subtopics if not child.is_reference]


def _flatten_h3_leaves(
    subtopic: OutlineSubtopic,
    *,
    inherited_papers: list[str] | None = None,
    title_prefix: str = "",
) -> list[tuple[str, str, list[str]]]:
    """Flatten subtopic (or deeper visible descendants after demotion) into H3 leaf tuples."""
    merged_papers: list[str] = []
    seen: set[str] = set()
    for pid in [*(inherited_papers or []), *_paper_ids(subtopic)]:
        if pid and pid not in seen:
            seen.add(pid)
            merged_papers.append(pid)
    full_title = f"{title_prefix}: {subtopic.title}" if title_prefix else subtopic.title
    children = _visible_children(subtopic)
    if not children:
        return [(full_title, subtopic.rationale, merged_papers)]
    leaves: list[tuple[str, str, list[str]]] = []
    for child in children:
        leaves.extend(
            _flatten_h3_leaves(
                child,
                inherited_papers=merged_papers,
                title_prefix=full_title,
            )
        )
    return leaves


def _subtopic_to_survey_h2_sections(
    subtopic: OutlineSubtopic,
    *,
    prefix: str,
) -> list[dict[str, Any]]:
    h2_children = _visible_children(subtopic)
    if not h2_children:
        return [
            {
                "h2": _numbered_heading(f"{prefix}.1", subtopic.title),
                "brief": subtopic.rationale,
                "paper_ids": _paper_ids(subtopic),
                "checklist_ids": [],
                "h3_sections": [],
            }
        ]

    sections: list[dict[str, Any]] = []
    for h2_idx, h2_subtopic in enumerate(h2_children, start=1):
        h3_children = _visible_children(h2_subtopic)
        section = {
            "h2": _numbered_heading(f"{prefix}.{h2_idx}", h2_subtopic.title),
            "brief": h2_subtopic.rationale,
            "paper_ids": _paper_ids(h2_subtopic),
            "checklist_ids": [],
            "h3_sections": [],
        }
        if h3_children:
            flat_h3: list[tuple[str, str, list[str]]] = []
            for h3_subtopic in h3_children:
                flat_h3.extend(
                    _flatten_h3_leaves(
                        h3_subtopic,
                        inherited_papers=_paper_ids(h2_subtopic),
                    )
                )
            section["h3_sections"] = [
                {
                    "h3": _numbered_heading(f"{prefix}.{h2_idx}.{h3_idx}", h3_title),
                    "brief": h3_brief,
                    "paper_ids": h3_pids,
                    "checklist_ids": [],
                }
                for h3_idx, (h3_title, h3_brief, h3_pids) in enumerate(flat_h3, start=1)
            ]
        sections.append(section)
    return sections


@dataclass
class OutlineAgentRun:
    node: OutlineNode
    rounds_used: int = 0
    stop_reason: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)
    trace_path: str = ""
    paperdb_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node.to_dict(),
            "rounds_used": self.rounds_used,
            "stop_reason": self.stop_reason,
            "history": list(self.history),
            "trace_path": self.trace_path,
            "paperdb_path": self.paperdb_path,
        }


# ---------------------------------------------------------------------------
# Flat H1/H2/H3 outline shape consumed by the Phase 3 writer and the
# artifact loaders. The recursive `OutlineNode` tree above is converted
# into this flat form via `to_survey_outline_json`.
# ---------------------------------------------------------------------------


@dataclass
class OutlineLeaf:
    """A node that will be written into a single section of the final report.

    A leaf is either an H2 with no H3 children, or an H3 under some H2.
    """
    h1: str
    h2: str
    h3: str = ""
    brief: str = ""
    paper_ids: list[str] = field(default_factory=list)
    checklist_ids: list[int] = field(default_factory=list)

    @property
    def path(self) -> str:
        if self.h3:
            return f"{self.h1} > {self.h2} > {self.h3}"
        return f"{self.h1} > {self.h2}"

    @property
    def heading(self) -> str:
        return self.h3 if self.h3 else self.h2

    @property
    def heading_level(self) -> int:
        return 3 if self.h3 else 2


@dataclass
class OutlineH2:
    h2: str
    brief: str = ""
    paper_ids: list[str] = field(default_factory=list)
    checklist_ids: list[int] = field(default_factory=list)
    h3_sections: list[dict] = field(default_factory=list)


@dataclass
class OutlineH1:
    h1: str
    h2_sections: list[OutlineH2] = field(default_factory=list)


@dataclass
class Outline:
    h1_sections: list[OutlineH1] = field(default_factory=list)

    def leaves(self) -> list[OutlineLeaf]:
        out: list[OutlineLeaf] = []
        for h1 in self.h1_sections:
            for h2 in h1.h2_sections:
                if h2.h3_sections:
                    for h3 in h2.h3_sections:
                        out.append(OutlineLeaf(
                            h1=h1.h1,
                            h2=h2.h2,
                            h3=str(h3.get("h3") or ""),
                            brief=str(h3.get("brief") or ""),
                            paper_ids=list(h3.get("paper_ids") or []),
                            checklist_ids=[
                                int(x) for x in (h3.get("checklist_ids") or [])
                                if str(x).strip().lstrip("-").isdigit()
                            ],
                        ))
                else:
                    out.append(OutlineLeaf(
                        h1=h1.h1,
                        h2=h2.h2,
                        h3="",
                        brief=h2.brief,
                        paper_ids=list(h2.paper_ids),
                        checklist_ids=list(h2.checklist_ids),
                    ))
        return out

    def all_paper_ids(self) -> list[str]:
        ids: list[str] = []
        seen: set[str] = set()
        for leaf in self.leaves():
            for pid in leaf.paper_ids:
                if pid not in seen:
                    seen.add(pid)
                    ids.append(pid)
        return ids

    def to_json(self) -> dict:
        return {
            "h1_sections": [
                {
                    "h1": h1.h1,
                    "h2_sections": [
                        {
                            "h2": h2.h2,
                            "brief": h2.brief,
                            "paper_ids": list(h2.paper_ids),
                            "checklist_ids": list(h2.checklist_ids),
                            "h3_sections": [dict(h3) for h3 in h2.h3_sections],
                        }
                        for h2 in h1.h2_sections
                    ],
                }
                for h1 in self.h1_sections
            ]
        }

    @classmethod
    def from_json(cls, obj: dict) -> "Outline":
        # Schema aliases: LLMs frequently emit "heading" / "title" / "children"
        # / "h2_leaves" / "subsections" etc. instead of the canonical field
        # names. Accept the aliases so a small naming drift doesn't silently
        # produce an empty outline.
        h1_list_aliases = ("h1_sections", "h1_chapters", "chapters", "sections")
        h2_list_aliases = ("h2_sections", "h2_leaves", "h2_chapters",
                           "subsections", "children")
        h3_list_aliases = ("h3_sections", "h3_leaves", "subsections", "children")
        h1_name_aliases = ("h1", "heading", "title", "name")
        h2_name_aliases = ("h2", "heading", "title", "name")
        h3_name_aliases = ("h3", "heading", "title", "name")

        def _pick(d: dict, keys: tuple[str, ...]) -> object:
            for k in keys:
                if k in d and d[k] is not None:
                    return d[k]
            return None

        raw_h1s = _pick(obj, h1_list_aliases) or []
        if not isinstance(raw_h1s, list):
            raw_h1s = []
        h1_sections: list[OutlineH1] = []
        for entry in raw_h1s:
            if not isinstance(entry, dict):
                continue
            name = str(_pick(entry, h1_name_aliases) or "").strip()
            if not name:
                continue
            h2_raw_list = _pick(entry, h2_list_aliases) or []
            if not isinstance(h2_raw_list, list):
                h2_raw_list = []
            h2_list: list[OutlineH2] = []
            for h2_raw in h2_raw_list:
                if not isinstance(h2_raw, dict):
                    continue
                h2_title = str(_pick(h2_raw, h2_name_aliases) or "").strip()
                if not h2_title:
                    continue
                h3_raw_list = _pick(h2_raw, h3_list_aliases) or []
                if not isinstance(h3_raw_list, list):
                    h3_raw_list = []
                h3_list: list[dict] = []
                for h3_raw in h3_raw_list:
                    if not isinstance(h3_raw, dict):
                        continue
                    h3_title = str(_pick(h3_raw, h3_name_aliases) or "").strip()
                    if not h3_title:
                        continue
                    h3_list.append({
                        "h3": h3_title,
                        "brief": str(h3_raw.get("brief") or "").strip(),
                        "paper_ids": [str(x) for x in (h3_raw.get("paper_ids") or [])],
                        "checklist_ids": _coerce_int_list(h3_raw.get("checklist_ids")),
                    })
                h2_list.append(OutlineH2(
                    h2=h2_title,
                    brief=str(h2_raw.get("brief") or "").strip(),
                    paper_ids=[str(x) for x in (h2_raw.get("paper_ids") or [])],
                    checklist_ids=_coerce_int_list(h2_raw.get("checklist_ids")),
                    h3_sections=h3_list,
                ))
            if not h2_list:
                continue
            h1_sections.append(OutlineH1(h1=name, h2_sections=h2_list))
        return cls(h1_sections=h1_sections)


def _coerce_int_list(raw: object) -> list[int]:
    if not isinstance(raw, list):
        return []
    out: list[int] = []
    for v in raw:
        try:
            i = int(v)
        except (TypeError, ValueError):
            continue
        if i not in out:
            out.append(i)
    return out


def _brief_is_concrete(leaf: OutlineLeaf) -> bool:
    brief = (leaf.brief or "").strip()
    if len(brief) < 20:
        return False
    text = f"{leaf.h1} {leaf.h2} {leaf.h3} {brief}".lower()
    concrete = (
        "data", "evidence", "effect", "percent", "table", "case", "example",
        "compare", "comparison", "measurement", "tool", "framework", "strategy",
        "mechanism", "implementation", "barrier", "recommendation", "metric",
        "benchmark", "dataset", "model", "policy", "method",
        "数据", "量化", "证据", "效果", "案例", "比较", "工具", "测量", "策略",
        "实施", "障碍", "建议", "机制", "数据集", "基准", "方法",
    )
    if any(k in text for k in concrete):
        return True
    vague = ("discuss", "analyze", "overview", "background", "introduction",
             "summary", "介绍", "分析", "讨论", "概述", "背景", "总结")
    return len(brief) >= 60 and not any(v in text for v in vague)


def covered_checklist_ids(outline: Outline) -> set[int]:
    out: set[int] = set()
    for leaf in outline.leaves():
        out.update(leaf.checklist_ids)
    return out


def audit_coverage(outline: Outline, checklist: list[str]) -> dict[str, object]:
    max_id = len(checklist)
    covered = covered_checklist_ids(outline)
    uncovered = [i for i in range(1, max_id + 1) if i not in covered]
    overloaded = [
        leaf.path for leaf in outline.leaves() if len(leaf.checklist_ids) > 4
    ]
    weak: list[str] = []
    for i in range(1, max_id + 1):
        carriers = [leaf for leaf in outline.leaves() if i in leaf.checklist_ids]
        if carriers and not any(_brief_is_concrete(leaf) for leaf in carriers):
            weak.append(f"{i}: {', '.join(c.path for c in carriers[:2])}")
    return {
        "covered": covered,
        "uncovered": uncovered,
        "overloaded": overloaded,
        "weak_briefs": weak,
    }


def render_audit_report(outline: Outline, checklist: list[str]) -> str:
    """Human-readable summary of the deterministic checklist audit."""
    if not checklist:
        return "(no checklist available)"
    audit = audit_coverage(outline, checklist)
    parts = [f"Checklist size: {len(checklist)}, leaves: {len(outline.leaves())}"]
    if audit["uncovered"]:
        parts.append(f"Uncovered checklist items: {audit['uncovered']}")
    if audit["overloaded"]:
        parts.append(f"Overloaded leaves (>4 ids): {audit['overloaded'][:5]}")
    if audit["weak_briefs"]:
        parts.append(f"Weak briefs: {audit['weak_briefs'][:5]}")
    if len(parts) == 1:
        parts.append("All checklist items are concretely covered.")
    return "\n".join(parts)


_OUTLINE_NUM_PREFIX_RE = __import__("re").compile(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*")


def _strip_outline_heading_number(title: str) -> str:
    return _OUTLINE_NUM_PREFIX_RE.sub("", title or "").strip()


def _format_canonical_heading(title: str, numbers: tuple[int, ...]) -> str:
    clean = _strip_outline_heading_number(title)
    prefix = ".".join(str(n) for n in numbers)
    sep = ". " if len(numbers) == 1 else " "
    return f"{prefix}{sep}{clean}" if clean else prefix


def _is_mirror_h2_section(h1: OutlineH1, h2: OutlineH2) -> bool:
    if len(h1.h2_sections) != 1 or h2.h3_sections:
        return False
    return (
        _strip_outline_heading_number(h2.h2).lower()
        == _strip_outline_heading_number(h1.h1).lower()
    )


def format_outline_context(outline: Outline, current: OutlineLeaf) -> str:
    """Markdown outline with canonical final section numbers and a marker on the active leaf."""
    lines: list[str] = []
    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        h1_display = _format_canonical_heading(h1.h1, (h1_idx,))
        if (
            len(h1.h2_sections) == 1
            and _is_mirror_h2_section(h1, h1.h2_sections[0])
        ):
            h2 = h1.h2_sections[0]
            marker = (
                " <- current"
                if h1.h1 == current.h1 and h2.h2 == current.h2 and not current.h3
                else ""
            )
            lines.append(f"## {h1_display}{marker}")
            continue
        lines.append(f"## {h1_display}")
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            h2_display = _format_canonical_heading(h2.h2, (h1_idx, h2_idx))
            marker = (
                " <- current"
                if h1.h1 == current.h1 and h2.h2 == current.h2 and not current.h3
                else ""
            )
            lines.append(f"  ### {h2_display}{marker}")
            for h3_idx, h3 in enumerate(h2.h3_sections, 1):
                h3_title = str(h3.get("h3") or "")
                h3_display = _format_canonical_heading(h3_title, (h1_idx, h2_idx, h3_idx))
                h3_marker = (
                    " <- current"
                    if h1.h1 == current.h1 and h2.h2 == current.h2 and h3_title == current.h3
                    else ""
                )
                lines.append(f"    #### {h3_display}{h3_marker}")
    return "\n".join(lines)
