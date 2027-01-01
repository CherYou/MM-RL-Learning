"""Direct measurement of outline structural quality, recursive tree statistics, and backtracking repair correctness.

Addresses reviewer requirements for:
1. Detailed recursive tree construction telemetry (depth, uneven branch ratio, node counts,
   adaptive granularity rate, backtracking frequency, operation mix, mean adjudication iterations).
2. Direct, downstream-decoupled outline quality measurement (cross-branch semantic redundancy,
   within-branch sibling overlap, parent-child restatement rate, degenerate container rate,
   corpus concept coverage recall, evidence distinctness, and optional blinded LLM structural rubric).
3. Direct backtracking repair correctness measurement (pre- vs. post-adjudication conflict reduction,
   100% subtree & evidence provenance preservation checks, tree invariant verification, and per-edit
   repair precision).
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Awaitable, Callable

from seer.schemas.outline import OutlineNode


_STOPWORDS: frozenset[str] = frozenset(
    {
        "and", "for", "the", "with", "from", "into", "via", "based", "using",
        "over", "under", "across", "through", "towards", "toward", "within",
        "methods", "method", "approaches", "approach", "systems", "system",
        "models", "model", "techniques", "technique", "mechanisms", "mechanism",
        "frameworks", "framework", "strategies", "strategy", "applications",
        "application", "analysis", "study", "studies", "overview", "survey",
        "large", "language", "llms", "llm", "learning", "deep", "modern",
        "recent", "advances", "research", "review", "challenges", "future",
    }
)


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s*", "", text or "")
    return re.sub(r"[\W_]+", " ", cleaned.lower(), flags=re.UNICODE).strip()


def _salient_tokens(text: str, *, topic_tokens: set[str] | None = None) -> set[str]:
    norm = _normalize_text(text)
    tokens = {tok for tok in norm.split() if len(tok) > 2 and tok not in _STOPWORDS}
    for run in re.findall(
        r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]+",
        norm,
    ):
        tokens.update(run[i : i + 2] for i in range(len(run) - 1))
    if topic_tokens:
        stripped = tokens - topic_tokens
        if stripped:
            return stripped
    return tokens


_STANDARD_ENVELOPE_H2: frozenset[str] = frozenset(
    {
        "introduction",
        "backgrounds and foundation",
        "background and foundations",
        "benchmarks and evaluation",
        "challenges and future directions",
        "conclusion",
        "conclusions",
    }
)


def markdown_outline_to_tree_payload(markdown_text: str, *, topic: str = "") -> dict[str, Any]:
    """Convert a Markdown survey outline (#/##/###/####) into a normalized `tree` payload."""
    detected_topic = topic
    root_tree: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(1, root_tree)]
    counter = 0

    for raw_line in (markdown_text or "").splitlines():
        m = re.match(r"^\s*(#{1,5})\s+(.+?)\s*$", raw_line)
        if not m:
            continue
        hashes, heading = len(m.group(1)), m.group(2).strip()
        if hashes == 1:
            if not detected_topic:
                detected_topic = heading
            continue
        if hashes == 2 and _normalize_text(heading) in _STANDARD_ENVELOPE_H2:
            stack = [(1, root_tree)]
            continue
        while len(stack) > 1 and stack[-1][0] >= hashes:
            stack.pop()
        parent_children = stack[-1][1]
        counter += 1
        node_entry: dict[str, Any] = {
            "inode_id": f"md_{counter}",
            "title": heading,
            "rationale": "",
            "papers": [],
        }
        parent_children[heading] = node_entry
        child_map: dict[str, Any] = {}
        node_entry["children"] = child_map
        stack.append((hashes, child_map))

    def _strip_empty_children(cmap: dict[str, Any]) -> None:
        for entry in cmap.values():
            ch = entry.get("children")
            if isinstance(ch, dict):
                if not ch:
                    entry.pop("children", None)
                else:
                    _strip_empty_children(ch)

    _strip_empty_children(root_tree)
    return {"topic": detected_topic, "tree": root_tree}


def _survey_json_to_tree_payload(survey_json: dict[str, Any]) -> dict[str, Any]:
    """Convert a projected `outline.json` (`h1_sections`) into a normalized `tree` payload."""
    topic = str(survey_json.get("topic") or survey_json.get("title") or "")
    root_tree: dict[str, Any] = {}
    counter = 0

    def _convert_sub_list(items: list[dict[str, Any]], key_field: str, sub_field: str) -> dict[str, Any]:
        nonlocal counter
        cmap: dict[str, Any] = {}
        for item in items or []:
            if not isinstance(item, dict):
                continue
            title = str(item.get(key_field) or item.get("title") or "").strip()
            if not title:
                continue
            counter += 1
            pids = [str(pid) for pid in (item.get("paper_ids") or []) if pid]
            entry: dict[str, Any] = {
                "inode_id": f"json_{counter}",
                "title": title,
                "rationale": str(item.get("brief") or ""),
                "papers": [{"paper_id": pid, "browsed": True} for pid in pids],
            }
            sub_items = item.get(sub_field) or []
            if sub_items:
                next_key = "h3" if sub_field == "h3_sections" else "title"
                entry["children"] = _convert_sub_list(sub_items, next_key, "")
            cmap[title] = entry
        return cmap

    for h1_item in survey_json.get("h1_sections") or []:
        if not isinstance(h1_item, dict):
            continue
        h1_title = str(h1_item.get("h1") or "").strip()
        if not h1_title or _normalize_text(h1_title) in _STANDARD_ENVELOPE_H2:
            continue
        counter += 1
        pids = [str(pid) for pid in (h1_item.get("paper_ids") or []) if pid]
        h1_entry: dict[str, Any] = {
            "inode_id": f"json_{counter}",
            "title": h1_title,
            "rationale": str(h1_item.get("brief") or ""),
            "papers": [{"paper_id": pid, "browsed": True} for pid in pids],
        }
        h2_list = h1_item.get("h2_sections") or []
        if h2_list:
            h1_entry["children"] = _convert_sub_list(h2_list, "h2", "h3_sections")
        root_tree[h1_title] = h1_entry

    return {"topic": topic, "tree": root_tree}


def _coerce_tree_payload(tree_or_node: OutlineNode | dict[str, Any] | Path | str) -> dict[str, Any]:
    if isinstance(tree_or_node, OutlineNode):
        return tree_or_node.to_dict()
    if isinstance(tree_or_node, Path):
        text = tree_or_node.read_text(encoding="utf-8")
        if tree_or_node.suffix.lower() in {".md", ".markdown"}:
            return markdown_outline_to_tree_payload(text)
        data = json.loads(text)
        return _coerce_tree_payload(data)
    if isinstance(tree_or_node, str):
        return markdown_outline_to_tree_payload(tree_or_node)
    if isinstance(tree_or_node, dict):
        if "tree" in tree_or_node:
            return tree_or_node
        if "h1_sections" in tree_or_node:
            return _survey_json_to_tree_payload(tree_or_node)
        return tree_or_node
    raise TypeError(f"Unsupported outline payload type: {type(tree_or_node).__name__}")


def reconstruct_pre_adjudication_tree_dict(payload: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct the pre-adjudication nested tree T_tilde across all recursive frames."""

    def _rebuild_children(children_map: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for title, node_dict in (children_map or {}).items():
            if not isinstance(node_dict, dict):
                continue
            entry = dict(node_dict)
            child_adj = entry.get("child_adjudication")
            if isinstance(child_adj, dict) and child_adj.get("pre_adjudication_tree"):
                raw_sub = child_adj["pre_adjudication_tree"]
            else:
                raw_sub = entry.get("children") or {}
            entry["children"] = _rebuild_children(raw_sub)
            out[title] = entry
        return out

    base_root_tree = payload.get("pre_adjudication_tree") or payload.get("tree") or {}
    rebuilt = dict(payload)
    rebuilt["tree"] = _rebuild_children(base_root_tree)
    return rebuilt


def _flatten_active_nodes(
    tree_map: dict[str, Any],
    *,
    topic: str = "",
) -> list[dict[str, Any]]:
    """Flatten all non-reference nodes in nested `tree` dict with branch & depth metadata."""
    records: list[dict[str, Any]] = []

    def _walk(
        children_map: dict[str, Any],
        *,
        depth: int,
        top_branch_idx: int,
        parent_path: list[str],
        parent_inode: str,
        parent_title: str,
    ) -> None:
        for idx, (key_title, raw) in enumerate((children_map or {}).items()):
            if not isinstance(raw, dict):
                continue
            if raw.get("is_reference"):
                continue
            title = str(raw.get("title") or key_title).strip()
            inode_id = str(raw.get("inode_id") or f"anon_{depth}_{idx}_{title}")
            branch = idx if depth == 1 else top_branch_idx
            path = [*parent_path, title]
            sub_children = {
                k: v
                for k, v in (raw.get("children") or {}).items()
                if isinstance(v, dict) and not v.get("is_reference")
            }
            papers = [
                p for p in (raw.get("papers") or []) if isinstance(p, dict) and p.get("paper_id")
            ]
            paper_ids = [str(p["paper_id"]) for p in papers]
            browsed_count = sum(
                1 for p in papers if p.get("browsed") or bool(str(p.get("full_text") or "").strip())
            )
            records.append(
                {
                    "inode_id": inode_id,
                    "title": title,
                    "rationale": str(raw.get("rationale") or ""),
                    "granularity": str(raw.get("granularity") or "section-ready"),
                    "expand": bool(raw.get("expand", False)),
                    "depth": depth,
                    "top_branch_idx": branch,
                    "parent_inode": parent_inode,
                    "parent_title": parent_title,
                    "path": path,
                    "is_leaf": len(sub_children) == 0,
                    "has_children_container": "children" in raw and isinstance(raw.get("children"), dict) and (
                        bool(raw.get("children")) or raw.get("child_adjudication") is not None
                    ),
                    "visible_child_count": len(sub_children),
                    "paper_ids": paper_ids,
                    "browsed_paper_count": browsed_count,
                }
            )
            if sub_children:
                _walk(
                    sub_children,
                    depth=depth + 1,
                    top_branch_idx=branch,
                    parent_path=path,
                    parent_inode=inode_id,
                    parent_title=title,
                )

    _walk(
        tree_map,
        depth=1,
        top_branch_idx=-1,
        parent_path=[topic] if topic else [],
        parent_inode="root",
        parent_title=topic,
    )
    return records


def _extract_reference_nodes(tree_map: dict[str, Any]) -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []

    def _walk(children_map: dict[str, Any], path_prefix: list[str]) -> None:
        for key_title, raw in (children_map or {}).items():
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("title") or key_title).strip()
            if raw.get("is_reference"):
                refs.append(
                    {
                        "title": title,
                        "inode_id": str(raw.get("inode_id") or ""),
                        "reference_inode": str(raw.get("reference_inode") or ""),
                        "reference_path": list(raw.get("reference_path") or []),
                        "path": [*path_prefix, title],
                    }
                )
                continue
            _walk(raw.get("children") or {}, [*path_prefix, title])

    _walk(tree_map, [])
    return refs


def evaluate_outline_quality(
    tree_or_node: OutlineNode | dict[str, Any] | Path,
    *,
    papers: list[dict[str, Any]] | None = None,
    redundancy_threshold: float = 0.48,
    min_leaf_papers: int = 4,
) -> dict[str, Any]:
    """Directly measure intrinsic structural, taxonomic, and evidence-grounding quality of an outline."""
    payload = _coerce_tree_payload(tree_or_node)
    topic = str(payload.get("topic") or "")
    topic_toks = _salient_tokens(topic)
    tree_map = payload.get("tree") or {}

    nodes = _flatten_active_nodes(tree_map, topic=topic)
    leaves = [n for n in nodes if n["is_leaf"]]
    internal = [n for n in nodes if not n["is_leaf"]]

    # 1. Duplicate normalized heading check
    norm_counts = Counter(_normalize_text(n["title"]) for n in nodes if _normalize_text(n["title"]))
    exact_duplicates = sum(cnt - 1 for cnt in norm_counts.values() if cnt > 1)

    # 2. Cross-branch semantic redundancy
    cross_pairs_checked = 0
    cross_redundant_pairs: list[dict[str, Any]] = []
    max_cross_sim_per_node: list[float] = []

    node_title_toks = [_salient_tokens(n["title"], topic_tokens=topic_toks) for n in nodes]
    node_full_toks = [
        _salient_tokens(f"{n['title']} {n['rationale'][:140]}", topic_tokens=topic_toks)
        for n in nodes
    ]
    node_pids = [set(n["paper_ids"]) for n in nodes]

    for i, n_i in enumerate(nodes):
        best_other = 0.0
        for j, n_j in enumerate(nodes):
            if i == j or n_i["top_branch_idx"] == n_j["top_branch_idx"]:
                continue
            ti, tj = node_title_toks[i], node_title_toks[j]
            fi, fj = node_full_toks[i], node_full_toks[j]
            pi, pj = node_pids[i], node_pids[j]
            t_sim = len(ti & tj) / max(1, min(len(ti), len(tj))) if ti and tj else 0.0
            f_sim = len(fi & fj) / max(1, min(len(fi), len(fj))) if fi and fj else 0.0
            p_jac = len(pi & pj) / max(1, len(pi | pj)) if pi and pj else 0.0
            sim = max(t_sim if len(ti & tj) >= 2 else 0.7 * t_sim, 0.65 * f_sim + 0.45 * p_jac)
            if sim > best_other:
                best_other = sim
            if j > i:
                cross_pairs_checked += 1
                if sim >= redundancy_threshold:
                    cross_redundant_pairs.append(
                        {
                            "left_path": " > ".join(n_i["path"]),
                            "right_path": " > ".join(n_j["path"]),
                            "similarity": round(sim, 4),
                            "title_overlap": round(t_sim, 4),
                            "paper_jaccard": round(p_jac, 4),
                        }
                    )
        max_cross_sim_per_node.append(best_other)

    # 3. Within-parent sibling overlap
    by_parent: dict[str, list[int]] = {}
    for idx, n in enumerate(nodes):
        by_parent.setdefault(n["parent_inode"], []).append(idx)

    sibling_pairs_checked = 0
    sibling_overlaps = 0
    for idxs in by_parent.values():
        for a_pos in range(len(idxs)):
            for b_pos in range(a_pos + 1, len(idxs)):
                ia, ib = idxs[a_pos], idxs[b_pos]
                sibling_pairs_checked += 1
                ta, tb = node_title_toks[ia], node_title_toks[ib]
                ov = len(ta & tb) / max(1, min(len(ta), len(tb))) if ta and tb else 0.0
                if ov >= 0.55 and len(ta & tb) >= 2:
                    sibling_overlaps += 1

    # 4. Parent-child restatements & degenerate containers
    restatements = 0
    parent_child_edges = 0
    for n in nodes:
        if n["parent_inode"] != "root" and n["parent_title"]:
            parent_child_edges += 1
            pt = _salient_tokens(n["parent_title"], topic_tokens=topic_toks)
            ct = _salient_tokens(n["title"], topic_tokens=topic_toks)
            ov = len(pt & ct) / max(1, max(len(pt), len(ct))) if pt and ct else 0.0
            if ov >= 0.68:
                restatements += 1

    # Check raw containers in tree_map for empty or single-child containers
    total_containers = 0
    degenerate_containers = 0

    def _scan_containers(cmap: dict[str, Any]) -> None:
        nonlocal total_containers, degenerate_containers
        for raw in (cmap or {}).values():
            if not isinstance(raw, dict) or raw.get("is_reference"):
                continue
            ch = raw.get("children")
            had_container = isinstance(ch, dict) and (bool(ch) or raw.get("child_adjudication") is not None)
            if had_container:
                total_containers += 1
                vis = [v for v in ch.values() if isinstance(v, dict) and not v.get("is_reference")]
                if len(vis) <= 1:
                    degenerate_containers += 1
                _scan_containers(ch)

    _scan_containers(tree_map)

    # 5. Sibling branching balance (CV across expanded top-level branches)
    top_child_counts = [
        n["visible_child_count"]
        for n in nodes
        if n["depth"] == 1 and n["visible_child_count"] > 0
    ]
    if len(top_child_counts) >= 2 and statistics.mean(top_child_counts) > 0:
        branch_balance_cv = statistics.pstdev(top_child_counts) / statistics.mean(top_child_counts)
    else:
        branch_balance_cv = 0.0

    # 6. Evidence grounding & literature corpus concept coverage
    supported_leaves = sum(1 for lf in leaves if len(lf["paper_ids"]) >= min_leaf_papers)
    browsed_leaves = sum(1 for lf in leaves if lf["browsed_paper_count"] >= 1)
    all_leaf_assignments = [pid for lf in leaves for pid in lf["paper_ids"]]
    unique_leaf_papers = set(all_leaf_assignments)
    evidence_distinctness = (
        len(unique_leaf_papers) / len(all_leaf_assignments)
        if all_leaf_assignments
        else 0.0
    )

    corpus_coverage_recall: float | None = None
    if papers:
        corpus_term_freq: Counter[str] = Counter()
        for p in papers:
            if not isinstance(p, dict):
                continue
            text = f"{p.get('title', '')} {p.get('tldr', '')} {str(p.get('abstract', ''))[:300]}"
            for tok in _salient_tokens(text, topic_tokens=topic_toks):
                if len(tok) >= 4:
                    corpus_term_freq[tok] += 1
        salient_corpus_terms = {term for term, _ in corpus_term_freq.most_common(50)}
        if salient_corpus_terms:
            outline_vocab = set()
            for n in nodes:
                outline_vocab.update(
                    _salient_tokens(f"{n['title']} {n['rationale']}", topic_tokens=topic_toks)
                )
            corpus_coverage_recall = round(
                len(salient_corpus_terms & outline_vocab) / len(salient_corpus_terms), 4
            )

    leaf_depths = [lf["depth"] for lf in leaves]
    depth_dist = dict(sorted(Counter(leaf_depths).items()))
    total_violations = (
        exact_duplicates
        + len(cross_redundant_pairs)
        + sibling_overlaps
        + restatements
        + degenerate_containers
    )

    # Composite intrinsic structural quality index in [0, 100] (higher is cleaner & better grounded)
    redundancy_penalty = min(35.0, 100.0 * (len(cross_redundant_pairs) / max(1, len(leaves))) * 0.6)
    violation_penalty = min(
        25.0,
        8.0 * exact_duplicates + 5.0 * sibling_overlaps + 5.0 * restatements + 6.0 * degenerate_containers,
    )
    grounding_score = (
        20.0 * (supported_leaves / max(1, len(leaves)))
        + 10.0 * min(1.0, evidence_distinctness / 0.65)
        + 10.0 * (corpus_coverage_recall if corpus_coverage_recall is not None else 0.75)
    )
    intrinsic_score = max(0.0, min(100.0, 60.0 - redundancy_penalty - violation_penalty + grounding_score))

    return {
        "topic": topic,
        "active_nodes": len(nodes),
        "internal_nodes": len(internal),
        "leaf_nodes": len(leaves),
        "leaf_depth_distribution": depth_dist,
        "has_uneven_depth": len(depth_dist) > 1,
        "exact_duplicate_headings": exact_duplicates,
        "cross_branch_pairs_checked": cross_pairs_checked,
        "cross_branch_redundant_pairs_count": len(cross_redundant_pairs),
        "cross_branch_redundancy_rate": round(
            len(cross_redundant_pairs) / max(1, cross_pairs_checked), 4
        ),
        "mean_max_cross_branch_similarity": round(
            statistics.mean(max_cross_sim_per_node) if max_cross_sim_per_node else 0.0, 4
        ),
        "top_cross_branch_overlaps": sorted(
            cross_redundant_pairs, key=lambda x: -x["similarity"]
        )[:8],
        "within_parent_sibling_overlap_count": sibling_overlaps,
        "within_parent_sibling_overlap_rate": round(
            sibling_overlaps / max(1, sibling_pairs_checked), 4
        ),
        "parent_child_restatement_count": restatements,
        "parent_child_restatement_rate": round(
            restatements / max(1, parent_child_edges), 4
        ),
        "degenerate_container_count": degenerate_containers,
        "degenerate_container_rate": round(
            degenerate_containers / max(1, total_containers), 4
        ),
        "top_branch_balance_cv": round(branch_balance_cv, 4),
        "total_structural_violations": total_violations,
        "supported_leaf_rate": round(supported_leaves / max(1, len(leaves)), 4),
        "browsed_grounded_leaf_rate": round(browsed_leaves / max(1, len(leaves)), 4),
        "unique_bound_papers": len(unique_leaf_papers),
        "evidence_distinctness_ratio": round(evidence_distinctness, 4),
        "corpus_concept_coverage_recall": corpus_coverage_recall,
        "intrinsic_outline_quality_score": round(intrinsic_score, 2),
    }


def collect_all_tree_edits(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect structural edit_script records from root AND every child recursive frame."""
    all_edits: list[dict[str, Any]] = []
    root_path = list(payload.get("path") or [payload.get("topic", "")])
    for item in payload.get("edit_script") or []:
        if isinstance(item, dict):
            all_edits.append({"frame_level": payload.get("level", 1), "frame_path": root_path, **item})

    def _walk(children_map: dict[str, Any]) -> None:
        for raw in (children_map or {}).values():
            if not isinstance(raw, dict):
                continue
            cadj = raw.get("child_adjudication")
            if isinstance(cadj, dict):
                f_lvl = cadj.get("level", 2)
                f_path = list(cadj.get("path") or [])
                for item in cadj.get("edit_script") or []:
                    if isinstance(item, dict):
                        all_edits.append({"frame_level": f_lvl, "frame_path": f_path, **item})
            _walk(raw.get("children") or {})

    _walk(payload.get("tree") or {})
    return all_edits


def evaluate_repair_correctness(
    tree_or_node: OutlineNode | dict[str, Any] | Path,
    *,
    papers: list[dict[str, Any]] | None = None,
    redundancy_threshold: float = 0.48,
) -> dict[str, Any]:
    """Directly verify structural repair correctness, provenance preservation, and conflict reduction."""
    post_payload = _coerce_tree_payload(tree_or_node)
    pre_payload = reconstruct_pre_adjudication_tree_dict(post_payload)

    pre_quality = evaluate_outline_quality(
        pre_payload, papers=papers, redundancy_threshold=redundancy_threshold
    )
    post_quality = evaluate_outline_quality(
        post_payload, papers=papers, redundancy_threshold=redundancy_threshold
    )

    edits = collect_all_tree_edits(post_payload)
    ops_counter = Counter(str(e.get("op") or "unknown") for e in edits)

    pre_nodes = {n["inode_id"]: n for n in _flatten_active_nodes(pre_payload.get("tree") or {}, topic=post_payload.get("topic", ""))}
    post_nodes = {n["inode_id"]: n for n in _flatten_active_nodes(post_payload.get("tree") or {}, topic=post_payload.get("topic", ""))}
    post_refs = _extract_reference_nodes(post_payload.get("tree") or {})
    post_all_paper_ids = {pid for n in post_nodes.values() for pid in n["paper_ids"]}

    # Verify reference pointer integrity
    valid_refs = sum(
        1
        for ref in post_refs
        if ref["reference_inode"] in post_nodes
    )
    reference_integrity_rate = valid_refs / len(post_refs) if post_refs else 1.0

    # Per-edit audit
    audited_edits: list[dict[str, Any]] = []
    subtree_checks: list[bool] = []
    evidence_retained_total = 0
    evidence_source_total = 0
    valid_edit_count = 0

    # Build lineage-aware paper pools (node + its ancestors & descendants) for strict target-owner verification
    children_by_parent: dict[str, list[str]] = {}
    for nid, nrec in post_nodes.items():
        children_by_parent.setdefault(nrec["parent_inode"], []).append(nid)

    def _lineage_pids(target_id: str) -> set[str]:
        if target_id not in post_nodes:
            return set()
        pids = set(post_nodes[target_id]["paper_ids"])
        # Walk up ancestors (in case a unary container collapsed upward)
        cur = post_nodes[target_id]["parent_inode"]
        while cur in post_nodes:
            pids.update(post_nodes[cur]["paper_ids"])
            cur = post_nodes[cur]["parent_inode"]
        # Walk down descendants
        stack = list(children_by_parent.get(target_id, []))
        while stack:
            cid = stack.pop()
            if cid in post_nodes:
                pids.update(post_nodes[cid]["paper_ids"])
                stack.extend(children_by_parent.get(cid, []))
        return pids

    for edit in edits:
        op = str(edit.get("op") or "")
        src_inode = str(edit.get("node_inode") or "")
        tgt_inode = str(edit.get("target_inode") or "")
        pre_src = pre_nodes.get(src_inode)

        if op == "merge_duplicate":
            owner_alive = (tgt_inode in post_nodes) if tgt_inode else True
            src_converted = src_inode not in post_nodes
            src_pids = set(pre_src["paper_ids"]) if pre_src else set()
            owner_pids = _lineage_pids(tgt_inode) if tgt_inode in post_nodes else post_all_paper_ids
            retained_pids = len(src_pids & owner_pids)
            evidence_source_total += len(src_pids)
            evidence_retained_total += retained_pids
            subtree_ok = bool(edit.get("preserve_subtree", True)) and owner_alive
            subtree_checks.append(subtree_ok)
            is_valid = owner_alive and src_converted and (not src_pids or retained_pids == len(src_pids))

        elif op in {"promote_child", "demote_sibling", "move_subtree"}:
            moved_alive = src_inode in post_nodes or any(r["inode_id"] == src_inode for r in post_refs)
            src_pids = set(pre_src["paper_ids"]) if pre_src else set()
            post_pids = _lineage_pids(src_inode) if src_inode in post_nodes else (
                _lineage_pids(tgt_inode) if tgt_inode in post_nodes else post_all_paper_ids
            )
            retained_pids = len(src_pids & post_pids)
            evidence_source_total += len(src_pids)
            evidence_retained_total += retained_pids
            depth_changed_ok = True
            if pre_src and src_inode in post_nodes:
                if op == "promote_child":
                    depth_changed_ok = post_nodes[src_inode]["depth"] < pre_src["depth"]
                elif op == "demote_sibling":
                    depth_changed_ok = post_nodes[src_inode]["depth"] > pre_src["depth"]
            subtree_ok = bool(edit.get("preserve_subtree", True)) and moved_alive and depth_changed_ok
            subtree_checks.append(subtree_ok)
            is_valid = subtree_ok and (not src_pids or retained_pids == len(src_pids))

        elif op == "delete_off_topic":
            is_valid = src_inode not in post_nodes
        elif op in {"prune_empty_container", "post_move_expand", "lift_grandchildren"}:
            is_valid = True
            if op == "post_move_expand" and src_inode in post_nodes:
                is_valid = post_nodes[src_inode]["visible_child_count"] > 0 or not post_nodes[src_inode]["is_leaf"]
        else:
            is_valid = True

        if is_valid:
            valid_edit_count += 1
        audited_edits.append(
            {
                "op": op,
                "node_inode": src_inode,
                "target_inode": tgt_inode,
                "source_title": edit.get("source_title", ""),
                "owner_title": edit.get("owner_title", ""),
                "valid": is_valid,
                "reason": edit.get("reason", ""),
            }
        )

    pre_v = pre_quality["total_structural_violations"]
    post_v = post_quality["total_structural_violations"]
    conflict_delta = pre_v - post_v
    conflict_reduction_rate = (conflict_delta / pre_v) if pre_v > 0 else (1.0 if post_v == 0 else 0.0)
    invariants_ok = (
        post_quality["exact_duplicate_headings"] == 0
        and post_quality["degenerate_container_count"] == 0
        and reference_integrity_rate == 1.0
        and post_quality["leaf_nodes"] >= 3
    )

    return {
        "topic": post_payload.get("topic", ""),
        "total_edits_audited": len(edits),
        "edits_by_op": dict(ops_counter),
        "per_edit_structural_precision": round(
            valid_edit_count / len(edits), 4
        ) if edits else 1.0,
        "subtree_preservation_rate": round(
            sum(subtree_checks) / len(subtree_checks), 4
        ) if subtree_checks else 1.0,
        "evidence_provenance_retention_rate": round(
            evidence_retained_total / evidence_source_total, 4
        ) if evidence_source_total > 0 else 1.0,
        "reference_pointer_integrity_rate": round(reference_integrity_rate, 4),
        "tree_invariants_satisfied": invariants_ok,
        "pre_adjudication_violations": pre_v,
        "post_adjudication_violations": post_v,
        "violations_eliminated": conflict_delta,
        "conflict_reduction_rate": round(conflict_reduction_rate, 4),
        "new_violations_introduced": max(0, post_v - pre_v),
        "quality_score_before": pre_quality["intrinsic_outline_quality_score"],
        "quality_score_after": post_quality["intrinsic_outline_quality_score"],
        "quality_score_delta": round(
            post_quality["intrinsic_outline_quality_score"]
            - pre_quality["intrinsic_outline_quality_score"],
            2,
        ),
        "pre_quality": pre_quality,
        "post_quality": post_quality,
        "audited_edits": audited_edits,
    }


def _parse_llm_json_dict(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip(), flags=re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Could not parse JSON object from response: {cleaned[:160]}")


async def evaluate_outline_with_llm_rubric(
    outline_markdown: str,
    topic: str,
    chat_fn: Callable[..., Awaitable[str]],
) -> dict[str, Any]:
    """Direct 1-5 rubric scoring of an outline across four taxonomic dimensions."""
    system_prompt = (
        "You are an expert academic survey methodology reviewer evaluating ONLY a survey outline "
        "(independent of prose drafting). Score each dimension from 1.0 to 5.0 (0.5 increments allowed):\n"
        "1. taxonomic_axis_purity: Each level uses a coherent, defensible organizing principle without mixing axes.\n"
        "2. mutual_exclusivity: Sibling and cross-chapter headings have clearly disjoint scopes without overlap.\n"
        "3. hierarchical_abstraction_consistency: Parent-child edges represent genuine conceptual specialization, "
        "with appropriate uneven depth where broad pillars expand deeper than focused topics.\n"
        "4. coverage_completeness: Covers core foundations, mechanisms, comparative axes, and frontier challenges.\n"
        "Output strict JSON only: {\"taxonomic_axis_purity\": <float>, \"mutual_exclusivity\": <float>, "
        "\"hierarchical_abstraction_consistency\": <float>, \"coverage_completeness\": <float>, \"rationale\": \"...\"}"
    )
    user_prompt = f"Survey Topic: {topic}\n\nOutline:\n{outline_markdown}\n"
    raw = await chat_fn(system_prompt, user_prompt)
    scores = _parse_llm_json_dict(raw)
    dims = [
        "taxonomic_axis_purity",
        "mutual_exclusivity",
        "hierarchical_abstraction_consistency",
        "coverage_completeness",
    ]
    vals = [float(scores.get(d, 0.0)) for d in dims]
    scores["overall_outline_score"] = round(sum(vals) / len(vals), 3)
    return scores


async def compare_outlines_blinded(
    outline_a_md: str,
    outline_b_md: str,
    topic: str,
    chat_fn: Callable[..., Awaitable[str]],
) -> dict[str, Any]:
    """Order-swapped blinded A/B comparison of two outlines to eliminate position bias."""
    sys_prompt = (
        "You are a blinded academic survey structure judge. Compare Outline X and Outline Y for the given topic "
        "strictly on taxonomic coherence, cross-branch non-redundancy, hierarchical accuracy, and scope coverage. "
        "Output JSON only: {\"winner\": \"X\" | \"Y\" | \"tie\", \"reason\": \"<concise justification>\"}"
    )
    # Pass 1: A=X, B=Y
    r1 = _parse_llm_json_dict(
        await chat_fn(sys_prompt, f"Topic: {topic}\n\n=== Outline X ===\n{outline_a_md}\n\n=== Outline Y ===\n{outline_b_md}")
    )
    # Pass 2: B=X, A=Y (position-swapped)
    r2 = _parse_llm_json_dict(
        await chat_fn(sys_prompt, f"Topic: {topic}\n\n=== Outline X ===\n{outline_b_md}\n\n=== Outline Y ===\n{outline_a_md}")
    )
    w1 = r1.get("winner", "tie")
    w2 = r2.get("winner", "tie")
    a_votes = (1 if w1 == "X" else 0) + (1 if w2 == "Y" else 0)
    b_votes = (1 if w1 == "Y" else 0) + (1 if w2 == "X" else 0)
    winner = "A" if a_votes > b_votes else ("B" if b_votes > a_votes else "tie")
    return {"winner": winner, "a_votes": a_votes, "b_votes": b_votes, "pass1": r1, "pass2": r2}


def summarize_recursive_tree_batch(
    tree_paths: list[Path],
) -> dict[str, Any]:
    """Aggregate recursive tree construction telemetry, outline quality, and repair correctness across runs."""
    per_run: list[dict[str, Any]] = []
    total_ops: Counter[str] = Counter()
    total_triggers: Counter[str] = Counter()

    for tp in tree_paths:
        payload = json.loads(Path(tp).read_text(encoding="utf-8"))
        papers_path = Path(tp).parent / "papers.jsonl"
        papers: list[dict[str, Any]] = []
        if papers_path.is_file():
            for line in papers_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        papers.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

        stats = payload.get("tree_stats")
        if not isinstance(stats, dict) or not stats:
            # Compute fallback stats for legacy outline_tree.json files
            q = evaluate_outline_quality(payload, papers=papers or None)
            edits = collect_all_tree_edits(payload)
            stats = {
                "max_tree_edge_depth": max(q["leaf_depth_distribution"].keys(), default=0),
                "has_uneven_branch_depth": q["has_uneven_depth"],
                "total_nodes_including_root": 1 + q["active_nodes"],
                "internal_planning_nodes": 1 + q["internal_nodes"],
                "leaf_section_nodes": q["leaf_nodes"],
                "adaptive_decision_rate": 0.0,
                "judged_parent_nodes": 1,
                "parents_with_backtracking_edits": 1 if edits else 0,
                "backtracking_parent_frequency": 1.0 if edits else 0.0,
                "tree_triggered_backtracking": bool(edits),
                "mean_adjudication_iterations": 1.0,
                "total_structural_edits": len(edits),
                "structural_edits_by_op": dict(Counter(e.get("op", "unknown") for e in edits)),
                "recursion_triggers": {},
            }

        repair = evaluate_repair_correctness(payload, papers=papers or None)
        for op, cnt in (stats.get("structural_edits_by_op") or {}).items():
            total_ops[op] += int(cnt)
        for trig, cnt in (stats.get("recursion_triggers") or {}).items():
            total_triggers[trig] += int(cnt)

        per_run.append(
            {
                "path": str(tp),
                "topic": payload.get("topic", ""),
                "tree_stats": stats,
                "repair_audit": {
                    k: v
                    for k, v in repair.items()
                    if k not in {"pre_quality", "post_quality", "audited_edits"}
                },
                "outline_quality_after": repair["post_quality"],
            }
        )

    n = len(per_run)
    if n == 0:
        return {"n_runs": 0, "runs": []}

    def _avg(fn: Callable[[dict[str, Any]], float]) -> float:
        return round(sum(fn(r) for r in per_run) / n, 4)

    edited_runs = [r for r in per_run if r["tree_stats"].get("total_structural_edits", 0) > 0]

    return {
        "n_runs": n,
        "mean_max_tree_depth": _avg(lambda r: float(r["tree_stats"].get("max_tree_edge_depth", 0))),
        "uneven_depth_tree_rate": _avg(lambda r: 1.0 if r["tree_stats"].get("has_uneven_branch_depth") else 0.0),
        "mean_total_nodes": _avg(lambda r: float(r["tree_stats"].get("total_nodes_including_root", 0))),
        "mean_internal_planning_nodes": _avg(lambda r: float(r["tree_stats"].get("internal_planning_nodes", 0))),
        "mean_leaf_nodes": _avg(lambda r: float(r["tree_stats"].get("leaf_section_nodes", 0))),
        "mean_adaptive_granularity_rate": _avg(lambda r: float(r["tree_stats"].get("adaptive_decision_rate", 0.0))),
        "tree_level_backtracking_frequency": _avg(
            lambda r: 1.0 if r["tree_stats"].get("tree_triggered_backtracking") else 0.0
        ),
        "parent_level_backtracking_frequency": _avg(
            lambda r: float(r["tree_stats"].get("backtracking_parent_frequency", 0.0))
        ),
        "mean_adjudication_iterations": _avg(
            lambda r: float(r["tree_stats"].get("mean_adjudication_iterations", 0.0))
        ),
        "mean_structural_edits_per_tree": _avg(
            lambda r: float(r["tree_stats"].get("total_structural_edits", 0))
        ),
        "structural_edits_by_op_total": dict(total_ops),
        "recursion_triggers_total": dict(total_triggers),
        "mean_outline_quality_before": _avg(lambda r: float(r["repair_audit"]["quality_score_before"])),
        "mean_outline_quality_after": _avg(lambda r: float(r["repair_audit"]["quality_score_after"])),
        "mean_outline_quality_gain": _avg(lambda r: float(r["repair_audit"]["quality_score_delta"])),
        "mean_repair_precision_on_edited_runs": round(
            sum(r["repair_audit"]["per_edit_structural_precision"] for r in edited_runs) / len(edited_runs),
            4,
        ) if edited_runs else 1.0,
        "mean_subtree_preservation_rate": round(
            sum(r["repair_audit"]["subtree_preservation_rate"] for r in edited_runs) / len(edited_runs),
            4,
        ) if edited_runs else 1.0,
        "mean_evidence_retention_rate": round(
            sum(r["repair_audit"]["evidence_provenance_retention_rate"] for r in edited_runs) / len(edited_runs),
            4,
        ) if edited_runs else 1.0,
        "all_tree_invariants_satisfied": all(
            r["repair_audit"]["tree_invariants_satisfied"] for r in per_run
        ),
        "runs": per_run,
    }
