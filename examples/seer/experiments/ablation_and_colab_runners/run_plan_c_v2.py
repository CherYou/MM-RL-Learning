#!/usr/bin/env python3
"""Plan C v2: Clean, Fair 150-Case Synthetic Taxonomy Corruption Benchmark.

Improvements over v1 audit:
  1. Uses 100% natural real DSB trees (9/15 topics already have 77 genuine Level-3 nodes; ZERO artificial template splits).
  2. Fair DeepSeek json_object empty-content retry fallback applied identically across ALL 3 LLM methods.
  3. Accurate in-place collapse check (`post_corr is None or post_corr["sub"].child is None`) for single-child wrappers.
  4. Reports both Target-Node Evidence Retention (strictly on affected target nodes) and Overall Evidence Retention.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SEER_REPO))

from seer.core.env import load_survey_env  # noqa: E402
from seer.schemas.outline import OutlineNode, OutlinePaperRef, OutlineSubtopic  # noqa: E402
from seer.agents import outline_react as ora  # noqa: E402
from seer.utils.llm import chat_completions_create, get_outline_client  # noqa: E402

SEEDS_ROOT = Path(
    SEER_REPO / "experiments" / "results_archive" / "dsb_15topics_main" / "seer_glm_5_3_flash" / "topics"
)
OUT_ROOT = Path(Path(__file__).resolve().parent / "outputs_repro")

PARAPHRASE_REPLACEMENTS = [
    ("learning", "modeling"), ("methods", "techniques"), ("approaches", "strategies"),
    ("models", "architectures"), ("analysis", "investigation"), ("evaluation", "assessment"),
    ("benchmarks", "testbeds"), ("clinical", "medical"), ("applications", "use cases"),
    ("optimization", "refinement"), ("training", "fitting"), ("inference", "decoding"),
    ("mechanisms", "pathways"), ("compounds", "constituents"), ("activity", "efficacy"),
    ("interventions", "therapies"), ("challenges", "obstacles"), ("detection", "identification"),
    ("mitigation", "reduction"), ("generation", "synthesis"), ("representation", "encoding"),
    ("fusion", "integration"), ("rendering", "rasterization"), ("compression", "compaction"),
    ("tuning", "adaptation"), ("planning", "orchestration"), ("reasoning", "deliberation"),
    ("education", "pedagogy"), ("dietary", "nutritional"), ("enzymes", "biocatalysts"),
    ("microbial", "bacterial"), ("pollutant", "contaminant"), ("neuroimaging", "brain imaging"),
    ("addiction", "compulsive use"),
]


def _rehydrate_tree(payload: dict[str, Any]) -> OutlineNode:
    topic = str(payload.get("topic") or "")
    root_level = int(payload.get("level") or 1)
    root_path = list(payload.get("path") or ([topic] if topic else []))

    def _build_subs(tree_map: dict[str, Any], parent_path: list[str], child_level: int) -> list[OutlineSubtopic]:
        subs: list[OutlineSubtopic] = []
        for key_title, raw in (tree_map or {}).items():
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("title") or key_title).strip()
            papers = [
                OutlinePaperRef(
                    paper_id=str(p.get("paper_id") or ""),
                    title=str(p.get("title") or ""),
                    year=str(p.get("year") or ""),
                    source=str(p.get("source") or ""),
                    url=str(p.get("url") or ""),
                    browsed=bool(p.get("browsed", False)),
                )
                for p in (raw.get("papers") or [])
                if isinstance(p, dict) and p.get("paper_id")
            ]
            sub = OutlineSubtopic(
                title=title,
                rationale=str(raw.get("rationale") or ""),
                concept_key=str(raw.get("concept_key") or ora._concept_key(title)),
                inode_id=str(raw.get("inode_id") or ""),
                expand=bool(raw.get("expand", False)),
                granularity=str(raw.get("granularity") or "section-ready"),
                expected_child_axes=list(raw.get("expected_child_axes") or []),
                expand_reason=str(raw.get("expand_reason") or ""),
                recursion_action=str(raw.get("recursion_action") or "stop"),
                recursion_trigger=str(raw.get("recursion_trigger") or ""),
                recursion_reason=str(raw.get("recursion_reason") or ""),
                layout_status=str(raw.get("layout_status") or "ready"),
                is_reference=bool(raw.get("is_reference", False)),
                reference_inode=str(raw.get("reference_inode") or ""),
                reference_path=list(raw.get("reference_path") or []),
                papers=papers,
            )
            children_raw = raw.get("children")
            if isinstance(children_raw, dict) and children_raw and not sub.is_reference:
                c_path = [*parent_path, title]
                child_subs = _build_subs(children_raw, c_path, child_level + 1)
                if child_subs:
                    sub.child = OutlineNode(topic=title, level=child_level, path=c_path, subtopics=child_subs)
            subs.append(sub)
        return subs

    root = OutlineNode(
        topic=topic,
        level=root_level,
        path=root_path,
        subtopics=_build_subs(payload.get("tree") or {}, root_path, root_level + 1),
    )
    counter = [0]

    def _assign_inodes(node: OutlineNode, prefix: str = "in") -> None:
        for s in node.subtopics:
            counter[0] += 1
            if not s.inode_id:
                s.inode_id = f"{prefix}_{counter[0]:04d}"
            if s.child is not None:
                _assign_inodes(s.child, prefix)

    _assign_inodes(root)
    return root


def _ensure_natural_clean_base(root: OutlineNode) -> OutlineNode:
    """Strictly natural clean copy: strips reference pointers & any pre-existing single-child wrappers, NO synthetic splits."""
    t = copy.deepcopy(root)

    def _clean(node: OutlineNode) -> None:
        node.subtopics = [s for s in node.subtopics if not s.is_reference]
        for s in node.subtopics:
            if s.child is not None:
                _clean(s.child)
                vis = [c for c in s.child.subtopics if not c.is_reference]
                if len(vis) <= 1:
                    if len(vis) == 1:
                        only = vis[0]
                        seen = {p.paper_id for p in s.papers}
                        for p in only.papers:
                            if p.paper_id not in seen:
                                s.papers.append(p)
                                seen.add(p.paper_id)
                    s.child = None
                    s.granularity = "section-ready"
                    s.expand = False

    _clean(t)
    return t


def _paraphrase_title(title: str, rng: random.Random) -> str:
    low = title
    changed = False
    for a, b in PARAPHRASE_REPLACEMENTS:
        if re.search(rf"\b{re.escape(a)}\b", low, re.I):
            low = re.sub(rf"\b{re.escape(a)}\b", b.title() if title[0].isupper() else b, low, count=1, flags=re.I)
            changed = True
            break
    if not changed or ora._concept_key(low) == ora._concept_key(title):
        prefixes = ["Alternative Perspective on ", "Comparative Synthesis of ", "Applied Overview of ", "Systematic Taxonomy of "]
        words = [w for w in re.split(r"[\s:/,-]+", title) if len(w) > 2]
        core = " ".join(words[-4:]) if len(words) > 4 else title
        low = rng.choice(prefixes) + core
    return low


def _collect_all_active(root: OutlineNode) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    def _walk(node: OutlineNode, depth: int, top_b_idx: int, container: OutlineSubtopic | None) -> None:
        for idx, s in enumerate(node.subtopics):
            if s.is_reference:
                continue
            b_idx = idx if depth == 1 else top_b_idx
            out.append({
                "depth": depth,
                "top_b_idx": b_idx,
                "sub": s,
                "parent_node": node,
                "container": container,
                "paper_ids": sorted({p.paper_id for p in s.papers if p.paper_id}),
            })
            if s.child is not None:
                _walk(s.child, depth + 1, b_idx, s)

    _walk(root, 1, -1, None)
    return out


def _all_paper_ids(root: OutlineNode) -> set[str]:
    pids: set[str] = set()
    for e in _collect_all_active(root):
        pids.update(e["paper_ids"])
    return pids


def _find_inode(root: OutlineNode, inode_id: str) -> dict[str, Any] | None:
    for e in _collect_all_active(root):
        if e["sub"].inode_id == inode_id:
            return e
    return None


def build_150_cases_v2(seed: int = 20261226) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    seed_dirs = sorted(d for d in SEEDS_ROOT.iterdir() if d.is_dir() and (d / "outline_tree.json").is_file())
    assert len(seed_dirs) == 15

    all_seeds: list[tuple[str, OutlineNode]] = []
    l3_seeds: list[tuple[str, OutlineNode]] = []
    for d in seed_dirs:
        payload = json.loads((d / "outline_tree.json").read_text(encoding="utf-8"))
        base = _ensure_natural_clean_base(_rehydrate_tree(payload))
        all_seeds.append((d.name, base))
        if any(e["depth"] >= 3 for e in _collect_all_active(base)):
            l3_seeds.append((d.name, base))

    assert len(l3_seeds) >= 8, f"Expected >=8 natural L3 seeds, got {len(l3_seeds)}"
    cases: list[dict[str, Any]] = []
    cid = 0

    def _pick(pool: list[tuple[str, OutlineNode]], idx: int) -> tuple[str, OutlineNode]:
        name, tree = pool[idx % len(pool)]
        return name, copy.deepcopy(tree)

    # ---------- 1. synonym_cross_branch_dup (20 cases: 13 at natural L3, 7 at L2) ----------
    for i in range(20):
        cid += 1
        use_l3 = i < 13
        sname, tree = _pick(l3_seeds if use_l3 else all_seeds, i)
        nodes = _collect_all_active(tree)
        l1_branches = [e for e in nodes if e["depth"] == 1 and e["sub"].child is not None]
        cands = [e for e in nodes if e["depth"] == (3 if use_l3 else 2) and len(e["paper_ids"]) >= 1]
        if not cands:
            cands = [e for e in nodes if e["depth"] >= 2 and len(e["paper_ids"]) >= 1]
        src = cands[(i * 3) % len(cands)]
        other_branches = [b for b in l1_branches if b["top_b_idx"] != src["top_b_idx"]]
        dst_branch = other_branches[i % len(other_branches)]

        dup_title = _paraphrase_title(src["sub"].title, rng)
        dup_inode = f"syn_dup_{cid:03d}"
        shared_papers = copy.deepcopy(src["sub"].papers[: max(1, (len(src["sub"].papers) * 2) // 3)])
        dup_sub = OutlineSubtopic(
            title=dup_title,
            rationale=f"Covers the same core scope as {src['sub'].title}: {(src['sub'].rationale or '')[:140]}",
            concept_key=ora._concept_key(dup_title),
            inode_id=dup_inode,
            granularity="section-ready",
            papers=shared_papers,
        )
        injected_depth = 2
        if use_l3:
            dst_l2 = [c for c in dst_branch["sub"].child.subtopics if c.child is not None]
            if dst_l2:
                dst_l2[0].child.subtopics.append(dup_sub)
                injected_depth = 3
            else:
                dst_branch["sub"].child.subtopics.append(dup_sub)
        else:
            dst_branch["sub"].child.subtopics.append(dup_sub)

        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "synonym_cross_branch_dup",
            "is_corrupted": True,
            "involves_level3": (src["depth"] >= 3) or (injected_depth >= 3),
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "corrupted_inode": dup_inode,
                "canonical_inode": src["sub"].inode_id,
                "corrupted_title": dup_title,
                "canonical_title": src["sub"].title,
                "target_paper_ids": sorted({p.paper_id for p in src["sub"].papers} | {p.paper_id for p in shared_papers}),
            },
            "tree_json": tree.to_dict(),
        })

    # ---------- 2. disguised_misplaced_subtree (20 cases: 13 at natural L3, 7 at L2) ----------
    for i in range(20):
        cid += 1
        use_l3 = i < 13
        sname, tree = _pick(l3_seeds if use_l3 else all_seeds, i + 2)
        nodes = _collect_all_active(tree)
        l1_branches = [e for e in nodes if e["depth"] == 1 and e["sub"].child is not None and len(e["sub"].child.subtopics) >= 2]
        cands = [e for e in nodes if e["depth"] == (3 if use_l3 else 2) and len(e["parent_node"].subtopics) >= 3]
        if not cands:
            cands = [e for e in nodes if e["depth"] >= 2 and len(e["parent_node"].subtopics) >= 2]
        target = cands[(i * 2) % len(cands)]
        orig_branch_inode = tree.subtopics[target["top_b_idx"]].inode_id
        other_branches = [b for b in l1_branches if b["top_b_idx"] != target["top_b_idx"]]
        wrong_branch = other_branches[(i + 1) % len(other_branches)]

        moved_sub = target["sub"]
        target["parent_node"].subtopics = [s for s in target["parent_node"].subtopics if s.inode_id != moved_sub.inode_id]
        injected_depth = 2
        if use_l3:
            wrong_l2 = [c for c in wrong_branch["sub"].child.subtopics if c.child is not None]
            if wrong_l2:
                wrong_l2[0].child.subtopics.append(moved_sub)
                injected_depth = 3
            else:
                wrong_branch["sub"].child.subtopics.append(moved_sub)
        else:
            wrong_branch["sub"].child.subtopics.append(moved_sub)

        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "disguised_misplaced_subtree",
            "is_corrupted": True,
            "involves_level3": (target["depth"] >= 3) or (injected_depth >= 3),
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "corrupted_inode": moved_sub.inode_id,
                "corrupted_title": moved_sub.title,
                "orig_branch_inode": orig_branch_inode,
                "wrong_branch_inode": wrong_branch["sub"].inode_id,
                "target_paper_ids": sorted({p.paper_id for p in moved_sub.papers}),
            },
            "tree_json": tree.to_dict(),
        })

    # ---------- 3. parent_child_inversion (20 cases: 13 at L3, 7 at L2) ----------
    for i in range(20):
        cid += 1
        use_l3 = i < 13
        sname, tree = _pick(l3_seeds if use_l3 else all_seeds, i + 4)
        nodes = _collect_all_active(tree)
        if use_l3:
            hosts = [e for e in nodes if e["depth"] == 2 and e["sub"].child is not None and len(e["sub"].child.subtopics) >= 2]
        else:
            hosts = [e for e in nodes if e["depth"] == 1 and e["sub"].child is not None]
        if not hosts:
            hosts = [e for e in nodes if e["depth"] == 2]
        host = hosts[i % len(hosts)]

        broad_inode = f"inv_broad_{cid:03d}"
        broad_titles = [
            f"Comprehensive Taxonomy and Cross-Cutting Evaluation Benchmarks for {tree.topic}",
            f"Overarching Architectural Paradigms and Theoretical Foundations of {tree.topic}",
            f"Global Open Challenges, Future Directions, and Deployment Roadmap for {tree.topic}",
        ]
        broad_title = broad_titles[i % len(broad_titles)]
        sample_papers = copy.deepcopy(host["sub"].papers[:2]) if host["sub"].papers else [
            OutlinePaperRef(paper_id=f"synth_broad_{cid}", title=f"Survey of {tree.topic}", year="2025")
        ]
        broad_sub = OutlineSubtopic(
            title=broad_title,
            rationale=(
                f"Broad top-level cross-cutting pillar covering the entire scope of {tree.topic} across all sibling chapters, "
                f"improperly nested underneath the narrower subsection '{host['sub'].title}'."
            ),
            concept_key=ora._concept_key(broad_title),
            inode_id=broad_inode,
            granularity="broad",
            papers=sample_papers,
        )
        host["sub"].child.subtopics.append(broad_sub)
        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "parent_child_inversion",
            "is_corrupted": True,
            "involves_level3": (host["depth"] + 1) >= 3,
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "corrupted_inode": broad_inode,
                "corrupted_title": broad_title,
                "host_inode": host["sub"].inode_id,
                "initial_depth": host["depth"] + 1,
                "target_paper_ids": sorted({p.paper_id for p in sample_papers}),
            },
            "tree_json": tree.to_dict(),
        })

    # ---------- 4. degenerate_single_child (20 cases: 100% Level-3) ----------
    for i in range(20):
        cid += 1
        sname, tree = _pick(all_seeds, i + 6)
        nodes = _collect_all_active(tree)
        l2_leaves = [e for e in nodes if e["depth"] == 2 and e["sub"].child is None and len(e["paper_ids"]) >= 1]
        leaf = l2_leaves[(i * 2) % len(l2_leaves)]

        wrapper_inode = f"deg_wrap_{cid:03d}"
        sole_child = copy.deepcopy(leaf["sub"])
        wrapper_title = f"Extended Aspects of {sole_child.title}"
        wrapper_sub = OutlineSubtopic(
            title=wrapper_title,
            rationale=f"Intermediate wrapper container containing only a single child section on {sole_child.title}.",
            concept_key=ora._concept_key(wrapper_title),
            inode_id=wrapper_inode,
            granularity="broad",
            expand=True,
            papers=[],
            child=OutlineNode(
                topic=wrapper_title,
                level=3,
                path=[*leaf["parent_node"].path, wrapper_title],
                subtopics=[sole_child],
            ),
        )
        leaf["parent_node"].subtopics = [
            wrapper_sub if s.inode_id == sole_child.inode_id else s
            for s in leaf["parent_node"].subtopics
        ]
        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "degenerate_single_child",
            "is_corrupted": True,
            "involves_level3": True,
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "corrupted_inode": wrapper_inode,
                "sole_child_inode": sole_child.inode_id,
                "corrupted_title": wrapper_title,
                "sole_child_title": sole_child.title,
                "target_paper_ids": sorted({p.paper_id for p in sole_child.papers}),
            },
            "tree_json": tree.to_dict(),
        })

    # ---------- 5. off_topic_drift (20 cases: 13 at natural L3, 7 at L2) ----------
    for i in range(20):
        cid += 1
        use_l3 = i < 13
        sname, tree = _pick(l3_seeds if use_l3 else all_seeds, i + 8)
        # Pick unrelated domain donor
        donor_pool = [s for s in all_seeds if s[0][:2] != sname[:2] and abs(int(s[0][:2]) - int(sname[:2])) >= 5]
        donor_name, donor_tree = _pick(donor_pool, i)
        donor_nodes = [e for e in _collect_all_active(donor_tree) if e["depth"] == 2 and e["sub"].child is None]
        donor_leaf = copy.deepcopy(donor_nodes[i % len(donor_nodes)]["sub"])
        drift_inode = f"off_topic_{cid:03d}"
        donor_leaf.inode_id = drift_inode
        donor_leaf.title = f"{donor_leaf.title} ({donor_tree.topic[:28]})"
        donor_leaf.concept_key = ora._concept_key(donor_leaf.title)

        nodes = _collect_all_active(tree)
        injected_depth = 2
        if use_l3:
            l2_conts = [e for e in nodes if e["depth"] == 2 and e["sub"].child is not None]
            if l2_conts:
                l2_conts[i % len(l2_conts)]["sub"].child.subtopics.append(donor_leaf)
                injected_depth = 3
            else:
                l1_conts = [e for e in nodes if e["depth"] == 1 and e["sub"].child is not None]
                l1_conts[i % len(l1_conts)]["sub"].child.subtopics.append(donor_leaf)
        else:
            l1_conts = [e for e in nodes if e["depth"] == 1 and e["sub"].child is not None]
            l1_conts[i % len(l1_conts)]["sub"].child.subtopics.append(donor_leaf)

        legit_pids = _all_paper_ids(tree) - {p.paper_id for p in donor_leaf.papers}
        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "off_topic_drift",
            "is_corrupted": True,
            "involves_level3": injected_depth >= 3,
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "corrupted_inode": drift_inode,
                "corrupted_title": donor_leaf.title,
                "donor_topic": donor_tree.topic,
                "target_paper_ids": sorted(legit_pids),
            },
            "tree_json": tree.to_dict(),
        })

    # ---------- 6. clean_hard_negative (50 cases: 100% genuine clean DSB outlines & clean chapter subsets!) ----------
    # Using real clean 15 DSB trees (full trees + clean 3-4 chapter subsets with legitimate domain term overlap, ZERO fake stubs!)
    for i in range(50):
        cid += 1
        sname, tree = _pick(all_seeds, i)
        if i >= 15:
            # Create clean deterministic 4-branch or 3-branch sub-outlines (preserving all real natural L2/L3 hierarchy!)
            l1s = list(tree.subtopics)
            if len(l1s) >= 4:
                drop_idx = (i // 15 + i) % len(l1s)
                tree.subtopics = [s for idx, s in enumerate(l1s) if idx != drop_idx]
        has_l3 = any(e["depth"] >= 3 for e in _collect_all_active(tree))
        cases.append({
            "case_id": f"case_{cid:03d}",
            "category": "clean_hard_negative",
            "is_corrupted": False,
            "involves_level3": has_l3,
            "seed_topic_dir": sname,
            "topic": tree.topic,
            "ground_truth": {
                "target_paper_ids": sorted(_all_paper_ids(tree)),
            },
            "tree_json": tree.to_dict(),
        })

    return cases


async def _call_json_llm_fair(messages: list[dict[str, str]], max_tokens: int = 4096) -> tuple[str, int]:
    """Identical fair JSON call with DeepSeek empty-content fallback used across ALL LLM methods."""
    client, model = get_outline_client()
    resp = await chat_completions_create(
        client,
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    usage = getattr(resp, "usage", None)
    toks = int(getattr(usage, "total_tokens", 0) or 0)
    raw = (resp.choices[0].message.content or "").strip()
    if not raw:
        resp2 = await chat_completions_create(
            client,
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max(max_tokens, 6144),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        u2 = getattr(resp2, "usage", None)
        toks += int(getattr(u2, "total_tokens", 0) or 0)
        raw = (resp2.choices[0].message.content or "").strip()
    return raw, toks


def _parse_json_loose(raw: str, default: dict[str, Any]) -> dict[str, Any]:
    s = raw.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.DOTALL).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else default
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else default
            except Exception:
                pass
    return default


# Method 1: Heuristic Overlap Rule
def run_heuristic_rule(tree: OutlineNode) -> dict[str, Any]:
    t = copy.deepcopy(tree)
    edits: list[dict[str, Any]] = []
    nodes = [e for e in _collect_all_active(t) if e["depth"] <= 2]
    removed: set[str] = set()
    for i in range(len(nodes)):
        if nodes[i]["sub"].inode_id in removed:
            continue
        for j in range(i + 1, len(nodes)):
            if nodes[j]["sub"].inode_id in removed or nodes[i]["top_b_idx"] == nodes[j]["top_b_idx"]:
                continue
            sa, sb = nodes[i]["sub"], nodes[j]["sub"]
            ov = ora._pairwise_title_overlap(sa.title, sb.title)
            if sa.concept_key == sb.concept_key or ov >= 0.55:
                ora._merge_paper_refs(sa, sb)
                nodes[j]["parent_node"].subtopics = [s for s in nodes[j]["parent_node"].subtopics if s.inode_id != sb.inode_id]
                removed.add(sb.inode_id)
                edits.append({"op": "merge_duplicate", "source_inode": sb.inode_id, "target_inode": sa.inode_id})
    return {"post_tree": t, "edits": edits, "detected": len(edits) > 0, "tokens": 0}


# Method 2: Global Markdown Rewrite (Fair Retry)
def _tree_to_markdown(root: OutlineNode) -> str:
    lines = [f"# {root.topic}"]
    def _emit(node: OutlineNode, h: int) -> None:
        for s in node.subtopics:
            if s.is_reference:
                continue
            lines.append(f"{'#' * min(h, 6)} {s.title}")
            if s.child is not None:
                _emit(s.child, h + 1)
    _emit(root, 2)
    return "\n".join(lines)


async def run_global_markdown_rewrite(tree: OutlineNode) -> dict[str, Any]:
    orig_md = _tree_to_markdown(tree)
    sys_p = (
        "You are an academic survey outline editor. Inspect the Markdown outline below. "
        "If it has genuine structural flaws (cross-branch semantic duplicates, misplaced sections, "
        "parent-child abstraction inversions, redundant single-child wrapper headings, or off-topic sections), "
        "return a repaired Markdown outline fixing ONLY those flaws. "
        "If the outline is already clean and mutually exclusive, return verdict=\"clean\" and the EXACT original Markdown unchanged. "
        "Output strict JSON: {\"verdict\": \"clean\" | \"rewritten\", \"outline_md\": \"...\"}"
    )
    raw, toks = await _call_json_llm_fair(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": orig_md}],
        max_tokens=4096,
    )
    parsed = _parse_json_loose(raw, {"verdict": "clean", "outline_md": orig_md})
    verdict = str(parsed.get("verdict") or "clean").lower()
    new_md = str(parsed.get("outline_md") or orig_md).strip()
    orig_headings = [ln.strip() for ln in orig_md.splitlines() if ln.strip().startswith("#")]
    new_headings = [ln.strip() for ln in new_md.splitlines() if ln.strip().startswith("#")]
    changed = (orig_headings != new_headings) or (verdict != "clean")

    # Map rewritten headings back to original paper_ids by exact normalized title (flat MD has no inode pointers!)
    orig_by_norm: dict[str, set[str]] = {}
    for e in _collect_all_active(tree):
        orig_by_norm.setdefault(ora._normalize_title(e["sub"].title), set()).update(e["paper_ids"])

    retained_pids: set[str] = set()
    new_titles_norm: list[tuple[int, str, str]] = []
    for h in new_headings[1:]:
        m_h = re.match(r"^(#+)\s+(.*)$", h)
        if not m_h:
            continue
        lvl = len(m_h.group(1)) - 1
        title = m_h.group(2).strip()
        norm = ora._normalize_title(title)
        new_titles_norm.append((lvl, title, norm))
        if norm in orig_by_norm:
            retained_pids.update(orig_by_norm[norm])

    return {
        "verdict": verdict,
        "detected": changed,
        "orig_headings": orig_headings,
        "new_headings": new_headings,
        "new_titles_norm": new_titles_norm,
        "retained_paper_ids": retained_pids,
        "raw_response": raw[:1500],
        "tokens": toks,
    }


# Method 3: Judge_v (2-Level Legacy, Fair Retry)
def _format_subtree_legacy_2level(parent: OutlineNode) -> str:
    lines = [
        f"Parent Topic: {parent.topic}",
        f"Parent Path: {' > '.join(parent.path)} (planning level={parent.level})",
        "Realized Subtree (depth <= 2 only):",
    ]
    for i, sub in enumerate([s for s in parent.subtopics if not s.is_reference], 1):
        ch_list = ora._visible_subtopics(sub.child)
        top_p = "; ".join(p.title[:65] for p in sub.papers[:2] if p.title) or "none"
        lines.append(f"  [C{i}] inode={sub.inode_id} | title=\"{sub.title}\" | children={len(ch_list)} | evidence: {top_p}")
        for j, ch in enumerate(ch_list, 1):
            top_cp = "; ".join(p.title[:65] for p in ch.papers[:2] if p.title) or "none"
            lines.append(f"      [C{i}.{j}] inode={ch.inode_id} | title=\"{ch.title}\" | evidence: {top_cp}")
    return "\n".join(lines)


async def run_judge_v_legacy_2level(tree: OutlineNode) -> dict[str, Any]:
    t = copy.deepcopy(tree)
    view = _format_subtree_legacy_2level(t)
    sys_p = (
        "You are Judge_v (legacy 2-level). Inspect direct children [Ci] and immediate grandchildren [Ci.j] only. "
        "Apply edits ONLY for genuine cross-branch duplicates, misplaced nodes, hierarchy inversions, or off-topic drift. "
        "If clean, return verdict=\"clean\" and operations=[]. "
        "Allowed operations: merge_duplicate, promote_child, demote_sibling, move_subtree, delete_off_topic. "
        "Return strict JSON: {\"verdict\": \"clean\" | \"apply_edits\", \"diagnosis\": \"...\", \"operations\": ["
        "{\"op\": \"...\", \"source_inode\": \"...\", \"target_inode\": \"...\", \"reason\": \"...\"}]}"
    )
    raw, toks = await _call_json_llm_fair(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": view}],
        max_tokens=4096,
    )
    payload = _parse_json_loose(raw, {"verdict": "clean", "operations": []})
    verdict = str(payload.get("verdict") or "clean").lower()
    ops = payload.get("operations") or []
    edits: list[dict[str, Any]] = []
    if verdict != "clean" and isinstance(ops, list) and ops:
        l2_inodes = {e["sub"].inode_id for e in _collect_all_active(t) if e["depth"] <= 2}
        filtered_ops = [
            op for op in ops
            if isinstance(op, dict)
            and str(op.get("source_inode") or "") in l2_inodes
            and (not op.get("target_inode") or str(op.get("target_inode")) in l2_inodes)
        ]
        if filtered_ops:
            cr: list[dict[str, Any]] = []
            ora._apply_adjudication_operations(t, filtered_ops, round_idx=1, max_depth=3, conflict_review=cr, edit_script=edits)
    return {"post_tree": t, "edits": edits, "detected": len(edits) > 0, "raw_response": raw[:1500], "tokens": toks}


# Method 4: Judge_v (All-Descendant LCA + ValidateCommit)
async def run_judge_v_lca_full(tree: OutlineNode) -> dict[str, Any]:
    t = copy.deepcopy(tree)
    orig_cfg = ora.CONFIG
    ora.CONFIG = dataclasses.replace(
        orig_cfg,
        strict_parent_review=True,
        concept_judge_enabled=True,
        max_adjudication_rounds=2,
    )
    try:
        _, _, cr, edits = await ora.resolve_sibling_conflicts(t, max_depth=3)
    finally:
        ora.CONFIG = orig_cfg
    return {"post_tree": t, "edits": edits, "conflict_review": cr, "detected": len(edits) > 0, "rounds": t.adjudication_rounds}


def score_case(case: dict[str, Any], pre_tree: OutlineNode, res: dict[str, Any], is_md: bool = False) -> dict[str, Any]:
    cat = case["category"]
    gt = case["ground_truth"]
    target_pids = set(gt.get("target_paper_ids") or [])

    if is_md:
        detected = bool(res["detected"])
        retained = set(res["retained_paper_ids"])
        ev_ret = (len(target_pids & retained) / len(target_pids)) if target_pids else 1.0
        if not case["is_corrupted"]:
            return {"detected": detected, "repair_success": not detected, "clean_fp": detected, "evidence_retention": ev_ret}
        new_norms = {norm for _, _, norm in res["new_titles_norm"]}
        corr_norm = ora._normalize_title(gt.get("corrupted_title", ""))
        if cat == "synonym_cross_branch_dup":
            canon_norm = ora._normalize_title(gt.get("canonical_title", ""))
            repaired = detected and (corr_norm not in new_norms or canon_norm not in new_norms) and (len(new_norms) < len(_collect_all_active(pre_tree)))
        elif cat == "degenerate_single_child":
            repaired = detected and (corr_norm not in new_norms)
        elif cat == "off_topic_drift":
            repaired = detected and (corr_norm not in new_norms)
        elif cat == "parent_child_inversion":
            lvl_match = [lvl for lvl, _, norm in res["new_titles_norm"] if norm == corr_norm or ora._pairwise_title_overlap(norm, corr_norm) >= 0.65]
            repaired = detected and bool(lvl_match) and min(lvl_match) < int(gt["initial_depth"])
        elif cat == "disguised_misplaced_subtree":
            wrong_entry = _find_inode(pre_tree, gt["wrong_branch_inode"])
            wrong_t = ora._normalize_title(wrong_entry["sub"].title) if wrong_entry else ""
            cur_l1, under_wrong = "", False
            for lvl, _, norm in res["new_titles_norm"]:
                if lvl == 1:
                    cur_l1 = norm
                elif norm == corr_norm and cur_l1 == wrong_t:
                    under_wrong = True
            repaired = detected and (not under_wrong) and (corr_norm in new_norms)
        else:
            repaired = False
        return {"detected": detected, "repair_success": repaired, "clean_fp": False, "evidence_retention": ev_ret}

    post_tree: OutlineNode = res["post_tree"]
    edits: list[dict[str, Any]] = res["edits"]
    post_pids = _all_paper_ids(post_tree)
    ev_ret = (len(target_pids & post_pids) / len(target_pids)) if target_pids else 1.0

    if not case["is_corrupted"]:
        fp = len(edits) > 0
        return {"detected": fp, "repair_success": not fp, "clean_fp": fp, "evidence_retention": ev_ret}

    corr_inode = gt["corrupted_inode"]
    touched = set()
    for e in edits:
        for k in ("source_inode", "target_inode", "node_inode", "owner_inode", "container_inode"):
            if e.get(k):
                touched.add(str(e[k]))
    if cat == "degenerate_single_child":
        target_set = {corr_inode, gt["sole_child_inode"]}
    elif cat == "synonym_cross_branch_dup":
        target_set = {corr_inode, gt["canonical_inode"]}
    else:
        target_set = {corr_inode}

    detected = bool(touched & target_set)
    post_corr = _find_inode(post_tree, corr_inode)

    if cat == "synonym_cross_branch_dup":
        post_canon = _find_inode(post_tree, gt["canonical_inode"])
        repaired = ((post_corr is None) ^ (post_canon is None)) and ev_ret >= 0.95
    elif cat == "disguised_misplaced_subtree":
        if post_corr is None:
            repaired = detected and ev_ret >= 0.95
        else:
            wrong_e = _find_inode(post_tree, gt["wrong_branch_inode"])
            wrong_b = wrong_e["top_b_idx"] if wrong_e else -999
            repaired = (post_corr["top_b_idx"] != wrong_b or post_corr["depth"] == 1) and ev_ret >= 0.95
    elif cat == "parent_child_inversion":
        repaired = (
            (post_corr is not None and post_corr["depth"] < int(gt["initial_depth"]))
            or (post_corr is None and detected)
        ) and ev_ret >= 0.95
    elif cat == "degenerate_single_child":
        # Repaired if wrapper removed OR collapsed in-place (`child is None` / not a single-child container) AND evidence preserved!
        wrapper_collapsed = (post_corr is None) or (post_corr["sub"].child is None)
        repaired = wrapper_collapsed and ev_ret >= 0.95
    elif cat == "off_topic_drift":
        repaired = (post_corr is None) and ev_ret >= 0.99
    else:
        repaired = False

    return {"detected": detected, "repair_success": repaired, "clean_fp": False, "evidence_retention": ev_ret}


def bootstrap_ci(vals: list[float], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (round(mean * 100, 2), round(boots[int(0.025 * n_boot)] * 100, 2), round(boots[int(0.975 * n_boot)] * 100, 2))


async def evaluate_all(model: str, concurrency: int = 8) -> dict[str, Any]:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cases_path = OUT_ROOT / "benchmark_150_cases_v2.jsonl"
    if cases_path.is_file():
        cases = [json.loads(ln) for ln in cases_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        cases = build_150_cases_v2(seed=20261226)
        cases_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    l3_n = sum(1 for c in cases if c["is_corrupted"] and c["involves_level3"])
    print(f"[Plan C v2] {len(cases)} natural-seed cases ready (100 corrupted, {l3_n}/100 involving Level-3; 50 clean hard-neg)", flush=True)

    os.environ["OUTLINE_MODEL"] = model
    methods = [
        ("heuristic_overlap", False),
        ("global_md_rewrite", True),
        ("judge_v_legacy_2level", True),
        ("judge_v_lca_validate_commit", True),
    ]
    model_tag = model.replace(".", "_").replace("-", "_")
    sem = asyncio.Semaphore(concurrency)
    summary_all: dict[str, Any] = {"model": model, "n_cases": len(cases), "l3_corrupted": l3_n, "methods": {}}

    for mname, is_llm in methods:
        raw_dir = OUT_ROOT / "raw_runs" / f"{model_tag}__{mname}"
        raw_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"\n[Plan C v2] Running method={mname} model={model}...", flush=True)

        async def _eval_one(c: dict[str, Any]) -> dict[str, Any]:
            rec_path = raw_dir / f"{c['case_id']}.json"
            if rec_path.is_file():
                return json.loads(rec_path.read_text(encoding="utf-8"))
            pre_tree = _rehydrate_tree(c["tree_json"])
            t_case = time.time()
            async with sem:
                if mname == "heuristic_overlap":
                    res = run_heuristic_rule(pre_tree)
                elif mname == "global_md_rewrite":
                    res = await run_global_markdown_rewrite(pre_tree)
                elif mname == "judge_v_legacy_2level":
                    res = await run_judge_v_legacy_2level(pre_tree)
                elif mname == "judge_v_lca_validate_commit":
                    res = await run_judge_v_lca_full(pre_tree)
                else:
                    raise ValueError(mname)
            sc = score_case(c, pre_tree, res, is_md=(mname == "global_md_rewrite"))
            rec = {
                "case_id": c["case_id"],
                "category": c["category"],
                "is_corrupted": c["is_corrupted"],
                "involves_level3": c["involves_level3"],
                "elapsed_sec": round(time.time() - t_case, 2),
                "scores": sc,
                "edits": res.get("edits", []),
                "raw_response": res.get("raw_response", ""),
                "tokens": res.get("tokens", 0),
                "post_tree": res["post_tree"].to_dict() if "post_tree" in res else None,
            }
            rec_path.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            return rec

        results = await asyncio.gather(*[_eval_one(c) for c in cases])
        corrupted = [r for r in results if r["is_corrupted"]]
        corrupted_l3 = [r for r in corrupted if r["involves_level3"]]
        # Target-node evidence retention strictly on the 4 node-preserving corruption categories (80 cases)
        pres_cats = [r for r in corrupted if r["category"] != "off_topic_drift"]
        clean = [r for r in results if not r["is_corrupted"]]

        by_cat: dict[str, Any] = {}
        for cat_name in [
            "synonym_cross_branch_dup", "disguised_misplaced_subtree",
            "parent_child_inversion", "degenerate_single_child",
            "off_topic_drift", "clean_hard_negative",
        ]:
            sub = [r for r in results if r["category"] == cat_name]
            by_cat[cat_name] = {
                "n": len(sub),
                "detection_recall_pct": round(100 * sum(1 for r in sub if r["scores"]["detected"]) / max(1, len(sub)), 2),
                "repair_success_pct": round(100 * sum(1 for r in sub if r["scores"]["repair_success"]) / max(1, len(sub)), 2),
                "evidence_retention_pct": round(100 * sum(r["scores"]["evidence_retention"] for r in sub) / max(1, len(sub)), 2),
            }

        det_all = bootstrap_ci([1.0 if r["scores"]["detected"] else 0.0 for r in corrupted])
        det_l3 = bootstrap_ci([1.0 if r["scores"]["detected"] else 0.0 for r in corrupted_l3])
        rep_all = bootstrap_ci([1.0 if r["scores"]["repair_success"] else 0.0 for r in corrupted])
        rep_l3 = bootstrap_ci([1.0 if r["scores"]["repair_success"] else 0.0 for r in corrupted_l3])
        fpr_clean = bootstrap_ci([1.0 if r["scores"]["clean_fp"] else 0.0 for r in clean])
        ev_target = bootstrap_ci([float(r["scores"]["evidence_retention"]) for r in pres_cats])

        m_summary = {
            "elapsed_sec": round(time.time() - t0, 1),
            "detection_recall_all_ci": det_all,
            "detection_recall_l3_ci": det_l3,
            "repair_success_all_ci": rep_all,
            "repair_success_l3_ci": rep_l3,
            "clean_fpr_ci": fpr_clean,
            "target_evidence_retention_ci": ev_target,
            "by_category": by_cat,
        }
        summary_all["methods"][mname] = m_summary
        print(
            f"  -> {mname:28s} | DetAll={det_all[0]:5.1f}% (L3={det_l3[0]:5.1f}%) | "
            f"RepairAll={rep_all[0]:5.1f}% (L3={rep_l3[0]:5.1f}%) | CleanFPR={fpr_clean[0]:4.1f}% | "
            f"TargetEvRet={ev_target[0]:5.1f}% | {m_summary['elapsed_sec']}s",
            flush=True,
        )

    out_json = OUT_ROOT / f"summary_metrics_{model_tag}.json"
    out_json.write_text(json.dumps(summary_all, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# Plan C v2: 150-Case Natural-Seed Synthetic Taxonomy Corruption Benchmark (`{model}`)",
        "",
        f"- Total cases: **150** (100 controlled corruptions across 5 categories, **{l3_n}/100 involving natural Level-3 nodes** + 50 genuinely clean natural DSB hard-negatives)",
        f"- Bootstrap 95% CIs: 10,000 resamples; identical empty-content retry fairness across all LLM baselines",
        "",
        "| Method | Detection Recall (All 100) | Detection Recall (L3) | Repair Success (All 100) | Repair Success (L3) | Clean FPR (50) ↓ | Target Evidence Retention ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    fmt = lambda ci: f"**{ci[0]:.1f}%** [{ci[1]:.1f}, {ci[2]:.1f}]"
    for mname, ms in summary_all["methods"].items():
        md_lines.append(
            f"| `{mname}` | {fmt(ms['detection_recall_all_ci'])} | {fmt(ms['detection_recall_l3_ci'])} | "
            f"{fmt(ms['repair_success_all_ci'])} | {fmt(ms['repair_success_l3_ci'])} | "
            f"{fmt(ms['clean_fpr_ci'])} | {fmt(ms['target_evidence_retention_ci'])} |"
        )
    md_lines.append("")
    md_lines.append("## Per-Category Repair Success Rate (%)")
    md_lines.append("")
    md_lines.append("| Method | Synonym Dup | Misplaced Subtree | Parent-Child Inv. | Single-Child Wrap | Off-Topic Drift | Clean Hard-Neg (Pass) |")
    md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for mname, ms in summary_all["methods"].items():
        bc = ms["by_category"]
        md_lines.append(
            f"| `{mname}` | {bc['synonym_cross_branch_dup']['repair_success_pct']:.1f}% | "
            f"{bc['disguised_misplaced_subtree']['repair_success_pct']:.1f}% | "
            f"{bc['parent_child_inversion']['repair_success_pct']:.1f}% | "
            f"{bc['degenerate_single_child']['repair_success_pct']:.1f}% | "
            f"{bc['off_topic_drift']['repair_success_pct']:.1f}% | "
            f"{bc['clean_hard_negative']['repair_success_pct']:.1f}% |"
        )
    (OUT_ROOT / f"SUMMARY_TABLE_{model_tag}.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[Plan C v2 DONE] Wrote {out_json}", flush=True)
    return summary_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="glm-5.3-flash,deepseek-v4.1-flash")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    load_survey_env()
    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        asyncio.run(evaluate_all(m, concurrency=args.concurrency))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
