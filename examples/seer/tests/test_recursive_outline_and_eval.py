"""Unit and integration tests for refactored recursive tree construction, iterative parent adjudication,
shared literature memory, zero-copy finalization, and direct outline quality & repair correctness metrics.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import pytest  # type: ignore
except ImportError:  # pragma: no cover
    pytest = None  # type: ignore

from seer.agents import outline_react as ora
from seer.agents.outline_restructure_mapping import build_restructured_outline_json
from seer.core.config import CONFIG, SurveyConfig
from seer.core.settings import OUTLINE_CONFIG
from seer.eval.outline_quality import (
    evaluate_outline_quality,
    evaluate_repair_correctness,
    summarize_recursive_tree_batch,
)
from seer.retrieval.paper_db import Paper, PaperDB
from seer.schemas.outline import OutlineNode, OutlinePaperRef, OutlineSubtopic


def _make_paper(pid: str, title: str, abstract: str = "Detailed experimental method and benchmark analysis.", full_text: str = "") -> Paper:
    return Paper(
        paper_id=pid,
        title=title,
        abstract=abstract,
        year="2025",
        source="arxiv",
        arxiv_id=pid.replace("arxiv:", ""),
        full_text=full_text,
    )


def test_dead_legacy_configs_removed():
    field_names = set(SurveyConfig.__dataclass_fields__.keys())
    assert "max_search_rounds" not in field_names
    assert "leaf_review_enabled" not in field_names
    assert "subsearch_enabled" not in field_names
    assert CONFIG.polish_extractive_digest is True
    assert CONFIG.global_polish_enabled is False
    assert OUTLINE_CONFIG.min_depth == 1
    assert OUTLINE_CONFIG.max_depth == 3


def test_adaptive_recursion_decisions_unlocked():
    broad_sub = OutlineSubtopic(
        title="Causal Mechanisms of Hallucination",
        rationale="Covers pretraining data bias, objective mismatch, and decoding dynamics.",
        expand=True,
        granularity="broad",
        expected_child_axes=["lifecycle stage"],
        expand_reason="Multiple distinct paradigms",
    )
    ready_sub = OutlineSubtopic(
        title="Formal Definitions and Notation",
        rationale="Self-contained mathematical formulation of factuality and faithfulness.",
        expand=False,
        granularity="section-ready",
        expand_reason="Already section-ready",
    )
    d_broad_l2 = ora._decide_recurse_subtopic(broad_sub, child_level=2, min_depth=1, max_depth=3)
    d_ready_l2 = ora._decide_recurse_subtopic(ready_sub, child_level=2, min_depth=1, max_depth=3)
    d_broad_l3 = ora._decide_recurse_subtopic(broad_sub, child_level=3, min_depth=1, max_depth=3)
    d_cap_l4 = ora._decide_recurse_subtopic(broad_sub, child_level=4, min_depth=1, max_depth=3)

    assert d_broad_l2["recurse"] is True and d_broad_l2["trigger"] == "agent_expand_broad"
    assert d_ready_l2["recurse"] is False and d_ready_l2["trigger"] == "agent_stop_expand_false"
    assert d_broad_l3["recurse"] is True and d_broad_l3["trigger"] == "agent_expand_broad"
    assert d_cap_l4["recurse"] is False and d_cap_l4["trigger"] == "max_depth_reached"


def test_restructure_mapping_preserves_h3_edits_on_keep():
    original_json = {
        "h1_sections": [
            {
                "h1": "1. Enzymatic Degradation Pathways",
                "brief": "Chapter brief",
                "paper_ids": ["arxiv:2501.00001"],
                "checklist_ids": [],
                "h2_sections": [
                    {"h2": "1.1 Biodegradation of Synthetic Polymers", "brief": "Polymer brief", "paper_ids": ["arxiv:2501.00002"], "checklist_ids": [], "h3_sections": []},
                    {"h2": "1.2 Redundant Old Subsection", "brief": "Old brief", "paper_ids": ["arxiv:2501.00003"], "checklist_ids": [], "h3_sections": []},
                ],
            }
        ]
    }
    new_md = (
        "# Microbial Enzymes\n\n"
        "## Introduction\n"
        "## Backgrounds and Foundation\n"
        "## Enzymatic Degradation Pathways\n"
        "### Oxidative Degradation of Synthetic Polymers\n"
        "### Halogenated Pollutant Hydrolysis\n"
        "## Benchmarks and Evaluation\n"
        "## Challenges and Future Directions\n"
        "## Conclusion\n"
    )
    mapping = [
        {"new_h2": "Enzymatic Degradation Pathways", "op": "keep", "from": ["Enzymatic Degradation Pathways"]},
        {"dropped": []},
    ]
    projected, payload = build_restructured_outline_json(new_md, mapping, original_json)
    h2_titles = [s["h2"] for s in projected["h1_sections"][0]["h2_sections"]]
    assert h2_titles == [
        "Oxidative Degradation of Synthetic Polymers",
        "Halogenated Pollutant Hydrolysis",
    ]
    # Matched subsection inherits original paper_ids & brief via token similarity!
    assert projected["h1_sections"][0]["h2_sections"][0]["paper_ids"] == ["arxiv:2501.00002"]
    assert not payload["warnings"]


def test_iterative_parent_adjudication_and_repair_correctness(tmp_path: Path):
    """End-to-end test of recursive tree construction + shared PaperDB + multi-round Judge_v + direct evaluation."""
    shared_db = PaperDB(enable_dense=False)
    for i in range(1, 15):
        shared_db.add(
            _make_paper(
                f"arxiv:2501.{i:05d}",
                f"Hallucination Detection and Retrieval Grounding Method {i}",
                full_text=f"Validated full text evidence for paper {i}." if i <= 6 else "",
            )
        )

    def _p_ref(i: int) -> OutlinePaperRef:
        p = shared_db.get(f"arxiv:2501.{i:05d}")
        assert p is not None
        return ora._paper_to_ref(p)

    # Build an intermediate realized parent tree with:
    # 1) Cross-branch semantic duplicate grandchildren ("Retrieval-Augmented Verification" under Detection
    #    AND "Knowledge-Grounded Retrieval Verification" under Mitigation)
    # 2) Narrow direct sibling ("Self-Refinement Decoding") that belongs under Mitigation
    g_det_1 = OutlineSubtopic(
        title="Internal State and Logit Probing",
        rationale="Probing hidden activations for truthfulness.",
        concept_key=ora._concept_key("Internal State and Logit Probing"),
        inode_id="inode_g_det_1",
        papers=[_p_ref(1), _p_ref(2), _p_ref(3), _p_ref(4)],
    )
    g_det_dup = OutlineSubtopic(
        title="Retrieval-Augmented Claim Verification",
        rationale="Verifying generated claims against retrieved external documents.",
        concept_key=ora._concept_key("Retrieval-Augmented Claim Verification"),
        inode_id="inode_g_det_dup",
        papers=[_p_ref(5), _p_ref(6), _p_ref(7), _p_ref(8)],
    )
    g_det_2 = OutlineSubtopic(
        title="Multi-Sample Consistency Entropy",
        rationale="Semantic entropy across sampled responses.",
        concept_key=ora._concept_key("Multi-Sample Consistency Entropy"),
        inode_id="inode_g_det_2",
        papers=[_p_ref(2), _p_ref(9), _p_ref(10), _p_ref(11)],
    )

    c_detection = OutlineSubtopic(
        title="Hallucination Detection Paradigms",
        rationale="Methods that detect hallucinations from model internals or outputs.",
        concept_key=ora._concept_key("Hallucination Detection Paradigms"),
        inode_id="inode_c_det",
        expand=True,
        granularity="broad",
        recursion_action="recurse",
        recursion_trigger="agent_expand_broad",
        papers=[_p_ref(1), _p_ref(2), _p_ref(3), _p_ref(4)],
        child=OutlineNode(
            topic="Hallucination Detection Paradigms",
            level=2,
            path=["Hallucination in LLMs", "Hallucination Detection Paradigms"],
            subtopics=[g_det_1, g_det_dup, g_det_2],
        ),
    )

    g_mit_owner = OutlineSubtopic(
        title="Knowledge-Grounded Retrieval Verification",
        rationale="Mitigating hallucinations via retrieval-augmented evidence verification.",
        concept_key=ora._concept_key("Knowledge-Grounded Retrieval Verification"),
        inode_id="inode_g_mit_owner",
        papers=[_p_ref(5), _p_ref(6), _p_ref(12), _p_ref(13)],
    )
    g_mit_2 = OutlineSubtopic(
        title="Activation Steering and Representation Editing",
        rationale="Intervening on attention heads at inference time.",
        concept_key=ora._concept_key("Activation Steering and Representation Editing"),
        inode_id="inode_g_mit_2",
        papers=[_p_ref(3), _p_ref(11), _p_ref(13), _p_ref(14)],
    )
    c_mitigation = OutlineSubtopic(
        title="Mitigation and Intervention Architectures",
        rationale="Training-time and inference-time mitigation strategies.",
        concept_key=ora._concept_key("Mitigation and Intervention Architectures"),
        inode_id="inode_c_mit",
        expand=True,
        granularity="broad",
        recursion_action="recurse",
        recursion_trigger="agent_expand_broad",
        papers=[_p_ref(5), _p_ref(12), _p_ref(13), _p_ref(14)],
        child=OutlineNode(
            topic="Mitigation and Intervention Architectures",
            level=2,
            path=["Hallucination in LLMs", "Mitigation and Intervention Architectures"],
            subtopics=[g_mit_owner, g_mit_2],
        ),
    )

    c_causes = OutlineSubtopic(
        title="Causal Roots Across Model Lifecycle",
        rationale="Data contamination, pretraining exposure bias, and alignment tax.",
        concept_key=ora._concept_key("Causal Roots Across Model Lifecycle"),
        inode_id="inode_c_causes",
        expand=False,
        granularity="section-ready",
        recursion_action="stop",
        recursion_trigger="agent_stop_expand_false",
        papers=[_p_ref(4), _p_ref(8), _p_ref(9), _p_ref(10)],
    )

    c_narrow_sibling = OutlineSubtopic(
        title="Post-Generation Self-Refinement Loops",
        rationale="Iterative critic-guided post-generation correction.",
        concept_key=ora._concept_key("Post-Generation Self-Refinement Loops"),
        inode_id="inode_c_narrow",
        expand=False,
        granularity="section-ready",
        recursion_action="stop",
        recursion_trigger="agent_stop_expand_false",
        papers=[_p_ref(7), _p_ref(11), _p_ref(12), _p_ref(14)],
    )

    c_formal = OutlineSubtopic(
        title="Taxonomic Foundations and Formal Definitions",
        rationale="Factuality versus faithfulness definitions.",
        concept_key=ora._concept_key("Taxonomic Foundations and Formal Definitions"),
        inode_id="inode_c_formal",
        expand=False,
        granularity="section-ready",
        recursion_action="stop",
        recursion_trigger="agent_stop_expand_false",
        papers=[_p_ref(1), _p_ref(4), _p_ref(10), _p_ref(13)],
    )

    root = OutlineNode(
        topic="Hallucination in LLMs",
        level=1,
        path=["Hallucination in LLMs"],
        subtopics=[c_formal, c_causes, c_detection, c_mitigation, c_narrow_sibling],
    )

    # Mock 2-round Judge_v response: Round 1 merges cross-branch retrieval duplicate & demotes narrow sibling;
    # Round 2 inspects repaired tree and confirms verdict="clean"!
    judge_responses = [
        {
            "verdict": "apply_edits",
            "diagnosis": "Cross-branch overlap on retrieval verification and narrow sibling self-refinement belongs under Mitigation.",
            "operations": [
                {
                    "op": "merge_duplicate",
                    "source_inode": "inode_g_det_dup",
                    "target_inode": "inode_g_mit_owner",
                    "new_title": "Retrieval-Augmented Grounding and Claim Verification",
                    "reason": "Both branches cover external retrieval verification; unify under Mitigation.",
                },
                {
                    "op": "demote_sibling",
                    "source_inode": "inode_c_narrow",
                    "target_inode": "inode_c_mit",
                    "reason": "Post-generation self-refinement is a specific mitigation paradigm.",
                },
            ],
        },
        {
            "verdict": "clean",
            "diagnosis": "All sibling and cross-branch scopes are now disjoint and abstraction-consistent.",
            "operations": [],
        },
    ]
    call_counter = {"n": 0}

    async def _fake_judge(parent, **kwargs):
        idx = min(call_counter["n"], len(judge_responses) - 1)
        call_counter["n"] += 1
        return judge_responses[idx]

    with patch.object(ora, "_llm_adjudicate_subtree_round", side_effect=_fake_judge):
        asyncio.run(ora.resolve_sibling_conflicts(root, max_depth=3))

    root.tree_stats = root.compute_tree_stats()
    tree_file = tmp_path / "outline_tree.json"
    tree_file.write_text(json.dumps(root.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    shared_db.dump_jsonl(tmp_path / "papers.jsonl")

    # Verify detailed tree statistics
    stats = root.tree_stats
    assert stats["has_uneven_branch_depth"] is True
    assert stats["adaptive_decision_rate"] == 1.0
    assert stats["tree_triggered_backtracking"] is True
    assert stats["mean_adjudication_iterations"] == 2.0
    assert stats["structural_edits_by_op"] == {"merge_duplicate": 1, "demote_sibling": 1}

    # Verify direct outline quality & repair correctness evaluator
    repair = evaluate_repair_correctness(tree_file, papers=[p.to_dict() for p in shared_db.all()])
    assert repair["total_edits_audited"] == 2
    assert repair["per_edit_structural_precision"] == 1.0
    assert repair["subtree_preservation_rate"] == 1.0
    assert repair["evidence_provenance_retention_rate"] == 1.0
    assert repair["tree_invariants_satisfied"] is True
    assert repair["post_adjudication_violations"] < repair["pre_adjudication_violations"]
    assert repair["quality_score_after"] > repair["quality_score_before"]

    batch = summarize_recursive_tree_batch([tree_file])
    assert batch["n_runs"] == 1
    assert batch["mean_adjudication_iterations"] == 2.0
    assert batch["mean_outline_quality_gain"] > 0

    # Verify direct outline quality evaluation also supports projected outline.json and markdown outlines
    survey_json = root.to_survey_outline_json()
    q_json = evaluate_outline_quality(survey_json)
    assert q_json["leaf_nodes"] >= 5
    q_md = evaluate_outline_quality(root.to_markdown())
    assert q_md["leaf_nodes"] >= 5


def test_depth3_lca_judge_visibility_and_transactional_invariants():
    """Verify Judge_v sees and repairs depth-3 great-grandchildren across branches and collapses unary containers."""
    p1 = OutlinePaperRef(paper_id="arxiv:2502.00001", title="Speculative Decoding Paper 1", browsed=True)
    p2 = OutlinePaperRef(paper_id="arxiv:2502.00002", title="Speculative Decoding Paper 2", browsed=True)
    p3 = OutlinePaperRef(paper_id="arxiv:2502.00003", title="KV Cache Quantization Paper", browsed=True)
    p4 = OutlinePaperRef(paper_id="arxiv:2502.00004", title="FlashAttention Kernel Paper", browsed=True)

    # Depth-3 nodes under Branch A -> Decoding Acceleration (only 2 children so merging 1 triggers unary collapse!)
    d3_spec_a = OutlineSubtopic(
        title="Draft-Verify Speculative Decoding",
        rationale="Using a small draft model to propose tokens verified in parallel.",
        concept_key=ora._concept_key("Draft-Verify Speculative Decoding"),
        inode_id="inode_d3_spec_a",
        papers=[p1, p2],
    )
    d3_medusa_a = OutlineSubtopic(
        title="Multi-Head Parallel Token Prediction",
        rationale="Auxiliary decoding heads on top of the backbone.",
        concept_key=ora._concept_key("Multi-Head Parallel Token Prediction"),
        inode_id="inode_d3_medusa_a",
        papers=[p2, p4],
    )
    d2_decoding_a = OutlineSubtopic(
        title="Autoregressive Decoding Acceleration",
        rationale="Reducing sequential decoding steps.",
        concept_key=ora._concept_key("Autoregressive Decoding Acceleration"),
        inode_id="inode_d2_dec_a",
        expand=True,
        granularity="broad",
        papers=[p1],
        child=OutlineNode(
            topic="Autoregressive Decoding Acceleration",
            level=3,
            path=["LLM Acceleration", "Algorithmic Methods", "Autoregressive Decoding Acceleration"],
            subtopics=[d3_spec_a, d3_medusa_a],
        ),
    )
    d2_quant_a = OutlineSubtopic(
        title="Weight and Activation Quantization",
        rationale="Low-bit numerical formats.",
        concept_key=ora._concept_key("Weight and Activation Quantization"),
        inode_id="inode_d2_quant_a",
        papers=[p3],
    )
    c_alg = OutlineSubtopic(
        title="Algorithmic Acceleration",
        rationale="Model and decoding level methods.",
        concept_key=ora._concept_key("Algorithmic Acceleration"),
        inode_id="inode_c_alg",
        expand=True,
        granularity="broad",
        papers=[p1, p3],
        child=OutlineNode(
            topic="Algorithmic Acceleration",
            level=2,
            path=["LLM Acceleration", "Algorithmic Acceleration"],
            subtopics=[d2_decoding_a, d2_quant_a],
        ),
    )

    # Branch B has a cross-branch depth-3 duplicate of Speculative Decoding
    d3_spec_b = OutlineSubtopic(
        title="Speculative Draft-and-Verify Serving",
        rationale="Serving runtime scheduling for speculative draft verification.",
        concept_key=ora._concept_key("Speculative Draft-and-Verify Serving"),
        inode_id="inode_d3_spec_b",
        papers=[p1, p4],
    )
    d3_paged_b = OutlineSubtopic(
        title="Paged KV-Cache Memory Management",
        rationale="Non-contiguous KV block allocation.",
        concept_key=ora._concept_key("Paged KV-Cache Memory Management"),
        inode_id="inode_d3_paged_b",
        papers=[p3, p4],
    )
    d3_batch_b = OutlineSubtopic(
        title="Continuous Iteration-Level Batching",
        rationale="Dynamic request scheduling.",
        concept_key=ora._concept_key("Continuous Iteration-Level Batching"),
        inode_id="inode_d3_batch_b",
        papers=[p4],
    )
    d2_runtime_b = OutlineSubtopic(
        title="Serving Runtime Scheduling",
        rationale="Inference engine optimizations.",
        concept_key=ora._concept_key("Serving Runtime Scheduling"),
        inode_id="inode_d2_rt_b",
        expand=True,
        granularity="broad",
        papers=[p4],
        child=OutlineNode(
            topic="Serving Runtime Scheduling",
            level=3,
            path=["LLM Acceleration", "Systems Engineering", "Serving Runtime Scheduling"],
            subtopics=[d3_spec_b, d3_paged_b, d3_batch_b],
        ),
    )
    d2_kernel_b = OutlineSubtopic(
        title="IO-Aware Attention Kernels",
        rationale="Tiled SRAM attention kernels.",
        concept_key=ora._concept_key("IO-Aware Attention Kernels"),
        inode_id="inode_d2_ker_b",
        papers=[p4],
    )
    c_sys = OutlineSubtopic(
        title="Systems and Hardware Engineering",
        rationale="Runtime and kernel optimizations.",
        concept_key=ora._concept_key("Systems and Hardware Engineering"),
        inode_id="inode_c_sys",
        expand=True,
        granularity="broad",
        papers=[p4],
        child=OutlineNode(
            topic="Systems and Hardware Engineering",
            level=2,
            path=["LLM Acceleration", "Systems and Hardware Engineering"],
            subtopics=[d2_runtime_b, d2_kernel_b],
        ),
    )
    c_hw = OutlineSubtopic(
        title="Hardware Co-Design",
        rationale="Custom accelerators.",
        concept_key=ora._concept_key("Hardware Co-Design"),
        inode_id="inode_c_hw",
        papers=[p3, p4],
    )

    root = OutlineNode(
        topic="LLM Acceleration",
        level=1,
        path=["LLM Acceleration"],
        subtopics=[c_alg, c_sys, c_hw],
    )

    # 1. Verify Judge_v formatting & hints expose depth-3 [C1.1.1] and [C2.1.1] nodes
    view = ora._format_subtree_for_judge(root)
    assert "[C1.1.1]" in view and "inode_d3_spec_a" in view
    assert "[C2.1.1]" in view and "inode_d3_spec_b" in view
    hints = ora._scan_structural_conflict_hints(root)
    assert any("inode_d3_spec_a" in h and "inode_d3_spec_b" in h for h in hints)

    # 2. Merge depth-3 duplicate inode_d3_spec_b into inode_d3_spec_a and verify unary collapse & invariants
    async def _fake_d3_judge(parent, **kwargs):
        if kwargs.get("round_idx", 1) == 1:
            return {
                "verdict": "apply_edits",
                "diagnosis": "Depth-3 speculative decoding duplicated across Algorithmic and Systems branches.",
                "operations": [
                    {
                        "op": "merge_duplicate",
                        "source_inode": "inode_d3_spec_a",
                        "target_inode": "inode_d3_spec_b",
                        "reason": "Consolidate speculative decoding under Serving Runtime Scheduling.",
                    }
                ],
            }
        return {"verdict": "clean", "diagnosis": "clean", "operations": []}

    with patch.object(ora, "_llm_adjudicate_subtree_round", side_effect=_fake_d3_judge):
        asyncio.run(ora.resolve_sibling_conflicts(root, max_depth=3))

    repair = evaluate_repair_correctness(root)
    assert repair["tree_invariants_satisfied"] is True
    assert repair["post_quality"]["degenerate_container_count"] == 0
    assert repair["evidence_provenance_retention_rate"] == 1.0
    assert repair["per_edit_structural_precision"] == 1.0


def test_static_outline_tools_preserve_prefix_cache():
    t1 = ora._outline_tools_for_round(
        round_idx=1, max_rounds=8, pending_critique=False, has_critiqued_latest_draft=False, has_latest_draft=False
    )
    t2 = ora._outline_tools_for_round(
        round_idx=2, max_rounds=8, pending_critique=True, has_critiqued_latest_draft=False, has_latest_draft=True
    )
    t7 = ora._outline_tools_for_round(
        round_idx=7, max_rounds=8, pending_critique=False, has_critiqued_latest_draft=True, has_latest_draft=True
    )
    assert t1 == t2 == t7 == ora.OUTLINE_TOOL_DEFINITIONS
    c2 = ora._outline_tool_choice_for_round(
        round_idx=2, max_rounds=8, pending_critique=True, has_critiqued_latest_draft=False, has_latest_draft=True
    )
    c7 = ora._outline_tool_choice_for_round(
        round_idx=7, max_rounds=8, pending_critique=False, has_critiqued_latest_draft=True, has_latest_draft=True
    )
    assert c2 == {"type": "function", "function": {"name": "self_critique"}}
    assert c7 == {"type": "function", "function": {"name": "finalize_outline"}}


class RecursiveOutlineAndEvalTestCase(unittest.TestCase):
    def test_all(self):
        import tempfile

        test_dead_legacy_configs_removed()
        test_adaptive_recursion_decisions_unlocked()
        test_restructure_mapping_preserves_h3_edits_on_keep()
        with tempfile.TemporaryDirectory() as td:
            test_iterative_parent_adjudication_and_repair_correctness(Path(td))


if __name__ == "__main__":
    unittest.main()
