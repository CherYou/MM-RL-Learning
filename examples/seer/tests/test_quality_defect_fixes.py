"""Regression tests for the three SEER full-survey quality & rubric fixes:

1. Canonical outline numbering & deterministic ``§X.Y`` / ``Section X.Y`` cross-reference
   remapping after prepending common sections (eliminating the +2 section shift).
2. Fixing ``_deterministic_python_fallback_code`` syntax error and eliminating leaked
   ``_(... placeholder — python render failed: ...)_`` strings (plus orphaned lead-ins).
3. Narrow-corpus leaf evidence-density stop guard (``agent_stop_sparse_evidence``)
   preventing over-fragmentation on sparse branches while preserving broad-corpus trees.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from seer.agents import outline_react as ora
from seer.pipeline.artifacts import (
    add_common_survey_sections_with_mapping,
    renumber_outline,
    set_common_section_injection_override,
)
from seer.pipeline.drafting import (
    _assemble,
    _load_successful_leaf_trace,
    _repair_leaf_cross_references,
    _section_trace_path,
)
from seer.pipeline.postprocess import (
    build_valid_section_numbers,
    find_broken_section_cross_references,
    find_survey_artifacts,
    remap_section_cross_references,
    sanitize_survey_markdown,
)
from seer.retrieval.paper_db import Paper, PaperDB
from seer.schemas.outline import (
    Outline,
    OutlineH1,
    OutlineH2,
    OutlineLeaf,
    OutlineSubtopic,
    format_outline_context,
)
from seer.tools import multimodal as mm


def _sample_core_outline() -> Outline:
    return Outline(
        h1_sections=[
            OutlineH1(
                h1="1. Bacteriocin Diversity and Classification",
                h2_sections=[
                    OutlineH2(h2="1.1 Lanthionine Rings", brief="Lanthipeptides", paper_ids=["p1"]),
                    OutlineH2(h2="1.2 Pediocin-like Class IIa", brief="Class IIa", paper_ids=["p2"]),
                    OutlineH2(h2="1.3 Leaderless Bacteriocins", brief="Leaderless", paper_ids=["p3"]),
                ],
            ),
            OutlineH1(
                h1="2. Biosynthesis, Immunity, and Regulatory Control",
                h2_sections=[
                    OutlineH2(h2="2.1 Precursor Processing", brief="Precursors", paper_ids=["p1"]),
                    OutlineH2(h2="2.2 Maturation Chemistry", brief="Maturation", paper_ids=["p2"]),
                ],
            ),
        ]
    )


def _sample_db(n: int = 6) -> PaperDB:
    db = PaperDB(enable_dense=False)
    for i in range(1, n + 1):
        db.add(
            Paper(
                paper_id=f"p{i}",
                title=f"Lactic Acid Bacteria Bacteriocin Study {i}",
                abstract="Detailed experimental study on LAB bacteriocins and antimicrobial peptides.",
                year="2025",
            )
        )
    return db


# ---------------------------------------------------------------------------
# 1. Canonical renumbering & cross-reference +2 shift fix
# ---------------------------------------------------------------------------


def test_common_section_injection_renumbers_outline_and_context():
    db = _sample_db()
    core = _sample_core_outline()
    set_common_section_injection_override(True)
    try:
        enriched, added_paths, path_map, h1_shift_map = (
            add_common_survey_sections_with_mapping(core, db)
        )
    finally:
        set_common_section_injection_override(None)

    h1_titles = [h1.h1 for h1 in enriched.h1_sections]
    assert h1_titles[0] == "1. Introduction"
    assert h1_titles[1] == "2. Foundations and Scope"
    assert h1_titles[2] == "3. Bacteriocin Diversity and Classification"
    assert h1_titles[3] == "4. Biosynthesis, Immunity, and Regulatory Control"
    assert h1_titles[-1] == "7. Conclusion"
    assert h1_shift_map == {1: 3, 2: 4}
    assert (
        path_map["1. Bacteriocin Diversity and Classification > 1.1 Lanthionine Rings"]
        == "3. Bacteriocin Diversity and Classification > 3.1 Lanthionine Rings"
    )
    assert any("1. Introduction" in p for p in added_paths)
    assert any("2. Foundations and Scope" in p for p in added_paths)

    # format_outline_context must show exact final section numbers matching _assemble
    target_leaf = next(l for l in enriched.leaves() if "Lanthionine Rings" in l.h2)
    ctx = format_outline_context(enriched, target_leaf)
    assert "## 1. Introduction" in ctx
    assert "### 1.1 Introduction" not in ctx  # mirror H2 suppressed just like _assemble
    assert "## 3. Bacteriocin Diversity and Classification" in ctx
    assert "### 3.1 Lanthionine Rings <- current" in ctx
    assert "## 4. Biosynthesis, Immunity, and Regulatory Control" in ctx
    assert "### 4.2 Maturation Chemistry" in ctx


def test_deterministic_cross_reference_remapper_fixes_offset_and_protects_code_urls():
    db = _sample_db()
    core = _sample_core_outline()
    set_common_section_injection_override(True)
    try:
        enriched, _, _, h1_shift_map = add_common_survey_sections_with_mapping(core, db)
    finally:
        set_common_section_injection_override(None)

    valid = build_valid_section_numbers(enriched)
    assert "1.1" not in valid  # mirror H2 Introduction has no 1.1
    assert "2.1" in valid  # Foundations has 2.1
    assert "2.2" not in valid
    assert {"3.1", "3.2", "3.3", "4.1", "4.2"}.issubset(valid)

    raw_prose = (
        "Chemistry sorting covers lanthionine rings (§1.1), unmodified peptides (§1.2–1.3), "
        "and maturation chemistry (Section 2.2), while background sits in §2.1. "
        "Version v1.2, ratio 1.5x, citation [[1]](https://example.org/sec1.1), "
        "and inline code `§1.1` must stay untouched. 中文见第1.2节与第2.2节。"
    )
    fixed, count = remap_section_cross_references(
        raw_prose,
        valid_sections=valid,
        h1_shift_map=h1_shift_map,
        only_if_invalid=True,
    )
    assert count == 6
    assert "(§3.1)" in fixed
    assert "(§3.2–3.3)" in fixed
    assert "(Section 4.2)" in fixed
    assert "in §2.1." in fixed  # valid 2.1 untouched when only_if_invalid=True
    assert "v1.2" in fixed
    assert "1.5x" in fixed
    assert "https://example.org/sec1.1" in fixed
    assert "`§1.1`" in fixed
    assert "第3.2节与第4.2节" in fixed

    # Verify assembly + artifact checker reports 0 broken cross-references after repair
    leaf_contents = {f"{l.h1}||{l.h2}||{l.h3}": raw_prose for l in enriched.leaves()}
    repaired_n = _repair_leaf_cross_references(
        enriched, leaf_contents, h1_shift_map=h1_shift_map
    )
    assert repaired_n > 0
    assembled = _assemble("LAB", enriched, leaf_contents)
    assert find_broken_section_cross_references(assembled) == []
    assert not any("broken section cross-references" in w for w in find_survey_artifacts(assembled))


def test_trace_resume_supports_legacy_unshifted_leaf_paths(tmp_path: Path):
    db = _sample_db()
    old_leaf = OutlineLeaf(
        h1="1. Bacteriocin Diversity and Classification",
        h2="1.1 Lanthionine Rings",
        brief="Lanthipeptides",
        paper_ids=["p1", "p2"],
    )
    new_leaf = OutlineLeaf(
        h1="3. Bacteriocin Diversity and Classification",
        h2="3.1 Lanthionine Rings",
        brief="Lanthipeptides",
        paper_ids=["p1", "p2"],
    )
    old_trace = _section_trace_path(tmp_path, 1, old_leaf)
    assert old_trace is not None
    old_trace.parent.mkdir(parents=True, exist_ok=True)
    old_trace.write_text(
        json.dumps(
            {
                "kind": "draft_leaf_agent_trace",
                "model": "deepseek-v4.1-flash",
                "status": "ok",
                "stop_reason": "finalize_section",
                "task_context_enabled": True,
                "deepseek_thinking": "default",
                "leaf": {
                    "path": old_leaf.path,
                    "brief": old_leaf.brief,
                    "initial_paper_ids": ["p1", "p2"],
                },
                "selected_paper_ids": ["p1"],
                "local_ref_map": {"p1": 1},
                "final": "Lanthipeptides [L1] link to §1.2.",
            }
        ),
        encoding="utf-8",
    )
    new_trace = _section_trace_path(tmp_path, 3, new_leaf)
    resumed = _load_successful_leaf_trace(
        new_trace, leaf=new_leaf, db=db, model="deepseek-v4.1-flash"
    )
    assert resumed is not None
    assert resumed.paper_ids == ["p1"]


# ---------------------------------------------------------------------------
# 2. Failed figure placeholders & python deterministic fallback fix
# ---------------------------------------------------------------------------


def test_deterministic_python_fallback_code_is_valid_syntax_and_renders(tmp_path: Path):
    code = mm._deterministic_python_fallback_code(
        "flowchart",
        "Pipeline placement of continued domain pretraining: pretraining → midtraining → domain CPT → SFT",
    )
    # Previously crashed with SyntaxError due to unescaped '\n' inside f-string
    ast.parse(code)
    assert mm._validate_python_code(code) == ""

    fragment, extra = asyncio.run(
        mm._render_python_figure(
            code,
            leaf_path="3. Adaptation > 3.1 CPT",
            mm_type="flowchart",
            description="Pipeline placement of CPT",
            out_dir=tmp_path,
            timeout=30.0,
        )
    )
    assert not extra.get("fallback"), f"Deterministic fallback render failed: {extra}"
    assert fragment.strip().startswith("![Pipeline placement of CPT](")
    assert (tmp_path / Path(extra["image_path"]).name).is_file()


def test_failed_and_capped_mm_markers_never_leak_placeholders_and_strip_orphan_leadin():
    body = (
        "Continued domain pretraining shifts token distributions before task tuning [1].\n\n"
        "The figure below places CPT within this pipeline and marks where forgetting risk enters.\n\n"
        '<mm_content type="flowchart" backend="python" description="CPT pipeline" />\n\n'
        "Subsequent fine-tuning recovers instruction following [2].\n\n"
        '<mm_content type="diagram" backend="python" description="Second diagram over cap" />\n'
    )
    leaf = OutlineLeaf(h1="3. Adaptation", h2="3.1 CPT", brief="CPT brief")
    db = _sample_db(2)

    async def _fail_backend(*args, **kwargs):
        return (
            mm._placeholder("python render failed", "flowchart", "CPT pipeline"),
            {"fallback": "python render failed", "runtime_error": "boom"},
        )

    async def _fake_route(*args, **kwargs):
        return "python", "test"

    async def _fake_summary(*args, **kwargs):
        return "summary"

    with (
        patch.object(mm, "_render_marker_with_backend", side_effect=_fail_backend),
        patch.object(mm, "route_marker", side_effect=_fake_route),
        patch.object(mm, "_summarize_leaf_content", side_effect=_fake_summary),
    ):
        expanded, recs = asyncio.run(
            mm.expand_mm_markers(
                body,
                leaf=leaf,
                db=db,
                client=object(),
                model="test-model",
                semaphore=asyncio.Semaphore(2),
                max_per_section=1,
                image_out_dir=None,
            )
        )

    assert "placeholder" not in expanded.lower()
    assert "python render failed" not in expanded.lower()
    assert "The figure below places CPT" not in expanded
    assert "Continued domain pretraining shifts token distributions" in expanded
    assert "Subsequent fine-tuning recovers instruction following" in expanded
    assert len(recs) == 2
    assert recs[0]["rendered"] is False and recs[0].get("fallback") == "python render failed"
    assert recs[1]["rendered"] is False and recs[1].get("skip_reason") == "per-section cap"

    # Legacy placeholder sanitation + artifact detection (including nested parentheses like "(PICO)")
    legacy = (
        "Substantive prose [1].\n\n"
        "_(flowchart placeholder — python render failed: Pre-retrieval pipeline (PICO) → MeSH/UMLS)_\n\n"
        "Next paragraph [2].\n"
    )
    assert any("failed figure placeholder" in w for w in find_survey_artifacts(legacy))
    cleaned = sanitize_survey_markdown(legacy)
    assert "placeholder" not in cleaned
    assert find_survey_artifacts(cleaned) == []


# ---------------------------------------------------------------------------
# 3. Narrow-corpus leaf evidence-density stop guard
# ---------------------------------------------------------------------------


def test_evidence_density_stop_guard_blocks_sparse_and_allows_dense():
    # Build a 25-paper corpus: 14 papers on Gaussian splatting compression/pruning,
    # only 2 papers on relightable BRDF inverse rendering, plus 9 unrelated distractor papers.
    db = PaperDB(enable_dense=False)
    for i in range(1, 15):
        db.add(
            Paper(
                paper_id=f"gs_comp_{i}",
                title=f"Gaussian Splatting Primitive Pruning and Quantization Compression {i}",
                abstract="Rate-distortion compression of 3D Gaussian splatting via primitive pruning and entropy quantization.",
                year="2025",
            )
        )
    for i in range(1, 3):
        db.add(
            Paper(
                paper_id=f"gs_relight_{i}",
                title=f"Relightable Gaussian Splatting Inverse Rendering BRDF {i}",
                abstract="Material BRDF decomposition for relightable 3D Gaussian splatting inverse rendering.",
                year="2025",
            )
        )
    for i in range(1, 10):
        db.add(
            Paper(
                paper_id=f"other_{i}",
                title=f"Unrelated Clinical Nutrition Trial {i}",
                abstract="Dietary carbohydrate metabolism and randomized clinical outcomes.",
                year="2025",
            )
        )

    dense_sub = OutlineSubtopic(
        title="Primitive Pruning and Quantization Compression",
        rationale="Compressing 3D Gaussian splatting storage with pruning and entropy coding.",
        expand=True,
        granularity="broad",
        expected_child_axes=["pruning", "quantization"],
    )
    sparse_sub = OutlineSubtopic(
        title="Relightable Inverse Rendering and BRDF Material Decomposition",
        rationale="Estimating surface albedo, roughness, and illumination.",
        expand=True,
        granularity="broad",
        expected_child_axes=["materials", "lighting"],
    )

    dense_cnt = ora._count_subtopic_evidence_papers(
        dense_sub, db, root_topic="3D Gaussian Splatting"
    )
    sparse_cnt = ora._count_subtopic_evidence_papers(
        sparse_sub, db, root_topic="3D Gaussian Splatting"
    )
    assert dense_cnt is not None and dense_cnt >= 14
    assert sparse_cnt is not None and sparse_cnt == 2

    req_l2 = ora._required_evidence_to_expand(2)
    req_l3 = ora._required_evidence_to_expand(3)
    assert req_l2 == 10
    assert req_l3 == 16

    dec_dense_l2 = ora._decide_recurse_subtopic(
        dense_sub,
        child_level=2,
        min_depth=1,
        max_depth=3,
        evidence_count=dense_cnt,
        min_evidence_papers=req_l2,
    )
    assert dec_dense_l2["recurse"] is True
    assert dec_dense_l2["trigger"] == "agent_expand_broad"

    # At L2->L3 (threshold 16), 14 papers is below the stricter deep-expansion threshold
    dec_dense_l3 = ora._decide_recurse_subtopic(
        dense_sub,
        child_level=3,
        min_depth=1,
        max_depth=3,
        evidence_count=dense_cnt,
        min_evidence_papers=req_l3,
    )
    assert dec_dense_l3["recurse"] is False
    assert dec_dense_l3["trigger"] == "agent_stop_sparse_evidence"

    dec_sparse_l2 = ora._decide_recurse_subtopic(
        sparse_sub,
        child_level=2,
        min_depth=1,
        max_depth=3,
        evidence_count=sparse_cnt,
        min_evidence_papers=req_l2,
    )
    assert dec_sparse_l2["recurse"] is False
    assert dec_sparse_l2["trigger"] == "agent_stop_sparse_evidence"

    # Verify compute_tree_stats treats agent_stop_sparse_evidence as an adaptive decision
    from seer.schemas.outline import OutlineNode

    sparse_sub.recursion_action = dec_sparse_l2["action"]
    sparse_sub.recursion_trigger = dec_sparse_l2["trigger"]
    root = OutlineNode(topic="3D Gaussian Splatting", level=1, subtopics=[sparse_sub])
    stats = root.compute_tree_stats()
    assert stats["recursion_triggers"]["agent_stop_sparse_evidence"] == 1
    assert stats["adaptive_decision_rate"] == 1.0
