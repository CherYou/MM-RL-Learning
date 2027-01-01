"""`run_draft_leaf_agents` must not lose a whole topic to one failed leaf.

Regression cover for the main-table runs where #05, #12 and #13 each aborted
with `failed_rc_1` after a single leaf failed -- #12 lost 115 completed
sections (1/116 failed) to one stream-idle timeout.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from seer.agents.draft_leaf import DraftLeafAgentResult, DraftLeafValidationError
from seer.pipeline import drafting
from seer.retrieval.paper_db import PaperDB
from seer.schemas.outline import OutlineLeaf


def _leaves() -> list[OutlineLeaf]:
    return [
        OutlineLeaf(h1="S1", h2=f"1.{i} Sub {i}", brief=f"brief {i}")
        for i in range(1, 4)
    ]


async def _noop_on_leaf_done(**_kwargs) -> None:
    return None


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    failing_titles: set[str],
    error_factory=lambda leaf: DraftLeafValidationError(
        f"Draft leaf {leaf.path!r} has no valid citation-grounded body"
    ),
) -> tuple[dict[str, str], dict[str, object], Path]:
    """Drive run_draft_leaf_agents with a stubbed per-leaf writer."""
    leaves = _leaves()
    # Only the failure-handling branch is under test: keep the outline and the
    # trace loader out of it.
    monkeypatch.setattr(drafting, "_apply_leaf_paper_ids", lambda *a, **k: None)
    monkeypatch.setattr(drafting, "_load_successful_leaf_trace", lambda *a, **k: None)

    async def _fake_agent(*, leaf: OutlineLeaf, **_kwargs) -> DraftLeafAgentResult:
        if leaf.h2 in failing_titles:
            raise error_factory(leaf)
        return DraftLeafAgentResult(
            leaf=leaf,
            body=f"Body for {leaf.h2} with a citation [L1].",
            paper_ids=[],
        )

    monkeypatch.setattr(drafting, "run_draft_leaf_agent", _fake_agent)

    leaf_contents: dict[str, str] = {}
    agent_results: dict[str, object] = {}
    asyncio.run(
        drafting.run_draft_leaf_agents(
            question="Q",
            outline=None,
            db=PaperDB(enable_dense=False),
            leaves=leaves,
            client=object(),
            model="test-model",
            checklist=None,
            primary_host=None,
            run_dir=tmp_path,
            leaf_contents=leaf_contents,
            agent_results=agent_results,
            on_leaf_done=_noop_on_leaf_done,
        )
    )
    return leaf_contents, agent_results, tmp_path / "draft-leaf-failures.json"


def test_one_failed_leaf_keeps_the_other_sections(monkeypatch, tmp_path):
    leaf_contents, _agent_results, failures_path = _run(
        monkeypatch, tmp_path, failing_titles={"1.2 Sub 2"}
    )

    # The two healthy sections survive; the failed one is absent rather than
    # being filled with placeholder prose.
    assert len(leaf_contents) == 2
    bodies = " ".join(leaf_contents.values())
    assert "1.1 Sub 1" in bodies and "1.3 Sub 3" in bodies
    assert "1.2 Sub 2" not in bodies

    assert failures_path.is_file()
    payload = json.loads(failures_path.read_text(encoding="utf-8"))
    assert payload["failed_leaf_count"] == 1
    assert payload["total_leaves"] == 3
    assert payload["failed_leaves"][0]["error_type"] == "DraftLeafValidationError"
    assert "1.2 Sub 2" in payload["failed_leaves"][0]["leaf_path"]


def test_every_leaf_failing_still_raises(monkeypatch, tmp_path):
    with pytest.raises(DraftLeafValidationError):
        _run(
            monkeypatch,
            tmp_path,
            failing_titles={"1.1 Sub 1", "1.2 Sub 2", "1.3 Sub 3"},
        )


def test_abort_flag_restores_strict_behaviour(monkeypatch, tmp_path):
    monkeypatch.setattr(drafting, "DRAFT_ABORT_ON_LEAF_FAILURE", True)
    with pytest.raises(DraftLeafValidationError):
        _run(monkeypatch, tmp_path, failing_titles={"1.2 Sub 2"})


def test_transport_error_on_one_leaf_is_tolerated(monkeypatch, tmp_path):
    """#12's actual failure: a stream-idle timeout, not a validation reject."""
    leaf_contents, _agent_results, failures_path = _run(
        monkeypatch,
        tmp_path,
        failing_titles={"1.3 Sub 3"},
        error_factory=lambda leaf: RuntimeError(
            "LLM request failed after 12 attempts: stream timed out: no chunk for 120s (idle)"
        ),
    )
    assert len(leaf_contents) == 2
    payload = json.loads(failures_path.read_text(encoding="utf-8"))
    assert payload["failed_leaves"][0]["error_type"] == "RuntimeError"


def test_cancellation_is_not_swallowed(monkeypatch, tmp_path):
    """SIGTERM/Ctrl-C must still stop the run promptly."""
    with pytest.raises(asyncio.CancelledError):
        _run(
            monkeypatch,
            tmp_path,
            failing_titles={"1.2 Sub 2"},
            error_factory=lambda leaf: asyncio.CancelledError(),
        )


def test_load_survey_env_preserves_caller_model_override(monkeypatch, tmp_path):
    """Caller env overrides (e.g., WRITER_MODEL=glm-5.3-flash) must not be clobbered by .env."""
    from seer.core import env as seer_env

    env_file = tmp_path / ".env"
    env_file.write_text(
        "WRITER_MODEL=deepseek-v4.1-flash\nUNSET_TEST_VAR=from_dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SURVEY_ENV_FILE", str(env_file))
    monkeypatch.setenv("WRITER_MODEL", "glm-5.3-flash")
    monkeypatch.delenv("UNSET_TEST_VAR", raising=False)
    monkeypatch.delenv("SURVEY_ENV_OVERRIDE", raising=False)

    loaded = seer_env.load_survey_env()
    assert loaded == env_file.resolve()
    assert seer_env.os.getenv("WRITER_MODEL") == "glm-5.3-flash"
    assert seer_env.os.getenv("UNSET_TEST_VAR") == "from_dotenv"


def test_conclusion_and_soft_fallback_preserve_valid_id_drafts():
    """Conclusion synthesis prose must not be dropped, and soft-fallback must still block fabricated IDs."""
    from seer.agents.draft_leaf import _is_abnormal_body, _validate_local_submission_body
    from seer.retrieval.paper_db import Paper

    concl_leaf = OutlineLeaf(h1="Conclusion", h2="Conclusion", brief="Closing synthesis")
    concl_body = (
        "The directed-evolution and machine-learning chapters show gains that are large "
        "but unevenly distributed across industrial hosts, while enzyme stability improves by 40% "
        "under immobilized workflows. Together, these themes define the closing synthesis of this survey "
        "and establish a realistic roadmap for field-ready deployment over the coming decade."
    )
    assert _is_abnormal_body(concl_body, leaf=concl_leaf) == ""

    db = PaperDB(enable_dense=False)
    db.add(Paper(paper_id="p1", title="Real Paper", abstract="Substantive abstract text about enzyme kinetics and turnover rates."))
    intro_leaf = OutlineLeaf(h1="Introduction", h2="Introduction", brief="Survey overview")
    soft_body = (
        "Enzymatic bioremediation bridges discovery and catalysis [p1]. "
        "Across recent industrial benchmarks, turnover improved by 35% in field pilots without an adjacent citation here. "
        "This survey organizes the landscape into five complementary layers spanning reservoirs, catalysis, engineering, immobilization, and whole-cell deployment."
    )
    # Hard gate rejects fabricated IDs even when relax_soft_gates=True.
    bad_body = soft_body + " Fake claim [arxiv:9999.99999]."
    _, _, bad_err = _validate_local_submission_body(
        bad_body, db=db, leaf=intro_leaf, candidate_ids=["p1"], relax_soft_gates=True
    )
    assert "Invalid citation token" in bad_err

    # Valid-ID draft survives relax_soft_gates=True for downstream Phase 4 grounding repair.
    rewritten, cited, soft_err = _validate_local_submission_body(
        soft_body, db=db, leaf=intro_leaf, candidate_ids=["p1"], relax_soft_gates=True
    )
    assert soft_err == ""
    assert "[L1]" in rewritten
    assert cited == ["p1"]


def test_leaf_resume_handles_index_shift_and_seeded_pool_matching(tmp_path):
    """Resuming after common sections prepend or re-seeding must reuse valid leaf traces."""
    from seer.agents.draft_leaf import _trace_matches_initial_papers
    from seer.pipeline.drafting import _load_successful_leaf_trace, _section_trace_path
    from seer.retrieval.paper_db import Paper

    db = PaperDB(enable_dense=False)
    for i in range(1, 7):
        db.add(Paper(paper_id=f"p{i}", title=f"Paper {i}", abstract="Substantive abstract."))

    leaf = OutlineLeaf(
        h1="1. Attention",
        h2="1.1 IO-Aware Kernels",
        brief="Exact attention kernels",
        paper_ids=["p1", "p2", "p3"],  # Pre-seed subset of the 5-paper trace pool
    )
    # Write trace at index 1 (as written during Pass 1 before Introduction/Foundations prepend)
    orig_path = _section_trace_path(tmp_path, 1, leaf)
    assert orig_path is not None
    orig_path.parent.mkdir(parents=True, exist_ok=True)
    trace_payload = {
        "kind": "draft_leaf_agent_trace",
        "model": "glm-5.3-flash",
        "status": "ok",
        "stop_reason": "finalize_section",
        "task_context_enabled": True,
        "deepseek_thinking": "default",
        "leaf": {
            "path": leaf.path,
            "brief": leaf.brief,
            "initial_paper_ids": ["p1", "p2", "p3", "p4", "p5"],
        },
        "selected_paper_ids": ["p1", "p2"],
        "local_ref_map": {"p1": 1, "p2": 2},
        "final": "IO-aware tiling cuts HBM reads [L1] and improves throughput [L2].",
    }
    orig_path.write_text(json.dumps(trace_payload), encoding="utf-8")

    # Restart expects index 3 (shifted by +2 after Introduction & Foundations prepend)
    shifted_path = _section_trace_path(tmp_path, 3, leaf)
    resumed = _load_successful_leaf_trace(
        shifted_path, leaf=leaf, db=db, model="glm-5.3-flash"
    )
    assert resumed is not None
    assert resumed.paper_ids == ["p1", "p2"]
    assert "[L1]" in resumed.body

    # Different brief or disjoint paper pool must still be rejected.
    changed_brief = OutlineLeaf(h1="1. Attention", h2="1.1 IO-Aware Kernels", brief="Different brief", paper_ids=["p1", "p2", "p3"])
    assert not _trace_matches_initial_papers(trace_payload, changed_brief)
    disjoint = OutlineLeaf(h1="1. Attention", h2="1.1 IO-Aware Kernels", brief=leaf.brief, paper_ids=["p6"])
    assert not _trace_matches_initial_papers(trace_payload, disjoint)
