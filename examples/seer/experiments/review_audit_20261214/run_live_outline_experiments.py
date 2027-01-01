"""Live end-to-end SEER recursive tree, ablation, repair correctness, and cross-model outline evaluation
on OpenAI-Compatible Gateway (`deepseek-v4.1-flash` and `glm-5.3-flash`).

Runs four live experimental suites over frozen DeepSurvey Bench literature corpora (`papers.jsonl`):
1. Suite 1: Live multi-round `Judge_v` backtracking replay & repair correctness across all 7 frozen topics
   on both `deepseek-v4.1-flash` and `glm-5.3-flash`.
2. Suite 2: Live end-to-end recursive tree construction (`build_outline_tree`, `min_depth=1, max_depth=3`,
   shared `PaperDB`, zero-copy finalization, concurrent children) across 5 DeepSurvey topics on both
   `deepseek-v4.1-flash` and `glm-5.3-flash`, comparing `single_react`, `seer_no_backtrack`, and `seer_full`
   with exact per-run token & call telemetry via `contextvars`.
3. Suite 3: Cross-model blinded 1-5 taxonomic outline rubric (`evaluate_outline_with_llm_rubric`) and
   order-swapped blinded A/B pairwise comparisons (`compare_outlines_blinded`), where `glm-5.3-flash`
   judges `deepseek-v4.1-flash` and `deepseek-v4.1-flash` judges `glm-5.3-flash`.
4. Suite 4: Live refactored `DraftLeafAgent` (zero-copy `finalize_section`) + extractive digest token
   verification on both models.

Saves incremental checkpoints after every run. Never logs or stores API keys.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import copy
import dataclasses
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

# Load private env file if provided via SURVEY_ENV_FILE or repo .env
_env_path = os.getenv("SURVEY_ENV_FILE", "").strip()
if _env_path and Path(_env_path).is_file():
    load_dotenv(_env_path, override=True)
else:
    load_dotenv(REPO_ROOT / ".env", override=True)

os.environ["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "1"
os.environ["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "0"

from openai import AsyncOpenAI
from seer.agents import draft_leaf as dl_mod
from seer.agents import outline_react as ora
from seer.core import config as core_cfg
from seer.core.token_usage import normalize_response_usage
from seer.eval.outline_quality import (
    compare_outlines_blinded,
    evaluate_outline_quality,
    evaluate_outline_with_llm_rubric,
    evaluate_repair_correctness,
    reconstruct_pre_adjudication_tree_dict,
)
from seer.pipeline.drafting import _extractive_leaf_digest
from seer.retrieval.paper_db import PaperDB
from seer.schemas.outline import OutlineNode
from seer.utils import llm as llm_utils
from experiments.review_audit_20261214.run_review_audit import (
    _load_jsonl,
    _outline_node_from_tree_json,
)

HERE = Path(__file__).resolve().parent
FROZEN_DIR = (
    HERE / "frozen_7topics"
    if (HERE / "frozen_7topics" / "inputs").is_dir()
    else REPO_ROOT / "experiments" / "rebuttal_7topic_20261027"
)
LIVE_OUT = HERE / "live_outline_results"

MODELS = ("glm-5.3-flash", "deepseek-v4.1-flash")
CROSS_JUDGE = {
    "glm-5.3-flash": "deepseek-v4.1-flash",
    "deepseek-v4.1-flash": "glm-5.3-flash",
}

# ContextVars for concurrent per-run model routing and isolated token accounting!
_CURRENT_MODEL: contextvars.ContextVar[str] = contextvars.ContextVar("_CURRENT_MODEL", default="")
_CURRENT_USAGE: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "_CURRENT_USAGE", default=None
)
_CURRENT_STRICT_REVIEW: contextvars.ContextVar[bool | None] = contextvars.ContextVar(
    "_CURRENT_STRICT_REVIEW", default=None
)

_ORIG_CHAT_CREATE = llm_utils.chat_completions_create


def _make_client() -> AsyncOpenAI:
    api_key = os.environ["WRITER_API_KEY"]
    base_url = os.environ["WRITER_BASE_URL"]
    return AsyncOpenAI(
        **llm_utils.openai_client_kwargs(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
            max_retries=0,
        )
    )


async def _instrumented_chat_create(client: AsyncOpenAI, **kwargs: Any) -> Any:
    override_model = _CURRENT_MODEL.get()
    if override_model:
        kwargs["model"] = override_model
    kwargs.setdefault("timeout", 120.0)
    resp = await _ORIG_CHAT_CREATE(client, **kwargs)
    bucket = _CURRENT_USAGE.get()
    if bucket is not None:
        u = normalize_response_usage(resp)
        bucket["calls"] += 1
        bucket["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
        bucket["completion_tokens"] += int(u.get("completion_tokens") or 0)
        bucket["total_tokens"] += int(u.get("total_tokens") or 0)
    return resp


def _install_hooks() -> None:
    core_cfg.CONFIG.deepseek_thinking = "default"
    llm_utils.chat_completions_create = _instrumented_chat_create
    ora.chat_completions_create = _instrumented_chat_create
    dl_mod.chat_completions_create = _instrumented_chat_create

    def _ctx_client() -> tuple[AsyncOpenAI, str]:
        m = _CURRENT_MODEL.get() or os.environ.get("OUTLINE_MODEL", "glm-5.3-flash")
        return _make_client(), m

    ora.get_outline_client = _ctx_client
    ora.get_eval_client = _ctx_client
    dl_mod.get_markdown_client = _ctx_client
    dl_mod.get_citation_judge_client = _ctx_client


def _new_usage_bucket() -> dict[str, int]:
    return {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _clean_markdown_for_blinded_eval(node_or_md: OutlineNode | str) -> str:
    """Render clean domain-taxonomy Markdown headings (#/##/###/####) without internal tags
    or static Introduction/Conclusion framing envelopes so blinded comparisons are 100% format-neutral.
    """
    framing = {
        "introduction",
        "backgrounds and foundation",
        "background and foundations",
        "background",
        "conclusion",
        "conclusions",
        "references",
    }
    if isinstance(node_or_md, str):
        out_md: list[str] = []
        skip_section = False
        for ln in node_or_md.splitlines():
            s = ln.strip()
            if not s or s.startswith("- Granularity") or s.startswith("- Expand"):
                continue
            if s.startswith("## ") or re.match(r"^#+\s*\d+(?:\.\d+)*\s+", s):
                clean_h = re.sub(r"^#+\s*(?:\d+(?:\.\d+)*[.)]?\s*)?", "", s).strip().lower()
                if s.startswith("## ") or re.match(r"^##?\s+\d+[.)]?\s+", s):
                    skip_section = clean_h in framing
            if not skip_section:
                out_md.append(ln)
        return "\n".join(out_md[:220])

    out_lines = [f"# {node_or_md.path[0] if node_or_md.path else node_or_md.topic}"]

    def _walk(subs: list[Any], hashes: int) -> None:
        prefix = "#" * min(6, hashes)
        for s in subs:
            if getattr(s, "is_reference", False):
                continue
            out_lines.append(f"{prefix} {s.title}")
            if getattr(s, "rationale", ""):
                out_lines.append(f"{s.rationale.strip()}")
            ch = getattr(s, "child", None)
            if ch is not None and getattr(ch, "subtopics", None):
                _walk(ch.subtopics, hashes + 1)

    _walk(node_or_md.subtopics, 2)
    return "\n".join(out_lines)


async def _make_judge_chat_fn(judge_model: str):
    client = _make_client()

    async def _chat(sys_prompt: str, user_prompt: str) -> str:
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        resp = await _ORIG_CHAT_CREATE(
            client,
            model=judge_model,
            messages=msgs,
            temperature=0.0,
            max_tokens=1536,
            response_format={"type": "json_object"},
            timeout=90.0,
        )
        txt = (resp.choices[0].message.content or "").strip()
        if not txt:
            resp2 = await _ORIG_CHAT_CREATE(
                client,
                model=judge_model,
                messages=msgs,
                temperature=0.0,
                max_tokens=2048,
                timeout=90.0,
            )
            txt = (resp2.choices[0].message.content or "").strip()
        return txt or "{}"

    return _chat


async def run_suite1_live_judge_replay(models: tuple[str, ...]) -> dict[str, Any]:
    """Suite 1: Replay live multi-round LLM `Judge_v` across all 7 frozen DeepSurvey topics."""
    inputs_root = FROZEN_DIR / "inputs"
    topic_dirs = sorted(p for p in inputs_root.iterdir() if p.is_dir())
    out_dir = LIVE_OUT / "suite1_live_judge_7topics"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_by_model: dict[str, Any] = {}

    for model in models:
        model_slug = model.replace(".", "_")
        summary_file = out_dir / f"{model_slug}_summary.json"
        if summary_file.is_file():
            results_by_model[model] = json.loads(summary_file.read_text(encoding="utf-8"))
            print(f"[Suite 1] Loaded cached {model}", flush=True)
            continue

        print(f"[Suite 1] Running live Judge_v replay on 7 topics with {model}...", flush=True)

        async def _one_topic(tdir: Path) -> dict[str, Any]:
            tok_m = _CURRENT_MODEL.set(model)
            usage = _new_usage_bucket()
            tok_u = _CURRENT_USAGE.set(usage)
            t0 = time.time()
            try:
                payload = json.loads((tdir / "outline_tree.json").read_text(encoding="utf-8"))
                papers = _load_jsonl(tdir / "papers.jsonl")
                root = _outline_node_from_tree_json(copy.deepcopy(payload))

                async def _post_order(n: OutlineNode) -> None:
                    for s in n.subtopics:
                        if not s.is_reference and s.child is not None and s.child.subtopics:
                            await _post_order(s.child)
                    await ora.resolve_sibling_conflicts(n, max_depth=3)

                await _post_order(root)
                root.tree_stats = root.compute_tree_stats()
                rep = evaluate_repair_correctness(root, papers=papers or None)
                saved = out_dir / f"{model_slug}_{tdir.name}_repaired.json"
                saved.write_text(json.dumps(root.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
                return {
                    "topic_id": tdir.name,
                    "topic": root.topic,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "judge_token_usage": usage,
                    "tree_stats": root.tree_stats,
                    "repair_audit": {
                        k: v for k, v in rep.items() if k not in {"pre_quality", "post_quality"}
                    },
                }
            finally:
                _CURRENT_MODEL.reset(tok_m)
                _CURRENT_USAGE.reset(tok_u)

        sem = asyncio.Semaphore(4)

        async def _guarded(td: Path) -> dict[str, Any]:
            async with sem:
                return await _one_topic(td)

        topic_rows = await asyncio.gather(*(_guarded(td) for td in topic_dirs))
        n = max(1, len(topic_rows))
        edited = [r for r in topic_rows if r["tree_stats"]["total_structural_edits"] > 0]
        ops_tot: Counter[str] = Counter()
        for r in topic_rows:
            for op, cnt in (r["tree_stats"].get("structural_edits_by_op") or {}).items():
                ops_tot[op] += int(cnt)

        agg = {
            "model": model,
            "n_topics": len(topic_rows),
            "tree_backtracking_frequency": round(
                sum(1.0 if r["tree_stats"]["tree_triggered_backtracking"] else 0.0 for r in topic_rows) / n, 4
            ),
            "mean_adjudication_iterations": round(
                sum(r["tree_stats"]["mean_adjudication_iterations"] for r in topic_rows) / n, 3
            ),
            "mean_adjudication_iterations_on_edited": round(
                sum(r["tree_stats"]["mean_adjudication_iterations"] for r in edited) / len(edited), 3
            ) if edited else 1.0,
            "mean_structural_edits_per_tree": round(
                sum(r["tree_stats"]["total_structural_edits"] for r in topic_rows) / n, 2
            ),
            "structural_edits_by_op": dict(ops_tot),
            "mean_quality_before": round(
                sum(r["repair_audit"]["quality_score_before"] for r in topic_rows) / n, 2
            ),
            "mean_quality_after": round(
                sum(r["repair_audit"]["quality_score_after"] for r in topic_rows) / n, 2
            ),
            "mean_quality_gain": round(
                sum(r["repair_audit"]["quality_score_delta"] for r in topic_rows) / n, 2
            ),
            "mean_violations_before": round(
                sum(r["repair_audit"]["pre_adjudication_violations"] for r in topic_rows) / n, 2
            ),
            "mean_violations_after": round(
                sum(r["repair_audit"]["post_adjudication_violations"] for r in topic_rows) / n, 2
            ),
            "per_edit_structural_precision": round(
                sum(r["repair_audit"]["per_edit_structural_precision"] for r in edited) / len(edited), 4
            ) if edited else 1.0,
            "subtree_preservation_rate": round(
                sum(r["repair_audit"]["subtree_preservation_rate"] for r in edited) / len(edited), 4
            ) if edited else 1.0,
            "evidence_provenance_retention_rate": round(
                sum(r["repair_audit"]["evidence_provenance_retention_rate"] for r in edited) / len(edited), 4
            ) if edited else 1.0,
            "all_tree_invariants_satisfied": all(
                r["repair_audit"]["tree_invariants_satisfied"] for r in topic_rows
            ),
            "mean_judge_tokens_per_tree": int(
                sum(r["judge_token_usage"]["total_tokens"] for r in topic_rows) / n
            ),
            "mean_judge_calls_per_tree": round(
                sum(r["judge_token_usage"]["calls"] for r in topic_rows) / n, 2
            ),
            "topics": topic_rows,
        }
        summary_file.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        results_by_model[model] = agg
        print(
            f"[Suite 1 Done] {model}: backtrack_freq={agg['tree_backtracking_frequency']}, "
            f"mean_iters={agg['mean_adjudication_iterations']}, edits/tree={agg['mean_structural_edits_per_tree']}, "
            f"quality={agg['mean_quality_before']}->{agg['mean_quality_after']}, "
            f"judge_tokens={agg['mean_judge_tokens_per_tree']}",
            flush=True,
        )

    return results_by_model


async def run_suite2_live_e2e_tree_construction(
    models: tuple[str, ...],
    max_topics: int = 5,
) -> dict[str, Any]:
    """Suite 2 & 3: Live end-to-end `build_outline_tree` from scratch (`single_react` vs `seer_no_backtrack` vs `seer_full`)
    plus Cross-Model Blinded LLM Structural Rubric and Pairwise Win-Rate against Official AutoSurvey!
    """
    inputs_root = FROZEN_DIR / "inputs"
    autosurvey_root = FROZEN_DIR / "autosurvey" / "runs"
    topic_dirs = sorted(p for p in inputs_root.iterdir() if p.is_dir())[:max_topics]
    out_dir = LIVE_OUT / "suite2_e2e_trees"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Use crisp 5-round max per node for controlled benchmark speed & zero waste
    ora.CONFIG = dataclasses.replace(
        ora.CONFIG,
        max_rounds=5,
        min_depth=1,
        max_depth=3,
        child_concurrency=2,
        max_expanded_children_per_node=3,
        auto_finalize_on_ready_critique=True,
        max_adjudication_rounds=3,
    )

    results_by_model: dict[str, Any] = {}

    for model in models:
        model_slug = model.replace(".", "_")
        judge_model = CROSS_JUDGE.get(model, MODELS[0])
        judge_chat = await _make_judge_chat_fn(judge_model)
        summary_file = out_dir / f"{model_slug}_e2e_summary.json"
        if summary_file.is_file():
            cached_agg = json.loads(summary_file.read_text(encoding="utf-8"))
            if int(cached_agg.get("n_topics") or 0) >= len(topic_dirs):
                results_by_model[model] = cached_agg
                print(f"[Suite 2] Loaded cached {model} ({cached_agg.get('n_topics')} topics)", flush=True)
                continue

        print(
            f"[Suite 2] Running live E2E build_outline_tree on {len(topic_dirs)} topics "
            f"with backbone={model} (cross-judge={judge_model})...",
            flush=True,
        )

        async def _run_topic_arms(tdir: Path) -> dict[str, Any]:
            tid = tdir.name
            topic_cache = out_dir / f"{model_slug}_{tid}_arms.json"
            if topic_cache.is_file():
                print(f"  [Suite 2 reuse] {model} {tid}", flush=True)
                return json.loads(topic_cache.read_text(encoding="utf-8"))

            seed_tree = json.loads((tdir / "outline_tree.json").read_text(encoding="utf-8"))
            topic = str(seed_tree.get("topic") or tid)
            papers_path = tdir / "papers.jsonl"
            papers = _load_jsonl(papers_path)

            # Arm A: Single-Agent ReAct (min_depth=1, max_depth=1, no recursive multi-agent tree)
            tok_m = _CURRENT_MODEL.set(model)
            u_single = _new_usage_bucket()
            tok_u = _CURRENT_USAGE.set(u_single)
            t0 = time.time()
            try:
                db_single = PaperDB(enable_dense=False)
                db_single.load_jsonl(papers_path)
                single_dir = out_dir / f"{model_slug}_{tid}_single_react"
                single_node = await ora.build_outline_tree(
                    topic,
                    min_depth=1,
                    max_depth=1,
                    out_dir=single_dir,
                    shared_db=db_single,
                )
                single_elapsed = round(time.time() - t0, 2)
            finally:
                _CURRENT_USAGE.reset(tok_u)
                _CURRENT_MODEL.reset(tok_m)

            # Arm B & C: Full Refactored SEER (min_depth=1, max_depth=3, shared PaperDB, iterative Judge_v)
            # Note: `seer_full` captures exact `pre_adjudication_tree` at every parent frame before `Judge_v`,
            # giving both the exact realized w/o-backtracking tree AND the post-backtracking tree!
            tok_m = _CURRENT_MODEL.set(model)
            u_seer = _new_usage_bucket()
            tok_u = _CURRENT_USAGE.set(u_seer)
            t1 = time.time()
            try:
                db_seer = PaperDB(enable_dense=False)
                db_seer.load_jsonl(papers_path)
                seer_dir = out_dir / f"{model_slug}_{tid}_seer_full"
                seer_node = await ora.build_outline_tree(
                    topic,
                    min_depth=1,
                    max_depth=3,
                    out_dir=seer_dir,
                    shared_db=db_seer,
                )
                seer_elapsed = round(time.time() - t1, 2)
            finally:
                _CURRENT_USAGE.reset(tok_u)
                _CURRENT_MODEL.reset(tok_m)

            seer_dict = seer_node.to_dict()
            (seer_dir / "outline_tree.json").write_text(
                json.dumps(seer_dict, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            (single_dir / "outline_tree.json").write_text(
                json.dumps(single_node.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
            )

            pre_dict = reconstruct_pre_adjudication_tree_dict(seer_dict)
            pre_node = _outline_node_from_tree_json(pre_dict)

            # Deterministic intrinsic quality & repair correctness
            q_single = evaluate_outline_quality(single_node, papers=papers or None)
            q_no_bt = evaluate_outline_quality(pre_dict, papers=papers or None)
            repair_seer = evaluate_repair_correctness(seer_dict, papers=papers or None)
            q_seer = repair_seer["post_quality"]

            # Clean neutral markdowns for Cross-Model Blinded LLM Rubric & A/B Win-Rate!
            md_single = _clean_markdown_for_blinded_eval(single_node)
            md_no_bt = _clean_markdown_for_blinded_eval(pre_node)
            md_seer = _clean_markdown_for_blinded_eval(seer_node)
            as_md_path = autosurvey_root / tid / "outline.md"
            md_autosurvey = (
                _clean_markdown_for_blinded_eval(as_md_path.read_text(encoding="utf-8"))
                if as_md_path.is_file()
                else ""
            )

            rubric_tasks = [
                evaluate_outline_with_llm_rubric(md_single, topic, judge_chat),
                evaluate_outline_with_llm_rubric(md_no_bt, topic, judge_chat),
                evaluate_outline_with_llm_rubric(md_seer, topic, judge_chat),
            ]
            if md_autosurvey:
                rubric_tasks.append(evaluate_outline_with_llm_rubric(md_autosurvey, topic, judge_chat))
            rubric_outs = await asyncio.gather(*rubric_tasks)
            rub_single, rub_no_bt, rub_seer = rubric_outs[0], rubric_outs[1], rubric_outs[2]
            rub_autosurvey = rubric_outs[3] if len(rubric_outs) > 3 else None

            ab_vs_single, ab_vs_nobt = await asyncio.gather(
                compare_outlines_blinded(md_seer, md_single, topic, judge_chat),
                compare_outlines_blinded(md_seer, md_no_bt, topic, judge_chat),
            )
            ab_vs_autosurvey = (
                await compare_outlines_blinded(md_seer, md_autosurvey, topic, judge_chat)
                if md_autosurvey
                else None
            )

            row = {
                "topic_id": tid,
                "topic": topic,
                "backbone_model": model,
                "cross_judge_model": judge_model,
                "single_react": {
                    "elapsed_sec": single_elapsed,
                    "token_usage": u_single,
                    "tree_stats": single_node.tree_stats,
                    "intrinsic_quality": q_single,
                    "llm_rubric": rub_single,
                },
                "seer_no_backtrack": {
                    "intrinsic_quality": q_no_bt,
                    "llm_rubric": rub_no_bt,
                },
                "seer_full": {
                    "elapsed_sec": seer_elapsed,
                    "token_usage": u_seer,
                    "tree_stats": seer_node.tree_stats,
                    "intrinsic_quality": q_seer,
                    "repair_audit": {
                        k: v for k, v in repair_seer.items() if k not in {"pre_quality", "post_quality"}
                    },
                    "llm_rubric": rub_seer,
                },
                "autosurvey_llm_rubric": rub_autosurvey,
                "blinded_pairwise": {
                    "seer_vs_single_react": ab_vs_single,
                    "seer_vs_no_backtrack": ab_vs_nobt,
                    "seer_vs_autosurvey": ab_vs_autosurvey,
                },
            }
            topic_cache.write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"  [Suite 2 Topic Done] {model} | {topic[:42]} | "
                f"depth={seer_node.tree_stats['min_leaf_edge_depth']}..{seer_node.tree_stats['max_leaf_edge_depth']} "
                f"(uneven={seer_node.tree_stats['has_uneven_branch_depth']}) | "
                f"nodes={seer_node.tree_stats['total_nodes_including_root']} | "
                f"adaptive={seer_node.tree_stats['adaptive_decision_rate']} | "
                f"edits={seer_node.tree_stats['total_structural_edits']} | "
                f"tokens={u_seer['total_tokens']:,} ({u_seer['calls']} calls) | "
                f"rubric={rub_seer['overall_outline_score']} (vs Single={rub_single['overall_outline_score']}, "
                f"NoBT={rub_no_bt['overall_outline_score']})",
                flush=True,
            )
            return row

        # Run 2 topics concurrently to avoid gateway queuing ReadTimeouts on DeepSeek
        topic_sem = asyncio.Semaphore(2)

        async def _guarded_topic(td: Path) -> dict[str, Any]:
            async with topic_sem:
                return await _run_topic_arms(td)

        rows = await asyncio.gather(*(_guarded_topic(td) for td in topic_dirs))
        n = max(1, len(rows))
        ops_counter: Counter[str] = Counter()
        trig_counter: Counter[str] = Counter()
        for r in rows:
            ts = r["seer_full"]["tree_stats"]
            for op, cnt in (ts.get("structural_edits_by_op") or {}).items():
                ops_counter[op] += int(cnt)
            for tr, cnt in (ts.get("recursion_triggers") or {}).items():
                trig_counter[tr] += int(cnt)

        edited_rows = [r for r in rows if r["seer_full"]["tree_stats"]["total_structural_edits"] > 0]

        def _win_summary(key: str) -> dict[str, Any]:
            items = [r["blinded_pairwise"][key] for r in rows if r["blinded_pairwise"].get(key)]
            if not items:
                return {}
            wins = sum(1 for x in items if x["winner"] == "A")
            losses = sum(1 for x in items if x["winner"] == "B")
            ties = sum(1 for x in items if x["winner"] == "tie")
            return {
                "n": len(items),
                "seer_wins": wins,
                "opponent_wins": losses,
                "ties": ties,
                "seer_non_loss_rate": round((wins + 0.5 * ties) / len(items), 4),
            }

        model_agg = {
            "backbone_model": model,
            "cross_judge_model": judge_model,
            "n_topics": len(rows),
            "seer_full_recursive_telemetry": {
                "mean_min_leaf_depth": round(
                    sum(r["seer_full"]["tree_stats"]["min_leaf_edge_depth"] for r in rows) / n, 3
                ),
                "mean_max_tree_depth": round(
                    sum(r["seer_full"]["tree_stats"]["max_tree_edge_depth"] for r in rows) / n, 3
                ),
                "uneven_depth_tree_rate": round(
                    sum(1.0 if r["seer_full"]["tree_stats"]["has_uneven_branch_depth"] else 0.0 for r in rows) / n, 4
                ),
                "mean_total_nodes": round(
                    sum(r["seer_full"]["tree_stats"]["total_nodes_including_root"] for r in rows) / n, 2
                ),
                "mean_internal_planning_nodes": round(
                    sum(r["seer_full"]["tree_stats"]["internal_planning_nodes"] for r in rows) / n, 2
                ),
                "mean_leaf_section_nodes": round(
                    sum(r["seer_full"]["tree_stats"]["leaf_section_nodes"] for r in rows) / n, 2
                ),
                "mean_adaptive_granularity_rate": round(
                    sum(r["seer_full"]["tree_stats"]["adaptive_decision_rate"] for r in rows) / n, 4
                ),
                "recursion_triggers_total": dict(trig_counter),
                "tree_backtracking_frequency": round(
                    sum(1.0 if r["seer_full"]["tree_stats"]["tree_triggered_backtracking"] else 0.0 for r in rows) / n,
                    4,
                ),
                "parent_backtracking_frequency": round(
                    sum(r["seer_full"]["tree_stats"]["backtracking_parent_frequency"] for r in rows) / n, 4
                ),
                "mean_adjudication_iterations": round(
                    sum(r["seer_full"]["tree_stats"]["mean_adjudication_iterations"] for r in rows) / n, 3
                ),
                "mean_structural_edits_per_tree": round(
                    sum(r["seer_full"]["tree_stats"]["total_structural_edits"] for r in rows) / n, 2
                ),
                "structural_edits_by_op_total": dict(ops_counter),
                "mean_outline_tokens": int(
                    sum(r["seer_full"]["token_usage"]["total_tokens"] for r in rows) / n
                ),
                "mean_outline_calls": round(
                    sum(r["seer_full"]["token_usage"]["calls"] for r in rows) / n, 1
                ),
                "token_reduction_vs_legacy_2_40M": round(
                    1.0 - (sum(r["seer_full"]["token_usage"]["total_tokens"] for r in rows) / n) / 2_402_000.0,
                    4,
                ),
            },
            "direct_outline_quality_comparison": {
                "autosurvey": {
                    "mean_cross_judge_rubric_score": round(
                        sum(
                            (r["autosurvey_llm_rubric"] or {}).get("overall_outline_score", 0.0)
                            for r in rows
                        )
                        / n,
                        3,
                    ),
                },
                "single_react": {
                    "mean_intrinsic_score": round(
                        sum(r["single_react"]["intrinsic_quality"]["intrinsic_outline_quality_score"] for r in rows)
                        / n,
                        2,
                    ),
                    "mean_corpus_coverage_recall": round(
                        sum(
                            r["single_react"]["intrinsic_quality"]["corpus_concept_coverage_recall"] or 0.0
                            for r in rows
                        )
                        / n,
                        4,
                    ),
                    "mean_cross_judge_rubric_score": round(
                        sum(r["single_react"]["llm_rubric"]["overall_outline_score"] for r in rows) / n, 3
                    ),
                    "mean_tokens": int(
                        sum(r["single_react"]["token_usage"]["total_tokens"] for r in rows) / n
                    ),
                },
                "seer_no_backtrack": {
                    "mean_intrinsic_score": round(
                        sum(r["seer_no_backtrack"]["intrinsic_quality"]["intrinsic_outline_quality_score"] for r in rows)
                        / n,
                        2,
                    ),
                    "mean_structural_violations": round(
                        sum(r["seer_no_backtrack"]["intrinsic_quality"]["total_structural_violations"] for r in rows)
                        / n,
                        2,
                    ),
                    "mean_cross_judge_rubric_score": round(
                        sum(r["seer_no_backtrack"]["llm_rubric"]["overall_outline_score"] for r in rows) / n, 3
                    ),
                },
                "seer_full": {
                    "mean_intrinsic_score": round(
                        sum(r["seer_full"]["intrinsic_quality"]["intrinsic_outline_quality_score"] for r in rows) / n,
                        2,
                    ),
                    "mean_structural_violations": round(
                        sum(r["seer_full"]["intrinsic_quality"]["total_structural_violations"] for r in rows) / n, 2
                    ),
                    "mean_corpus_coverage_recall": round(
                        sum(
                            r["seer_full"]["intrinsic_quality"]["corpus_concept_coverage_recall"] or 0.0
                            for r in rows
                        )
                        / n,
                        4,
                    ),
                    "mean_cross_judge_rubric_score": round(
                        sum(r["seer_full"]["llm_rubric"]["overall_outline_score"] for r in rows) / n, 3
                    ),
                },
            },
            "repair_correctness": {
                "per_edit_structural_precision": round(
                    sum(r["seer_full"]["repair_audit"]["per_edit_structural_precision"] for r in edited_rows)
                    / len(edited_rows),
                    4,
                ) if edited_rows else 1.0,
                "subtree_preservation_rate": round(
                    sum(r["seer_full"]["repair_audit"]["subtree_preservation_rate"] for r in edited_rows)
                    / len(edited_rows),
                    4,
                ) if edited_rows else 1.0,
                "evidence_provenance_retention_rate": round(
                    sum(r["seer_full"]["repair_audit"]["evidence_provenance_retention_rate"] for r in edited_rows)
                    / len(edited_rows),
                    4,
                ) if edited_rows else 1.0,
                "all_tree_invariants_satisfied": all(
                    r["seer_full"]["repair_audit"]["tree_invariants_satisfied"] for r in rows
                ),
            },
            "blinded_pairwise_win_rates": {
                "seer_full_vs_single_react": _win_summary("seer_vs_single_react"),
                "seer_full_vs_seer_no_backtrack": _win_summary("seer_vs_no_backtrack"),
                "seer_full_vs_autosurvey": _win_summary("seer_vs_autosurvey"),
            },
            "topics": rows,
        }
        summary_file.write_text(json.dumps(model_agg, ensure_ascii=False, indent=2), encoding="utf-8")
        results_by_model[model] = model_agg

    return results_by_model


async def run_suite4_draft_leaf_verification(models: tuple[str, ...]) -> dict[str, Any]:
    """Suite 4: Live verification of refactored `run_draft_leaf_agent` (zero-copy `finalize_section`)
    and `_extractive_leaf_digest` on both OpenAI-Compatible Gateway models.
    """
    from seer.schemas.outline import Outline

    out_dir = LIVE_OUT / "suite4_draft_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "draft_verification.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    tdir = FROZEN_DIR / "inputs" / "05_aea1c9ad13cc"
    db = PaperDB(enable_dense=False)
    db.load_jsonl(tdir / "papers.jsonl")
    outline_json = json.loads((tdir / "outline.json").read_text(encoding="utf-8"))
    outline_obj = Outline.from_json(outline_json)
    body_leaves = [
        lf
        for lf in outline_obj.leaves()
        if "introduction" not in lf.path.lower() and "background" not in lf.path.lower()
    ]
    target_leaf = body_leaves[0] if body_leaves else outline_obj.leaves()[0]

    dl_mod.DRAFT_CONFIG = dataclasses.replace(dl_mod.DRAFT_CONFIG, max_rounds=5, closeout_rounds=3)

    out: dict[str, Any] = {}
    for model in models:
        tok_m = _CURRENT_MODEL.set(model)
        usage = _new_usage_bucket()
        tok_u = _CURRENT_USAGE.set(usage)
        t0 = time.time()
        try:
            trace_file = out_dir / f"{model.replace('.', '_')}_leaf_trace.json"
            leaf_res = await dl_mod.run_draft_leaf_agent(
                question="Multimodal Machine Learning Taxonomy",
                outline=outline_obj,
                leaf=target_leaf,
                db=db,
                trace_path=trace_file,
            )
            digest = _extractive_leaf_digest(leaf_res.body, max_words=80)
            word_cnt = len((leaf_res.body or "").split())
            out[model] = {
                "ok": bool(leaf_res.body and word_cnt >= 200),
                "stop_reason": leaf_res.stop_reason,
                "elapsed_sec": round(time.time() - t0, 2),
                "word_count": word_cnt,
                "cited_papers_count": len(leaf_res.paper_ids),
                "extractive_digest_sample": digest[:180],
                "extractive_digest_llm_calls": 0,
                "leaf_token_usage": usage,
                "projected_24_leaf_draft_tokens": usage["total_tokens"] * 24,
            }
            print(
                f"[Suite 4] {model}: ok={out[model]['ok']} ({leaf_res.stop_reason}), words={word_cnt}, "
                f"cited={len(leaf_res.paper_ids)}, leaf_tokens={usage['total_tokens']:,} "
                f"({usage['calls']} calls)",
                flush=True,
            )
        finally:
            _CURRENT_USAGE.reset(tok_u)
            _CURRENT_MODEL.reset(tok_m)

    cache_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-e2e-topics", type=int, default=5)
    parser.add_argument("--env-file", type=str, default="")
    args = parser.parse_args()
    if args.env_file and Path(args.env_file).is_file():
        load_dotenv(args.env_file, override=True)

    LIVE_OUT.mkdir(parents=True, exist_ok=True)
    # Fast network preflight before running suites so offline sandbox fails fast without writing fallback caches
    preflight_client = AsyncOpenAI(
        api_key=os.environ["WRITER_API_KEY"],
        base_url=os.environ["WRITER_BASE_URL"],
        timeout=8.0,
        max_retries=0,
    )
    await preflight_client.models.list()
    _install_hooks()
    t0 = time.time()

    s1 = await run_suite1_live_judge_replay(MODELS)
    s2 = await run_suite2_live_e2e_tree_construction(MODELS, max_topics=args.max_e2e_topics)
    s4 = await run_suite4_draft_leaf_verification(MODELS)

    combined = {
        "generated_at_epoch": int(time.time()),
        "total_elapsed_sec": round(time.time() - t0, 2),
        "suite1_live_judge_7topics": {
            m: {k: v for k, v in d.items() if k != "topics"} for m, d in s1.items()
        },
        "suite2_live_e2e_trees_and_cross_eval": {
            m: {k: v for k, v in d.items() if k != "topics"} for m, d in s2.items()
        },
        "suite4_live_draft_leaf_verification": s4,
    }
    out_file = LIVE_OUT / "live_gateway_master_summary.json"
    out_file.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LIVE gateway MASTER SUMMARY ===", flush=True)
    print(json.dumps(combined, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
