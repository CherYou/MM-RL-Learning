"""Resumable 15-topic DeepSurvey Bench main-table refresh runner for `deepseek-v4.1-flash` and `glm-5.3-flash`.

Supports:
- Full end-to-end SEER generation (`--stage pipeline` or `--stage outline`) across all 15 DeepSurvey Bench topics
  (Table 4 of the SEER supplement) on OpenAI-Compatible Gateway (`https://api.openai-compatible.example/v1`).
- Optional `--seed-papers-root` to pre-seed each topic's `PaperDB` from historical `papers.jsonl` corpora
  (enabling reproducible controlled-corpus comparisons or air-gapped compute execution).
- Automatic checkpoint/resume (`meta.json` + `survey-*.md` / `outline_tree.json`), per-topic token accounting
  (`task_token_usage.json`), and aggregated recursive-tree, outline-quality, repair-correctness, and token tables.

Usage examples:
  # 1. Refresh all 15 DeepSurvey Bench full surveys on both models (resumable):
  python experiments/review_audit_20261214/run_main_table_refresh.py \
      --models glm-5.3-flash,deepseek-v4.1-flash --stage pipeline --concurrency 2

  # 2. Controlled-corpus mode pre-seeded from historical 15-topic PaperDBs:
  python experiments/review_audit_20261214/run_main_table_refresh.py \
      --models glm-5.3-flash,deepseek-v4.1-flash --stage pipeline \
      --seed-papers-root outputs/seed_papers \
      --offline-db-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from seer.eval.outline_quality import summarize_recursive_tree_batch

DEEPSURVEY_15_TOPICS: tuple[tuple[int, str, str], ...] = (
    (1, "Life Sciences", "Microbial Enzymes in Pollutant Bioremediation"),
    (2, "Life Sciences", "Lactic Acid Bacteria and Bacteriocins"),
    (3, "Nutrition", "Dietary Sugars and Body Weight in Randomised Controlled Trials"),
    (4, "Chemistry", "Flavonoids and Phenolic Compounds from Medicinal Plants"),
    (5, "Psychology", "Neuroimaging Studies of Internet and Gaming Addiction"),
    (6, "Psychology", "Technology-Delivered Interventions for Youth Depression and Anxiety"),
    (7, "Machine Learning", "Multimodal Machine Learning Taxonomy"),
    (8, "Machine Learning", "Deep Learning Applications in Computer Vision"),
    (9, "Machine Learning", "3D Gaussian Splatting"),
    (10, "LLMs", "Hallucination in LLMs"),
    (11, "LLMs", "Instruction Tuning for LLMs"),
    (12, "LLMs", "Acceleration for LLMs"),
    (13, "LLMs", "LLMs-based Agents"),
    (14, "Interdisciplinary", "LLMs in Medicine"),
    (15, "Interdisciplinary", "Challenges of LLMs in Education"),
)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:56]


def _discover_seed_papers(seed_root: Path | None) -> dict[str, Path]:
    if seed_root is None or not seed_root.is_dir():
        return {}
    mapping: dict[str, Path] = {}
    for tf in seed_root.rglob("outline_tree.json"):
        if "eval" in tf.parts or "archive" in str(tf).lower():
            continue
        p_jsonl = tf.parent / "papers.jsonl"
        if not p_jsonl.is_file():
            continue
        try:
            topic = str(json.loads(tf.read_text(encoding="utf-8")).get("topic") or "").strip().lower()
        except Exception:
            continue
        if topic:
            mapping[topic] = p_jsonl
    return mapping


def _is_completed(run_dir: Path, stage: str) -> bool:
    if not (run_dir / "outline_tree.json").is_file():
        return False
    if stage == "outline":
        return True
    meta_file = run_dir / "meta.json"
    if not meta_file.is_file():
        return False
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        rep = Path(meta.get("report_path") or "")
        if rep.is_file() and rep.name != "survey-partial.md":
            return True
    except Exception:
        pass
    md_reports = [
        p
        for p in run_dir.glob("survey-*.md")
        if p.name != "survey-partial.md" and p.stat().st_size > 2000
    ]
    return bool(md_reports)


async def _run_single_job(
    *,
    model: str,
    eval_model: str,
    topic_idx: int,
    domain: str,
    topic: str,
    stage: str,
    out_root: Path,
    seed_papers: Path | None,
    offline_db_only: bool,
    no_backtracking: bool,
    env_file: str,
    egress_proxy: str = "",
    no_dense: bool = False,
    gen_api_url: str = "",
    gen_api_key: str = "",
) -> dict[str, Any]:
    arm_tag = f"{model.replace('.', '_')}_{'nobt' if no_backtracking else 'seer_refactored'}"
    run_dir = out_root / arm_tag / f"{topic_idx:02d}_{_slug(topic)}"
    run_dir.mkdir(parents=True, exist_ok=True)

    if _is_completed(run_dir, stage):
        print(f"[SKIP completed] {model} | #{topic_idx:02d} {topic}", flush=True)
        return {"topic_idx": topic_idx, "topic": topic, "model": model, "run_dir": str(run_dir), "status": "reused"}

    if seed_papers is not None and not (run_dir / "papers.jsonl").is_file():
        shutil.copy2(seed_papers, run_dir / "papers.jsonl")

    child_env = dict(os.environ)
    if env_file:
        child_env["SURVEY_ENV_FILE"] = env_file
    for role_var in (
        "WRITER_MODEL",
        "SEARCH_MODEL",
        "OUTLINE_MODEL",
        "MARKDOWN_MODEL",
        "CITATION_JUDGE_MODEL",
        "PAPER_SEARCH_SUMMARY_MODEL_NAME",
    ):
        child_env[role_var] = model
    if gen_api_url:
        for url_var in (
            "WRITER_BASE_URL",
            "SEARCH_BASE_URL",
            "OUTLINE_BASE_URL",
            "MARKDOWN_BASE_URL",
            "CITATION_JUDGE_BASE_URL",
            "PAPER_SEARCH_OPENAI_API_BASE",
        ):
            child_env[url_var] = gen_api_url
        key_val = gen_api_key or "EMPTY"
        for key_var in (
            "WRITER_API_KEY",
            "SEARCH_API_KEY",
            "OUTLINE_API_KEY",
            "MARKDOWN_API_KEY",
            "CITATION_JUDGE_API_KEY",
            "PAPER_SEARCH_OPENAI_API_KEY",
        ):
            child_env[key_var] = key_val
        child_env["NO_PROXY"] = "127.0.0.1,localhost"
        child_env["no_proxy"] = "127.0.0.1,localhost"
    child_env["EVAL_MODEL"] = eval_model
    child_env["SURVEY_DEEPSEEK_THINKING"] = "default"
    child_env["SURVEY_MM_ALLOWED_BACKENDS"] = "python"
    child_env["SURVEY_MM_RENDER_ENABLED"] = "1"
    child_env["SURVEY_MM_REVIEW_ENABLED"] = "0"
    child_env.setdefault("SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES", "1")
    child_env.setdefault("SURVEY_AUTO_MAX_TOTAL_LEAVES", "30")
    child_env.setdefault("SURVEY_AUTO_MAX_PLANNING_CALLS", "10")
    child_env.setdefault("SURVEY_AUTO_MAX_EXPANDED_CHILDREN_L2", "2")
    child_env.setdefault("SURVEY_TARGET_DOC_WORDS", "28000")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS", "5")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS", "8192")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS", "4096")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS", "16384")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS", "4")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_CONCURRENCY", "2")
    child_env.setdefault("SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES", "1")
    child_env.setdefault("SURVEY_POLISH_MAX_TOKENS", "6144")
    child_env.setdefault("SURVEY_MM_MAX_TOKENS", "4096")
    if no_dense:
        child_env["SURVEY_EMBEDDING_API_KEY"] = ""
    if egress_proxy:
        child_env["HTTPS_PROXY"] = egress_proxy
        child_env["HTTP_PROXY"] = egress_proxy
        child_env["NO_PROXY"] = "127.0.0.1,localhost"
        for ca_candidate in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
            if Path(ca_candidate).is_file():
                child_env["SSL_CERT_FILE"] = ca_candidate
                child_env["REQUESTS_CA_BUNDLE"] = ca_candidate
                break
    if offline_db_only:
        child_env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "1"
        child_env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "0"

    # If outline already succeeded on a prior attempt and stage=='pipeline', resume straight at --stage draft!
    if stage == "pipeline" and (run_dir / "outline_tree.json").is_file() and (run_dir / "outline.json").is_file():
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "seer",
            "--stage",
            "draft",
            "--topic",
            topic,
            "--outline-result",
            str(run_dir),
        ]
    else:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "seer",
            "--stage",
            stage,
            "--topic",
            topic,
            "--min-depth",
            "1",
            "--max-depth",
            "3",
            "--exact-run-dir",
            str(run_dir),
        ]
        if stage == "pipeline":
            cmd.append("--no-latex")
        if no_backtracking:
            cmd.append("--no-backtracking")

    log_path = run_dir / "runner.log"
    t0 = time.time()
    print(f"[START] {model} | #{topic_idx:02d} ({domain}) {topic}", flush=True)
    with log_path.open("a", encoding="utf-8") as log_fp:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        rc = await proc.wait()

    elapsed = round(time.time() - t0, 1)
    ok = rc == 0 and _is_completed(run_dir, stage)
    status = "ok" if ok else f"failed_rc_{rc}"
    print(f"[DONE {status}] {model} | #{topic_idx:02d} {topic} ({elapsed}s)", flush=True)
    return {
        "topic_idx": topic_idx,
        "topic": topic,
        "domain": domain,
        "model": model,
        "run_dir": str(run_dir),
        "status": status,
        "elapsed_sec": elapsed,
    }


def _aggregate_arm(arm_dir: Path) -> dict[str, Any]:
    tree_files = sorted(arm_dir.glob("*/outline_tree.json"))
    tree_summary = summarize_recursive_tree_batch(tree_files)
    tok_files = sorted(arm_dir.glob("*/task_token_usage.json"))
    tot_tokens: list[int] = []
    tot_calls: list[int] = []
    for tf in tok_files:
        try:
            d = json.loads(tf.read_text(encoding="utf-8"))
            totals = d.get("totals") or {}
            tot_tokens.append(int(totals.get("total_tokens") or 0))
            tot_calls.append(int(totals.get("requests") or 0))
        except Exception:
            pass
    return {
        "arm_dir": str(arm_dir),
        "completed_trees": len(tree_files),
        "mean_total_tokens": int(sum(tot_tokens) / len(tot_tokens)) if tot_tokens else 0,
        "mean_total_calls": round(sum(tot_calls) / len(tot_calls), 1) if tot_calls else 0.0,
        "recursive_tree_and_quality_summary": {
            k: v for k, v in tree_summary.items() if k != "runs"
        },
    }


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="glm-5.3-flash,deepseek-v4.1-flash")
    parser.add_argument("--stage", choices=("outline", "pipeline"), default="pipeline")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--topic-ids", default="", help="Optional comma-separated 1..15 subset")
    parser.add_argument("--seed-papers-root", default="")
    parser.add_argument("--offline-db-only", action="store_true")
    parser.add_argument("--no-backtracking", action="store_true")
    parser.add_argument("--no-dense", action="store_true", help="Disable DashScope dense retrieval")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--egress-proxy", default="")
    parser.add_argument("--gen-api-url", default="", help="Override LLM base_url (e.g. http://127.0.0.1:8001/v1)")
    parser.add_argument("--gen-api-key", default="", help="Override LLM api_key (e.g. EMPTY)")
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "main_table_refresh_20261214"),
    )
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    selected_ids = (
        {int(x.strip()) for x in args.topic_ids.split(",") if x.strip()}
        if args.topic_ids.strip()
        else {idx for idx, _, _ in DEEPSURVEY_15_TOPICS}
    )
    seed_map = _discover_seed_papers(Path(args.seed_papers_root) if args.seed_papers_root else None)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    all_summaries: dict[str, Any] = {}

    for model in models:
        eval_model = next((m for m in models if m != model), model)

        async def _job(t_idx: int, dom: str, top: str) -> dict[str, Any]:
            async with sem:
                return await _run_single_job(
                    model=model,
                    eval_model=eval_model,
                    topic_idx=t_idx,
                    domain=dom,
                    topic=top,
                    stage=args.stage,
                    out_root=out_root,
                    seed_papers=seed_map.get(top.lower()),
                    offline_db_only=args.offline_db_only,
                    no_backtracking=args.no_backtracking,
                    env_file=args.env_file,
                    egress_proxy=args.egress_proxy,
                    no_dense=args.no_dense,
                    gen_api_url=args.gen_api_url,
                    gen_api_key=args.gen_api_key,
                )

        jobs = [
            _job(t_idx, dom, top)
            for t_idx, dom, top in DEEPSURVEY_15_TOPICS
            if t_idx in selected_ids
        ]
        arm_tag = f"{model.replace('.', '_')}_{'nobt' if args.no_backtracking else 'seer_refactored'}"
        job_results: list[dict[str, Any]] = []
        for coro in asyncio.as_completed(jobs):
            res = await coro
            job_results.append(res)
            # Incrementally checkpoint progress after every single completed topic!
            progress_payload = {
                "updated_at_epoch": int(time.time()),
                "current_model": model,
                "completed_in_current_arm": len(job_results),
                "target_in_current_arm": len(selected_ids),
                "latest_finished": res,
                "current_arm_aggregate": _aggregate_arm(out_root / arm_tag),
                "finished_arms": {m: v["aggregate"] for m, v in all_summaries.items()},
            }
            (out_root / "live_progress.json").write_text(
                json.dumps(progress_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        job_results.sort(key=lambda x: int(x.get("topic_idx", 0)))
        all_summaries[model] = {
            "jobs": job_results,
            "aggregate": _aggregate_arm(out_root / arm_tag),
        }

    report_path = out_root / "main_table_refresh_summary.json"
    report_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {report_path}", flush=True)
    print(json.dumps({m: v["aggregate"] for m, v in all_summaries.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(async_main())
