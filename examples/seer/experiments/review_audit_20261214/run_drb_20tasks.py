#!/usr/bin/env python3
"""Resumable 20-task (10 zh + 10 en) DeepResearch Bench runner for refactored SEER.

Default 20-task benchmark split (100% aligned with historical SEER DRB runs):
  - Set A (first 10 tasks: 5 zh + 5 en, historical paper split seed=20260720):
      zh: 10, 19, 20, 23, 49
      en: 56, 71, 76, 88, 97
  - Set B (next 10 tasks: 5 zh + 5 en, historical earlier split seed=1038287483015528132):
      zh: 7, 8, 13, 29, 39
      en: 62, 72, 89, 93, 95

Runs refactored SEER (`python -u -m seer`) in web-only general-domain mode
(`--no-multimodal-render --no-common-sections --no-latex`), exports each
completed report directly into DeepResearch-Bench JSONL format
(`data/test_data/raw_data/<model_tag>.jsonl`), and checkpoints live progress.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_QUERY_FILE = REPO_ROOT / 'external' / 'deep_research_bench' / 'data' / 'prompt_data' / 'query.jsonl'

# Interleaved Set A (paper 10 tasks) first, then Set B (10 tasks) -> 10 zh + 10 en = 20 tasks total
# Exact language-stratified uniform random sampling without replacement from query.jsonl (50 zh: 1..50, 50 en: 51..100)
SET_A_SEED: int = 20260720
SET_B_SEED: int = 1038287483015528132
SET_A_IDS: tuple[int, ...] = (10, 56, 19, 71, 20, 76, 23, 88, 49, 97)
SET_B_IDS: tuple[int, ...] = (7, 62, 8, 72, 13, 89, 29, 93, 39, 95)
DEFAULT_20_TASK_IDS: tuple[int, ...] = SET_A_IDS + SET_B_IDS


def sample_drb_20_task_ids(query_file: Path = DEFAULT_BENCH_QUERY_FILE) -> tuple[int, ...]:
    """Reproducibly derive the prespecified 20-task bilingual split (10 zh + 10 en) from query.jsonl."""
    import random

    rows = [json.loads(x) for x in query_file.read_text(encoding="utf-8").splitlines() if x.strip()]
    zh_pool = [int(r["id"]) for r in rows if r.get("language") == "zh"]
    en_pool = [int(r["id"]) for r in rows if r.get("language") == "en"]
    interleaved: list[int] = []
    for seed in (SET_A_SEED, SET_B_SEED):
        rng = random.Random(seed)
        zh_draw = sorted(rng.sample(zh_pool, 5))
        en_draw = sorted(rng.sample(en_pool, 5))
        for zid, eid in zip(zh_draw, en_draw):
            interleaved.extend((zid, eid))
    result = tuple(interleaved)
    assert result == DEFAULT_20_TASK_IDS, f"Sampling mismatch: {result} != {DEFAULT_20_TASK_IDS}"
    return result


def _model_tag(model: str) -> str:
    return "seer_" + model.strip().lower().replace(".", "_").replace("-", "_")


def _find_final_report(run_dir: Path) -> Path | None:
    meta_file = run_dir / "meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            rep = Path(meta.get("report_path") or "")
            if rep.is_file() and rep.name != "survey-partial.md" and rep.stat().st_size > 2000:
                return rep
        except Exception:
            pass
    cands = sorted(
        (
            p
            for p in run_dir.glob("survey-*.md")
            if p.name != "survey-partial.md" and p.stat().st_size > 2000
        ),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _load_queries(query_file: Path, task_ids: list[int]) -> list[dict[str, Any]]:
    by_id: dict[int, dict[str, Any]] = {}
    for line in query_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        by_id[int(obj["id"])] = obj
    selected: list[dict[str, Any]] = []
    for qid in task_ids:
        if qid not in by_id:
            raise KeyError(f"Query id {qid} not found in {query_file}")
        selected.append(by_id[qid])
    return selected


def _write_manifest_and_queries(out_root: Path, queries: list[dict[str, Any]]) -> None:
    q_path = out_root / "query_20tasks_10zh_10en.jsonl"
    m_path = out_root / "sample_manifest.json"
    if not q_path.is_file():
        q_path.write_text(
            "\n".join(json.dumps(q, ensure_ascii=False) for q in queries) + "\n",
            encoding="utf-8",
        )
    if not m_path.is_file():
        zh_ids = [int(q["id"]) for q in queries if q.get("language") == "zh"]
        en_ids = [int(q["id"]) for q in queries if q.get("language") == "en"]
        manifest = {
            "schema_version": "seer-drb-20tasks-v1",
            "source_query_file": str(DEFAULT_BENCH_QUERY_FILE),
            "counts": {"zh": len(zh_ids), "en": len(en_ids), "total": len(queries)},
            "set_a_paper_10_ids": list(SET_A_IDS),
            "set_b_historical_10_ids": list(SET_B_IDS),
            "zh_ids": zh_ids,
            "en_ids": en_ids,
            "selected": [
                {
                    "id": int(q["id"]),
                    "language": q.get("language"),
                    "topic": q.get("topic"),
                    "prompt": q.get("prompt"),
                }
                for q in queries
            ],
        }
        m_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _export_drb_raw_jsonl(
    out_root: Path,
    model: str,
    queries: list[dict[str, Any]],
) -> dict[str, Any]:
    tag = _model_tag(model)
    arm_dir = out_root / "runs" / tag
    raw_dir = out_root / "data" / "test_data" / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / f"{tag}.jsonl"
    set_a_file = raw_dir / f"{tag}_setA_10.jsonl"

    records: list[dict[str, Any]] = []
    set_a_records: list[dict[str, Any]] = []
    per_task: list[dict[str, Any]] = []
    set_a_set = set(SET_A_IDS)

    for q in queries:
        qid = int(q["id"])
        run_dir = arm_dir / f"q_{qid:03d}_{q.get('language', 'unk')}"
        rep = _find_final_report(run_dir)
        tu_path = run_dir / "task_token_usage.json"
        models_used: list[str] = []
        tot_tok = 0
        if tu_path.is_file():
            try:
                tu = json.loads(tu_path.read_text(encoding="utf-8"))
                models_used = sorted((tu.get("by_model") or {}).keys())
                tot_tok = int((tu.get("totals") or {}).get("total_tokens") or 0)
            except Exception:
                pass
        if rep is not None:
            article = rep.read_text(encoding="utf-8")
            rec = {"id": qid, "prompt": q["prompt"], "article": article}
            records.append(rec)
            if qid in set_a_set:
                set_a_records.append(rec)
            per_task.append(
                {
                    "id": qid,
                    "language": q.get("language"),
                    "status": "done",
                    "report": rep.name,
                    "chars": len(article),
                    "models_used": models_used,
                    "total_tokens": tot_tok,
                }
            )
        else:
            per_task.append(
                {
                    "id": qid,
                    "language": q.get("language"),
                    "status": "pending_or_running",
                    "models_used": models_used,
                    "total_tokens": tot_tok,
                }
            )

    tmp_raw = raw_file.with_suffix(".jsonl.tmp")
    tmp_raw.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    tmp_raw.replace(raw_file)

    tmp_a = set_a_file.with_suffix(".jsonl.tmp")
    tmp_a.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in set_a_records)
        + ("\n" if set_a_records else ""),
        encoding="utf-8",
    )
    tmp_a.replace(set_a_file)

    done_zh = sum(1 for t in per_task if t["status"] == "done" and t["language"] == "zh")
    done_en = sum(1 for t in per_task if t["status"] == "done" and t["language"] == "en")
    progress = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "model_tag": tag,
        "done_total": len(records),
        "target_total": len(queries),
        "done_zh": done_zh,
        "done_en": done_en,
        "done_set_a": len(set_a_records),
        "raw_jsonl": str(raw_file),
        "set_a_jsonl": str(set_a_file),
        "tasks": per_task,
    }
    (out_root / f"live_progress_{tag}.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return progress


def _parse_env_file(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    kv: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[7:].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _load_embedding_env(out_root: Path, env_file: str = "") -> dict[str, str]:
    """Load multilingual OpenAI-compatible embedding config at runtime.

    Prefers Jina Embeddings v3 (https://api.jinaai.cn/v1, dim=1024) using the
    JINA_API_KEY already configured in SEER's .env so embedding requests never
    compete with external eval judge quotas.
    """
    env_candidates: list[Path] = []
    if env_file:
        env_candidates.append(Path(env_file))
    env_candidates.append(REPO_ROOT / ".env")
    for candidate in env_candidates:
        kv = _parse_env_file(candidate)
        jina_key = kv.get("JINA_API_KEY") or kv.get("JINA_READER_API_KEY") or ""
        if jina_key:
            base_url = (kv.get("JINA_EMBEDDING_BASE_URL") or "https://api.jinaai.cn/v1").strip().rstrip("/")
            return {
                "SURVEY_EMBEDDING_API_KEY": jina_key,
                "SURVEY_EMBEDDING_BASE_URL": base_url,
                "SURVEY_EMBEDDING_MODEL": kv.get("JINA_EMBEDDING_MODEL") or "jina-embeddings-v3",
                "SURVEY_EMBEDDING_DIMENSION": kv.get("JINA_EMBEDDING_DIMENSION") or "1024",
                "SURVEY_EMBEDDING_BATCH": "24",
                "SURVEY_EMBEDDING_CONCURRENCY": "3",
                "SURVEY_EMBEDDING_CACHE_DIR": str(out_root / "emb_cache"),
            }
    return {}


def build_drb_child_env(
    *,
    model: str,
    eval_model: str,
    out_root: Path,
    env_file: str,
    egress_proxy: str,
    target_words: int,
    max_leaves: int,
) -> dict[str, str]:
    child_env = dict(os.environ)
    if env_file:
        child_env["SURVEY_ENV_FILE"] = env_file
    child_env["SURVEY_ENV_OVERRIDE"] = "0"
    for role_var in (
        "WRITER_MODEL",
        "SEARCH_MODEL",
        "OUTLINE_MODEL",
        "MARKDOWN_MODEL",
        "CITATION_JUDGE_MODEL",
        "PAPER_SEARCH_SUMMARY_MODEL_NAME",
    ):
        child_env[role_var] = model
    child_env["EVAL_MODEL"] = eval_model

    # General-domain DeepResearch Bench adaptive (task-profile routed Web/DeepXiv) configuration
    child_env["SURVEY_DEEPSEEK_THINKING"] = "default"
    child_env["SURVEY_TASK_PROFILE_ENABLED"] = "1"
    child_env["SURVEY_AUTO_DEEPXIV_MODE"] = "auto"
    child_env["SURVEY_AUTO_ENABLE_DEEPXIV_SEARCH"] = "1"
    child_env["SURVEY_AUTO_SEED_USE_DEEPXIV"] = "1"
    child_env["SURVEY_AUTO_MIN_ACADEMIC_PAPERS"] = "0"
    child_env["SURVEY_AUTO_MIN_RECENT_PAPERS"] = "0"
    child_env["SURVEY_AUTO_NON_LEAF_MIN_ACADEMIC_PAPERS"] = "0"
    child_env["SURVEY_AUTO_NON_LEAF_MIN_RECENT_PAPERS"] = "0"
    child_env["SURVEY_AUTO_INJECT_COMMON_SECTIONS"] = "0"
    child_env["SURVEY_MM_RENDER_ENABLED"] = "0"
    child_env["SURVEY_MM_REVIEW_ENABLED"] = "0"
    child_env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "0"
    child_env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "1"

    # Seeding, pre-browsing, and tree scale tuned for high depth + high factual grounding
    child_env["SURVEY_AUTO_MIN_TOTAL_PAPERS"] = "350"
    child_env["SURVEY_AUTO_SECTION_MIN_PAPERS"] = "20"
    child_env["SURVEY_AUTO_SEED_SEARCH_TOP_K"] = "25"
    child_env["SURVEY_AUTO_SEED_SEARCH_CONCURRENCY"] = "4"
    child_env["SURVEY_AUTO_PREBROWSE_PER_LEAF"] = "7"
    child_env["SURVEY_AUTO_PREBROWSE_CONCURRENCY"] = "3"
    child_env["SURVEY_AUTO_MAX_TOTAL_LEAVES"] = str(max_leaves)
    child_env["SURVEY_AUTO_MAX_PLANNING_CALLS"] = "12"
    child_env["SURVEY_AUTO_MAX_EXPANDED_CHILDREN_L2"] = "3"
    child_env["SURVEY_TARGET_DOC_WORDS"] = str(target_words)

    # Stability, ReAct round budget, and calibrated grounding/polish settings
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["MAX_CHAT_RETRIES"] = "12"
    child_env["LLM_REQUEST_TIMEOUT"] = "180"
    child_env["SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES"] = "1"
    child_env["SURVEY_AUTO_DRAFT_MAX_ROUNDS"] = "8"
    child_env["SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS"] = "3"
    child_env["SURVEY_AUTO_DRAFT_MAX_TOKENS"] = "16384"
    child_env["SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY"] = "3"
    child_env["SURVEY_AUTO_CHILD_CONCURRENCY"] = "2"
    child_env["SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS"] = "4"
    child_env["SURVEY_CITATION_GROUNDING_COMPACT_EVIDENCE_CHARS"] = "900"
    child_env["SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS"] = "8192"
    child_env["SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS"] = "4096"
    child_env["SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS"] = "16384"
    child_env["SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS"] = "6"
    child_env["SURVEY_CITATION_GROUNDING_CONCURRENCY"] = "4"
    child_env["SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES"] = "1"
    child_env["SURVEY_POLISH_MAX_TOKENS"] = "12288"
    child_env["SURVEY_GLOBAL_POLISH_ENABLED"] = "0"

    child_env.update(_load_embedding_env(out_root, env_file=env_file))

    if egress_proxy:
        child_env["HTTPS_PROXY"] = egress_proxy
        child_env["HTTP_PROXY"] = egress_proxy
        child_env["NO_PROXY"] = "127.0.0.1,localhost"
        child_env["no_proxy"] = "127.0.0.1,localhost"
        for ca_candidate in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
            if Path(ca_candidate).is_file():
                child_env["SSL_CERT_FILE"] = ca_candidate
                child_env["REQUESTS_CA_BUNDLE"] = ca_candidate
                break
    return child_env


async def _run_single_task(
    *,
    model: str,
    eval_model: str,
    query: dict[str, Any],
    out_root: Path,
    env_file: str,
    egress_proxy: str,
    min_depth: int,
    max_depth: int,
    target_words: int,
    max_leaves: int,
    enable_global_restructure: bool = False,
) -> dict[str, Any]:
    qid = int(query["id"])
    lang = str(query.get("language") or "unk")
    prompt = str(query.get("prompt") or "").strip()
    tag = _model_tag(model)
    run_dir = out_root / "runs" / tag / f"q_{qid:03d}_{lang}"
    run_dir.mkdir(parents=True, exist_ok=True)

    existing_rep = _find_final_report(run_dir)
    if existing_rep is not None:
        print(f"[SKIP done] {model} | q_{qid:03d} ({lang}) -> {existing_rep.name}", flush=True)
        return {"id": qid, "language": lang, "model": model, "status": "reused", "report": str(existing_rep)}

    child_env = build_drb_child_env(
        model=model,
        eval_model=eval_model,
        out_root=out_root,
        env_file=env_file,
        egress_proxy=egress_proxy,
        target_words=target_words,
        max_leaves=max_leaves,
    )

    if (run_dir / "outline_tree.json").is_file() and (run_dir / "outline.json").is_file():
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "seer",
            "--stage",
            "draft",
            "--topic",
            prompt,
            "--outline-result",
            str(run_dir),
            "--no-multimodal-render",
            "--no-common-sections",
        ]
    else:
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "seer",
            "--stage",
            "pipeline",
            "--topic",
            prompt,
            "--min-depth",
            str(min_depth),
            "--max-depth",
            str(max_depth),
            "--exact-run-dir",
            str(run_dir),
            "--no-multimodal-render",
            "--no-common-sections",
            "--no-latex",
        ]
        if enable_global_restructure:
            cmd.append("--enable-global-restructure")

    log_path = run_dir / "runner.log"
    t0 = time.time()
    print(f"[START] {model} | q_{qid:03d} ({lang}) {prompt[:64]}", flush=True)
    with log_path.open("a", encoding="utf-8") as log_fp:
        log_fp.write(f"\n=== LAUNCH {time.strftime('%Y-%m-%d %H:%M:%S')} model={model} cmd={' '.join(cmd[:8])} ===\n")
        log_fp.flush()
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(REPO_ROOT),
            env=child_env,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
        )
        rc = await proc.wait()

    elapsed = round(time.time() - t0, 1)
    rep = _find_final_report(run_dir)
    ok = rc == 0 and rep is not None
    status = "ok" if ok else f"failed_rc_{rc}"
    print(f"[DONE {status}] {model} | q_{qid:03d} ({lang}) elapsed={elapsed}s", flush=True)
    return {
        "id": qid,
        "language": lang,
        "model": model,
        "status": status,
        "elapsed_sec": elapsed,
        "report": str(rep) if rep else "",
    }


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="Run refactored SEER on 20 DeepResearch Bench tasks (10 zh + 10 en)")
    parser.add_argument("--model", required=True, help="Backbone model name (e.g. glm-5.3-flash or deepseek-v4.1-flash)")
    parser.add_argument("--eval-model", default="", help="Cross-model judge name")
    parser.add_argument("--query-file", default=str(DEFAULT_BENCH_QUERY_FILE))
    parser.add_argument(
        "--task-ids",
        default=",".join(str(i) for i in DEFAULT_20_TASK_IDS),
        help="Comma-separated query IDs in execution order",
    )
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--target-words", type=int, default=28000)
    parser.add_argument("--max-leaves", type=int, default=28)
    parser.add_argument("--enable-global-restructure", action="store_true", help="Opt-in post-hoc global Markdown restructure (disabled by default since Judge_v already adjudicates the tree)")
    parser.add_argument("--no-global-restructure", action="store_true")
    parser.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    parser.add_argument("--egress-proxy", default="<HTTP_PROXY_URL>")
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "deepresearch_bench_10zh_10en_20261221"),
    )
    args = parser.parse_args()

    task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    queries = _load_queries(Path(args.query_file), task_ids)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    _write_manifest_and_queries(out_root, queries)

    eval_model = args.eval_model.strip() or (
        "deepseek-v4.1-flash" if "glm" in args.model.lower() else "glm-5.3-flash"
    )
    sem = asyncio.Semaphore(max(1, args.concurrency))

    # Initial export in case of resume
    _export_drb_raw_jsonl(out_root, args.model, queries)

    async def _job(q: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            res = await _run_single_task(
                model=args.model,
                eval_model=eval_model,
                query=q,
                out_root=out_root,
                env_file=args.env_file,
                egress_proxy=args.egress_proxy,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                target_words=args.target_words,
                max_leaves=args.max_leaves,
                enable_global_restructure=bool(args.enable_global_restructure and not args.no_global_restructure),
            )
            _export_drb_raw_jsonl(out_root, args.model, queries)
            return res

    results = await asyncio.gather(*[_job(q) for q in queries])
    progress = _export_drb_raw_jsonl(out_root, args.model, queries)
    print(
        f"\n[FINISHED] model={args.model} done={progress['done_total']}/{progress['target_total']} "
        f"(zh={progress['done_zh']}, en={progress['done_en']}, setA={progress['done_set_a']}/10)",
        flush=True,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
