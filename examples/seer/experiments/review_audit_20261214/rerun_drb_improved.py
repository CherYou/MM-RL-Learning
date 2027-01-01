#!/usr/bin/env python3
"""Safe staging-and-swap rerunner for DeepResearch Bench tasks after general SEER fixes.

Runs specified task IDs into `runs_v2/<tag>/q_<id>_<lang>` without disturbing live
progress or existing reports. Only when a task finishes cleanly (`rc == 0` with a
valid final `survey-*.md`) does it:
  1. Archive the previous `runs/<tag>/q_<id>_<lang>` into `runs_v1_archive/<tag>/`.
  2. Move the new run directory into `runs/<tag>/q_<id>_<lang>`.
  3. Re-export `data/test_data/raw_data/<tag>.jsonl` and `live_progress_<tag>.json`.
  4. Archive and clear ONLY that task ID from `cleaned_data/<tag>.jsonl`,
     `results/race_gemini25/<tag>/raw_results.jsonl`, and
     `results/fact_gemini25/<tag>/by_task/q_<id>` so the eval watcher re-scores
     the newly generated report automatically.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_drb_20tasks as base_runner  # noqa: E402


def _remove_id_from_jsonl(path: Path, qid: int, backup_path: Path | None = None) -> int:
    if not path.is_file():
        return 0
    kept: list[str] = []
    removed: list[str] = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if int(obj.get("id", -1)) == qid:
                removed.append(s)
                continue
        except Exception:
            pass
        kept.append(s)
    if removed:
        if backup_path is not None:
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            with backup_path.open("a", encoding="utf-8") as bf:
                for r in removed:
                    bf.write(r + "\n")
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        tmp.replace(path)
    return len(removed)


async def _run_staged_task(
    *,
    model: str,
    eval_model: str,
    query: dict[str, Any],
    out_root: Path,
    all_queries: list[dict[str, Any]],
    env_file: str,
    egress_proxy: str,
    min_depth: int,
    max_depth: int,
    target_words: int,
    max_leaves: int,
    enable_global_restructure: bool = False,
    fresh: bool = False,
) -> dict[str, Any]:
    qid = int(query["id"])
    lang = str(query.get("language") or "unk")
    prompt = str(query.get("prompt") or "").strip()
    tag = base_runner._model_tag(model)

    stage_dir = out_root / "runs_v2" / tag / f"q_{qid:03d}_{lang}"
    if fresh and stage_dir.exists():
        shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)

    child_env = base_runner.build_drb_child_env(
        model=model,
        eval_model=eval_model,
        out_root=out_root,
        env_file=env_file,
        egress_proxy=egress_proxy,
        target_words=target_words,
        max_leaves=max_leaves,
    )

    if (stage_dir / "outline_tree.json").is_file() and (stage_dir / "outline.json").is_file():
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
            str(stage_dir),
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
            str(stage_dir),
            "--no-multimodal-render",
            "--no-common-sections",
            "--no-latex",
        ]
        if enable_global_restructure:
            cmd.append("--enable-global-restructure")
    log_path = stage_dir / "runner.log"
    t0 = time.time()
    print(f"[RERUN v2 START] {model} | q_{qid:03d} ({lang}) {prompt[:64]}", flush=True)
    with log_path.open("a", encoding="utf-8") as log_fp:
        log_fp.write(f"\n=== RERUN v2 {time.strftime('%Y-%m-%d %H:%M:%S')} model={model} ===\n")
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
    rep = base_runner._find_final_report(stage_dir)
    if rc != 0 or rep is None:
        print(f"[RERUN v2 FAIL] {model} | q_{qid:03d} rc={rc} elapsed={elapsed}s", flush=True)
        return {"id": qid, "status": f"failed_rc_{rc}", "elapsed_sec": elapsed}

    # Swap staged v2 run into active runs/<tag>/q_<id>_<lang> after archiving v1
    live_dir = out_root / "runs" / tag / f"q_{qid:03d}_{lang}"
    archive_dir = out_root / "runs_v1_archive" / tag / f"q_{qid:03d}_{lang}_{time.strftime('%Y%m%d_%H%M%S')}"
    archive_dir.parent.mkdir(parents=True, exist_ok=True)
    if live_dir.exists():
        shutil.move(str(live_dir), str(archive_dir))
    shutil.move(str(stage_dir), str(live_dir))

    # Re-export DRB raw JSONL & live progress
    base_runner._export_drb_raw_jsonl(out_root, model, all_queries)

    # Clear cached cleaned_data, RACE result (with v1 backup), and FACT dir so eval watcher re-scores it
    cleaned_f = out_root / "data" / "test_data" / "cleaned_data" / f"{tag}.jsonl"
    race_f = out_root / "results" / "race_gemini25" / tag / "raw_results.jsonl"
    race_bk = out_root / "results" / "race_gemini25" / tag / "raw_results_v1_backup.jsonl"
    _remove_id_from_jsonl(cleaned_f, qid)
    _remove_id_from_jsonl(race_f, qid, backup_path=race_bk)
    fact_qdir = out_root / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}"
    if fact_qdir.is_dir():
        shutil.rmtree(fact_qdir, ignore_errors=True)

    new_rep = base_runner._find_final_report(live_dir)
    new_chars = len(new_rep.read_text(encoding="utf-8", errors="ignore")) if new_rep else 0
    print(f"[RERUN v2 SWAPPED] {model} | q_{qid:03d} ({lang}) elapsed={elapsed}s chars={new_chars}", flush=True)
    return {"id": qid, "status": "swapped", "elapsed_sec": elapsed, "chars": new_chars}


async def async_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--task-ids", required=True, help="Comma-separated IDs to rerun")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--max-depth", type=int, default=3)
    parser.add_argument("--target-words", type=int, default=28000)
    parser.add_argument("--max-leaves", type=int, default=28)
    parser.add_argument("--enable-global-restructure", action="store_true")
    parser.add_argument("--no-global-restructure", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Remove existing runs_v2 stage dir before launching")
    parser.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    parser.add_argument("--egress-proxy", default="<HTTP_PROXY_URL>")
    parser.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs" / "deepresearch_bench_10zh_10en_20261221"),
    )
    args = parser.parse_args()

    out_root = Path(args.output_root)
    all_queries = base_runner._load_queries(base_runner.DEFAULT_BENCH_QUERY_FILE, list(base_runner.DEFAULT_20_TASK_IDS))
    target_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    target_queries = base_runner._load_queries(base_runner.DEFAULT_BENCH_QUERY_FILE, target_ids)
    eval_model = "deepseek-v4.1-flash" if "glm" in args.model.lower() else "glm-5.3-flash"

    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def _job(q: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            return await _run_staged_task(
                model=args.model,
                eval_model=eval_model,
                query=q,
                out_root=out_root,
                all_queries=all_queries,
                env_file=args.env_file,
                egress_proxy=args.egress_proxy,
                min_depth=args.min_depth,
                max_depth=args.max_depth,
                target_words=args.target_words,
                max_leaves=args.max_leaves,
                enable_global_restructure=bool(args.enable_global_restructure and not args.no_global_restructure),
                fresh=args.fresh,
            )

    res = await asyncio.gather(*[_job(q) for q in target_queries])
    print("[RERUN v2 ALL DONE]", json.dumps(res, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(async_main())
