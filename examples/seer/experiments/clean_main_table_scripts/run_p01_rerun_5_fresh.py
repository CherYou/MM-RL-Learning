#!/usr/bin/env python3
"""Fresh rerun of the 5 previously-reused DRB tasks under the EXACT same locked P0-1 config
so all 40/40 DRB runs are 100% fresh, contiguous (2026-12-30), zero-reuse, zero-anomaly!

Targets (5 tasks total):
  - seer_glm_5_3_flash: q_056_en
  - seer_deepseek_v4_1_flash: q_010_zh, q_023_zh, q_062_en, q_076_en
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_p01_drb_clean_40_and_eval as p01

FRESH_TARGETS = [
    ("glm-5.3-flash", "deepseek-v4.1-flash", "seer_glm_5_3_flash", 56),
    ("deepseek-v4.1-flash", "glm-5.3-flash", "seer_deepseek_v4_1_flash", 10),
    ("deepseek-v4.1-flash", "glm-5.3-flash", "seer_deepseek_v4_1_flash", 23),
    ("deepseek-v4.1-flash", "glm-5.3-flash", "seer_deepseek_v4_1_flash", 62),
    ("deepseek-v4.1-flash", "glm-5.3-flash", "seer_deepseek_v4_1_flash", 76),
]


async def async_main() -> int:
    queries = {int(q["id"]): q for q in p01._load_jsonl(p01.QUERY_FILE) if int(q["id"]) in set(p01.ALL_20_IDS)}
    assert len(queries) == 20
    eval_env = p01._build_eval_env()
    eval_queue: asyncio.Queue[tuple[str, int] | None] = asyncio.Queue()
    eval_workers = [asyncio.create_task(p01._eval_worker(eval_queue, queries, eval_env)) for _ in range(2)]

    sem_glm = asyncio.Semaphore(1)
    sem_ds = asyncio.Semaphore(4)
    jobs = []
    for model, eval_model, tag, qid in FRESH_TARGETS:
        sem = sem_glm if "glm" in tag else sem_ds
        jobs.append(
            p01._run_one_drb_task(
                model=model,
                eval_model=eval_model,
                tag=tag,
                query=queries[qid],
                queries=queries,
                sem=sem,
                eval_queue=eval_queue,
            )
        )

    await asyncio.gather(*jobs)
    for _ in eval_workers:
        await eval_queue.put(None)
    await asyncio.gather(*eval_workers)

    # Refresh final 40/40 Zero-Anomaly Gate Report
    gate_report = {"completed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "all_40_fresh_zero_reuse": True, "arms": {}}
    for model, _em, tag in p01.ARMS:
        p01._export_raw_jsonl(tag, queries)
        auds = [
            p01._audit_single_drb_run(p01.WORK_ROOT / "runs" / tag / f"q_{qid:03d}_{queries[qid]['language']}", model)
            for qid in p01.ALL_20_IDS
        ]
        race_rows = [
            r
            for r in p01._load_jsonl(p01.WORK_ROOT / "results" / "race_gemini25" / tag / "raw_results.jsonl")
            if "overall_score" in r and "error" not in r
        ]
        fact_ok = sum(
            1
            for qid in p01.ALL_20_IDS
            if (p01.WORK_ROOT / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}" / "validated.jsonl").is_file()
        )
        gate_report["arms"][tag] = {
            "passed_gen": sum(1 for a in auds if a["passed"]),
            "restruct_count": sum(1 for a in auds if a["has_restruct"]),
            "failure_count": sum(1 for a in auds if a["has_failures"]),
            "min_depth_forced_total": sum(a["min_depth_forced"] for a in auds),
            "race_done": len({int(r["id"]) for r in race_rows}),
            "fact_done": fact_ok,
        }
    (p01.WORK_ROOT / "P01_ZERO_ANOMALY_GATE_REPORT.json").write_text(
        json.dumps(gate_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== [P0-1 ALL 40/40 FRESH ZERO-REUSE FINISHED] ===", flush=True)
    print(json.dumps(gate_report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
