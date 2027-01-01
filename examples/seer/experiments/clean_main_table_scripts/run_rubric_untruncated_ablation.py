#!/usr/bin/env python3
"""Controlled Diagnostic Experiment: Standard 160k vs. Untruncated (--max-chars 0) Stage-2
Hierarchical Rubric Aggregation across all 5 Plan B Arms (DeepSeek-V4.1-Flash, 7 DSB Topics,
Judge: kimi-k3.1-pro).

Controls:
  - Reuses the EXACT cached Stage-1 `sections/` evaluations verbatim (0 Stage-1 variance!),
    isolating ONLY the effect of lifting `aggregation_max_chars` from 160,000 -> 0 (unbounded).
  - Runs completely outside `experiments/results_archive/dsb_15topics_main/` so Table 1 & Table 2
    main numbers remain 100% untouched under the unified 160k protocol.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[2]
EVAL_SCRIPT = SEER_REPO / "external" / "survey_eval" / "deepsurvey_rubric_eval.py"
RUNNER_ENV = Path(__file__).resolve().parents[2] / '.env'

DSB_MAIN_DS = SEER_REPO / "experiments" / "results_archive" / "dsb_15topics_main" / "seer_deepseek_v4_1_flash"
P02_EVAL_DS = Path(__file__).resolve().parents[2] / 'outputs' / 'clean_main_table_20261229' / 'p02_dsb_leaf_repair' / 'eval_kimi' / 'seer_deepseek_v4_1_flash' / 'deepsurvey_rubric'
PLANB_RUNS = Path(__file__).resolve().parents[2] / 'outputs' / 'plan_b_e2e_ablation' / 'dsb_7topics'
PLANB_EVAL = SEER_REPO / "experiments" / "results_archive" / "e2e_component_ablation" / "eval_kimi_dsb"
WORK_ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'clean_main_table_20261229' / 'rubric_maxchars_ablation_20261230'

DSB_7_MAP = {
    "02_lactic_acid_bacteria_and_bacteriocins": "Lactic Acid Bacteria and Bacteriocins",
    "03_dietary_sugars_and_body_weight_in_randomised_controlled_": "Dietary Sugars and Body Weight in Randomised Controlled Trials",
    "04_flavonoids_and_phenolic_compounds_from_medicinal_plants": "Flavonoids and Phenolic Compounds from Medicinal Plants",
    "06_technology_delivered_interventions_for_youth_depression_": "Technology-Delivered Interventions for Youth Depression and Anxiety",
    "09_3d_gaussian_splatting": "3D Gaussian Splatting",
    "11_instruction_tuning_for_llms": "Instruction Tuning for LLMs",
    "14_llms_in_medicine": "LLMs in Medicine",
}

ARMS = [
    ("seer_full", "Full SEER"),
    ("deepseek-v4_1-flash__single_react", "Single ReAct (w/o Recursion)"),
    ("deepseek-v4_1-flash__wo_backtracking", "SEER w/o Backtracking"),
    ("deepseek-v4_1-flash__global_md_rewrite", "Global MD Rewrite"),
    ("deepseek-v4_1-flash__wo_self_critique", "SEER w/o Self-Critique"),
]


def _parse_env(p: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _find_survey_md(td: Path) -> Path:
    cands = sorted(
        (p for p in td.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 2000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    assert cands, f"No survey-*.md found in {td}"
    return cands[0]


def _stage_arm(arm_id: str) -> tuple[Path, Path]:
    staged = WORK_ROOT / "staged_md" / arm_id
    out_dir = WORK_ROOT / "eval_untruncated" / arm_id
    staged.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sec_dst = out_dir / "sections"
    sec_dst.mkdir(parents=True, exist_ok=True)

    if arm_id == "seer_full":
        for tdir, topic in DSB_7_MAP.items():
            md = _find_survey_md(DSB_MAIN_DS / "topics" / tdir)
            shutil.copy2(md, staged / f"{topic}.md")
        # Copy original 15-topic sections first, then overlay the 3 P0-2 repaired sections!
        orig_sec = DSB_MAIN_DS / "eval_kimi" / "deepsurvey" / "sections"
        p02_sec = P02_EVAL_DS / "sections"
        for src_root in (orig_sec, p02_sec):
            if src_root.is_dir():
                for sub in src_root.iterdir():
                    if sub.is_dir():
                        dst_sub = sec_dst / sub.name
                        if dst_sub.exists():
                            shutil.rmtree(dst_sub)
                        shutil.copytree(sub, dst_sub, copy_function=shutil.copy2)
    else:
        for tdir, topic in DSB_7_MAP.items():
            md = _find_survey_md(PLANB_RUNS / arm_id / tdir)
            shutil.copy2(md, staged / f"{topic}.md")
        src_sec = PLANB_EVAL / arm_id / "deepsurvey_rubric" / "sections"
        assert src_sec.is_dir(), f"Missing sections cache: {src_sec}"
        for sub in src_sec.iterdir():
            if sub.is_dir():
                dst_sub = sec_dst / sub.name
                if not dst_sub.exists():
                    shutil.copytree(sub, dst_sub, copy_function=shutil.copy2)
    return staged, out_dir


async def _run_arm(arm_id: str, label: str, api_key: str, api_url: str, sem: asyncio.Semaphore) -> dict[str, Any]:
    async with sem:
        staged, out_dir = _stage_arm(arm_id)
        rub_out = out_dir / "deepsurvey_rubric.json"
        if not rub_out.is_file():
            env = dict(os.environ)
            env["PYTHONUNBUFFERED"] = "1"
            for pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                env.pop(pv, None)
            helper = (
                "import sys; "
                r"sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'external' / 'survey_eval')); "
                r"sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'experiments' / 'review_audit_20261214')); "
                "import deepsurvey_rubric_eval as d; "
                "from run_baseline_kimi_eval import _streaming_call_api; "
                "d.call_api = _streaming_call_api; "
                "sys.argv = ['deepsurvey_rubric_eval.py'] + sys.argv[1:]; "
                "d.main()"
            )
            cmd = [
                sys.executable, "-u", "-c", helper,
                "--survey-dir", str(staged),
                "--output-dir", str(out_dir),
                "--model", "kimi-k3.1-pro",
                "--api-key", api_key,
                "--api-url", api_url,
                "--max-chars", "0",
                "--section-max-chars", "60000",
                "--max-core-tables", "-1",
                "--concurrency", "2",
            ]
            t0 = time.time()
            print(f"[DIAG START] {arm_id} (--max-chars 0, reusing Stage-1 cache)...", flush=True)
            proc = await asyncio.create_subprocess_exec(*cmd, env=env)
            rc = await proc.wait()
            if rc != 0:
                raise RuntimeError(f"deepsurvey_rubric_eval.py failed for {arm_id} rc={rc}")
            print(f"[DIAG DONE] {arm_id} in {time.time() - t0:.1f}s", flush=True)
        return {"arm_id": arm_id, "label": label, "rubric": json.loads(rub_out.read_text(encoding="utf-8"))}


def _extract_arm_metrics(rub_obj: dict[str, Any], topics_set: set[str]) -> dict[str, Any]:
    docs = [t for t in rub_obj["topics"] if t["topic"] in topics_set]
    assert len(docs) == 7, f"Expected 7 topics, got {len(docs)}"
    wt10 = round(2.0 * statistics.mean(float(d["weighted_total"]) for d in docs), 2)
    core10 = round(2.0 * statistics.mean(float(d["groups"]["core_quality"]["score"]) for d in docs), 2)
    writ10 = round(2.0 * statistics.mean(float(d["groups"]["writing_quality"]["score"]) for d in docs), 2)
    depth10 = round(2.0 * statistics.mean(float(d["groups"]["content_depth"]["score"]) for d in docs), 2)
    org10 = round(2.0 * statistics.mean(float(d["groups"]["core_quality"]["sub_dimensions"]["organization"]["score"]) for d in docs), 2)
    read10 = round(2.0 * statistics.mean(float(d["groups"]["writing_quality"]["sub_dimensions"]["readability"]["score"]) for d in docs), 2)
    agg_chars = [int((d.get("hierarchical_evaluation") or {}).get("aggregation_context_chars", 0)) for d in docs]
    cache_hits = sum(int((d.get("hierarchical_evaluation") or {}).get("section_cache_hits", 0)) for d in docs)
    chunks = sum(int((d.get("hierarchical_evaluation") or {}).get("section_chunk_count", 0)) for d in docs)
    per_t = {
        d["topic"]: {
            "wt10": round(2.0 * float(d["weighted_total"]), 2),
            "core10": round(2.0 * float(d["groups"]["core_quality"]["score"]), 2),
            "writ10": round(2.0 * float(d["groups"]["writing_quality"]["score"]), 2),
            "depth10": round(2.0 * float(d["groups"]["content_depth"]["score"]), 2),
            "org10": round(2.0 * float(d["groups"]["core_quality"]["sub_dimensions"]["organization"]["score"]), 2),
            "read10": round(2.0 * float(d["groups"]["writing_quality"]["sub_dimensions"]["readability"]["score"]), 2),
            "agg_chars": int((d.get("hierarchical_evaluation") or {}).get("aggregation_context_chars", 0)),
        }
        for d in docs
    }
    return {
        "wt10": wt10,
        "core10": core10,
        "writ10": writ10,
        "depth10": depth10,
        "org10": org10,
        "read10": read10,
        "agg_chars_mean": int(round(statistics.mean(agg_chars))),
        "agg_chars_max": max(agg_chars),
        "section_cache_hits": cache_hits,
        "section_chunks_total": chunks,
        "per_topic": per_t,
    }


async def async_main() -> int:
    kv = _parse_env(RUNNER_ENV)
    api_key = kv.get("EVAL_API_KEY") or kv.get("WRITER_API_KEY") or kv.get("OPENAI_API_KEY") or ""
    api_url = (kv.get("EVAL_BASE_URL") or kv.get("WRITER_BASE_URL") or "https://api.openai-compatible.invalid/v1").rstrip("/")
    assert api_key, "Missing EVAL_API_KEY / WRITER_API_KEY in .env"

    sem = asyncio.Semaphore(2)
    res_list = await asyncio.gather(*[_run_arm(aid, lbl, api_key, api_url, sem) for aid, lbl in ARMS])

    topics_set = set(DSB_7_MAP.values())
    orig_sources = {
        "seer_full": DSB_MAIN_DS / "deepsurvey_rubric.json",
        "deepseek-v4_1-flash__single_react": PLANB_EVAL / "deepseek-v4_1-flash__single_react" / "deepsurvey_rubric" / "deepsurvey_rubric.json",
        "deepseek-v4_1-flash__wo_backtracking": PLANB_EVAL / "deepseek-v4_1-flash__wo_backtracking" / "deepsurvey_rubric" / "deepsurvey_rubric.json",
        "deepseek-v4_1-flash__global_md_rewrite": PLANB_EVAL / "deepseek-v4_1-flash__global_md_rewrite" / "deepsurvey_rubric" / "deepsurvey_rubric.json",
        "deepseek-v4_1-flash__wo_self_critique": PLANB_EVAL / "deepseek-v4_1-flash__wo_self_critique" / "deepsurvey_rubric" / "deepsurvey_rubric.json",
    }

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "model": "kimi-k3.1-pro", "arms": []}
    lines = [
        "# Diagnostic Comparison: Standard 160k Cap vs. Untruncated (`--max-chars 0`) Hierarchical Rubric Aggregation",
        "",
        "Same 7 DSB topics, same `kimi-k3.1-pro` judge, **100% identical cached Stage-1 section evaluations** (isolating Stage-2 aggregation truncation only).",
        "",
        "| Arm | Agg Chars (160k -> Unbounded) | WT-10 (160k -> Unb., Δ) | Core (Δ) | Writ (Δ) | Depth (Δ) | Org (Δ) | Read (Δ) | Cache Hits |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in res_list:
        aid = item["arm_id"]
        lbl = item["label"]
        old_m = _extract_arm_metrics(json.loads(orig_sources[aid].read_text(encoding="utf-8")), topics_set)
        new_m = _extract_arm_metrics(item["rubric"], topics_set)
        d_wt = round(new_m["wt10"] - old_m["wt10"], 2)
        d_c = round(new_m["core10"] - old_m["core10"], 2)
        d_w = round(new_m["writ10"] - old_m["writ10"], 2)
        d_d = round(new_m["depth10"] - old_m["depth10"], 2)
        d_o = round(new_m["org10"] - old_m["org10"], 2)
        d_r = round(new_m["read10"] - old_m["read10"], 2)
        report["arms"].append({"arm_id": aid, "label": lbl, "cap_160k": old_m, "untruncated": new_m, "delta": {"wt10": d_wt, "core10": d_c, "writ10": d_w, "depth10": d_d, "org10": d_o, "read10": d_r}})
        lines.append(
            f"| **{lbl}** | {old_m['agg_chars_mean']//1000}k -> {new_m['agg_chars_mean']//1000}k (max {new_m['agg_chars_max']//1000}k) | {old_m['wt10']:.2f} -> **{new_m['wt10']:.2f}** ({d_wt:+.2f}) | {new_m['core10']:.2f} ({d_c:+.2f}) | {new_m['writ10']:.2f} ({d_w:+.2f}) | {new_m['depth10']:.2f} ({d_d:+.2f}) | {new_m['org10']:.2f} ({d_o:+.2f}) | {new_m['read10']:.2f} ({d_r:+.2f}) | {new_m['section_cache_hits']}/{new_m['section_chunks_total']} |"
        )

    (WORK_ROOT / "RUBRIC_MAXCHARS_160K_VS_UNTRUNCATED_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (WORK_ROOT / "RUBRIC_MAXCHARS_160K_VS_UNTRUNCATED_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
