#!/usr/bin/env python3
"""Continuous resumable Kimi-k3.1-Pro Rubric + Citation evaluator for GLM-5.3-Flash,
Qwen3.5-35B-A3B, and Qwen3.8-27B runs on shared NFS.

Features:
- Scores ANY arm with >=1 completed survey immediately (min_ready=1) and automatically
  re-aggregates incrementally whenever additional topics finish later (100% cache reuse).
- Runs TWO independent lanes in parallel:
    * Lane A (Rubric, concurrency=3) -> writes <arm>/eval_kimi/deepsurvey/
    * Lane B (Citation NLI, topic_concurrency=3) -> writes citation_eval_kimi_20261218/<arm_id>/
- Prioritizes completing Qwen3.5-35B-A3B (SEER 14/15 + remaining baselines) first,
  then all Qwen3.8-27B baselines (75/75) + SEER (3/15), plus GLM-5.3-Flash check.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / 'external' / 'survey_eval'
REV_DIR = REPO_ROOT / "experiments/review_audit_20261214"
SEED_ROOT = REPO_ROOT / 'outputs' / 'seed_papers'

for p in (str(REV_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import deepsurvey_rubric_eval as ds_eval  # type: ignore
from run_baseline_kimi_eval import _streaming_call_api  # type: ignore
import run_citation_metrics_eval as cite_mod  # type: ignore

ds_eval.call_api = _streaming_call_api

_STAGE_LOCK = threading.Lock()
_SUMMARY_LOCK = threading.Lock()


def _stage_seer(seer_root: Path, staged_dir: Path) -> int:
    with _STAGE_LOCK:
        staged_dir.mkdir(parents=True, exist_ok=True)
        n = 0
        if not seer_root.is_dir():
            return 0
        for arm_sub in seer_root.glob("*_seer_refactored"):
            for d in sorted(arm_sub.iterdir()):
                if not d.is_dir():
                    continue
                ot = d / "outline_tree.json"
                mds = [
                    p
                    for p in sorted(d.glob("survey-*.md"))
                    if p.name != "survey-partial.md" and p.stat().st_size > 2000
                ]
                if not (ot.is_file() and mds):
                    continue
                try:
                    topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
                except Exception:
                    continue
                if not topic:
                    continue
                dst = staged_dir / f"{topic}.md"
                if dst.is_symlink() or dst.exists():
                    try:
                        if dst.is_symlink() and dst.resolve() == mds[-1].resolve():
                            n += 1
                            continue
                    except Exception:
                        pass
                    dst.unlink()
                dst.symlink_to(mds[-1])
                n += 1
        return n


def _rubric_done_count(eval_out: Path) -> int:
    jf = eval_out / "deepsurvey_rubric.json"
    if not jf.is_file():
        return 0
    try:
        return len(json.loads(jf.read_text(encoding="utf-8")).get("topics") or [])
    except Exception:
        return 0


def _cite_done_count(arm_id: str, cite_out: Path, existing_cite: dict[str, dict[str, Any]]) -> int:
    # Fast check 1: citation_quality.jsonl (1 JSON line per completed doc)
    jl = cite_out / "citation_quality.jsonl"
    if jl.is_file():
        try:
            cnt = sum(1 for ln in jl.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
            if cnt > 0:
                return cnt
        except Exception:
            pass
    # Fast check 2: global summary table
    rec = existing_cite.get(arm_id)
    if rec and int(rec.get("n") or 0) > 0 and (cite_out / "citation_quality.json").is_file():
        return int(rec.get("n") or 0)
    # Fallback: parse report JSON
    for name in ("citation_quality.json", "citation_eval.json", "deepsurvey_citation.json", "report.json", "summary.json"):
        jf = cite_out / name
        if jf.is_file():
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                return len(d.get("documents") or [])
            except Exception:
                pass
    return 0


def _run_rubric(label: str, gen_dir: Path, eval_out: Path, judge: str, api_key: str, api_url: str, concurrency: int = 3) -> None:
    eval_out.mkdir(parents=True, exist_ok=True)
    print(f"\n[RUBRIC START] {label} -> {eval_out}", flush=True)
    eval_code = f"""
import os, sys
sys.path.insert(0, '${SEER_REPO_ROOT}/experiments/review_audit_20261214')
sys.path.insert(0, str(EVAL_DIR))
import deepsurvey_rubric_eval as ds_eval
from run_baseline_kimi_eval import _streaming_call_api
ds_eval.call_api = _streaming_call_api
sys.argv = [
    'deepsurvey_rubric_eval.py',
    '--survey-dir', {str(gen_dir)!r},
    '--output-dir', {str(eval_out)!r},
    '--model', {judge!r},
    '--api-key', os.environ['WRITER_API_KEY'],
    '--api-url', os.environ['WRITER_BASE_URL'],
    '--concurrency', {str(concurrency)!r},
]
ds_eval.main()
"""
    env = dict(os.environ)
    env["WRITER_API_KEY"] = api_key
    env["WRITER_BASE_URL"] = api_url
    rc = subprocess.run([sys.executable, "-c", eval_code], env=env, check=False).returncode
    print(f"[RUBRIC DONE] {label} rc={rc} n={_rubric_done_count(eval_out)}", flush=True)


def _discover_targets(seed_map: dict[str, Path], shared_ev: Path, min_ready: int = 1) -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []

    def _add_seer(arm_id: str, label: str, s_root: Path, m_slug: str, ev_tag: str) -> None:
        s_staged = s_root / "generated_done"
        _stage_seer(s_root, s_staged)
        with _STAGE_LOCK:
            s_ev = cite_mod._prepare_evidence_dir(
                REPO_ROOT / "outputs/citation_eval_kimi_20261218" / f"_evidence_seer_{ev_tag}",
                seed_map,
                s_root / f"{m_slug}_seer_refactored",
            )
        targets.append({
            "id": arm_id,
            "label": label,
            "gen_dir": s_staged,
            "rubric_out": s_root / "eval_kimi/deepsurvey",
            "cite_out": REPO_ROOT / "outputs/citation_eval_kimi_20261218" / arm_id,
            "ev_dir": s_ev,
            "min_ready": min_ready,
        })

    def _add_base(arm_id: str, label: str, arm_dir: Path) -> None:
        targets.append({
            "id": arm_id,
            "label": label,
            "gen_dir": arm_dir / "generated",
            "rubric_out": arm_dir / "eval_kimi/deepsurvey",
            "cite_out": REPO_ROOT / "outputs/citation_eval_kimi_20261218" / arm_id,
            "ev_dir": shared_ev,
            "min_ready": min_ready,
        })

    # Priority 0: SEER (DeepSeek-V4.1-Flash) — actively resuming 8/15 -> 15/15
    _add_seer(
        "seer_deepseek_best",
        "SEER (DeepSeek-V4.1-Flash)",
        REPO_ROOT / "outputs/main_table_glm53_best_20261217",
        "glm-5_3-flash",
        "deepseek",
    )

    # Priority 1: Qwen3.5-35B-A3B (SEER 14/15 FIRST, then remaining baselines)
    b_q35 = REPO_ROOT / "outputs/baselines_qwen35_35b_a3b_20261220"
    _add_seer("seer_qwen35_35b_a3b", "SEER (Qwen3.5-35B-A3B)", REPO_ROOT / "outputs/main_table_qwen35_35b_a3b_20261220", "Qwen3_5-35B-A3B", "qwen35_35b_a3b")
    for bname, bdisp in (
        ("surveyx", "SurveyX"),
        ("lira", "LiRA"),
        ("surveyforge", "SurveyForge"),
        ("autosurvey", "AutoSurvey"),
        ("surveygen", "SurveyGen"),
    ):
        _add_base(f"{bname}_qwen35_35b_a3b", f"{bdisp} (Qwen3.5-35B-A3B)", b_q35 / f"{bname}_Qwen3_5-35B-A3B")

    # Priority 2: Qwen3.8-27B (all 5 completed 15/15 baselines + SEER 3/15)
    b_q38 = REPO_ROOT / "outputs/baselines_qwen38_27b_20261220"
    for bname, bdisp in (
        ("autosurvey", "AutoSurvey"),
        ("surveyforge", "SurveyForge"),
        ("surveygen", "SurveyGen"),
        ("surveyx", "SurveyX"),
        ("lira", "LiRA"),
    ):
        _add_base(f"{bname}_qwen38_27b", f"{bdisp} (Qwen3.8-27B)", b_q38 / f"{bname}_Qwen3_8-27B")
    _add_seer("seer_qwen38_27b", "SEER (Qwen3.8-27B)", REPO_ROOT / "outputs/main_table_qwen38_27b_20261220", "Qwen3_8-27B", "qwen38_27b")

    # Priority 3: GLM-5.3-Flash (safety verification — all 6 already 15/15)
    b_glm = REPO_ROOT / "outputs/baselines_glm53_15topics_20261217"
    for bname, bdisp in (
        ("autosurvey", "AutoSurvey"),
        ("surveyforge", "SurveyForge"),
        ("surveyx", "SurveyX"),
        ("lira", "LiRA"),
        ("surveygen", "SurveyGen"),
    ):
        _add_base(f"{bname}_glm53", f"{bdisp} (GLM-5.3-Flash)", b_glm / f"{bname}_glm-5_3-flash")
    _add_seer("seer_glm53_true", "SEER (GLM-5.3-Flash)", REPO_ROOT / "outputs/main_table_glm53_true_20261218", "glm-5_3-flash", "glm53")

    return targets


def _count_ready(gen_dir: Path) -> int:
    if not gen_dir.is_dir():
        return 0
    return len([p for p in gen_dir.glob("*.md") if p.is_file() and p.stat().st_size > 2000])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default="kimi-k3.1-pro")
    ap.add_argument("--watch", action="store_true", help="Keep polling until all targets are scored")
    ap.add_argument("--poll-sec", type=int, default=120)
    ap.add_argument("--min-ready", type=int, default=1, help="Minimum completed .md surveys required to score an arm")
    ap.add_argument("--rubric-concurrency", type=int, default=3)
    ap.add_argument("--cite-concurrency", type=int, default=3)
    ap.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    args = ap.parse_args()

    env_vals = dotenv_values(args.env_file) if os.path.isfile(args.env_file) else {}
    api_key = os.getenv("WRITER_API_KEY") or env_vals.get("WRITER_API_KEY") or ""
    api_url = os.getenv("WRITER_BASE_URL") or env_vals.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1"
    if not api_key:
        raise SystemExit("Missing WRITER_API_KEY")

    cite_root = REPO_ROOT / "outputs/citation_eval_kimi_20261218"
    cite_root.mkdir(parents=True, exist_ok=True)
    seed_map = cite_mod._discover_seed_papers(SEED_ROOT)
    shared_ev = cite_mod._prepare_evidence_dir(cite_root / "_evidence_shared", seed_map)

    summary_json = cite_root / "citation_scores_summary.json"
    existing_cite: dict[str, dict[str, Any]] = {}
    if summary_json.is_file():
        try:
            for r in json.loads(summary_json.read_text(encoding="utf-8")).get("arms", []):
                existing_cite[r["arm_id"]] = r
        except Exception:
            pass

    print(
        f"[EVAL WATCHER] Parallel 2-lane startup: judge={args.judge_model} min_ready={args.min_ready} "
        f"rubric_conc={args.rubric_concurrency} cite_conc={args.cite_concurrency}",
        flush=True,
    )

    def _rubric_lane() -> None:
        while True:
            targets = _discover_targets(seed_map, shared_ev, min_ready=args.min_ready)
            did_work = False
            for t in targets:
                ready = _count_ready(t["gen_dir"])
                if ready < t["min_ready"]:
                    continue
                rub_n = _rubric_done_count(t["rubric_out"])
                if rub_n < ready:
                    did_work = True
                    try:
                        _run_rubric(
                            f"{t['label']} ({ready} topics)",
                            t["gen_dir"],
                            t["rubric_out"],
                            args.judge_model,
                            api_key,
                            api_url,
                            concurrency=args.rubric_concurrency,
                        )
                    except Exception as exc:
                        print(f"[RUBRIC ERR] {t['label']}: {type(exc).__name__}: {exc}", flush=True)
            if not args.watch:
                break
            if not did_work:
                print(f"[RUBRIC LANE] All ready arms scored; sleeping {args.poll_sec}s...", flush=True)
                time.sleep(args.poll_sec)

    def _citation_lane() -> None:
        while True:
            targets = _discover_targets(seed_map, shared_ev, min_ready=args.min_ready)
            did_work = False
            for t in targets:
                ready = _count_ready(t["gen_dir"])
                if ready < t["min_ready"]:
                    continue
                cite_n = _cite_done_count(t["id"], t["cite_out"], existing_cite)
                if cite_n < ready:
                    did_work = True
                    try:
                        row = cite_mod._evaluate_arm(
                            arm_id=t["id"],
                            label=t["label"],
                            survey_dir=t["gen_dir"],
                            evidence_dir=t["ev_dir"],
                            output_dir=t["cite_out"],
                            model=args.judge_model,
                            api_key=api_key,
                            api_url=api_url,
                            topic_concurrency=args.cite_concurrency,
                            batch_size=12,
                        )
                        if row is not None:
                            with _SUMMARY_LOCK:
                                existing_cite[t["id"]] = row
                                cite_mod._write_summary(cite_root, list(existing_cite.values()), args.judge_model)
                    except Exception as exc:
                        print(f"[CITATION ERR] {t['label']}: {type(exc).__name__}: {exc}", flush=True)
            if not args.watch:
                break
            if not did_work:
                print(f"[CITATION LANE] All ready arms scored; sleeping {args.poll_sec}s...", flush=True)
                time.sleep(args.poll_sec)

    t_rub = threading.Thread(target=_rubric_lane, name="rubric_lane", daemon=False)
    t_cit = threading.Thread(target=_citation_lane, name="citation_lane", daemon=False)
    t_rub.start()
    t_cit.start()
    t_rub.join()
    t_cit.join()
    print("[EVAL WATCHER] All targets scored!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
