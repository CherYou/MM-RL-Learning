#!/usr/bin/env python3
"""Unified Kimi-k3.1-Pro Rubric & Citation NLI Evaluator + DRB Set A Exporter for Plan A & Plan B.

Reuses the exact migrated `survey_eval/deepsurvey_rubric_eval.py` and `deepsurvey_citation_eval.py`
harness from `external/survey_eval` so all Plan A & Plan B DSB scores are 100% comparable
to the main table and baselines under the identical `kimi-k3.1-pro` judge.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[1]
EXP_ROOT = Path(__file__).resolve().parents[1] / 'outputs'
SURVEY_EVAL_DIR = Path(__file__).resolve().parents[1] / 'external' / 'survey_eval'
REV_DIR = Path(__file__).resolve().parents[1] / 'experiments' / 'review_audit_20261214'
DRB_QUERY_FILE = Path(__file__).resolve().parents[1] / 'external' / 'deep_research_bench' / 'data' / 'prompt_data' / 'query.jsonl'


def _load_kimi_creds() -> tuple[str, str]:
    api_key = os.getenv("EVAL_API_KEY") or os.getenv("WRITER_API_KEY") or ""
    api_url = os.getenv("EVAL_BASE_URL") or os.getenv("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1"
    for ln in (SEER_REPO / ".env").read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            k, v = k.strip(), v.strip().strip('"').strip("'")
            if k == "EVAL_API_KEY" and v:
                api_key = v
            elif k == "WRITER_API_KEY" and v and not api_key:
                api_key = v
            elif k == "EVAL_BASE_URL" and v:
                api_url = v
            elif k == "WRITER_BASE_URL" and v and api_url == "https://api.openai-compatible.example/v1":
                api_url = v
    assert api_key, "Missing WRITER_API_KEY / EVAL_API_KEY in SEER/.env"
    return api_key, api_url.rstrip("/")


def _find_final_md(run_dir: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    cands = sorted(
        (p for p in run_dir.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 2000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _stage_arm_for_eval(arm_dir: Path, staged_dir: Path) -> int:
    staged_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for td in sorted(arm_dir.iterdir()):
        if not td.is_dir():
            continue
        md = _find_final_md(td)
        ot = td / "outline_tree.json"
        if not (md and ot.is_file()):
            continue
        try:
            topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
        except Exception:
            continue
        if not topic:
            continue
        dst = staged_dir / f"{topic}.md"
        dst.write_text(md.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
        # Also stage papers.jsonl for citation NLI
        pj = td / "papers.jsonl"
        if pj.is_file():
            ev_dir = staged_dir.parent / "_evidence"
            ev_dir.mkdir(parents=True, exist_ok=True)
            (ev_dir / f"{topic}.papers.jsonl").write_bytes(pj.read_bytes())
        n += 1
    return n


def export_plan_b_drb_setA() -> dict[str, int]:
    drb_root = EXP_ROOT / "plan_b_e2e_ablation" / "drb_setA_10tasks"
    out_raw = EXP_ROOT / "plan_b_e2e_ablation" / "drb_setA_exported_jsonl"
    out_raw.mkdir(parents=True, exist_ok=True)
    queries = {}
    for ln in DRB_QUERY_FILE.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            o = json.loads(ln)
            queries[int(o["id"])] = o

    counts: dict[str, int] = {}
    if not drb_root.is_dir():
        return counts
    for arm_d in sorted(drb_root.iterdir()):
        if not arm_d.is_dir():
            continue
        rows = []
        for qdir in sorted(arm_d.iterdir()):
            if not qdir.is_dir() or not qdir.name.startswith("q_"):
                continue
            md = _find_final_md(qdir)
            if not md:
                continue
            qid = int(qdir.name.split("_")[1])
            q = queries.get(qid, {})
            rows.append({
                "id": qid,
                "prompt": q.get("prompt", ""),
                "article": md.read_text(encoding="utf-8", errors="ignore"),
            })
        if rows:
            out_f = out_raw / f"plan_b_{arm_d.name}.jsonl"
            out_f.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        counts[arm_d.name] = len(rows)
    return counts


def run_rubric_for_arm(arm_name: str, arm_dir: Path, eval_out: Path, with_citation: bool = True) -> dict[str, Any]:
    staged = eval_out / "_staged"
    n = _stage_arm_for_eval(arm_dir, staged)
    if n == 0:
        return {"arm": arm_name, "n": 0, "status": "empty"}
    rubric_out = eval_out / "deepsurvey_rubric"
    rubric_out.mkdir(parents=True, exist_ok=True)
    for p in (str(REV_DIR), str(SURVEY_EVAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import deepsurvey_rubric_eval as ds_eval  # type: ignore
    from run_baseline_kimi_eval import _streaming_call_api  # type: ignore

    ds_eval.call_api = _streaming_call_api
    api_key, api_url = _load_kimi_creds()

    old_argv = sys.argv
    try:
        sys.argv = [
            "deepsurvey_rubric_eval.py",
            "--survey-dir", str(staged),
            "--output-dir", str(rubric_out),
            "--model", "kimi-k3.1-pro",
            "--api-url", api_url,
            "--api-key", api_key,
            "--concurrency", "2",
        ]
        ds_eval.main()
    finally:
        sys.argv = old_argv

    rub_agg = {}
    rub_p = rubric_out / "deepsurvey_rubric.json"
    if rub_p.is_file():
        rub_agg = json.loads(rub_p.read_text(encoding="utf-8")).get("aggregate") or {}

    cite_summary: dict[str, Any] = {}
    if with_citation:
        ev_dir = staged.parent / "_evidence"
        cite_out = eval_out / "citation_nli"
        cite_out.mkdir(parents=True, exist_ok=True)
        import deepsurvey_citation_eval as base_eval  # type: ignore
        import run_citation_metrics_eval as cite_mod  # type: ignore

        base_eval.call_nli = cite_mod._streaming_call_nli
        cite_summary = cite_mod._evaluate_arm(
            arm_id=arm_name,
            label=arm_name,
            survey_dir=staged,
            evidence_dir=ev_dir,
            output_dir=cite_out,
            model="kimi-k3.1-pro",
            api_key=api_key,
            api_url=api_url,
            topic_concurrency=2,
            batch_size=12,
        )

    return {
        "arm": arm_name,
        "n": n,
        "rc": 0,
        "out": str(rubric_out),
        "rubric_aggregate": rub_agg,
        "citation": cite_summary,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", choices=("a", "b", "all"), default="all")
    ap.add_argument("--skip-citation", action="store_true")
    args = ap.parse_args()

    summary: dict[str, Any] = {"updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "plan_a": [], "plan_b_dsb": [], "plan_b_drb_exported": {}}
    if args.plan in ("a", "all"):
        pa_root = EXP_ROOT / "plan_a_cache_paired" / "outputs" / "cache_ablation_paired_20261225"
        if pa_root.is_dir():
            for arm_d in sorted(pa_root.iterdir()):
                if arm_d.is_dir():
                    res = run_rubric_for_arm(
                        arm_d.name,
                        arm_d,
                        EXP_ROOT / "plan_a_cache_paired" / "eval_kimi" / arm_d.name,
                        with_citation=not args.skip_citation,
                    )
                    summary["plan_a"].append(res)
    if args.plan in ("b", "all"):
        pb_dsb = EXP_ROOT / "plan_b_e2e_ablation" / "dsb_7topics"
        if pb_dsb.is_dir():
            for arm_d in sorted(pb_dsb.iterdir()):
                if arm_d.is_dir():
                    res = run_rubric_for_arm(
                        arm_d.name,
                        arm_d,
                        EXP_ROOT / "plan_b_e2e_ablation" / "eval_kimi_dsb" / arm_d.name,
                        with_citation=not args.skip_citation,
                    )
                    summary["plan_b_dsb"].append(res)
        summary["plan_b_drb_exported"] = export_plan_b_drb_setA()

    out_p = EXP_ROOT / "unified_eval_summary.json"
    out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
