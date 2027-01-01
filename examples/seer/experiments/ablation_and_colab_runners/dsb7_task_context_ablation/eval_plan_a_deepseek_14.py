#!/usr/bin/env python3
"""Low-concurrency, BelowNormal-priority Kimi-k3.1-Pro Rubric + Citation NLI evaluator
for the 14 completed Plan A DeepSeek-V4.1-Flash paired runs (7 ctx=on + 7 ctx=off),
plus combined 28/28 Dual-Backbone Plan A report builder."""
from __future__ import annotations

import ctypes
import json
import os
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

EXP_ROOT = Path(__file__).resolve().parents[3] / 'outputs'
PA_ROOT = EXP_ROOT / "plan_a_cache_paired"
OUT_ROOT = PA_ROOT / "outputs" / "cache_ablation_paired_20261225"
EVAL_ROOT = PA_ROOT / "eval_kimi"
SEER_REPO = Path(__file__).resolve().parents[3]
REV_DIR = Path(__file__).resolve().parents[3] / 'experiments' / 'review_audit_20261214'
EVAL_DIR = Path(__file__).resolve().parents[3] / 'external' / 'survey_eval'

for p in (str(REV_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import deepsurvey_rubric_eval as ds_eval  # type: ignore
from run_baseline_kimi_eval import _streaming_call_api  # type: ignore
import deepsurvey_citation_eval as base_eval  # type: ignore
import run_citation_metrics_eval as cite_mod  # type: ignore

ds_eval.call_api = _streaming_call_api
base_eval.call_nli = cite_mod._streaming_call_nli

ARMS = ("deepseek-v4.1-flash_ctx_on", "deepseek-v4.1-flash_ctx_off")


def _lower_priority_windows() -> None:
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
            print("[PRIORITY] Process set to BELOW_NORMAL_PRIORITY_CLASS", flush=True)
        except Exception as exc:
            print(f"[PRIORITY] Skipped ({exc})", flush=True)


def _load_kimi_creds() -> tuple[str, str]:
    kv = dotenv_values(SEER_REPO / ".env")
    api_key = (kv.get("EVAL_API_KEY") or kv.get("WRITER_API_KEY") or os.getenv("WRITER_API_KEY") or "").strip()
    api_url = (kv.get("EVAL_BASE_URL") or kv.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1").strip().rstrip("/")
    assert api_key, "Missing API key in SEER/.env"
    return api_key, api_url


def _find_final_md(run_dir: Path) -> Path | None:
    cands = sorted(
        (p for p in run_dir.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 2000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _stage_arm(arm_name: str) -> tuple[Path, Path, dict[str, str]]:
    arm_dir = OUT_ROOT / arm_name
    eval_arm = EVAL_ROOT / arm_name
    staged = eval_arm / "_staged"
    ev_dir = eval_arm / "_evidence"
    staged.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    topic_to_dir: dict[str, str] = {}
    for td in sorted(arm_dir.iterdir()):
        if not td.is_dir():
            continue
        md = _find_final_md(td)
        ot = td / "outline_tree.json"
        if not (md and ot.is_file()):
            continue
        topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
        if not topic:
            continue
        shutil.copy2(md, staged / f"{topic}.md")
        pj = td / "papers.jsonl"
        if pj.is_file():
            shutil.copy2(pj, ev_dir / f"{topic}.papers.jsonl")
        topic_to_dir[topic] = td.name
    return staged, ev_dir, topic_to_dir


def _boot_ci(vals: list[float], n: int = 10000) -> tuple[float, float, float]:
    rng = random.Random(42)
    meds = sorted(statistics.median([rng.choice(vals) for _ in range(len(vals))]) for _ in range(n))
    return statistics.median(vals), meds[int(0.025 * n)], meds[int(0.975 * n)]


def _extract_ledger(p: Path) -> dict[str, float]:
    o = json.loads(p.read_text(encoding="utf-8"))
    t = o["totals"]
    req = int(t["requests"])
    pt = int(t["prompt_tokens"])
    ct = int(t["cached_tokens"])
    uc = max(0, pt - ct)
    fl = sum((o.get("log_stats") or {}).get("truncated_finish_length_by_phase", {}).values())
    return {
        "requests": req,
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "uncached_tokens": uc,
        "prompt_per_req": pt / max(1, req),
        "uncached_per_req": uc / max(1, req),
        "kv_hit_pct": ct / max(1, pt) * 100.0,
        "finish_length": fl,
    }


def main() -> int:
    _lower_priority_windows()
    api_key, api_url = _load_kimi_creds()
    t_all = time.time()

    arm_maps: dict[str, dict[str, str]] = {}
    arm_paths: dict[str, tuple[Path, Path]] = {}

    for arm in ARMS:
        staged, ev_dir, t2d = _stage_arm(arm)
        arm_maps[arm] = t2d
        arm_paths[arm] = (staged, ev_dir)
        print(f"[STAGE] {arm}: {len(t2d)}/7 surveys staged", flush=True)
        assert len(t2d) == 7, f"Expected 7 completed surveys in {arm}, got {len(t2d)}"

    # Phase 1: Kimi-k3.1-Pro Rubric (max 2 section calls in flight)
    for arm in ARMS:
        staged, _ = arm_paths[arm]
        rub_out = EVAL_ROOT / arm / "deepsurvey_rubric"
        rub_out.mkdir(parents=True, exist_ok=True)
        rub_json_p = rub_out / "deepsurvey_rubric.json"
        if rub_json_p.is_file():
            try:
                existing = json.loads(rub_json_p.read_text(encoding="utf-8"))
                if len(existing.get("topics") or []) >= 7:
                    print(f"[RUBRIC REUSE] {arm} already has 7/7 topics.", flush=True)
                    continue
            except Exception:
                pass
        print(f"\n=== [RUBRIC START] {arm} (kimi-k3.1-pro, section_concurrency=2) ===", flush=True)
        t0 = time.time()
        old_argv = sys.argv
        try:
            sys.argv = [
                "deepsurvey_rubric_eval.py",
                "--survey-dir", str(staged),
                "--output-dir", str(rub_out),
                "--model", "kimi-k3.1-pro",
                "--api-key", api_key,
                "--api-url", api_url,
                "--concurrency", "2",
            ]
            ds_eval.main()
        finally:
            sys.argv = old_argv
        print(f"=== [RUBRIC DONE] {arm} in {time.time()-t0:.1f}s ===", flush=True)

    # Phase 2: Kimi-k3.1-Pro Citation NLI (strictly 1 stream in flight)
    for arm in ARMS:
        staged, ev_dir = arm_paths[arm]
        cite_out = EVAL_ROOT / arm / "citation_nli"
        cite_out.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [CITATION NLI START] {arm} (kimi-k3.1-pro, topic_concurrency=2, batch=12) ===", flush=True)
        t1 = time.time()
        cite_mod._evaluate_arm(
            arm_id=arm,
            label=arm,
            survey_dir=staged,
            evidence_dir=ev_dir,
            output_dir=cite_out,
            model="kimi-k3.1-pro",
            api_key=api_key,
            api_url=api_url,
            topic_concurrency=2,
            batch_size=12,
        )
        print(f"=== [CITATION NLI DONE] {arm} in {time.time()-t1:.1f}s ===", flush=True)

    # Phase 3: Build Paired ON vs OFF Report for DeepSeek-V4.1-Flash + Combined 28/28 Dual-Backbone Summary
    rub_on = {t["topic"]: t for t in json.loads((EVAL_ROOT / ARMS[0] / "deepsurvey_rubric" / "deepsurvey_rubric.json").read_text(encoding="utf-8"))["topics"]}
    rub_off = {t["topic"]: t for t in json.loads((EVAL_ROOT / ARMS[1] / "deepsurvey_rubric" / "deepsurvey_rubric.json").read_text(encoding="utf-8"))["topics"]}
    cite_on = {r["document"][:-3]: r for r in (json.loads(x) for x in (EVAL_ROOT / ARMS[0] / "citation_nli" / "citation_quality.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}
    cite_off = {r["document"][:-3]: r for r in (json.loads(x) for x in (EVAL_ROOT / ARMS[1] / "citation_nli" / "citation_quality.jsonl").read_text(encoding="utf-8").splitlines() if x.strip())}

    rows = []
    for topic, tdir in sorted(arm_maps[ARMS[0]].items(), key=lambda kv: kv[1]):
        l_on = _extract_ledger(OUT_ROOT / ARMS[0] / tdir / "cost_ledger.json")
        l_off = _extract_ledger(OUT_ROOT / ARMS[1] / tdir / "cost_ledger.json")
        r_on, r_off = rub_on[topic], rub_off[topic]
        c_on, c_off = cite_on[topic], cite_off[topic]
        wt_on, wt_off = float(r_on["weighted_total"]), float(r_off["weighted_total"])
        rec_on, rec_off = float(c_on["Citation Recall"]) * 100.0, float(c_off["Citation Recall"]) * 100.0
        prec_on, prec_off = float(c_on["Citation Precision"]) * 100.0, float(c_off["Citation Precision"]) * 100.0
        val_on, val_off = float(c_on["Valid Ratio"]) * 100.0, float(c_off["Valid Ratio"]) * 100.0
        rows.append({
            "tdir": tdir,
            "topic": topic,
            "on_prompt_per_req": round(l_on["prompt_per_req"], 1),
            "off_prompt_per_req": round(l_off["prompt_per_req"], 1),
            "delta_prompt_per_req_pct": round((l_on["prompt_per_req"] - l_off["prompt_per_req"]) / l_off["prompt_per_req"] * 100.0, 2),
            "delta_uncached_per_req_pct": round((l_on["uncached_per_req"] - l_off["uncached_per_req"]) / max(1.0, l_off["uncached_per_req"]) * 100.0, 2),
            "on_kv_hit_pct": round(l_on["kv_hit_pct"], 2),
            "off_kv_hit_pct": round(l_off["kv_hit_pct"], 2),
            "on_finish_length": int(l_on["finish_length"]),
            "off_finish_length": int(l_off["finish_length"]),
            "on_wt5": round(wt_on, 4),
            "off_wt5": round(wt_off, 4),
            "delta_wt5": round(wt_on - wt_off, 4),
            "on_wt10": round(wt_on * 2, 2),
            "off_wt10": round(wt_off * 2, 2),
            "delta_wt10": round((wt_on - wt_off) * 2, 2),
            "on_claims": int(c_on.get("claims", 0)),
            "off_claims": int(c_off.get("claims", 0)),
            "on_supported_claims": int(c_on.get("supported_claims", 0)),
            "off_supported_claims": int(c_off.get("supported_claims", 0)),
            "on_total_citations": int(c_on.get("total_citations", 0)),
            "off_total_citations": int(c_off.get("total_citations", 0)),
            "on_valid_citations": int(c_on.get("valid_citations", 0)),
            "off_valid_citations": int(c_off.get("valid_citations", 0)),
            "on_useful_citations": int(c_on.get("useful_citations", 0)),
            "off_useful_citations": int(c_off.get("useful_citations", 0)),
            "on_cit_recall_pct": round(rec_on, 2),
            "off_cit_recall_pct": round(rec_off, 2),
            "delta_cit_recall_pp": round(rec_on - rec_off, 2),
            "on_cit_prec_pct": round(prec_on, 2),
            "off_cit_prec_pct": round(prec_off, 2),
            "delta_cit_prec_pp": round(prec_on - prec_off, 2),
            "on_valid_pct": round(val_on, 2),
            "off_valid_pct": round(val_off, 2),
        })

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": round(time.time() - t_all, 1),
        "model": "deepseek-v4.1-flash",
        "judge": "kimi-k3.1-pro",
        "n_pairs": len(rows),
        "medians_ci95": {
            k: dict(zip(("median", "ci_lo", "ci_hi"), [round(x, 3) for x in _boot_ci([r[k] for r in rows])]))
            for k in ("delta_prompt_per_req_pct", "delta_uncached_per_req_pct", "delta_wt10", "delta_cit_recall_pp", "delta_cit_prec_pp")
        },
        "means": {
            "on_wt5": round(statistics.mean(r["on_wt5"] for r in rows), 4),
            "off_wt5": round(statistics.mean(r["off_wt5"] for r in rows), 4),
            "on_wt10": round(statistics.mean(r["on_wt10"] for r in rows), 2),
            "off_wt10": round(statistics.mean(r["off_wt10"] for r in rows), 2),
            "on_cit_recall_micro_pct": round(100.0 * sum(r.get("on_supported_claims", 0) for r in rows) / max(1, sum(r.get("on_claims", 0) for r in rows)), 2),
            "off_cit_recall_micro_pct": round(100.0 * sum(r.get("off_supported_claims", 0) for r in rows) / max(1, sum(r.get("off_claims", 0) for r in rows)), 2),
            "on_cit_prec_micro_pct": round(100.0 * sum(r.get("on_useful_citations", 0) for r in rows) / max(1, sum(r.get("on_total_citations", 0) for r in rows)), 2),
            "off_cit_prec_micro_pct": round(100.0 * sum(r.get("off_useful_citations", 0) for r in rows) / max(1, sum(r.get("off_total_citations", 0) for r in rows)), 2),
            "on_valid_micro_pct": round(100.0 * sum(r.get("on_valid_citations", 0) for r in rows) / max(1, sum(r.get("on_total_citations", 0) for r in rows)), 2),
            "off_valid_micro_pct": round(100.0 * sum(r.get("off_valid_citations", 0) for r in rows) / max(1, sum(r.get("off_total_citations", 0) for r in rows)), 2),
            "on_cit_recall_macro_pct": round(statistics.mean(r["on_cit_recall_pct"] for r in rows), 2),
            "off_cit_recall_macro_pct": round(statistics.mean(r["off_cit_recall_pct"] for r in rows), 2),
            "on_cit_prec_macro_pct": round(statistics.mean(r["on_cit_prec_pct"] for r in rows), 2),
            "off_cit_prec_macro_pct": round(statistics.mean(r["off_cit_prec_pct"] for r in rows), 2),
            "on_valid_macro_pct": round(statistics.mean(r["on_valid_pct"] for r in rows), 2),
            "off_valid_macro_pct": round(statistics.mean(r["off_valid_pct"] for r in rows), 2),
        },
        "total_finish_length": {
            "on": sum(r["on_finish_length"] for r in rows),
            "off": sum(r["off_finish_length"] for r in rows),
        },
        "rows": rows,
    }
    (EVAL_ROOT / "PLAN_A_DEEPSEEK41_PAIRED_REPORT.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md = [
        "# Plan A Paired ON vs. OFF Complete Report — `DeepSeek-V4.1-Flash` (7/7 Topics, Judge: `kimi-k3.1-pro`)",
        "",
        "| Topic | ΔPrompt/Req | ΔUncached/Req | Trunc (ON/OFF) | WT-10 (ON / OFF / Δ) | Cit. Recall (ON / OFF / Δ) | Cit. Prec. (ON / OFF / Δ) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| `{r['tdir'][:24]}` | {r['delta_prompt_per_req_pct']:+.1f}% | {r['delta_uncached_per_req_pct']:+.1f}% | "
            f"{r['on_finish_length']} / {r['off_finish_length']} | "
            f"{r['on_wt10']:.2f} / {r['off_wt10']:.2f} ({r['delta_wt10']:+.2f}) | "
            f"{r['on_cit_recall_pct']:.1f}% / {r['off_cit_recall_pct']:.1f}% ({r['delta_cit_recall_pp']:+.1f}pp) | "
            f"{r['on_cit_prec_pct']:.1f}% / {r['off_cit_prec_pct']:.1f}% ({r['delta_cit_prec_pp']:+.1f}pp) |"
        )
    m = summary["means"]
    ci = summary["medians_ci95"]
    md.append(
        f"| **Mean / Paired Median [95% CI]** | **{ci['delta_prompt_per_req_pct']['median']:+.1f}%** [{ci['delta_prompt_per_req_pct']['ci_lo']:+.1f}, {ci['delta_prompt_per_req_pct']['ci_hi']:+.1f}] | "
        f"**{ci['delta_uncached_per_req_pct']['median']:+.1f}%** [{ci['delta_uncached_per_req_pct']['ci_lo']:+.1f}, {ci['delta_uncached_per_req_pct']['ci_hi']:+.1f}] | "
        f"**{summary['total_finish_length']['on']} / {summary['total_finish_length']['off']}** | "
        f"**{m['on_wt10']:.2f} / {m['off_wt10']:.2f}** (Δmed {ci['delta_wt10']['median']:+.2f}) | "
        f"**{m['on_cit_recall_micro_pct']:.2f}% / {m['off_cit_recall_micro_pct']:.2f}%** (Δmed {ci['delta_cit_recall_pp']['median']:+.2f}pp) | "
        f"**{m['on_cit_prec_micro_pct']:.2f}% / {m['off_cit_prec_micro_pct']:.2f}%** (Δmed {ci['delta_cit_prec_pp']['median']:+.2f}pp) |"
    )
    md_text = "\n".join(md) + "\n"
    (EVAL_ROOT / "PLAN_A_DEEPSEEK41_PAIRED_REPORT.md").write_text(md_text, encoding="utf-8")

    # Combine with GLM-5.3-Flash 7/7 report into dual-backbone 28/28 master report
    glm_p = EVAL_ROOT / "PLAN_A_GLM53_PAIRED_REPORT.json"
    if glm_p.is_file():
        glm_s = json.loads(glm_p.read_text(encoding="utf-8"))
        comb = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_total_runs": 28,
            "n_pairs_total": 14,
            "judge": "kimi-k3.1-pro",
            "glm_5_3_flash": glm_s,
            "deepseek_v4_1_flash": summary,
        }
        (EVAL_ROOT / "PLAN_A_DUAL_BACKBONE_28_REPORT.json").write_text(
            json.dumps(comb, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
