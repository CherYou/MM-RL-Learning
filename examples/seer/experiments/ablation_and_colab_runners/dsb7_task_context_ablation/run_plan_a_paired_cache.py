#!/usr/bin/env python3
"""Plan A: Controlled Paired Task-Scoped Context & KV-Cache Switch Experiment (28 runs).

Runs 7 domain-stratified DSB topics (IDs 2, 3, 4, 6, 9, 11, 14) with identical frozen
initial outlines (`outline_tree.json`, `outline.json`, `papers.jsonl`) under:
  - Models: glm-5.3-flash, deepseek-v4.1-flash
  - Modes : --task-context on vs. --task-context off
  - Online search/browse ENABLED (SURVEY_OFFLINE_PAPER_DB_ONLY=0) so tool-history folding triggers.

For every run:
  1. Executes `python -u -m seer --stage draft --outline-result <RUN_OUT> --task-context <on|off>`
  2. Computes `python -m seer.eval.cost_ledger --run-dir <RUN_OUT> --log <RUN_OUT>/draft.log --out <RUN_OUT>/cost_ledger.json`
  3. Aggregates paired prompt tokens/req, uncached input reduction (paired median + 10,000-bootstrap 95% CI),
     prefix KV-cache hit rate, finish=length truncations, and (optionally) Kimi-k3.1-Pro Rubric + Citation NLI.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[3]
FROZEN_ROOT = Path(__file__).resolve().parents[3] / 'outputs' / 'main_table_glm53_true_20261218' / 'glm-5_3-flash_seer_refactored'
OUT_ROOT = Path(__file__).resolve().parents[3] / 'outputs' / 'plan_a_cache_paired' / 'outputs' / 'cache_ablation_paired_20261225'
SUMMARY_DIR = Path(__file__).resolve().parents[3] / 'outputs' / 'plan_a_cache_paired'

TOPIC_PREFIXES = ("02_", "03_", "04_", "06_", "09_", "11_", "14_")


def _find_final_md(run_dir: Path) -> Path | None:
    cands = sorted(
        (p for p in run_dir.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 2000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _bootstrap_median_ci(vals: list[float], n_boot: int = 10000, seed: int = 20261225) -> tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    med = statistics.median(vals)
    boots = sorted(statistics.median(vals[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    return (round(med, 4), round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4))


def _bootstrap_mean_ci(vals: list[float], n_boot: int = 10000, seed: int = 20261225) -> tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    rng = random.Random(seed)
    n = len(vals)
    mean = sum(vals) / n
    boots = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (round(mean, 4), round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4))


def _extract_draft_metrics(run_dir: Path) -> dict[str, Any] | None:
    ledger_p = run_dir / "cost_ledger.json"
    if not ledger_p.is_file():
        return None
    led = json.loads(ledger_p.read_text(encoding="utf-8"))
    st = (led.get("stages") or {}).get("draft") or {}
    req = int(st.get("requests") or 0)
    prompt = int(st.get("prompt_tokens") or 0)
    comp = int(st.get("completion_tokens") or 0)
    cached = max(int(st.get("cached_tokens") or 0), int(st.get("cache_read_input_tokens") or 0))
    uncached = max(0, prompt - cached)
    trunc = int((led.get("summary") or {}).get("truncated_calls") or 0)
    md = _find_final_md(run_dir)
    md_chars = len(md.read_text(encoding="utf-8", errors="ignore")) if md else 0
    return {
        "requests": req,
        "prompt_tokens": prompt,
        "completion_tokens": comp,
        "cached_tokens": cached,
        "uncached_input_tokens": uncached,
        "prompt_per_req": round(prompt / req, 1) if req else 0.0,
        "uncached_per_req": round(uncached / req, 1) if req else 0.0,
        "cache_hit_rate": round(cached / prompt, 4) if prompt else 0.0,
        "truncated_finish_length": trunc,
        "md_chars": md_chars,
        "leaves_ok": int((led.get("leaves") or {}).get("leaves_ok") or 0),
        "active_seconds": float(st.get("active_seconds") or 0.0),
    }


def analyze_plan_a(models: list[str], topic_dirs: list[Path]) -> dict[str, Any]:
    report: dict[str, Any] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    md_lines = [
        "# Plan A: Controlled Paired Task-Scoped Context & KV-Cache Ablation (7 DSB Topics × 2 Backbones × ON/OFF)",
        "",
        f"- Updated: `{report['generated_at']}`",
        "- Frozen outlines from `main_table_glm53_true_20261218` (IDs 2, 3, 4, 6, 9, 11, 14), online search/browse enabled.",
        "- Paired reductions report **paired median [10,000-resample Bootstrap 95% CI]**.",
        "",
        "| Backbone | N Pairs | Prompt/Req (OFF → ON) | Prompt/Req Δ% [95% CI] | Uncached Input (OFF → ON) | Uncached Δ% [95% CI] | KV-Cache Hit (OFF → ON) | Truncations (OFF → ON) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for model in models:
        mtag = model
        pairs: list[dict[str, Any]] = []
        for td in topic_dirs:
            d_on = OUT_ROOT / f"{mtag}_ctx_on" / td.name
            d_off = OUT_ROOT / f"{mtag}_ctx_off" / td.name
            m_on = _extract_draft_metrics(d_on)
            m_off = _extract_draft_metrics(d_off)
            if m_on and m_off and m_on["requests"] > 0 and m_off["requests"] > 0:
                p_red = (m_off["prompt_per_req"] - m_on["prompt_per_req"]) / max(1.0, m_off["prompt_per_req"])
                u_red = (m_off["uncached_input_tokens"] - m_on["uncached_input_tokens"]) / max(1.0, m_off["uncached_input_tokens"])
                pairs.append({
                    "topic": td.name,
                    "on": m_on,
                    "off": m_off,
                    "prompt_per_req_reduction": p_red,
                    "uncached_total_reduction": u_red,
                })
        n = len(pairs)
        if n > 0:
            p_off_avg = sum(x["off"]["prompt_per_req"] for x in pairs) / n
            p_on_avg = sum(x["on"]["prompt_per_req"] for x in pairs) / n
            u_off_avg = sum(x["off"]["uncached_input_tokens"] for x in pairs) / n
            u_on_avg = sum(x["on"]["uncached_input_tokens"] for x in pairs) / n
            c_off_avg = sum(x["off"]["cache_hit_rate"] for x in pairs) / n
            c_on_avg = sum(x["on"]["cache_hit_rate"] for x in pairs) / n
            t_off_sum = sum(x["off"]["truncated_finish_length"] for x in pairs)
            t_on_sum = sum(x["on"]["truncated_finish_length"] for x in pairs)
            p_ci = _bootstrap_median_ci([x["prompt_per_req_reduction"] * 100 for x in pairs])
            u_ci = _bootstrap_median_ci([x["uncached_total_reduction"] * 100 for x in pairs])
            report["models"][model] = {
                "n_pairs": n,
                "prompt_per_req_off_mean": round(p_off_avg, 1),
                "prompt_per_req_on_mean": round(p_on_avg, 1),
                "prompt_per_req_reduction_median_ci95_pct": p_ci,
                "uncached_input_off_mean": round(u_off_avg, 1),
                "uncached_input_on_mean": round(u_on_avg, 1),
                "uncached_input_reduction_median_ci95_pct": u_ci,
                "cache_hit_off_mean_pct": round(c_off_avg * 100, 2),
                "cache_hit_on_mean_pct": round(c_on_avg * 100, 2),
                "truncations_off_total": t_off_sum,
                "truncations_on_total": t_on_sum,
                "pairs": pairs,
            }
            md_lines.append(
                f"| `{model}` | {n}/7 | {p_off_avg:,.0f} → {p_on_avg:,.0f} | **{p_ci[0]:+.1f}%** [{p_ci[1]:+.1f}, {p_ci[2]:+.1f}] | "
                f"{u_off_avg/1e6:.2f}M → {u_on_avg/1e6:.2f}M | **{u_ci[0]:+.1f}%** [{u_ci[1]:+.1f}, {u_ci[2]:+.1f}] | "
                f"{c_off_avg*100:.2f}% → **{c_on_avg*100:.2f}%** | {t_off_sum} → {t_on_sum} |"
            )
        else:
            report["models"][model] = {"n_pairs": 0, "pairs": []}
            md_lines.append(f"| `{model}` | 0/7 | — | — | — | — | — | — |")

    (SUMMARY_DIR / "plan_a_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (SUMMARY_DIR / "PLAN_A_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return report


async def _run_one(model: str, ctx: str, seed_dir: Path, sem: asyncio.Semaphore) -> dict[str, Any]:
    run_out = OUT_ROOT / f"{model}_ctx_{ctx}" / seed_dir.name
    run_out.mkdir(parents=True, exist_ok=True)
    ledger_p = run_out / "cost_ledger.json"
    if _find_final_md(run_out) is not None and ledger_p.is_file():
        print(f"[PLAN A SKIP] {model} ctx={ctx} {seed_dir.name} (already complete)", flush=True)
        return {"model": model, "ctx": ctx, "topic": seed_dir.name, "status": "reused"}

    async with sem:
        # Clean any partial/interrupted artifacts so cost_ledger.json reflects a single pure pass
        for stale_dir in ("draft-traces", "figures", "cache"):
            sp = run_out / stale_dir
            if sp.is_dir():
                shutil.rmtree(sp, ignore_errors=True)
        for stale_pat in ("draft.log", "cost_ledger.json", "survey-*.md", "*token_usage*", "paper_db*", "papers.jsonl", "outline_tree.json", "outline.json"):
            for fp in run_out.glob(stale_pat):
                if fp.is_file():
                    fp.unlink(missing_ok=True)
        # Prepare clean frozen outline + seed papers
        for fn in ("outline_tree.json", "outline.json", "papers.jsonl"):
            src = seed_dir / fn
            dst = run_out / fn
            if src.is_file():
                shutil.copy2(src, dst)

        env = dict(os.environ)
        env["SURVEY_ENV_FILE"] = str(SEER_REPO / ".env")
        env["SURVEY_ENV_OVERRIDE"] = "0"
        for role in (
            "WRITER_MODEL",
            "MARKDOWN_MODEL",
            "CITATION_JUDGE_MODEL",
            "SEARCH_MODEL",
            "OUTLINE_MODEL",
            "PAPER_SEARCH_SUMMARY_MODEL_NAME",
        ):
            env[role] = model
        env["EVAL_MODEL"] = "deepseek-v4.1-flash" if "glm" in model else "glm-5.3-flash"
        env["SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES"] = "0"
        env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "0"
        env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "1"
        env["SURVEY_MM_RENDER_ENABLED"] = "0"
        env["SURVEY_MM_REVIEW_ENABLED"] = "0"
        env["SURVEY_GLOBAL_POLISH_ENABLED"] = "0"
        env["SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY"] = "3"
        env["WEB_SEARCH_ENGINE"] = "jina"
        env["MAX_CHAT_RETRIES"] = "10"
        env["LLM_REQUEST_TIMEOUT"] = "180"
        # Use Jina Embeddings v3 (same as DRB) instead of DashScope arrearage endpoint
        for raw_ln in (SEER_REPO / ".env").read_text(encoding="utf-8", errors="ignore").splitlines():
            if raw_ln.strip().startswith("JINA_API_KEY="):
                jk = raw_ln.split("=", 1)[1].strip().strip('"').strip("'")
                if jk:
                    env["SURVEY_EMBEDDING_API_KEY"] = jk
                    env["SURVEY_EMBEDDING_BASE_URL"] = "https://api.jinaai.cn/v1"
                    env["SURVEY_EMBEDDING_MODEL"] = "jina-embeddings-v3"
                    env["SURVEY_EMBEDDING_DIMENSION"] = "1024"
                    env["SURVEY_EMBEDDING_BATCH"] = "32"
                    env["SURVEY_EMBEDDING_CONCURRENCY"] = "4"
                    emb_cache = SUMMARY_DIR.parent / "shared_emb_cache"
                    emb_cache.mkdir(parents=True, exist_ok=True)
                    env["SURVEY_EMBEDDING_CACHE_DIR"] = str(emb_cache)
                break
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONPATH"] = str(SEER_REPO)

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "seer",
            "--stage",
            "draft",
            "--outline-result",
            str(run_out),
            "--task-context",
            ctx,
            "--no-multimodal-render",
            "--no-common-sections",
        ]
        log_path = run_out / "draft.log"
        t0 = time.time()
        print(f"[PLAN A START] {model} | ctx={ctx} | {seed_dir.name}", flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== PLAN A {time.strftime('%Y-%m-%d %H:%M:%S')} model={model} ctx={ctx} ===\n")
            lf.flush()
            proc = await asyncio.create_subprocess_exec(
                *cmd, cwd=str(SEER_REPO), env=env, stdout=lf, stderr=subprocess.STDOUT
            )
            rc = await proc.wait()

        elapsed = round(time.time() - t0, 1)
        # Always compute cost_ledger.json
        lcmd = [
            sys.executable,
            "-m",
            "seer.eval.cost_ledger",
            "--run-dir",
            str(run_out),
            "--log",
            str(log_path),
            "--out",
            str(ledger_p),
        ]
        subprocess.run(lcmd, cwd=str(SEER_REPO), env=env, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        ok = rc == 0 and _find_final_md(run_out) is not None
        print(f"[PLAN A {'DONE' if ok else 'FAIL'}] {model} | ctx={ctx} | {seed_dir.name} rc={rc} elapsed={elapsed}s", flush=True)
        return {"model": model, "ctx": ctx, "topic": seed_dir.name, "status": "ok" if ok else f"fail_{rc}", "elapsed_sec": elapsed}


async def async_main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="glm-5.3-flash,deepseek-v4.1-flash")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    topic_dirs = sorted(d for d in FROZEN_ROOT.iterdir() if d.is_dir() and d.name.startswith(TOPIC_PREFIXES))
    assert len(topic_dirs) == 7, f"Expected 7 DSB topics, found {[d.name for d in topic_dirs]}"

    if args.analyze_only:
        rep = analyze_plan_a(models, topic_dirs)
        print((SUMMARY_DIR / "PLAN_A_SUMMARY.md").read_text(encoding="utf-8"))
        return 0

    # Strict ordered queue: pair (on, off) per topic so paired results land early
    queue: asyncio.Queue[tuple[str, str, Path]] = asyncio.Queue()
    for model in models:
        for td in topic_dirs:
            for ctx in ("on", "off"):
                queue.put_nowait((model, ctx, td))

    sem = asyncio.Semaphore(max(1, args.concurrency))
    results: list[dict[str, Any]] = []

    async def _worker() -> None:
        while True:
            try:
                model, ctx, td = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                res = await _run_one(model, ctx, td, sem)
                results.append(res)
                analyze_plan_a(models, topic_dirs)
            finally:
                queue.task_done()

    workers = [asyncio.create_task(_worker()) for _ in range(max(1, args.concurrency))]
    await asyncio.gather(*workers)

    print("[PLAN A ALL DONE]", json.dumps(results, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
