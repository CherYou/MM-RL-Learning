#!/usr/bin/env python3
"""Run official DeepSurvey Rubric evaluation over all existing baseline survey corpora
using the independent third-family judge `kimi-k3.1-pro` (via OpenAI-Compatible Gateway API).

Key engineering safeguards:
1. Imports the exact frozen official `deepsurvey_rubric_eval.py` (no rubric/scoring drift).
2. Monkey-patches `call_api` to use streaming (`stream=True`) so the cluster compute-node
   egress proxy's 60-second silent-response cutoff NEVER aborts long Kimi judge calls.
3. Supports full section-level + topic-level checkpoint resume (`--resume` default on)
   and writes incremental summary tables (`baseline_scores_summary.json` & `.md`) after
   every finished baseline arm.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / 'external' / 'survey_eval'
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import deepsurvey_rubric_eval as ds_eval  # type: ignore  # noqa: E402


DEFAULT_ARMS: list[tuple[str, str, str]] = [
    # Priority 1: DeepSurvey Bench direct baselines & historical reference arms
    (
        "autosurvey_dsb7",
        "AutoSurvey (7-topic matched-budget DSB)",
        str(REPO_ROOT / "outputs" / "baselines" / "autosurvey_dsb7"),
    ),
    (
        "seer_no_context_dsb5",
        "SEER w/o Task-Context (5-topic DSB)",
        str(REPO_ROOT / "outputs" / "baselines" / "seer_no_context_dsb5"),
    ),
    (
        "seer_legacy_dpskv4f_dsb15",
        "SEER-Legacy DeepSeek-v4-flash (15-topic DSB)",
        str(REPO_ROOT / "outputs" / "legacy_dpskv4f" / "generated"),
    ),
    (
        "seer_legacy_dpskv4p_dsb15",
        "SEER-Legacy DeepSeek-v4-pro (15-topic DSB)",
        str(REPO_ROOT / "outputs" / "legacy_dpskv4p" / "generated"),
    ),
    # Priority 2: Public SurveyBench baselines (20 topics each)
    (
        "surveybench_autosurvey_20",
        "SurveyBench AutoSurvey (20 topics)",
        str(EVAL_DIR / "SurveyBench" / "data" / "AutoSurvey"),
    ),
    (
        "surveybench_surveyforge_20",
        "SurveyBench SurveyForge (20 topics)",
        str(EVAL_DIR / "SurveyBench" / "data" / "SurveyForge"),
    ),
    (
        "surveybench_llm_x_mr_v2_20",
        "SurveyBench LLMxMR-V2 (20 topics)",
        str(EVAL_DIR / "SurveyBench" / "data" / "LLMxMR-V2"),
    ),
    (
        "surveybench_openai_dr_20",
        "SurveyBench OpenAI DeepResearch (20 topics)",
        str(EVAL_DIR / "SurveyBench" / "data" / "OpenAI_DeepResearch"),
    ),
    (
        "surveybench_human_20",
        "SurveyBench HumanSurvey (20 topics)",
        str(EVAL_DIR / "SurveyBench" / "data" / "HumanSurvey"),
    ),
]


def _streaming_call_api(prompt: str, model: str, key: str, url: str) -> dict[str, Any]:
    """Drop-in streaming replacement for ds_eval.call_api immune to 60s proxy cutoffs."""
    import httpx

    first_tok_timeout = float(os.environ.get("DEEPSURVEY_API_TIMEOUT", "240"))
    max_attempts = int(os.environ.get("DEEPSURVEY_API_MAX_ATTEMPTS", "8"))
    retry_sleep = float(os.environ.get("DEEPSURVEY_API_RETRY_SLEEP", "6"))
    timeout = httpx.Timeout(connect=20.0, read=first_tok_timeout, write=60.0, pool=20.0)
    client = OpenAI(api_key=key, base_url=url, timeout=timeout, max_retries=0)

    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model.lower().startswith(("qwen", "mimo", "glm")):
        kwargs["extra_body"] = {"enable_thinking": False}

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            stream = client.chat.completions.create(**kwargs)
            parts: list[str] = []
            prompt_tokens = None
            completion_tokens = None
            total_tokens = None
            if hasattr(stream, "choices"):
                parts.append(stream.choices[0].message.content or "")
                usage = getattr(stream, "usage", None)
                if usage is not None:
                    prompt_tokens = getattr(usage, "prompt_tokens", None)
                    completion_tokens = getattr(usage, "completion_tokens", None)
                    total_tokens = getattr(usage, "total_tokens", None)
            else:
                for chunk in stream:
                    usage = getattr(chunk, "usage", None)
                    if usage is not None:
                        prompt_tokens = getattr(usage, "prompt_tokens", None)
                        completion_tokens = getattr(usage, "completion_tokens", None)
                        total_tokens = getattr(usage, "total_tokens", None)
                    for choice in getattr(chunk, "choices", None) or []:
                        delta = getattr(choice, "delta", None)
                        if delta is not None and getattr(delta, "content", None):
                            parts.append(delta.content)
            content = "".join(parts)
            if not content.strip():
                raise RuntimeError("Empty streaming response from judge")
            return {
                "response": content,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
        except Exception as exc:
            last_error = exc
            msg = str(exc).lower()
            status = getattr(exc, "status_code", None)
            if status in (400, 401, 402, 403, 404, 422):
                raise
            retryable = status in (408, 409, 429, 500, 502, 503, 504) or any(
                m in msg
                for m in (
                    "connection",
                    "reset",
                    "timeout",
                    "timed out",
                    "temporarily",
                    "rate limit",
                    "server error",
                    "remoteprotocol",
                    "incomplete",
                    "empty streaming",
                    "eof",
                )
            )
            if not retryable or attempt >= max_attempts:
                raise
            wait = min(60.0, retry_sleep * attempt) + random.uniform(0.0, 2.0)
            print(
                f"[BaselineEval API] retry {attempt}/{max_attempts} ({type(exc).__name__}: {str(exc)[:180]}); sleep {wait:.1f}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"API call failed without response: {last_error}")


def _extract_arm_summary(arm_id: str, label: str, rubric_path: Path) -> dict[str, Any] | None:
    if not rubric_path.is_file():
        return None
    data = json.loads(rubric_path.read_text(encoding="utf-8"))
    agg = data.get("aggregate") or {}
    groups = agg.get("groups") or {}
    topics = data.get("topics") or []
    wt5 = float(agg.get("weighted_total") or 0.0)
    core5 = float((groups.get("core_quality") or {}).get("score") or 0.0)
    writ5 = float((groups.get("writing_quality") or {}).get("score") or 0.0)
    dep5 = float((groups.get("content_depth") or {}).get("score") or 0.0)
    return {
        "arm_id": arm_id,
        "label": label,
        "judge_model": data.get("model"),
        "n_topics": len(topics),
        "weighted_total_10": round(wt5 * 2.0, 2),
        "core_quality_10": round(core5 * 2.0, 2),
        "writing_quality_10": round(writ5 * 2.0, 2),
        "content_depth_10": round(dep5 * 2.0, 2),
        "weighted_total_5": round(wt5, 4),
        "rubric_path": str(rubric_path),
    }


def _write_summary(out_root: Path, rows: list[dict[str, Any]], judge_model: str) -> None:
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge_model": judge_model,
        "arms": rows,
    }
    (out_root / "baseline_scores_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        f"# Baseline DeepSurvey Rubric Scores (Judge: `{judge_model}`)",
        "",
        f"Updated: `{payload['updated_at']}`",
        "",
        "| Arm | System | N | Weighted Total (10) | Core Quality | Writing Quality | Content Depth |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['arm_id']}` | {r['label']} | {r['n_topics']} | "
            f"**{r['weighted_total_10']:.2f}** | {r['core_quality_10']:.2f} | "
            f"{r['writing_quality_10']:.2f} | {r['content_depth_10']:.2f} |"
        )
    (out_root / "baseline_scores_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--env-file", default="${SEER_REPO_ROOT}/.env")
    ap.add_argument(
        "--output-root",
        default="${SEER_REPO_ROOT}/outputs/baseline_kimi_eval_20261217",
    )
    ap.add_argument("--arms", default="", help="Comma-separated subset of arm_ids (default: all)")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-chars", type=int, default=160000)
    ap.add_argument("--section-max-chars", type=int, default=60000)
    args = ap.parse_args()

    env_vals = dotenv_values(args.env_file) if os.path.isfile(args.env_file) else {}
    api_key = os.getenv("WRITER_API_KEY") or env_vals.get("WRITER_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    api_url = os.getenv("WRITER_BASE_URL") or env_vals.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1"
    if not api_key:
        raise SystemExit("Missing API key in env or --env-file")

    # Inject streaming call_api into official deepsurvey_rubric_eval
    ds_eval.call_api = _streaming_call_api

    selected = {x.strip() for x in args.arms.split(",") if x.strip()} if args.arms.strip() else None
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    for arm_id, label, survey_dir_str in DEFAULT_ARMS:
        if selected is not None and arm_id not in selected:
            continue
        survey_dir = Path(survey_dir_str)
        if not survey_dir.is_dir():
            print(f"[SKIP missing dir] {arm_id}: {survey_dir}", flush=True)
            continue
        md_files = sorted(survey_dir.glob("*.md"))
        if not md_files:
            print(f"[SKIP no md] {arm_id}: {survey_dir}", flush=True)
            continue

        arm_out = out_root / arm_id / "deepsurvey"
        arm_out.mkdir(parents=True, exist_ok=True)
        rubric_json = arm_out / "deepsurvey_rubric.json"

        # Check if already complete for all md files under same judge model
        existing = _extract_arm_summary(arm_id, label, rubric_json)
        if existing and existing["n_topics"] >= len(md_files) and existing["judge_model"] == args.model:
            print(
                f"[REUSE complete] {arm_id}: n={existing['n_topics']} wt={existing['weighted_total_10']:.2f}",
                flush=True,
            )
            summary_rows.append(existing)
            _write_summary(out_root, summary_rows, args.model)
            continue

        print(f"\n[START ARM] {arm_id} ({label}) | files={len(md_files)} | judge={args.model}", flush=True)
        t0 = time.time()
        argv_backup = list(sys.argv)
        try:
            sys.argv = [
                "deepsurvey_rubric_eval.py",
                "--survey-dir",
                str(survey_dir),
                "--output-dir",
                str(arm_out),
                "--model",
                args.model,
                "--api-key",
                api_key,
                "--api-url",
                api_url,
                "--max-chars",
                str(args.max_chars),
                "--section-max-chars",
                str(args.section_max_chars),
                "--concurrency",
                str(args.concurrency),
            ]
            ds_eval.main()
        except Exception as exc:
            print(f"[ARM ERROR] {arm_id}: {type(exc).__name__}: {exc}", flush=True)
        finally:
            sys.argv = argv_backup

        row = _extract_arm_summary(arm_id, label, rubric_json)
        elapsed = round(time.time() - t0, 1)
        if row:
            print(
                f"[DONE ARM] {arm_id} in {elapsed}s | n={row['n_topics']}/{len(md_files)} | "
                f"WT={row['weighted_total_10']:.2f} (Core={row['core_quality_10']:.2f}, "
                f"Writ={row['writing_quality_10']:.2f}, Depth={row['content_depth_10']:.2f})",
                flush=True,
            )
            summary_rows.append(row)
            _write_summary(out_root, summary_rows, args.model)
        else:
            print(f"[WARN] {arm_id} finished in {elapsed}s without rubric JSON", flush=True)

    print("\n=== ALL SELECTED BASELINE ARMS FINISHED ===", flush=True)
    if (out_root / "baseline_scores_summary.md").is_file():
        print((out_root / "baseline_scores_summary.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
