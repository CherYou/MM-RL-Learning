#!/usr/bin/env python3
"""Run DeepSurvey Citation Evaluation (Citation Recall, Citation Precision, Valid Ratio)
across SEER and matched-backbone (`glm-5.3-flash`) baselines using streaming `kimi-k3.1-pro`.

Wraps `survey_eval/deepsurvey_citation_batch_eval.py` with:
  1. Streaming `base.call_nli` (`stream=True`) to avoid the 60s egress proxy cutoff.
  2. Automatic `<Topic>.papers.jsonl` evidence-dir symlinking from frozen 15-topic corpora
     (and SEER run-specific `papers.jsonl` where present).
  3. Topic-level parallelism (`--topic-concurrency`) + full claim-level resume caching.
  4. Unified Markdown + JSON summary table (`citation_scores_summary.md`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import dotenv_values
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = Path(__file__).resolve().parents[2] / 'external' / 'survey_eval'
SEED_ROOT_DEFAULT = Path(__file__).resolve().parents[2] / 'outputs' / 'seed_papers'

if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import deepsurvey_citation_batch_eval as batch_eval  # type: ignore
import deepsurvey_citation_eval as base_eval  # type: ignore


def _streaming_call_nli(
    prompt: str,
    model: str,
    api_key: str,
    api_url: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    timeout = httpx.Timeout(connect=20.0, read=240.0, write=60.0, pool=20.0)
    client = OpenAI(api_key=api_key, base_url=api_url, timeout=timeout, max_retries=0)
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if any(k in model.lower() for k in ("qwen", "mimo", "glm", "deepseek")):
        kwargs["extra_body"] = {"enable_thinking": False}

    last_err: Exception | None = None
    for attempt in range(1, 9):
        try:
            stream = client.chat.completions.create(**kwargs)
            parts: list[str] = []
            p_tok: int | None = None
            c_tok: int | None = None
            t_tok: int | None = None
            if hasattr(stream, "choices"):
                parts.append(stream.choices[0].message.content or "")
                u = getattr(stream, "usage", None)
                if u:
                    p_tok = getattr(u, "prompt_tokens", None)
                    c_tok = getattr(u, "completion_tokens", None)
                    t_tok = getattr(u, "total_tokens", None)
            else:
                for ch in stream:
                    u = getattr(ch, "usage", None)
                    if u:
                        p_tok = getattr(u, "prompt_tokens", None)
                        c_tok = getattr(u, "completion_tokens", None)
                        t_tok = getattr(u, "total_tokens", None)
                    for cc in getattr(ch, "choices", None) or []:
                        d = getattr(cc, "delta", None)
                        if d is not None and getattr(d, "content", None):
                            parts.append(d.content)
            content = "".join(parts).strip()
            if not content:
                raise RuntimeError("Empty streaming NLI reply")
            return (
                {"response": content},
                {
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "total_tokens": t_tok,
                },
            )
        except Exception as exc:
            last_err = exc
            status = getattr(exc, "status_code", None)
            if status in (400, 401, 402, 403, 404, 422):
                raise
            wait = min(45.0, 3.5 * attempt) + random.uniform(0.0, 1.5)
            print(
                f"[CitationNLI] retry {attempt}/8 ({type(exc).__name__}: {str(exc)[:140]}); sleep {wait:.1f}s",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"Streaming NLI failed after retries: {last_err}")


base_eval.call_nli = _streaming_call_nli


def _discover_seed_papers(seed_root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not seed_root.is_dir():
        return mapping
    for tf in seed_root.rglob("outline_tree.json"):
        if "eval" in tf.parts or "archive" in str(tf).lower():
            continue
        pj = tf.parent / "papers.jsonl"
        if not pj.is_file():
            continue
        try:
            topic = str(json.loads(tf.read_text(encoding="utf-8")).get("topic") or "").strip()
        except Exception:
            continue
        if topic:
            mapping[topic] = pj
    return mapping


def _prepare_evidence_dir(
    evidence_dir: Path,
    seed_map: dict[str, Path],
    seer_run_root: Path | None = None,
) -> Path:
    evidence_dir.mkdir(parents=True, exist_ok=True)
    # First symlink frozen 15-topic seed corpora
    for topic, src in seed_map.items():
        dst = evidence_dir / f"{topic}.papers.jsonl"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    # Override with run-specific papers.jsonl for SEER runs (contains seed + any browsed papers)
    if seer_run_root and seer_run_root.is_dir():
        for ot in seer_run_root.glob("*/outline_tree.json"):
            pj = ot.parent / "papers.jsonl"
            if not pj.is_file():
                continue
            try:
                topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
            except Exception:
                continue
            if topic:
                dst = evidence_dir / f"{topic}.papers.jsonl"
                if dst.is_symlink() or dst.exists():
                    dst.unlink()
                dst.symlink_to(pj)
    return evidence_dir


def _stage_seer_completed(seer_run_root: Path, staged_dir: Path) -> int:
    staged_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    if not seer_run_root.is_dir():
        return 0
    for d in sorted(seer_run_root.iterdir()):
        if not d.is_dir():
            continue
        ot = d / "outline_tree.json"
        if not ot.is_file():
            continue
        mds = [p for p in sorted(d.glob("survey-*.md")) if p.name != "survey-partial.md" and p.stat().st_size > 2000]
        if not mds:
            continue
        try:
            topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
        except Exception:
            continue
        if not topic:
            continue
        dst = staged_dir / f"{topic}.md"
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(mds[-1])
        count += 1
    return count


def _evaluate_arm(
    *,
    arm_id: str,
    label: str,
    survey_dir: Path,
    evidence_dir: Path,
    output_dir: Path,
    model: str,
    api_key: str,
    api_url: str,
    topic_concurrency: int = 2,
    batch_size: int = 12,
    limit: int = 0,
) -> dict[str, Any] | None:
    if not survey_dir.is_dir():
        print(f"[SKIP missing dir] {arm_id}: {survey_dir}", flush=True)
        return None
    files = sorted(p for p in survey_dir.glob("*.md") if p.is_file() and p.stat().st_size > 2000)
    if limit > 0:
        files = files[:limit]
    if not files:
        print(f"[SKIP no surveys] {arm_id}: {survey_dir}", flush=True)
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ CITATION EVAL: {arm_id} ({label}, n={len(files)}, judge={model}) ================", flush=True)
    t0 = time.time()

    def _one(sf: Path) -> dict[str, Any]:
        return batch_eval.evaluate_document_batch(
            survey_file=sf,
            output_dir=output_dir,
            model=model,
            api_key=api_key,
            api_url=api_url.rstrip("/"),
            evidence_dir=evidence_dir,
            source_max_chars=12000,
            source_chunk_chars=3000,
            batch_size=batch_size,
            batch_max_chars=90000,
            parse_attempts=3,
            resume=True,
        )

    docs_by_name: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, topic_concurrency)) as pool:
        futs = {pool.submit(_one, sf): sf for sf in files}
        for fut in concurrent.futures.as_completed(futs):
            sf = futs[fut]
            doc = fut.result()
            docs_by_name[sf.name] = doc
            m = doc["metrics"]
            print(
                f"  [DOC DONE] {arm_id} | {sf.stem[:46]:46s} | Rec={m['Citation Recall']:.3f} Prec={m['Citation Precision']:.3f} Valid={m['Valid Ratio']:.3f}",
                flush=True,
            )

    documents = [docs_by_name[sf.name] for sf in files]
    report = base_eval.write_report(
        output_dir,
        documents,
        {
            "runner": "batched_streaming",
            "arm_id": arm_id,
            "label": label,
            "survey_dir": str(survey_dir),
            "evidence_dir": str(evidence_dir),
            "model": model,
            "batch_size": batch_size,
            "resume": True,
        },
    )
    agg = report["aggregate"]["metrics"]
    elapsed = round(time.time() - t0, 1)
    print(
        f"[ARM DONE] {arm_id} (n={len(documents)}, {elapsed}s) | Recall={agg['Citation Recall']:.4f} | Precision={agg['Citation Precision']:.4f} | Valid={agg['Valid Ratio']:.4f}",
        flush=True,
    )
    return {
        "arm_id": arm_id,
        "label": label,
        "n": len(documents),
        "citation_recall": agg["Citation Recall"],
        "citation_precision": agg["Citation Precision"],
        "valid_ratio": agg["Valid Ratio"],
        "elapsed_sec": elapsed,
        "output_dir": str(output_dir),
    }


def _write_summary(out_root: Path, rows: list[dict[str, Any]], judge: str) -> None:
    (out_root / "citation_scores_summary.json").write_text(
        json.dumps({"judge": judge, "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        f"# DeepSurvey Citation Evaluation Summary (Judge: `{judge}`)",
        "",
        f"Updated: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "| Arm | System | N | Citation Recall | Citation Precision | Valid Ratio |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['arm_id']}` | {r['label']} | {r['n']} | **{r['citation_recall']:.2f}** ({r['citation_recall']:.4f}) | **{r['citation_precision']:.2f}** ({r['citation_precision']:.4f}) | **{r['valid_ratio']:.2f}** ({r['valid_ratio']:.4f}) |"
        )
    (out_root / "citation_scores_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arms",
        default="surveygen_glm53,autosurvey_glm53,surveyforge_glm53,seer_glm53_true,seer_deepseek_best,surveyx_glm53,lira_glm53",
    )
    ap.add_argument("--model", default="kimi-k3.1-pro")
    ap.add_argument("--topic-concurrency", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="If >0, only evaluate first N surveys per arm (smoke test)")
    ap.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    ap.add_argument("--output-root", default=str(REPO_ROOT / "outputs/citation_eval_kimi_20261218"))
    args = ap.parse_args()

    env_vals = dotenv_values(args.env_file) if os.path.isfile(args.env_file) else {}
    api_key = os.getenv("WRITER_API_KEY") or env_vals.get("WRITER_API_KEY") or ""
    api_url = os.getenv("WRITER_BASE_URL") or env_vals.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1"
    if not api_key:
        raise SystemExit("Missing WRITER_API_KEY")

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    seed_map = _discover_seed_papers(SEED_ROOT_DEFAULT)
    shared_ev = _prepare_evidence_dir(out_root / "_evidence_shared", seed_map)

    b_root = REPO_ROOT / "outputs/baselines_glm53_15topics_20261217"
    seer_glm_root = REPO_ROOT / "outputs/main_table_glm53_true_20261218/glm-5_3-flash_seer_refactored"
    seer_ds_root = REPO_ROOT / "outputs/main_table_glm53_best_20261217/glm-5_3-flash_seer_refactored"

    seer_glm_staged = out_root / "_staged_seer_glm53"
    seer_ds_staged = out_root / "_staged_seer_deepseek"
    _stage_seer_completed(seer_glm_root, seer_glm_staged)
    _stage_seer_completed(seer_ds_root, seer_ds_staged)
    seer_glm_ev = _prepare_evidence_dir(out_root / "_evidence_seer_glm53", seed_map, seer_glm_root)
    seer_ds_ev = _prepare_evidence_dir(out_root / "_evidence_seer_deepseek", seed_map, seer_ds_root)

    registry: dict[str, tuple[str, Path, Path]] = {
        "surveygen_glm53": ("SurveyGen (GLM-5.3-Flash)", b_root / "surveygen_glm-5_3-flash/generated", shared_ev),
        "autosurvey_glm53": ("AutoSurvey (GLM-5.3-Flash)", b_root / "autosurvey_glm-5_3-flash/generated", shared_ev),
        "surveyforge_glm53": ("SurveyForge (GLM-5.3-Flash)", b_root / "surveyforge_glm-5_3-flash/generated", shared_ev),
        "surveyx_glm53": ("SurveyX (GLM-5.3-Flash)", b_root / "surveyx_glm-5_3-flash/generated", shared_ev),
        "lira_glm53": ("LiRA (GLM-5.3-Flash)", b_root / "lira_glm-5_3-flash/generated", shared_ev),
        "seer_glm53_true": ("SEER (GLM-5.3-Flash)", seer_glm_staged, seer_glm_ev),
        "seer_deepseek_best": ("SEER (DeepSeek-V4.1-Flash)", seer_ds_staged, seer_ds_ev),
    }

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    # Preserve previously completed arm rows on resume
    summary_json = out_root / "citation_scores_summary.json"
    existing_by_id: dict[str, dict[str, Any]] = {}
    if summary_json.is_file():
        try:
            for r in json.loads(summary_json.read_text(encoding="utf-8")).get("arms", []):
                existing_by_id[r["arm_id"]] = r
        except Exception:
            pass

    for arm_id in selected:
        if arm_id not in registry:
            print(f"[SKIP unknown arm] {arm_id}", flush=True)
            continue
        label, sdir, edir = registry[arm_id]
        row = _evaluate_arm(
            arm_id=arm_id,
            label=label,
            survey_dir=sdir,
            evidence_dir=edir,
            output_dir=out_root / arm_id,
            model=args.model,
            api_key=api_key,
            api_url=api_url,
            topic_concurrency=args.topic_concurrency,
            batch_size=args.batch_size,
            limit=args.limit,
        )
        if row is not None:
            existing_by_id[arm_id] = row
            _write_summary(out_root, list(existing_by_id.values()), args.model)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
