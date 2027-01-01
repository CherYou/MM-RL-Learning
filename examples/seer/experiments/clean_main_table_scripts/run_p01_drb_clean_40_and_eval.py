#!/usr/bin/env python3
"""P0-1: Zero-Anomaly Pure Adaptive (D_min=1..3, B_leaf=24, B_plan=10, B_child=2) DRB 40/40 Runner
+ Concurrent Official Gemini-2.5-Pro (RACE) & Gemini-2.5-Flash (FACT) Evaluator.

Carbon Audit Guardrails strictly enforced:
  - Guardrail #1 (Original Timestamp Preservation): Copies the 5 untouched 100%-zero-failure pure
    1..3 runs (GLM: q_056_en; DS: q_010_zh, q_023_zh, q_062_en, q_076_en from runs_v1_archive) with
    `shutil.copy2` preserving original file mtimes & NEVER touching `meta.json` / `task_token_usage.json`.
  - Guardrail #2 (100% Budget Alignment): Runs the 19 remaining GLM-5.3 + 16 remaining DS-V4.1 tasks
    (including q_095_en fresh since old q_095_en had 1 failed leaf) under the EXACT same tree budget
    as the 5 reused runs:
      --min-depth 1 --max-depth 3, enable_global_restructure=False,
      B_leaf=24, B_plan=10, B_child=2, target_words=28000,
      SURVEY_AUTO_DRAFT_MAX_ROUNDS=8, SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS=3,
      SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE=1 (hard 0-empty-section gate!).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[2]
RUNNER_ENV = Path(__file__).resolve().parents[2] / '.env'
OLD_DRB_OUT = Path(__file__).resolve().parents[2] / 'outputs' / 'deepresearch_bench_10zh_10en_20261221'
EXT_DRB_DIR = SEER_REPO / "external" / "deep_research_bench"
PATCHED_EVAL_SRC = OLD_DRB_OUT / "drb_eval_gemini25"
WORK_ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'clean_main_table_20261229' / 'p01_drb_clean_40'
QUERY_FILE = EXT_DRB_DIR / "data" / "prompt_data" / "query.jsonl"
JUDGE_ENV_SRC = OLD_DRB_OUT / ".eval_judge.env"

ALL_20_IDS: tuple[int, ...] = (10, 56, 19, 71, 20, 76, 23, 88, 49, 97, 7, 62, 8, 72, 13, 89, 29, 93, 39, 95)
REUSE_PURE_MAP: dict[str, dict[int, tuple[str, Path]]] = {
    "seer_glm_5_3_flash": {
        56: ("q_056_en", OLD_DRB_OUT / "runs" / "seer_glm_5_3_flash" / "q_056_en"),
    },
    "seer_deepseek_v4_1_flash": {
        10: ("q_010_zh", OLD_DRB_OUT / "runs_v1_archive" / "seer_deepseek_v4_1_flash" / "q_010_zh_20261225_020636"),
        23: ("q_023_zh", OLD_DRB_OUT / "runs_v1_archive" / "seer_deepseek_v4_1_flash" / "q_023_zh_20261224_231517"),
        62: ("q_062_en", OLD_DRB_OUT / "runs_v1_archive" / "seer_deepseek_v4_1_flash" / "q_062_en_20261225_081009"),
        76: ("q_076_en", OLD_DRB_OUT / "runs_v1_archive" / "seer_deepseek_v4_1_flash" / "q_076_en_20261225_050903"),
    },
}

ARMS = (
    ("glm-5.3-flash", "deepseek-v4.1-flash", "seer_glm_5_3_flash"),
    ("deepseek-v4.1-flash", "glm-5.3-flash", "seer_deepseek_v4_1_flash"),
)


def _parse_env(path: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    if not path.is_file():
        return kv
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            out.append(json.loads(s))
        except Exception:
            pass
    return out


def _find_final_md(run_dir: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    cands = sorted(
        (p for p in run_dir.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 2000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _copytree_preserve_timestamps(src: Path, dst: Path) -> None:
    """Copy directory tree preserving exact original file and directory mtimes."""
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        d_item = dst / item.name
        if item.is_dir():
            _copytree_preserve_timestamps(item, d_item)
        else:
            shutil.copy2(item, d_item)
    st = src.stat()
    try:
        os.utime(dst, (st.st_atime, st.st_mtime))
    except OSError:
        pass


def _audit_single_drb_run(td: Path, expected_model: str) -> dict[str, Any]:
    rep = _find_final_md(td)
    ot_p = td / "outline_tree.json"
    tu_p = td / "task_token_usage.json"
    has_restruct = any(x.name.startswith("outline_restructured_agent") for x in td.iterdir()) if td.is_dir() else False
    has_failures = (td / "draft-leaf-failures.json").exists()
    min_depth_forced = 0
    if ot_p.is_file():
        min_depth_forced = ot_p.read_text(encoding="utf-8", errors="ignore").count('"min_depth_forced"')
    models = []
    if tu_p.is_file():
        try:
            tu = json.loads(tu_p.read_text(encoding="utf-8"))
            models = sorted((tu.get("by_model") or {}).keys())
        except Exception:
            pass
    model_ok = (len(models) == 1) and (models[0].lower() == expected_model.lower())
    passed = bool(rep is not None and ot_p.is_file() and not has_restruct and not has_failures and min_depth_forced == 0 and model_ok)
    return {
        "passed": passed,
        "report": rep.name if rep else None,
        "has_restruct": has_restruct,
        "has_failures": has_failures,
        "min_depth_forced": min_depth_forced,
        "models": models,
    }


def _bootstrap_workspace(queries: dict[int, dict[str, Any]]) -> None:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    # 1. Copy .eval_judge.env into WORK_ROOT (kept strictly outside SEER submission repo!)
    if not (WORK_ROOT / ".eval_judge.env").is_file():
        shutil.copy2(JUDGE_ENV_SRC, WORK_ROOT / ".eval_judge.env")
    # 2. Prepare Windows-native zero-symlink drb_eval_gemini25/
    eval_dir = WORK_ROOT / "drb_eval_gemini25"
    if not (eval_dir / "deepresearch_bench_race.py").is_file():
        eval_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PATCHED_EVAL_SRC / "deepresearch_bench_race.py", eval_dir / "deepresearch_bench_race.py")
        if not (eval_dir / "utils").is_dir():
            shutil.copytree(PATCHED_EVAL_SRC / "utils", eval_dir / "utils", copy_function=shutil.copy2)
        for sub in ("data", "prompt"):
            if not (eval_dir / sub).is_dir():
                shutil.copytree(EXT_DRB_DIR / sub, eval_dir / sub, copy_function=shutil.copy2)

    # 3. Copy the 5 untouched 100%-zero-failure pure 1..3 runs preserving exact original timestamps!
    for tag, id_map in REUSE_PURE_MAP.items():
        for qid, (qname, src_dir) in id_map.items():
            dst_dir = WORK_ROOT / "runs" / tag / qname
            if not dst_dir.is_dir():
                assert src_dir.is_dir(), f"Missing reusable pure run: {src_dir}"
                print(f"[P0-1 REUSE] Preserving original timestamps: {src_dir.name} -> {tag}/{qname}", flush=True)
                _copytree_preserve_timestamps(src_dir, dst_dir)

        # Copy existing RACE rows for ONLY those reused IDs (preserving original RACE scores!)
        race_dst = WORK_ROOT / "results" / "race_gemini25" / tag / "raw_results.jsonl"
        race_dst.parent.mkdir(parents=True, exist_ok=True)
        existing_race = {int(r["id"]): r for r in _load_jsonl(race_dst) if "overall_score" in r}
        if not all(qid in existing_race for qid in id_map):
            old_race_dir = OLD_DRB_OUT / "results" / "race_gemini25" / tag
            src_race_map: dict[int, dict[str, Any]] = {}
            for fn in ("raw_results.jsonl", "raw_results_v1_backup.jsonl"):
                for r in _load_jsonl(old_race_dir / fn):
                    if "overall_score" in r and "error" not in r:
                        src_race_map[int(r["id"])] = r
            # Prefer v1 backup for DS reused IDs!
            if "deepseek" in tag:
                for r in _load_jsonl(old_race_dir / "raw_results_v1_backup.jsonl"):
                    if "overall_score" in r and "error" not in r:
                        src_race_map[int(r["id"])] = r
            for qid in id_map:
                if qid in src_race_map and qid not in existing_race:
                    existing_race[qid] = src_race_map[qid]
            race_dst.write_text(
                "\n".join(json.dumps(existing_race[k], ensure_ascii=False) for k in sorted(existing_race)) + "\n",
                encoding="utf-8",
            )

        # Copy existing FACT by_task/q_XXX directories for ONLY those reused IDs!
        for qid in id_map:
            fact_src = OLD_DRB_OUT / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}"
            fact_dst = WORK_ROOT / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}"
            if fact_src.is_dir() and not fact_dst.is_dir():
                _copytree_preserve_timestamps(fact_src, fact_dst)

    # Export initial raw JSONLs
    for model, _em, tag in ARMS:
        _export_raw_jsonl(tag, queries)


def _export_raw_jsonl(tag: str, queries: dict[int, dict[str, Any]]) -> int:
    raw_dir = WORK_ROOT / "data" / "test_data" / "raw_data"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / f"{tag}.jsonl"
    recs = []
    for qid in ALL_20_IDS:
        q = queries[qid]
        lang = q.get("language", "unk")
        td = WORK_ROOT / "runs" / tag / f"q_{qid:03d}_{lang}"
        rep = _find_final_md(td)
        if rep is not None and not (td / "draft-leaf-failures.json").exists():
            recs.append({
                "id": qid,
                "prompt": q["prompt"],
                "article": rep.read_text(encoding="utf-8", errors="ignore"),
            })
    tmp = raw_file.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + ("\n" if recs else ""), encoding="utf-8")
    tmp.replace(raw_file)
    return len(recs)


def _build_drb_gen_env(model: str, eval_model: str) -> dict[str, str]:
    kv = _parse_env(RUNNER_ENV)
    env = dict(os.environ)
    env.update(kv)
    env["SURVEY_ENV_FILE"] = str(RUNNER_ENV)
    env["SURVEY_ENV_OVERRIDE"] = "0"
    for role_var in (
        "WRITER_MODEL",
        "SEARCH_MODEL",
        "OUTLINE_MODEL",
        "MARKDOWN_MODEL",
        "CITATION_JUDGE_MODEL",
        "PAPER_SEARCH_SUMMARY_MODEL_NAME",
    ):
        env[role_var] = model
    env["EVAL_MODEL"] = eval_model

    # Pure adaptive 1..3 aligned with the 5 reused runs (Guardrail #2: B_leaf=24, B_plan=10, B_child=2)
    env["SURVEY_DEEPSEEK_THINKING"] = "default"
    env["SURVEY_TASK_PROFILE_ENABLED"] = "1"
    env["SURVEY_AUTO_DEEPXIV_MODE"] = "auto"
    env["SURVEY_AUTO_ENABLE_DEEPXIV_SEARCH"] = "1"
    env["SURVEY_AUTO_SEED_USE_DEEPXIV"] = "1"
    env["SURVEY_AUTO_MIN_ACADEMIC_PAPERS"] = "0"
    env["SURVEY_AUTO_MIN_RECENT_PAPERS"] = "0"
    env["SURVEY_AUTO_NON_LEAF_MIN_ACADEMIC_PAPERS"] = "0"
    env["SURVEY_AUTO_NON_LEAF_MIN_RECENT_PAPERS"] = "0"
    env["SURVEY_AUTO_INJECT_COMMON_SECTIONS"] = "0"
    env["SURVEY_MM_RENDER_ENABLED"] = "0"
    env["SURVEY_MM_REVIEW_ENABLED"] = "0"
    env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "0"
    env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "1"

    env["SURVEY_AUTO_MIN_TOTAL_PAPERS"] = "350"
    env["SURVEY_AUTO_SECTION_MIN_PAPERS"] = "20"
    env["SURVEY_AUTO_SEED_SEARCH_TOP_K"] = "25"
    env["SURVEY_AUTO_SEED_SEARCH_CONCURRENCY"] = "4"
    env["SURVEY_AUTO_PREBROWSE_PER_LEAF"] = "7"
    env["SURVEY_AUTO_PREBROWSE_CONCURRENCY"] = "3"
    env["SURVEY_AUTO_MAX_TOTAL_LEAVES"] = "24"
    env["SURVEY_AUTO_MAX_PLANNING_CALLS"] = "10"
    env["SURVEY_AUTO_MAX_EXPANDED_CHILDREN_L2"] = "2"
    env["SURVEY_TARGET_DOC_WORDS"] = "28000"

    # Use working HTTPS Serper URL & verified HTTP-200 Jina Embeddings v3
    if env.get("SERPER_SEARCH_URL", "").startswith("http://search.example.invalid"):
        env["SERPER_SEARCH_URL"] = env["SERPER_SEARCH_URL"].replace("http://", "https://", 1)
    jina_key = kv.get("JINA_API_KEY") or kv.get("JINA_READER_API_KEY") or ""
    if jina_key:
        env["SURVEY_EMBEDDING_API_KEY"] = jina_key
        env["SURVEY_EMBEDDING_BASE_URL"] = "https://api.jinaai.cn/v1"
        env["SURVEY_EMBEDDING_MODEL"] = "jina-embeddings-v3"
        env["SURVEY_EMBEDDING_DIMENSION"] = "1024"
        env["SURVEY_EMBEDDING_BATCH"] = "24"
        env["SURVEY_EMBEDDING_CONCURRENCY"] = "3"
        env["SURVEY_EMBEDDING_CACHE_DIR"] = str(WORK_ROOT / "emb_cache")

    env["PYTHONUNBUFFERED"] = "1"
    env["MAX_CHAT_RETRIES"] = "12"
    env["LLM_REQUEST_TIMEOUT"] = "180"
    env["SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES"] = "1"
    env["SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE"] = "1"
    env["SURVEY_AUTO_DRAFT_MAX_ROUNDS"] = "8"
    env["SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS"] = "3"
    env["SURVEY_AUTO_DRAFT_MAX_TOKENS"] = "16384"
    env["SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY"] = "3"
    env["SURVEY_AUTO_CHILD_CONCURRENCY"] = "2"
    env["SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS"] = "4"
    env["SURVEY_CITATION_GROUNDING_COMPACT_EVIDENCE_CHARS"] = "900"
    env["SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS"] = "8192"
    env["SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS"] = "4096"
    env["SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS"] = "16384"
    env["SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS"] = "6"
    env["SURVEY_CITATION_GROUNDING_CONCURRENCY"] = "4"
    env["SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES"] = "1"
    env["SURVEY_POLISH_MAX_TOKENS"] = "12288"
    env["SURVEY_GLOBAL_POLISH_ENABLED"] = "0"
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(pvar, None)
    return env


def _build_eval_env() -> dict[str, str]:
    seer_kv = _parse_env(RUNNER_ENV)
    judge_kv = _parse_env(WORK_ROOT / ".eval_judge.env")
    env = dict(os.environ)
    gkey = judge_kv.get("GEMINI_API_KEY") or judge_kv.get("OPENAI_API_KEY") or ""
    gbase = judge_kv.get("GEMINI_BASE_URL") or "https://api.example-judge-gateway.invalid"
    env["GEMINI_API_KEY"] = gkey
    env["GEMINI_BASE_URL"] = gbase
    env["OPENAI_API_KEY"] = gkey
    env["OPENAI_BASE_URL"] = judge_kv.get("OPENAI_BASE_URL") or "https://api.example-judge-gateway.invalid"
    env["JINA_API_KEY"] = judge_kv.get("JINA_API_KEY") or seer_kv.get("JINA_API_KEY") or ""
    env["SEER_REPO_ROOT"] = str(SEER_REPO)
    env["RACE_MODEL"] = "gemini-2.5-pro"
    env["FACT_MODEL"] = "gemini-2.5-flash"
    env["DEEPRESEARCH_CLEAN_MODE"] = "local"
    env["PYTHONUNBUFFERED"] = "1"
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(pvar, None)
    return env


async def _run_one_drb_task(
    *,
    model: str,
    eval_model: str,
    tag: str,
    query: dict[str, Any],
    queries: dict[int, dict[str, Any]],
    sem: asyncio.Semaphore,
    eval_queue: asyncio.Queue[tuple[str, int]],
) -> dict[str, Any]:
    qid = int(query["id"])
    lang = str(query.get("language") or "unk")
    prompt = str(query.get("prompt") or "").strip()
    run_dir = WORK_ROOT / "runs" / tag / f"q_{qid:03d}_{lang}"

    # Check if already completed and zero-anomaly compliant (including the 5 reused pure runs!)
    aud = _audit_single_drb_run(run_dir, model)
    if aud["passed"]:
        print(f"[P0-1 SKIP PURE OK] {tag}/q_{qid:03d}_{lang} -> {aud['report']}", flush=True)
        await eval_queue.put((tag, qid))
        return {"tag": tag, "id": qid, "status": "ok_existing", **aud}

    async with sem:
        run_dir.mkdir(parents=True, exist_ok=True)
        env = _build_drb_gen_env(model, eval_model)
        for attempt in range(1, 4):
            # Remove stale failure file before attempt
            fl = run_dir / "draft-leaf-failures.json"
            if fl.exists():
                fl.unlink()
            if (run_dir / "outline_tree.json").is_file() and (run_dir / "outline.json").is_file():
                cmd = [
                    sys.executable, "-u", "-m", "seer",
                    "--stage", "draft",
                    "--topic", prompt,
                    "--outline-result", str(run_dir),
                    "--no-multimodal-render", "--no-common-sections", "--no-latex",
                ]
            else:
                cmd = [
                    sys.executable, "-u", "-m", "seer",
                    "--stage", "pipeline",
                    "--topic", prompt,
                    "--min-depth", "1",
                    "--max-depth", "3",
                    "--exact-run-dir", str(run_dir),
                    "--no-multimodal-render", "--no-common-sections", "--no-latex",
                ]
            log_p = run_dir / "runner.log"
            t0 = time.time()
            print(f"[P0-1 GEN START] {tag}/q_{qid:03d}_{lang} (attempt {attempt}/3) | {prompt[:60]}", flush=True)
            with log_p.open("a", encoding="utf-8") as lf:
                lf.write(f"\n=== P0-1 CLEAN 1..3 (B_leaf=24,B_plan=10,B_child=2) {time.strftime('%Y-%m-%d %H:%M:%S')} attempt={attempt} ===\n")
                lf.flush()
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(SEER_REPO),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
                rc = await proc.wait()
            elapsed = round(time.time() - t0, 1)
            aud = _audit_single_drb_run(run_dir, model)
            if rc == 0 and aud["passed"]:
                _export_raw_jsonl(tag, queries)
                print(f"[P0-1 GEN OK] {tag}/q_{qid:03d}_{lang} in {elapsed}s | {aud['report']}", flush=True)
                await eval_queue.put((tag, qid))
                return {"tag": tag, "id": qid, "status": "ok", "elapsed_sec": elapsed, **aud}
            print(f"[P0-1 GEN RETRY] {tag}/q_{qid:03d}_{lang} attempt={attempt} rc={rc} aud={aud} elapsed={elapsed}s", flush=True)
        return {"tag": tag, "id": qid, "status": "failed", **aud}


def _eval_one_task_sync(tag: str, qid: int, queries: dict[int, dict[str, Any]], eval_env: dict[str, str]) -> None:
    eval_dir = WORK_ROOT / "drb_eval_gemini25"
    raw_dir = WORK_ROOT / "data" / "test_data" / "raw_data"
    cleaned_dir = WORK_ROOT / "data" / "test_data" / "cleaned_data"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    _export_raw_jsonl(tag, queries)

    # 1. RACE (gemini-2.5-pro) if not already scored
    race_dir = WORK_ROOT / "results" / "race_gemini25" / tag
    race_dir.mkdir(parents=True, exist_ok=True)
    race_jsonl = race_dir / "raw_results.jsonl"
    valid_race = [r for r in _load_jsonl(race_jsonl) if "error" not in r and "overall_score" in r]
    if qid not in {int(r["id"]) for r in valid_race}:
        if race_jsonl.is_file():
            race_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in valid_race) + ("\n" if valid_race else ""), encoding="utf-8")
        sub_q = race_dir / f"_query_q{qid:03d}.jsonl"
        sub_q.write_text(json.dumps(queries[qid], ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[P0-1 RACE START] {tag} q_{qid:03d} (gemini-2.5-pro)", flush=True)
        cmd = [
            sys.executable, "-u", str(eval_dir / "deepresearch_bench_race.py"),
            tag,
            "--raw_data_dir", str(raw_dir),
            "--cleaned_data_dir", str(cleaned_dir),
            "--max_workers", "1",
            "--query_file", str(sub_q),
            "--output_dir", str(race_dir),
        ]
        rc = subprocess.run(cmd, cwd=str(eval_dir), env=eval_env, check=False).returncode
        print(f"[P0-1 RACE DONE] {tag} q_{qid:03d} rc={rc}", flush=True)

    # 2. FACT (gemini-2.5-flash + Jina) if not already scored
    fact_tdir = WORK_ROOT / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}"
    val_p = fact_tdir / "validated.jsonl"
    stat_p = fact_tdir / "fact_result.txt"
    if not (val_p.is_file() and stat_p.is_file() and val_p.stat().st_size > 10):
        fact_tdir.mkdir(parents=True, exist_ok=True)
        raw_map = {int(r["id"]): r for r in _load_jsonl(raw_dir / f"{tag}.jsonl")}
        rec = raw_map.get(qid)
        if rec:
            one_raw = fact_tdir / "raw.jsonl"
            one_q = fact_tdir / "query.jsonl"
            one_raw.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
            one_q.write_text(json.dumps(queries[qid], ensure_ascii=False) + "\n", encoding="utf-8")
            ext_p = fact_tdir / "extracted.jsonl"
            ded_p = fact_tdir / "deduplicated.jsonl"
            scr_p = fact_tdir / "scraped.jsonl"
            print(f"[P0-1 FACT START] {tag} q_{qid:03d} (gemini-2.5-flash)", flush=True)
            steps = [
                (ext_p, [sys.executable, "-u", "-m", "utils.extract_structured", "--raw_data_path", str(one_raw), "--output_path", str(ext_p), "--force"]),
                (ded_p, [sys.executable, "-u", "-m", "utils.deduplicate_exact", "--raw_data_path", str(ext_p), "--output_path", str(ded_p)]),
                (scr_p, [sys.executable, "-u", "-m", "utils.scrape", "--raw_data_path", str(ded_p), "--output_path", str(scr_p), "--n_total_process", "4"]),
                (val_p, [sys.executable, "-u", "-m", "utils.validate", "--raw_data_path", str(scr_p), "--output_path", str(val_p), "--query_data_path", str(one_q), "--n_total_process", "4"]),
                (stat_p, [sys.executable, "-u", "-m", "utils.stat", "--input_path", str(val_p), "--output_path", str(stat_p)]),
            ]
            for out_p, cmd in steps:
                if cmd[3] not in ("utils.extract_structured", "utils.deduplicate_exact") and out_p.is_file() and out_p.stat().st_size > 10:
                    continue
                rc = subprocess.run(cmd, cwd=str(eval_dir), env=eval_env, check=False).returncode
                if rc != 0:
                    print(f"[P0-1 FACT WARN] {tag} q_{qid:03d} step {cmd[3]} rc={rc}", flush=True)
                    break
            if stat_p.is_file():
                print(f"[P0-1 FACT DONE] {tag} q_{qid:03d}: {stat_p.read_text(encoding='utf-8').strip().replace(chr(10), ' | ')}", flush=True)


async def _eval_worker(eval_queue: asyncio.Queue[tuple[str, int] | None], queries: dict[int, dict[str, Any]], eval_env: dict[str, str]) -> None:
    while True:
        item = await eval_queue.get()
        if item is None:
            eval_queue.task_done()
            break
        tag, qid = item
        try:
            await asyncio.to_thread(_eval_one_task_sync, tag, qid, queries, eval_env)
        except Exception as exc:
            print(f"[P0-1 EVAL ERR] {tag} q_{qid:03d}: {exc}", flush=True)
        finally:
            eval_queue.task_done()


async def async_main() -> int:
    queries = {int(q["id"]): q for q in _load_jsonl(QUERY_FILE) if int(q["id"]) in set(ALL_20_IDS)}
    assert len(queries) == 20, f"Expected 20 queries, got {len(queries)}"
    _bootstrap_workspace(queries)

    eval_env = _build_eval_env()
    eval_queue: asyncio.Queue[tuple[str, int] | None] = asyncio.Queue()
    eval_workers = [asyncio.create_task(_eval_worker(eval_queue, queries, eval_env)) for _ in range(2)]

    sem_glm = asyncio.Semaphore(2)
    sem_ds = asyncio.Semaphore(2)
    jobs = []
    for qid in ALL_20_IDS:
        jobs.append(_run_one_drb_task(model="glm-5.3-flash", eval_model="deepseek-v4.1-flash", tag="seer_glm_5_3_flash", query=queries[qid], queries=queries, sem=sem_glm, eval_queue=eval_queue))
        jobs.append(_run_one_drb_task(model="deepseek-v4.1-flash", eval_model="glm-5.3-flash", tag="seer_deepseek_v4_1_flash", query=queries[qid], queries=queries, sem=sem_ds, eval_queue=eval_queue))

    gen_results = await asyncio.gather(*jobs)
    for _ in eval_workers:
        await eval_queue.put(None)
    await asyncio.gather(*eval_workers)

    # Final Zero-Anomaly Gate Summary
    gate_report = {"completed_at": time.strftime("%Y-%m-%d %H:%M:%S"), "arms": {}}
    for model, _em, tag in ARMS:
        _export_raw_jsonl(tag, queries)
        auds = [_audit_single_drb_run(WORK_ROOT / "runs" / tag / f"q_{qid:03d}_{queries[qid]['language']}", model) for qid in ALL_20_IDS]
        race_rows = [r for r in _load_jsonl(WORK_ROOT / "results" / "race_gemini25" / tag / "raw_results.jsonl") if "overall_score" in r and "error" not in r]
        fact_ok = sum(1 for qid in ALL_20_IDS if (WORK_ROOT / "results" / "fact_gemini25" / tag / "by_task" / f"q_{qid:03d}" / "validated.jsonl").is_file())
        gate_report["arms"][tag] = {
            "passed_gen": sum(1 for a in auds if a["passed"]),
            "restruct_count": sum(1 for a in auds if a["has_restruct"]),
            "failure_count": sum(1 for a in auds if a["has_failures"]),
            "min_depth_forced_total": sum(a["min_depth_forced"] for a in auds),
            "race_done": len({int(r["id"]) for r in race_rows}),
            "fact_done": fact_ok,
        }
    (WORK_ROOT / "P01_ZERO_ANOMALY_GATE_REPORT.json").write_text(json.dumps(gate_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== [P0-1 ALL 40 TASKS FINISHED] ===", flush=True)
    print(json.dumps(gate_report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
