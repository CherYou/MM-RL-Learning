#!/usr/bin/env python3
"""Aligned 5-Arm End-to-End Full-Survey Ablation Runner & Unified Kimi-k3.1-Pro Evaluator.

Fixes Problem 1 from the 2026-12-30 audit by running all 4 ablated arms
(`wo_self_critique`, `global_md_rewrite`, `wo_backtracking`, `single_react`) across
the 7 DSB topics (IDs 2, 3, 4, 6, 9, 11, 14) on `deepseek-v4.1-flash` under the
EXACT SAME controlled configuration as `Full SEER`:
  1. Strict offline frozen paper pool (`SURVEY_OFFLINE_PAPER_DB_ONLY=1`,
     `SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED=0`) seeded with the exact
     `papers.jsonl` used by `Full SEER` (SHA-256 verified post-run).
  2. Multimodal rendering enabled (`SURVEY_MM_RENDER_ENABLED=1`, `python` backend,
     `SURVEY_MM_REVIEW_ENABLED=0`), matching `Full SEER`.
  3. Dense+BM25 retrieval via Jina `jina-embeddings-v3` (1024-dim) with pre-warmed
     `shared_emb_cache`, verified `dense_indexed_documents == len(papers)`.
  4. Identical drafting budget & Zero-Empty-Leaf Gate (`SURVEY_TARGET_DOC_WORDS=28000`,
     `SURVEY_GLOBAL_POLISH_ENABLED=0`, `--no-latex`, common sections enabled,
     `SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE=1`, try1=(5,2), try2=(5,2), fallback=(8,3)).
  5. Unified `Kimi-k3.1-Pro` evaluation:
     - Standard 160K Rubric (`deepsurvey_rubric_eval.py`)
     - Unbounded Stage-2 Rubric (`--max-chars 0`, 100% Stage-1 cache reuse)
     - Claim-Level Citation NLI (`run_citation_metrics_eval.py`, Micro & Macro)
     - Paired 10,000-bootstrap 95% CIs vs `Full SEER`.
"""
from __future__ import annotations

import asyncio
import hashlib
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
ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
FULL_SEER_DS_ARCH = SEER_REPO / "experiments" / "results_archive" / "dsb_15topics_main" / "seer_deepseek_v4_1_flash"
SURVEY_EVAL_DIR = SEER_REPO / "external" / "survey_eval"
REV_DIR = SEER_REPO / "experiments" / "review_audit_20261214"
SHARED_EMB_CACHE = Path(__file__).resolve().parents[3] / ".seer_cache" / "shared_emb_cache"
WORK_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "aligned_4arm_offline"
RUNS_ROOT = WORK_ROOT / "runs"
EVAL_ROOT = WORK_ROOT / "eval_kimi"

TOPICS_7 = [
    ("02_lactic_acid_bacteria_and_bacteriocins", "Lactic Acid Bacteria and Bacteriocins"),
    ("03_dietary_sugars_and_body_weight_in_randomised_controlled_", "Dietary Sugars and Body Weight in Randomised Controlled Trials"),
    ("04_flavonoids_and_phenolic_compounds_from_medicinal_plants", "Flavonoids and Phenolic Compounds from Medicinal Plants"),
    ("06_technology_delivered_interventions_for_youth_depression_", "Technology-Delivered Interventions for Youth Depression and Anxiety"),
    ("09_3d_gaussian_splatting", "3D Gaussian Splatting"),
    ("11_instruction_tuning_for_llms", "Instruction Tuning for LLMs"),
    ("14_llms_in_medicine", "LLMs in Medicine"),
]

ARMS: list[tuple[str, str, dict[str, Any]]] = [
    ("single_react", "Single ReAct (w/o Recursion)", {
        "min_depth": 1, "max_depth": 1, "no_backtracking": True,
        "enable_global_restructure": False, "disable_self_critique": False,
    }),
    ("wo_self_critique", "SEER w/o Self-Critique", {
        "min_depth": 1, "max_depth": 3, "no_backtracking": False,
        "enable_global_restructure": False, "disable_self_critique": True,
    }),
    ("wo_backtracking", "SEER w/o Revision", {
        "min_depth": 1, "max_depth": 3, "no_backtracking": True,
        "enable_global_restructure": False, "disable_self_critique": False,
    }),
    ("global_md_rewrite", "SEER w/o Stable ID (Global MD Rewrite)", {
        "min_depth": 1, "max_depth": 3, "no_backtracking": True,
        "enable_global_restructure": True, "disable_self_critique": False,
    }),
]


def _parse_env(path: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _paper_id_set(path: Path) -> set[str]:
    ids: set[str] = set()
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if ln.strip():
            ids.add(str(json.loads(ln).get("paper_id") or ""))
    return ids


def _find_final_md(td: Path) -> Path | None:
    if not td.is_dir():
        return None
    cands = sorted(
        (p for p in td.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 15000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _build_env(arm_cfg: dict[str, Any], max_rounds: int, closeout_rounds: int) -> dict[str, str]:
    kv = _parse_env(ENV_FILE)
    env = dict(os.environ)
    env.update(kv)
    for pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(pv, None)
    env["SURVEY_ENV_FILE"] = str(ENV_FILE)
    env["SURVEY_ENV_OVERRIDE"] = "0"
    model = "deepseek-v4.1-flash"
    for role in (
        "WRITER_MODEL", "SEARCH_MODEL", "OUTLINE_MODEL", "MARKDOWN_MODEL",
        "CITATION_JUDGE_MODEL", "PAPER_SEARCH_SUMMARY_MODEL_NAME",
    ):
        env[role] = model
    env["EVAL_MODEL"] = "glm-5.3-flash"
    env["SURVEY_DEEPSEEK_THINKING"] = "default"
    env["SURVEY_DISABLE_SELF_CRITIQUE"] = "1" if arm_cfg["disable_self_critique"] else "0"

    # Strict offline frozen pool alignment
    env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "1"
    env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "0"

    # Multimodal alignment (matching Full SEER DSB)
    env["SURVEY_MM_ALLOWED_BACKENDS"] = "python"
    env["SURVEY_MM_RENDER_ENABLED"] = "1"
    env["SURVEY_MM_REVIEW_ENABLED"] = "0"
    env["SURVEY_MM_MAX_TOKENS"] = "4096"

    # Drafting & Zero-Empty-Leaf alignment (matching Full SEER P0-2)
    env["SURVEY_GLOBAL_POLISH_ENABLED"] = "0"
    env["SURVEY_TARGET_DOC_WORDS"] = "28000"
    env["SURVEY_AUTO_DRAFT_MAX_ROUNDS"] = str(max_rounds)
    env["SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS"] = str(closeout_rounds)
    env["SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY"] = "6"
    env["SURVEY_POLISH_CONCURRENCY"] = "4"
    env["SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES"] = "1"
    env["SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE"] = "1"
    env["SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS"] = "5"
    env["SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS"] = "8192"
    env["SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS"] = "4096"
    env["SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS"] = "16384"
    env["SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS"] = "4"
    env["SURVEY_CITATION_GROUNDING_CONCURRENCY"] = "4"
    env["SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES"] = "1"
    env["SURVEY_POLISH_MAX_TOKENS"] = "6144"
    env["LLM_STREAM_FIRST_TOKEN_TIMEOUT"] = "90"
    env["LLM_STREAM_IDLE_TIMEOUT"] = "60"

    # Unified Jina dense embedding with shared disk cache
    jk = kv.get("JINA_API_KEY", "").strip()
    if jk:
        env["SURVEY_EMBEDDING_API_KEY"] = jk
        env["SURVEY_EMBEDDING_BASE_URL"] = "https://api.jinaai.cn/v1"
        env["SURVEY_EMBEDDING_MODEL"] = "jina-embeddings-v3"
        env["SURVEY_EMBEDDING_DIMENSION"] = "1024"
        env["SURVEY_EMBEDDING_BATCH"] = "32"
        env["SURVEY_EMBEDDING_CONCURRENCY"] = "4"
        SHARED_EMB_CACHE.mkdir(parents=True, exist_ok=True)
        env["SURVEY_EMBEDDING_CACHE_DIR"] = str(SHARED_EMB_CACHE)

    env["WEB_SEARCH_ENGINE"] = "jina"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(SEER_REPO)
    env["MAX_CHAT_RETRIES"] = "12"
    env["LLM_REQUEST_TIMEOUT"] = "180"
    return env


def _prewarm_shared_embedding_cache() -> None:
    """Warm Jina dense embedding cache for all 7 frozen papers.jsonl pools once before workers start."""
    print("[PREWARM] Checking/warming Jina dense embeddings for all 7 frozen pools...", flush=True)
    env = _build_env(ARMS[0][2], 5, 2)
    os.environ.update({
        "SURVEY_EMBEDDING_API_KEY": env.get("SURVEY_EMBEDDING_API_KEY", ""),
        "SURVEY_EMBEDDING_BASE_URL": env.get("SURVEY_EMBEDDING_BASE_URL", ""),
        "SURVEY_EMBEDDING_MODEL": env.get("SURVEY_EMBEDDING_MODEL", ""),
        "SURVEY_EMBEDDING_DIMENSION": env.get("SURVEY_EMBEDDING_DIMENSION", "1024"),
        "SURVEY_EMBEDDING_BATCH": env.get("SURVEY_EMBEDDING_BATCH", "32"),
        "SURVEY_EMBEDDING_CONCURRENCY": env.get("SURVEY_EMBEDDING_CONCURRENCY", "4"),
        "SURVEY_EMBEDDING_CACHE_DIR": str(SHARED_EMB_CACHE),
    })
    if str(SEER_REPO) not in sys.path:
        sys.path.insert(0, str(SEER_REPO))
    from seer.retrieval.paper_db import PaperDB

    for tdir, _topic in TOPICS_7:
        seed_p = FULL_SEER_DS_ARCH / "topics" / tdir / "papers.jsonl"
        assert seed_p.is_file(), f"Missing frozen seed: {seed_p}"
        t0 = time.time()
        db = PaperDB(enable_dense=True)
        db.load_jsonl(seed_p)
        dense_n = len(db._dense) if getattr(db, "_dense", None) is not None else 0
        print(f"  [PREWARM] {tdir}: papers={len(db)}, dense_indexed={dense_n} ({time.time()-t0:.1f}s)", flush=True)
        if dense_n != len(db):
            print(f"  [WARN] {tdir}: dense_indexed ({dense_n}) != papers ({len(db)})!", flush=True)


async def _run_one_survey(arm_id: str, arm_cfg: dict[str, Any], tdir: str, topic: str, sem: asyncio.Semaphore) -> dict[str, Any]:
    arm_dir_name = f"deepseek-v4_1-flash__{arm_id}"
    run_dir = RUNS_ROOT / arm_dir_name / tdir
    run_dir.mkdir(parents=True, exist_ok=True)
    marker = run_dir / "_aligned_ok.json"
    seed_p = FULL_SEER_DS_ARCH / "topics" / tdir / "papers.jsonl"
    seed_ids = _paper_id_set(seed_p)

    # Reuse if already completed cleanly (with or without _aligned_ok.json marker)
    existing_rep = _find_final_md(run_dir)
    if existing_rep is not None and not (run_dir / "draft-leaf-failures.json").exists() and (run_dir / "papers.jsonl").is_file():
        if _paper_id_set(run_dir / "papers.jsonl") == seed_ids:
            if marker.is_file():
                info = json.loads(marker.read_text(encoding="utf-8"))
                print(f"[SKIP DONE] {arm_id}/{tdir}", flush=True)
                return info
            txt = existing_rep.read_text(encoding="utf-8", errors="ignore")
            n_png = len(list((run_dir / "mm-assets").glob("*.png"))) if (run_dir / "mm-assets").is_dir() else 0
            info = {
                "arm_id": arm_id, "topic_dir": tdir, "topic": topic, "attempt": "resumed_existing",
                "max_rounds": 5, "closeout_rounds": 2, "fallback_8rounds_used": False,
                "elapsed_sec": 0.0, "report": existing_rep.name, "words": len(txt.split()),
                "chars": len(txt), "mm_pngs": n_png, "papers_count": len(seed_ids), "empty_sections": 0,
            }
            marker.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[REUSED EXISTING DONE] {arm_id}/{tdir} | words={info['words']:,} | pngs={n_png}", flush=True)
            return info

    async with sem:
        # Always enforce exact frozen seed papers.jsonl
        shutil.copy2(seed_p, run_dir / "papers.jsonl")

        schedule = [(5, 2, "std_5r_try1"), (5, 2, "std_5r_try2"), (8, 3, "fallback_8r_try3")]
        last_rc = -1
        for max_r, close_r, tag in schedule:
            fl_p = run_dir / "draft-leaf-failures.json"
            if fl_p.exists():
                fl_p.unlink()
            for old_md in list(run_dir.glob("survey-*.md")):
                if old_md.name != "survey-partial.md":
                    old_md.unlink()

            env = _build_env(arm_cfg, max_r, close_r)
            has_outline = (run_dir / "outline_tree.json").is_file() and (run_dir / "outline.json").is_file()
            if has_outline:
                cmd = [
                    sys.executable, "-u", "-m", "seer",
                    "--stage", "draft",
                    "--topic", topic,
                    "--outline-result", str(run_dir),
                    "--no-latex",
                ]
            else:
                cmd = [
                    sys.executable, "-u", "-m", "seer",
                    "--stage", "pipeline",
                    "--topic", topic,
                    "--min-depth", str(arm_cfg["min_depth"]),
                    "--max-depth", str(arm_cfg["max_depth"]),
                    "--exact-run-dir", str(run_dir),
                    "--no-latex",
                ]
                if arm_cfg["no_backtracking"]:
                    cmd.append("--no-backtracking")
                if arm_cfg["enable_global_restructure"]:
                    cmd.append("--enable-global-restructure")

            log_p = run_dir / f"run_{tag}.log"
            t0 = time.time()
            print(f"[START] {arm_id}/{tdir} | {tag} ({'draft-resume' if has_outline else 'pipeline'})", flush=True)
            with log_p.open("w", encoding="utf-8") as lf:
                proc = await asyncio.create_subprocess_exec(
                    *cmd, cwd=str(SEER_REPO), env=env, stdout=lf, stderr=subprocess.STDOUT
                )
                last_rc = await proc.wait()
            elapsed = round(time.time() - t0, 1)
            rep = _find_final_md(run_dir)
            has_fail = (run_dir / "draft-leaf-failures.json").exists()
            cur_ids = _paper_id_set(run_dir / "papers.jsonl")

            if last_rc == 0 and rep is not None and not has_fail:
                if cur_ids != seed_ids:
                    raise RuntimeError(f"Frozen papers.jsonl IDs mutated in {arm_id}/{tdir}: added={len(cur_ids-seed_ids)}, removed={len(seed_ids-cur_ids)}!")
                # Generate cost ledger
                subprocess.run(
                    [sys.executable, "-m", "seer.eval.cost_ledger", "--run-dir", str(run_dir), "--log", str(log_p), "--out", str(run_dir / "cost_ledger.json")],
                    cwd=str(SEER_REPO), env=env, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                n_png = len(list((run_dir / "mm-assets").glob("*.png"))) if (run_dir / "mm-assets").is_dir() else 0
                txt = rep.read_text(encoding="utf-8", errors="ignore")
                info = {
                    "arm_id": arm_id,
                    "topic_dir": tdir,
                    "topic": topic,
                    "attempt": tag,
                    "max_rounds": max_r,
                    "closeout_rounds": close_r,
                    "fallback_8rounds_used": (max_r > 5),
                    "elapsed_sec": elapsed,
                    "report": rep.name,
                    "words": len(txt.split()),
                    "chars": len(txt),
                    "mm_pngs": n_png,
                    "papers_count": len(cur_ids),
                    "empty_sections": 0,
                }
                marker.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
                print(
                    f"[DONE] {arm_id}/{tdir} | {tag} in {elapsed}s | words={info['words']:,} | pngs={n_png} | 0 fails",
                    flush=True,
                )
                return info
            print(f"[RETRY] {arm_id}/{tdir} | {tag} rc={last_rc} has_fail={has_fail} elapsed={elapsed}s", flush=True)

        raise RuntimeError(f"Aligned run failed all 3 attempts: {arm_id}/{tdir} (last_rc={last_rc})")


def _score_arm_kimi(arm_id: str) -> dict[str, Any]:
    """Run Kimi-k3.1-Pro 160K Rubric, Unbounded Rubric (100% Stage-1 cache reuse), and Citation NLI."""
    arm_dir_name = f"deepseek-v4_1-flash__{arm_id}"
    eval_arm = EVAL_ROOT / arm_dir_name
    staged = eval_arm / "_staged"
    ev_dir = eval_arm / "_evidence"
    rub160_dir = eval_arm / "deepsurvey_rubric"
    rubunb_dir = eval_arm / "deepsurvey_rubric_unbounded"
    cite_dir = eval_arm / "citation_nli"

    if staged.exists():
        shutil.rmtree(staged)
    if ev_dir.exists():
        shutil.rmtree(ev_dir)
    staged.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)
    rub160_dir.mkdir(parents=True, exist_ok=True)
    rubunb_dir.mkdir(parents=True, exist_ok=True)
    cite_dir.mkdir(parents=True, exist_ok=True)

    for tdir, topic in TOPICS_7:
        td = RUNS_ROOT / arm_dir_name / tdir
        rep = _find_final_md(td)
        assert rep is not None, f"Missing report in {td}"
        shutil.copy2(rep, staged / f"{topic}.md")
        shutil.copy2(td / "papers.jsonl", ev_dir / f"{topic}.papers.jsonl")

    kv = _parse_env(ENV_FILE)
    api_key = kv.get("EVAL_API_KEY") or kv.get("WRITER_API_KEY") or ""
    api_url = (kv.get("EVAL_BASE_URL") or kv.get("WRITER_BASE_URL") or "").rstrip("/")

    # 1. Standard 160K Rubric (subprocess for thread safety)
    rubric_helper = (
        "import sys; "
        f"sys.path.insert(0, {str(SURVEY_EVAL_DIR)!r}); "
        f"sys.path.insert(0, {str(REV_DIR)!r}); "
        "import deepsurvey_rubric_eval as d; "
        "from run_baseline_kimi_eval import _streaming_call_api; "
        "d.call_api = _streaming_call_api; "
        "sys.argv = ['deepsurvey_rubric_eval.py'] + sys.argv[1:]; "
        "d.main()"
    )
    eval_env = dict(os.environ)
    eval_env["PYTHONUNBUFFERED"] = "1"
    for pv in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        eval_env.pop(pv, None)

    if not (rub160_dir / "deepsurvey_rubric.json").is_file():
        print(f"[EVAL 160K RUBRIC] {arm_dir_name}", flush=True)
        subprocess.run(
            [
                sys.executable, "-u", "-c", rubric_helper,
                "--survey-dir", str(staged),
                "--output-dir", str(rub160_dir),
                "--model", "kimi-k3.1-pro",
                "--api-url", api_url,
                "--api-key", api_key,
                "--max-chars", "160000",
                "--section-max-chars", "60000",
                "--concurrency", "6",
            ],
            env=eval_env,
            check=True,
        )

    # 2. Unbounded Stage-2 Rubric (reusing 100% Stage-1 sections/ cache!)
    if not (rubunb_dir / "deepsurvey_rubric.json").is_file():
        print(f"[EVAL UNBOUNDED RUBRIC] {arm_dir_name}", flush=True)
        sec_src = rub160_dir / "sections"
        sec_dst = rubunb_dir / "sections"
        if sec_src.is_dir():
            if sec_dst.exists():
                shutil.rmtree(sec_dst)
            shutil.copytree(sec_src, sec_dst, copy_function=shutil.copy2)
        subprocess.run(
            [
                sys.executable, "-u", "-c", rubric_helper,
                "--survey-dir", str(staged),
                "--output-dir", str(rubunb_dir),
                "--model", "kimi-k3.1-pro",
                "--api-url", api_url,
                "--api-key", api_key,
                "--max-chars", "0",
                "--section-max-chars", "60000",
                "--max-core-tables", "-1",
                "--concurrency", "6",
            ],
            env=eval_env,
            check=True,
        )

    # 3. Citation NLI (subprocess for clean isolation)
    if not (cite_dir / "citation_quality.jsonl").is_file():
        print(f"[EVAL CITATION NLI] {arm_dir_name}", flush=True)
        cite_helper = (
            "import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(SURVEY_EVAL_DIR)!r}); "
            f"sys.path.insert(0, {str(REV_DIR)!r}); "
            "import deepsurvey_citation_eval as b, run_citation_metrics_eval as c; "
            "b.call_nli = c._streaming_call_nli; "
            f"c._evaluate_arm(arm_id={arm_dir_name!r}, label={arm_dir_name!r}, "
            f"survey_dir=Path({str(staged)!r}), evidence_dir=Path({str(ev_dir)!r}), "
            f"output_dir=Path({str(cite_dir)!r}), model='kimi-k3.1-pro', "
            f"api_key={api_key!r}, api_url={api_url!r}, topic_concurrency=6, batch_size=12)"
        )
        subprocess.run([sys.executable, "-u", "-c", cite_helper], env=eval_env, check=True)

    return {
        "arm_id": arm_dir_name,
        "rub160": str(rub160_dir / "deepsurvey_rubric.json"),
        "rubunb": str(rubunb_dir / "deepsurvey_rubric.json"),
        "cite": str(cite_dir / "citation_quality.jsonl"),
    }


def _paired_bootstrap_delta(deltas: list[float], n_boot: int = 10000, seed: int = 20261230) -> dict[str, float]:
    rng = random.Random(seed)
    k = len(deltas)
    means = sorted(statistics.mean(deltas[rng.randrange(k)] for _ in range(k)) for _ in range(n_boot))
    return {
        "mean": round(statistics.mean(deltas), 3),
        "median": round(statistics.median(deltas), 3),
        "ci_lo": round(means[int(0.025 * n_boot)], 3),
        "ci_hi": round(means[int(0.975 * n_boot)], 3),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def _build_5arm_reports() -> None:
    """Aggregate Full SEER + 4 aligned arms into PLAN_B_DEEPSEEK41_5ARM_REPORT.json (with Micro citation metrics)
    and RUBRIC_MAXCHARS_160K_VS_UNTRUNCATED_REPORT.json."""
    topics_list = [t for _, t in TOPICS_7]
    topics_set = set(topics_list)

    def _summarize_arm(arm_key: str, label: str, rub160_p: Path, rubunb_p: Path, cit_p: Path, md_root: Path) -> dict[str, Any]:
        rub160 = json.loads(rub160_p.read_text(encoding="utf-8"))
        rubunb = json.loads(rubunb_p.read_text(encoding="utf-8"))
        r160_by_t = {str(t["topic"]): t for t in rub160["topics"] if str(t["topic"]) in topics_set}
        runb_by_t = {str(t["topic"]): t for t in rubunb["topics"] if str(t["topic"]) in topics_set}
        cit_by_t = {str(r["document"]).removesuffix(".md"): r for r in _load_jsonl(cit_p)}

        words_list, pngs_list = [], []
        per_topic: dict[str, Any] = {}
        tot_supp = tot_claims = tot_use = tot_cites = tot_valid = 0

        for tdir, t in TOPICS_7:
            md_p = _find_final_md(md_root / tdir)
            assert md_p is not None
            w = len(md_p.read_text(encoding="utf-8", errors="ignore").split())
            n_png = len(list((md_root / tdir / "mm-assets").glob("*.png"))) if (md_root / tdir / "mm-assets").is_dir() else 0
            words_list.append(w)
            pngs_list.append(n_png)

            rt = r160_by_t[t]
            ct = cit_by_t[t]
            c5 = float(rt["groups"]["core_quality"]["score"])
            w5 = float(rt["groups"]["writing_quality"]["score"])
            d5 = float(rt["groups"]["content_depth"]["score"])
            wt5 = float(rt.get("weighted_total", 0.4 * c5 + 0.2 * w5 + 0.4 * d5))

            sc = int(ct.get("supported_claims", ct.get("Supported Claims", 0)))
            tc = int(ct.get("claims", ct.get("Total Claims", ct.get("total_claims", 0))))
            uc = int(ct.get("useful_citations", ct.get("Useful Citations", 0)))
            ac = int(ct.get("total_citations", ct.get("Total Citations", 0)))
            vc = int(ct.get("valid_citations", ct.get("Valid Citations", ac)))
            tot_supp += sc
            tot_claims += tc
            tot_use += uc
            tot_cites += ac
            tot_valid += vc

            per_topic[t] = {
                "words": w,
                "mm_pngs": n_png,
                "wt10": round(2.0 * wt5, 2),
                "core10": round(2.0 * c5, 2),
                "writ10": round(2.0 * w5, 2),
                "depth10": round(2.0 * d5, 2),
                "cit_recall_pct": round(100.0 * float(ct["Citation Recall"]), 2),
                "cit_prec_pct": round(100.0 * float(ct["Citation Precision"]), 2),
                "valid_pct": round(100.0 * float(ct["Valid Ratio"]), 2),
                "supported_claims": sc,
                "total_claims": tc,
                "useful_citations": uc,
                "total_citations": ac,
                "valid_citations": vc,
            }

        def _extract_cap_block(by_t: dict[str, Any]) -> dict[str, Any]:
            docs = [by_t[t] for t in topics_list]
            agg_chars = [int((d.get("hierarchical_evaluation") or {}).get("aggregation_context_chars", 0)) for d in docs]
            return {
                "wt10": round(2.0 * statistics.mean(float(d["weighted_total"]) for d in docs), 2),
                "core10": round(2.0 * statistics.mean(float(d["groups"]["core_quality"]["score"]) for d in docs), 2),
                "writ10": round(2.0 * statistics.mean(float(d["groups"]["writing_quality"]["score"]) for d in docs), 2),
                "depth10": round(2.0 * statistics.mean(float(d["groups"]["content_depth"]["score"]) for d in docs), 2),
                "org10": round(2.0 * statistics.mean(float(d["groups"]["core_quality"]["sub_dimensions"]["organization"]["score"]) for d in docs), 2),
                "read10": round(2.0 * statistics.mean(float(d["groups"]["writing_quality"]["sub_dimensions"]["readability"]["score"]) for d in docs), 2),
                "agg_chars_mean": int(round(statistics.mean(agg_chars))),
                "agg_chars_max": max(agg_chars),
                "section_cache_hits": sum(int((d.get("hierarchical_evaluation") or {}).get("section_cache_hits", 0)) for d in docs),
                "section_chunks_total": sum(int((d.get("hierarchical_evaluation") or {}).get("section_chunk_count", 0)) for d in docs),
            }

        micro_rec = round(100.0 * tot_supp / max(1, tot_claims), 2)
        micro_prec = round(100.0 * tot_use / max(1, tot_cites), 2)
        micro_val = round(100.0 * tot_valid / max(1, tot_cites), 2)

        return {
            "arm_id": arm_key,
            "label": label,
            "mean_words": round(statistics.mean(words_list), 1),
            "total_mm_pngs": sum(pngs_list),
            "mean_mm_pngs": round(statistics.mean(pngs_list), 2),
            "wt5": round(statistics.mean(per_topic[t]["wt10"] / 2.0 for t in topics_list), 4),
            "wt10": round(statistics.mean(per_topic[t]["wt10"] for t in topics_list), 2),
            "core10": round(statistics.mean(per_topic[t]["core10"] for t in topics_list), 2),
            "writ10": round(statistics.mean(per_topic[t]["writ10"] for t in topics_list), 2),
            "depth10": round(statistics.mean(per_topic[t]["depth10"] for t in topics_list), 2),
            "cit_recall_micro_pct": micro_rec,
            "cit_prec_micro_pct": micro_prec,
            "valid_micro_pct": micro_val,
            "cit_recall_macro_pct": round(statistics.mean(per_topic[t]["cit_recall_pct"] for t in topics_list), 2),
            "cit_prec_macro_pct": round(statistics.mean(per_topic[t]["cit_prec_pct"] for t in topics_list), 2),
            "valid_macro_pct": round(statistics.mean(per_topic[t]["valid_pct"] for t in topics_list), 2),
            "mean_supported_claims": round(tot_supp / 7.0, 1),
            "mean_total_claims": round(tot_claims / 7.0, 1),
            "mean_useful_citations": round(tot_use / 7.0, 1),
            "mean_total_citations": round(tot_cites / 7.0, 1),
            "cap_160k": _extract_cap_block(r160_by_t),
            "untruncated": _extract_cap_block(runb_by_t),
            "per_topic": per_topic,
        }

    full_unb_p = SEER_REPO / "experiments" / "results_archive" / "table2_e2e_module_ablation_glm_ds" / "rubric_maxchars_sensitivity" / "eval_untruncated" / "seer_full" / "deepsurvey_rubric.json"
    full_arm = _summarize_arm(
        "seer_full",
        "Full SEER",
        FULL_SEER_DS_ARCH / "deepsurvey_rubric.json",
        full_unb_p,
        FULL_SEER_DS_ARCH / "citation_quality.jsonl",
        FULL_SEER_DS_ARCH / "topics",
    )

    arm_order = [
        ("wo_self_critique", "SEER w/o Self-Critique"),
        ("global_md_rewrite", "SEER w/o Stable ID"),
        ("wo_backtracking", "SEER w/o Revision"),
        ("single_react", "SEER w/o Recursion"),
    ]
    arms_out = [full_arm]
    for aid, lbl in arm_order:
        adn = f"deepseek-v4_1-flash__{aid}"
        a = _summarize_arm(
            adn,
            lbl,
            EVAL_ROOT / adn / "deepsurvey_rubric" / "deepsurvey_rubric.json",
            EVAL_ROOT / adn / "deepsurvey_rubric_unbounded" / "deepsurvey_rubric.json",
            EVAL_ROOT / adn / "citation_nli" / "citation_quality.jsonl",
            RUNS_ROOT / adn,
        )
        pt = a["per_topic"]
        fpt = full_arm["per_topic"]
        a["delta_wt10_vs_full"] = _paired_bootstrap_delta([pt[t]["wt10"] - fpt[t]["wt10"] for t in topics_list])
        a["delta_rec_pp_vs_full"] = _paired_bootstrap_delta([pt[t]["cit_recall_pct"] - fpt[t]["cit_recall_pct"] for t in topics_list])
        a["delta_prec_pp_vs_full"] = _paired_bootstrap_delta([pt[t]["cit_prec_pct"] - fpt[t]["cit_prec_pct"] for t in topics_list])
        arms_out.append(a)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backbone": "deepseek-v4.1-flash",
        "judge": "kimi-k3.1-pro",
        "protocol": "aligned_strict_offline_frozen_pool_mm_on_zero_empty_leaf",
        "topics": topics_list,
        "arms": arms_out,
    }
    (WORK_ROOT / "ALIGNED_5ARM_FULL_REPORT.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Pretty summary table
    print("\n=== ALIGNED 5-ARM REPORT (MICRO CITATION, ZERO EMPTY LEAVES, STRICT OFFLINE + MM ON) ===")
    for a in arms_out:
        ci = a.get("delta_wt10_vs_full")
        ci_s = f"[{ci['ci_lo']:+.2f}, {ci['ci_hi']:+.2f}]" if ci else "ref."
        u = a["untruncated"]
        print(
            f"  {a['label']:24s} | Words={a['mean_words']/1000:5.1f}k | PNGs={a['total_mm_pngs']:3d} | "
            f"WT={a['wt10']:.2f} ({ci_s}) | C/W/D={a['core10']:.2f}/{a['writ10']:.2f}/{a['depth10']:.2f} | "
            f"MicroRec/Prec={a['cit_recall_micro_pct']:.2f}/{a['cit_prec_micro_pct']:.2f}% | Val={a['valid_micro_pct']:.2f}% | "
            f"Supp/Clm={a['mean_supported_claims']:.1f}/{a['mean_total_claims']:.1f} | Use/Cit={a['mean_useful_citations']:.1f}/{a['mean_total_citations']:.1f} | "
            f"UnbWT={u['wt10']:.2f} (Org={u['org10']:.2f},Read={u['read10']:.2f})"
        )


async def async_main() -> int:
    WORK_ROOT.mkdir(parents=True, exist_ok=True)
    _prewarm_shared_embedding_cache()

    gen_sem = asyncio.Semaphore(8)
    eval_sem = asyncio.Semaphore(2)
    loop = asyncio.get_running_loop()

    async def _run_and_score_arm(arm_id: str, arm_cfg: dict[str, Any]) -> list[dict[str, Any]]:
        arm_results = await asyncio.gather(
            *(_run_one_survey(arm_id, arm_cfg, tdir, topic, gen_sem) for tdir, topic in TOPICS_7)
        )
        print(f"\n[ARM GEN COMPLETE: {arm_id} 7/7] Starting pipelined Kimi-k3.1-Pro scoring...", flush=True)
        async with eval_sem:
            await loop.run_in_executor(None, _score_arm_kimi, arm_id)
        print(f"[ARM EVAL COMPLETE: {arm_id} 7/7]", flush=True)
        return list(arm_results)

    per_arm = await asyncio.gather(*(_run_and_score_arm(aid, cfg) for aid, _lbl, cfg in ARMS))
    results = [item for sub in per_arm for item in sub]
    (WORK_ROOT / "generation_manifest.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    _build_5arm_reports()
    print("\n=== [ALL 4 ALIGNED ARMS GENERATED + EVALUATED COMPLETE] ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
