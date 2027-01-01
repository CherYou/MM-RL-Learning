#!/usr/bin/env python3
"""P0-2: Zero-Empty-Section Leaf Repair & Kimi-k3.1-Pro Re-Evaluation for 8 DSB Main-Table Surveys.

Carbon Audit Guardrails enforced:
  - Guardrail #1: Preserves original timestamps on untouched files & all 22 non-target DSB surveys.
  - Guardrail #3: Attempts standard DSB 5 rounds (2 closeout) FIRST (up to 2 attempts) so inference
    budget matches Table 8 & Table 2 ablation arms; falls back to 8 rounds (3 closeout) ONLY if a
    stubborn leaf still fails, recording exact per-topic round provenance in `p02_repair_manifest.json`.
  - Zero-Anomaly Gate: `SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE=1`, `0` `draft-leaf-failures.json`,
    100% pure single-backbone `by_model`.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

SEER_REPO = Path(__file__).resolve().parents[2]
RUNNER_ENV = Path(__file__).resolve().parents[2] / '.env'
SURVEY_EVAL_DIR = Path(__file__).resolve().parents[2] / 'external' / 'survey_eval'
REV_DIR = Path(__file__).resolve().parents[2] / 'experiments' / 'review_audit_20261214'
LIGHT_TAR = Path(os.environ.get('SEER_LOCAL_ARCHIVE_PATH', str(Path(__file__).resolve().parents[2] / 'archives')))
WORK_ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'clean_main_table_20261229' / 'p02_dsb_leaf_repair'
BACKUP_ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'clean_main_table_20261229' / 'p02_dsb_leaf_repair_pristine_backup'
EVAL_ROOT = WORK_ROOT / "eval_kimi"

TARGETS: dict[str, tuple[str, str, list[str]]] = {
    "seer_deepseek_v4_1_flash": (
        "deepseek-v4.1-flash",
        "glm-5.3-flash",
        [
            "01_microbial_enzymes_in_pollutant_bioremediation",
            "02_lactic_acid_bacteria_and_bacteriocins",
            "04_flavonoids_and_phenolic_compounds_from_medicinal_plants",
            "05_neuroimaging_studies_of_internet_and_gaming_addiction",
            "06_technology_delivered_interventions_for_youth_depression_",
            "10_hallucination_in_llms",
        ],
    ),
    "seer_glm_5_3_flash": (
        "glm-5.3-flash",
        "deepseek-v4.1-flash",
        [
            "03_dietary_sugars_and_body_weight_in_randomised_controlled_",
            "07_multimodal_machine_learning_taxonomy",
        ],
    ),
}

DSB_7_SET = {
    "Lactic Acid Bacteria and Bacteriocins",
    "Dietary Sugars and Body Weight in Randomised Controlled Trials",
    "Flavonoids and Phenolic Compounds from Medicinal Plants",
    "Technology-Delivered Interventions for Youth Depression and Anxiety",
    "3D Gaussian Splatting",
    "Instruction Tuning for LLMs",
    "LLMs in Medicine",
}


def _parse_env(path: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _find_final_md(td: Path) -> Path | None:
    cands = sorted(
        (p for p in td.glob("survey-*.md") if p.name != "survey-partial.md" and p.stat().st_size > 20000),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return cands[0] if cands else None


def _ensure_pristine_backup() -> None:
    if not BACKUP_ROOT.exists():
        print(f"[P0-2] Creating timestamp-preserving pristine backup at {BACKUP_ROOT}...", flush=True)
        for arm in TARGETS:
            shutil.copytree(WORK_ROOT / arm, BACKUP_ROOT / arm, copy_function=shutil.copy2)


def _build_dsb_repair_env(model: str, eval_model: str, max_rounds: int, closeout_rounds: int) -> dict[str, str]:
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
    env["SURVEY_DEEPSEEK_THINKING"] = "default"
    env["SURVEY_OFFLINE_PAPER_DB_ONLY"] = "1"
    env["SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED"] = "0"
    env["SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES"] = "1"
    env["SURVEY_DRAFT_ABORT_ON_LEAF_FAILURE"] = "1"
    env["SURVEY_AUTO_DRAFT_MAX_ROUNDS"] = str(max_rounds)
    env["SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS"] = str(closeout_rounds)
    env["SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY"] = "3"
    env["SURVEY_MM_ALLOWED_BACKENDS"] = "python"
    env["SURVEY_MM_RENDER_ENABLED"] = "1"
    env["SURVEY_MM_REVIEW_ENABLED"] = "0"
    env["SURVEY_TARGET_DOC_WORDS"] = "28000"
    env["SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS"] = "5"
    env["SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS"] = "8192"
    env["SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS"] = "4096"
    env["SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS"] = "16384"
    env["SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS"] = "4"
    env["SURVEY_CITATION_GROUNDING_CONCURRENCY"] = "2"
    env["SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES"] = "1"
    env["SURVEY_POLISH_MAX_TOKENS"] = "6144"
    env["SURVEY_MM_MAX_TOKENS"] = "4096"
    # Disable dead DashScope embedding key in offline mode (uses fast deterministic lexical/BM25 over frozen pool)
    env["SURVEY_EMBEDDING_API_KEY"] = ""
    env["PYTHONUNBUFFERED"] = "1"
    for pvar in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(pvar, None)
    return env


async def _repair_one_topic(arm: str, model: str, eval_model: str, tname: str, sem: asyncio.Semaphore) -> dict[str, Any]:
    td = WORK_ROOT / arm / tname
    marker = td / "_p02_repaired_ok.json"
    if marker.is_file() and _find_final_md(td) is not None and not (td / "draft-leaf-failures.json").exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        print(f"[P0-2 SKIP DONE] {arm}/{tname} -> {info.get('report')}", flush=True)
        return info

    topic = str(json.loads((td / "outline_tree.json").read_text(encoding="utf-8")).get("topic") or "").strip()
    async with sem:
        # Schedule: Try 1 = (5,2), Try 2 = (5,2), Try 3 = (8,3) fallback per Guardrail #3
        schedule = [(5, 2, "standard_5r_try1"), (5, 2, "standard_5r_try2"), (8, 3, "fallback_8r_try3")]
        last_rc = -1
        for max_r, close_r, tag_try in schedule:
            # Remove stale failure log and old final survey-*.md before running
            fl_p = td / "draft-leaf-failures.json"
            if fl_p.exists():
                fl_p.unlink()
            for old_md in list(td.glob("survey-*.md")):
                if old_md.name != "survey-partial.md":
                    old_md.unlink()

            env = _build_dsb_repair_env(model, eval_model, max_r, close_r)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "seer",
                "--stage",
                "draft",
                "--topic",
                topic,
                "--outline-result",
                str(td),
                "--no-latex",
            ]
            log_p = td / f"p02_repair_{tag_try}.log"
            t0 = time.time()
            print(f"[P0-2 START] {arm}/{tname} | {tag_try} (rounds={max_r}/{close_r})", flush=True)
            with log_p.open("w", encoding="utf-8") as lf:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=str(SEER_REPO),
                    env=env,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
                last_rc = await proc.wait()
            elapsed = round(time.time() - t0, 1)
            rep = _find_final_md(td)
            has_fail = (td / "draft-leaf-failures.json").exists()
            if last_rc == 0 and rep is not None and not has_fail:
                info = {
                    "arm": arm,
                    "model": model,
                    "topic_dir": tname,
                    "topic": topic,
                    "attempt": tag_try,
                    "max_rounds": max_r,
                    "closeout_rounds": close_r,
                    "fallback_8rounds_used": (max_r > 5),
                    "elapsed_sec": elapsed,
                    "report": rep.name,
                    "chars": len(rep.read_text(encoding="utf-8", errors="ignore")),
                    "empty_sections": 0,
                }
                marker.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[P0-2 SUCCESS] {arm}/{tname} | {tag_try} in {elapsed}s | report={rep.name} ({info['chars']:,} chars)", flush=True)
                return info
            print(f"[P0-2 RETRY NEEDED] {arm}/{tname} | {tag_try} rc={last_rc} has_fail={has_fail} elapsed={elapsed}s", flush=True)

        raise RuntimeError(f"P0-2 failed all 3 attempts for {arm}/{tname} (last_rc={last_rc})")


def _preseed_citation_nli_cache(arm: str, cite_out: Path) -> int:
    """Copy existing per-batch NLI cache from light archive so unchanged sections hit cache immediately."""
    if not LIGHT_TAR.is_file():
        return 0
    src_prefix = (
        "SEER/outputs/citation_eval_kimi_20261218/seer_deepseek_best/cache/"
        if "deepseek" in arm
        else "SEER/outputs/citation_eval_kimi_20261218/seer_glm53_true/cache/"
    )
    cache_dst = cite_out / "cache"
    cache_dst.mkdir(parents=True, exist_ok=True)
    copied = 0
    with tarfile.open(LIGHT_TAR, "r:gz") as tf:
        for m in tf.getmembers():
            if m.isfile() and m.name.startswith(src_prefix):
                rel = m.name[len(src_prefix):]
                dp = cache_dst / rel
                if not dp.exists():
                    dp.parent.mkdir(parents=True, exist_ok=True)
                    dp.write_bytes(tf.extractfile(m).read())
                    copied += 1
    return copied


def _score_repaired_arm_kimi(arm: str, tnames: list[str]) -> dict[str, Any]:
    for p in (str(REV_DIR), str(SURVEY_EVAL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)

    kv = _parse_env(RUNNER_ENV)
    api_key = kv.get("EVAL_API_KEY") or kv.get("WRITER_API_KEY") or ""
    api_url = (kv.get("EVAL_BASE_URL") or kv.get("WRITER_BASE_URL") or "https://api.openai-compatible.invalid/v1").rstrip("/")

    arm_eval = EVAL_ROOT / arm
    staged = arm_eval / "_staged"
    ev_dir = arm_eval / "_evidence"
    if staged.exists():
        shutil.rmtree(staged)
    if ev_dir.exists():
        shutil.rmtree(ev_dir)
    staged.mkdir(parents=True, exist_ok=True)
    ev_dir.mkdir(parents=True, exist_ok=True)

    for tname in tnames:
        td = WORK_ROOT / arm / tname
        rep = _find_final_md(td)
        assert rep is not None, f"Missing repaired report in {td}"
        topic = str(json.loads((td / "outline_tree.json").read_text(encoding="utf-8")).get("topic") or "").strip()
        (staged / f"{topic}.md").write_text(rep.read_text(encoding="utf-8", errors="ignore"), encoding="utf-8")
        shutil.copy2(td / "papers.jsonl", ev_dir / f"{topic}.papers.jsonl")

    # 1. Kimi-k3.1-Pro Rubric
    rubric_out = arm_eval / "deepsurvey_rubric"
    rubric_out.mkdir(parents=True, exist_ok=True)
    import deepsurvey_rubric_eval as ds_eval  # type: ignore
    from run_baseline_kimi_eval import _streaming_call_api  # type: ignore
    ds_eval.call_api = _streaming_call_api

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

    # 2. Kimi-k3.1-Pro Citation NLI (with pre-seeded cache from original evaluation)
    cite_out = arm_eval / "citation_nli"
    cite_out.mkdir(parents=True, exist_ok=True)
    seeded = _preseed_citation_nli_cache(arm, cite_out)
    print(f"[P0-2 KIMI] Pre-seeded {seeded} NLI cache files for {arm}", flush=True)

    import deepsurvey_citation_eval as base_eval  # type: ignore
    import run_citation_metrics_eval as cite_mod  # type: ignore
    base_eval.call_nli = cite_mod._streaming_call_nli
    cite_summary = cite_mod._evaluate_arm(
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
    return {"arm": arm, "n_scored": len(tnames), "citation": cite_summary}


def _merge_and_promote_dsb15() -> dict[str, Any]:
    dsb_arch = SEER_REPO / "experiments" / "results_archive" / "dsb_15topics_main"
    summary_out: dict[str, Any] = {}

    for arm, (expected_model, _eval_m, tnames) in TARGETS.items():
        arm_arch = dsb_arch / arm
        # Backup pre-repair summary files once
        bk_dir = WORK_ROOT / "pre_promotion_archive_backup" / arm
        if not bk_dir.exists():
            bk_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(arm_arch / "deepsurvey_rubric.json", bk_dir / "deepsurvey_rubric.json")
            shutil.copy2(arm_arch / "citation_quality.jsonl", bk_dir / "citation_quality.jsonl")

        # 1. Promote repaired survey-*.md, mm-assets, draft-validation.json, task_token_usage.json, and remove draft-leaf-failures.json!
        for tname in tnames:
            src_td = WORK_ROOT / arm / tname
            dst_td = arm_arch / "topics" / tname
            for old_md in list(dst_td.glob("survey-*.md")):
                old_md.unlink()
            old_fl = dst_td / "draft-leaf-failures.json"
            if old_fl.exists():
                old_fl.unlink()
            rep = _find_final_md(src_td)
            assert rep is not None
            shutil.copy2(rep, dst_td / rep.name)
            for fn in ("draft-validation.json", "task_token_usage.json"):
                if (src_td / fn).is_file():
                    shutil.copy2(src_td / fn, dst_td / fn)
            if (src_td / "mm-assets").is_dir():
                if (dst_td / "mm-assets").exists():
                    shutil.rmtree(dst_td / "mm-assets")
                shutil.copytree(src_td / "mm-assets", dst_td / "mm-assets", copy_function=shutil.copy2)
            # Also update generated_done if present
            gen_done = arm_arch / "generated_done"
            if gen_done.is_dir():
                topic = str(json.loads((src_td / "outline_tree.json").read_text(encoding="utf-8")).get("topic") or "").strip()
                if (gen_done / f"{topic}.md").exists():
                    shutil.copy2(rep, gen_done / f"{topic}.md")

        # 2. Zero-drift merge deepsurvey_rubric.json (replace ONLY the repaired topics, keep untouched 9/13 bit-exact!)
        orig_rub = json.loads((bk_dir / "deepsurvey_rubric.json").read_text(encoding="utf-8"))
        new_rub = json.loads((EVAL_ROOT / arm / "deepsurvey_rubric" / "deepsurvey_rubric.json").read_text(encoding="utf-8"))
        doc_key = "topics" if "topics" in orig_rub else ("documents" if "documents" in orig_rub else "results")
        orig_docs = orig_rub.get(doc_key) or []
        new_docs = new_rub.get(doc_key) or []
        assert len(orig_docs) == 15, f"Expected 15 original topics for {arm}, got {len(orig_docs)}"
        new_by_name = {(d.get("topic") or d.get("document") or d.get("file")): d for d in new_docs}

        merged_docs = []
        replaced_names = []
        for d in orig_docs:
            k = d.get("topic") or d.get("document") or d.get("file")
            if k in new_by_name:
                merged_docs.append(new_by_name[k])
                replaced_names.append(k)
            else:
                merged_docs.append(d)
        assert len(replaced_names) == len(new_docs), f"Mismatch replaced ({len(replaced_names)}) vs new ({len(new_docs)}) in {arm}"

        # Recompute aggregate across all 15 merged topics using exact hierarchical schema
        merged_rub = dict(orig_rub)
        merged_rub[doc_key] = merged_docs
        orig_agg = orig_rub.get("aggregate") or {}
        new_groups: dict[str, Any] = {}
        for gk, gv in (orig_agg.get("groups") or {}).items():
            g_scores = [float(d["groups"][gk]["score"]) for d in merged_docs]
            sub_out: dict[str, Any] = {}
            for sk, sv in (gv.get("sub_dimensions") or {}).items():
                s_scores = [float(d["groups"][gk]["sub_dimensions"][sk]["score"]) for d in merged_docs]
                sub_out[sk] = {"display_name": sv["display_name"], "score": statistics.mean(s_scores)}
            new_groups[gk] = {
                "display_name": gv["display_name"],
                "score": statistics.mean(g_scores),
                "sub_dimensions": sub_out,
            }
        core5 = new_groups["core_quality"]["score"]
        writ5 = new_groups["writing_quality"]["score"]
        dep5 = new_groups["content_depth"]["score"]
        wt5 = statistics.mean(float(d["weighted_total"]) for d in merged_docs)
        merged_rub["aggregate"] = {
            "groups": new_groups,
            "weighted_total": wt5,
            "weighted_total_formula": orig_agg.get("weighted_total_formula", "0.4*Core Quality + 0.2*Writing Quality + 0.4*Content Depth"),
        }
        (arm_arch / "deepsurvey_rubric.json").write_text(json.dumps(merged_rub, ensure_ascii=False, indent=2), encoding="utf-8")

        # 3. Zero-drift merge citation_quality.jsonl
        orig_cit = [json.loads(x) for x in (bk_dir / "citation_quality.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        new_cit = [json.loads(x) for x in (EVAL_ROOT / arm / "citation_nli" / "citation_quality.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        new_cit_map = {r["document"]: r for r in new_cit}
        merged_cit = [new_cit_map.get(r["document"], r) for r in orig_cit]
        assert sum(1 for r in orig_cit if r["document"] in new_cit_map) == len(new_cit)
        (arm_arch / "citation_quality.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in merged_cit) + "\n",
            encoding="utf-8",
        )

        # Compute both Micro and Macro citation stats across 15 docs
        tot_claims = sum(int(r["claims"]) for r in merged_cit)
        tot_supp = sum(int(r["supported_claims"]) for r in merged_cit)
        tot_cites = sum(int(r["total_citations"]) for r in merged_cit)
        tot_use = sum(int(r["useful_citations"]) for r in merged_cit)
        tot_val = sum(int(r.get("valid_citations", r["total_citations"])) for r in merged_cit)
        micro_rec = tot_supp / max(1, tot_claims)
        micro_prec = tot_use / max(1, tot_cites)
        micro_val = tot_val / max(1, tot_cites)
        macro_rec = statistics.mean(float(r.get("Citation Recall", r.get("citation_recall", 0.0))) for r in merged_cit)
        macro_prec = statistics.mean(float(r.get("Citation Precision", r.get("citation_precision", 0.0))) for r in merged_cit)
        macro_val = statistics.mean(float(r.get("Valid Ratio", r.get("valid_citation_ratio", 1.0))) for r in merged_cit)

        # Also check 7-topic DSB subset for Table 2 SEER Full anchor (DeepSeek-V4.1-Flash)
        sub7_stats = None
        if "deepseek" in arm:
            docs7 = [d for d in merged_docs if (d.get("topic") or d.get("document") or "").replace(".md", "") in DSB_7_SET]
            cit7 = [r for r in merged_cit if r["document"].replace(".md", "") in DSB_7_SET]
            if len(docs7) == 7 and len(cit7) == 7:
                sub7_stats = {
                    "n": 7,
                    "wt10": round(2.0 * statistics.mean(float(d["weighted_total"]) for d in docs7), 2),
                    "core10": round(2.0 * statistics.mean(float(d["groups"]["core_quality"]["score"]) for d in docs7), 2),
                    "writ10": round(2.0 * statistics.mean(float(d["groups"]["writing_quality"]["score"]) for d in docs7), 2),
                    "depth10": round(2.0 * statistics.mean(float(d["groups"]["content_depth"]["score"]) for d in docs7), 2),
                    "cit_recall_macro_pct": round(100.0 * statistics.mean(float(r.get("Citation Recall", r.get("citation_recall", 0.0))) for r in cit7), 2),
                    "cit_prec_macro_pct": round(100.0 * statistics.mean(float(r.get("Citation Precision", r.get("citation_precision", 0.0))) for r in cit7), 2),
                    "valid_macro_pct": round(100.0 * statistics.mean(float(r.get("Valid Ratio", r.get("valid_citation_ratio", 1.0))) for r in cit7), 2),
                    "claims_mean": round(statistics.mean(float(r["claims"]) for r in cit7), 1),
                    "supported_mean": round(statistics.mean(float(r["supported_claims"]) for r in cit7), 1),
                    "total_cites_mean": round(statistics.mean(float(r["total_citations"]) for r in cit7), 1),
                    "useful_cites_mean": round(statistics.mean(float(r["useful_citations"]) for r in cit7), 1),
                }

        summary_out[arm] = {
            "n_topics": len(merged_docs),
            "empty_sections_remaining": sum(1 for td in (arm_arch / "topics").iterdir() if (td / "draft-leaf-failures.json").exists()),
            "wt10": round(wt5 * 2.0, 2),
            "core10": round(core5 * 2.0, 2),
            "writ10": round(writ5 * 2.0, 2),
            "depth10": round(dep5 * 2.0, 2),
            "cit_micro": {"recall": round(micro_rec, 4), "precision": round(micro_prec, 4), "valid": round(micro_val, 4)},
            "cit_macro_pct": {"recall": round(macro_rec * 100, 2), "precision": round(macro_prec * 100, 2), "valid": round(macro_val * 100, 2)},
            "dsb7_ablation_anchor": sub7_stats,
        }

    # Refresh dsb15_integrity_audit.json & Table 3 multimodal richness!
    audit = {"verified_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seer_main_arms": {}}
    for arm, (exp_m, _, _) in TARGETS.items():
        by_m: dict[str, int] = {}
        fails = []
        n_tu = 0
        for td in sorted((dsb_arch / arm / "topics").iterdir()):
            if not td.is_dir():
                continue
            tu_p = td / "task_token_usage.json"
            if tu_p.is_file():
                n_tu += 1
                tu = json.loads(tu_p.read_text(encoding="utf-8"))
                for mk, mv in (tu.get("by_model") or {}).items():
                    cnt = int(mv.get("requests", 0)) if isinstance(mv, dict) else int(mv)
                    by_m[mk] = by_m.get(mk, 0) + cnt
            if (td / "draft-leaf-failures.json").is_file():
                fails.append(td.name)
        audit["seer_main_arms"][arm] = {
            "expected_model": exp_m,
            "n_topic_dirs_with_token_usage": n_tu,
            "by_model_requests_total": by_m,
            "leaf_failure_records": fails,
        }
    (dsb_arch / "dsb15_integrity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    # Scrub any personal paths inside promoted dsb_15topics_main files
    for fp in dsb_arch.rglob("*"):
        if fp.is_file() and fp.suffix.lower() in (".json", ".jsonl"):
            t = fp.read_text(encoding="utf-8", errors="ignore")
            nt = re.sub(r"[A-Za-z]:\\\\[^\"]+\\\\SEER\\\\[^\"]+", ".", t, flags=re.I)
            nt = re.sub(r"\$\{SEER_REPO_ROOT\}/[^\"]+", ".", nt, flags=re.I)
            if nt != t:
                fp.write_text(nt, encoding="utf-8")

    subprocess.run([sys.executable, "-u", str(SEER_REPO / "experiments" / "compute_dsb_multimodal_richness.py")], check=True)
    return summary_out


async def async_main() -> int:
    _ensure_pristine_backup()
    sem = asyncio.Semaphore(2)
    jobs = []
    for arm, (model, eval_m, tnames) in TARGETS.items():
        for tname in tnames:
            jobs.append(_repair_one_topic(arm, model, eval_m, tname, sem))
    repaired = await asyncio.gather(*jobs)

    manifest = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_repaired_surveys": len(repaired),
        "any_fallback_8rounds_used": any(r["fallback_8rounds_used"] for r in repaired),
        "repairs": repaired,
    }
    (WORK_ROOT / "p02_repair_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[P0-2 ALL 8 REPAIRS COMPLETE]", json.dumps(manifest, ensure_ascii=False), flush=True)

    for arm, (_m, _em, tnames) in TARGETS.items():
        print(f"[P0-2 KIMI EVAL START] {arm} ({len(tnames)} repaired surveys)...", flush=True)
        _score_repaired_arm_kimi(arm, tnames)

    merged_summary = _merge_and_promote_dsb15()
    (WORK_ROOT / "P02_FINAL_MERGED_DSB15_SUMMARY.json").write_text(
        json.dumps({"manifest": manifest, "dsb15_merged": merged_summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== [P0-2 COMPLETE & PROMOTED] ===")
    print(json.dumps(merged_summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
