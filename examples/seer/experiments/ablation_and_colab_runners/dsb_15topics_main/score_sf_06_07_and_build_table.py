#!/usr/bin/env python3
"""Zero-drift incremental Kimi-k3.1-Pro Rubric + Citation NLI evaluator for SurveyForge Qwen3.5 #06 & #07,
plus exact 15/15 merge and full 6-system Qwen3.5-35B-A3B Main Table generator."""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

EXP_ROOT = Path(__file__).resolve().parents[3] / 'outputs'
COLAB_DIR = EXP_ROOT / "colab_qwen35_finish"
WORK_DIR = COLAB_DIR / "merged_15of15"
EXT_SF = COLAB_DIR / "extracted_sf" / "surveyforge_Qwen3_5-35B-A3B" / "generated"
SCRATCH_MIG = Path(os.environ.get('SEER_LOCAL_ARCHIVE_PATH', str(Path(__file__).resolve().parents[3] / 'archives')))
LIGHT_EXP_TAR = SCRATCH_MIG / "seer_experiments_light.tar.gz"
SEER_REPO = Path(__file__).resolve().parents[3]
REV_DIR = Path(__file__).resolve().parents[3] / 'experiments' / 'review_audit_20261214'
EVAL_DIR = Path(__file__).resolve().parents[3] / 'external' / 'survey_eval'
SEED_ROOT = EXP_ROOT / "inputs" / "seer" / "outputs" / "deepsurvey_topics_dpskv4p_main_20260719_231928"

for p in (str(REV_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import deepsurvey_rubric_eval as ds_eval  # type: ignore
from run_baseline_kimi_eval import _streaming_call_api  # type: ignore
import deepsurvey_citation_batch_eval as batch_eval  # type: ignore
import deepsurvey_citation_eval as base_eval  # type: ignore
import run_citation_metrics_eval as cite_mod  # type: ignore

ds_eval.call_api = _streaming_call_api
base_eval.call_nli = cite_mod._streaming_call_nli

NEW_TOPICS = [
    "Technology-Delivered Interventions for Youth Depression and Anxiety",
    "Multimodal Machine Learning Taxonomy",
]


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _discover_seed_map() -> dict[str, Path]:
    out: dict[str, Path] = {}
    for ot in (SEED_ROOT / "runs").glob("*/outline_tree.json"):
        pj = ot.parent / "papers.jsonl"
        if pj.is_file():
            topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
            if topic:
                out[topic.lower()] = pj
                out[_norm_key(topic)] = pj
    for d in (SEED_ROOT / "runs").iterdir():
        pj = d / "papers.jsonl"
        if d.is_dir() and pj.is_file():
            clean = _norm_key(re.sub(r"^\d{8}-\d{6}_", "", d.name))
            for t in NEW_TOPICS:
                nt = _norm_key(t)
                if clean == nt or clean[:28] == nt[:28]:
                    out[t.lower()] = pj
                    out[nt] = pj
    return out


def _load_kimi_creds() -> tuple[str, str]:
    kv = dotenv_values(SEER_REPO / ".env")
    api_key = (kv.get("WRITER_API_KEY") or os.getenv("WRITER_API_KEY") or "").strip()
    api_url = (kv.get("WRITER_BASE_URL") or os.getenv("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1").strip().rstrip("/")
    assert api_key, "Missing WRITER_API_KEY in SEER/.env"
    return api_key, api_url


def _macro_micro_citation(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    macro_rec = sum(r["Citation Recall"] for r in rows) / max(1, n)
    macro_prec = sum(r["Citation Precision"] for r in rows) / max(1, n)
    macro_val = sum(r["Valid Ratio"] for r in rows) / max(1, n)
    tot_claims = sum(int(r.get("claims") or 0) for r in rows)
    tot_supp = sum(int(r.get("supported_claims") or 0) for r in rows)
    tot_cites = sum(int(r.get("total_citations") or 0) for r in rows)
    tot_valid = sum(int(r.get("valid_citations") or 0) for r in rows)
    tot_useful = sum(int(r.get("useful_citations") or 0) for r in rows)
    return {
        "n": n,
        "macro": {
            "recall": round(macro_rec, 4),
            "precision": round(macro_prec, 4),
            "valid": round(macro_val, 4),
        },
        "micro": {
            "recall": round(tot_supp / max(1, tot_claims), 4),
            "precision": round(tot_useful / max(1, tot_cites), 4),
            "valid": round(tot_valid / max(1, tot_cites), 4),
        },
        "counts": {
            "claims": tot_claims,
            "supported_claims": tot_supp,
            "total_citations": tot_cites,
            "valid_citations": tot_valid,
            "useful_citations": tot_useful,
        },
    }


def _rubric_summary_from_agg(agg: dict[str, Any]) -> dict[str, Any]:
    g = agg.get("groups") or {}
    wt5 = float(agg.get("weighted_total") or 0.0)
    c5 = float((g.get("core_quality") or {}).get("score") or 0.0)
    w5 = float((g.get("writing_quality") or {}).get("score") or 0.0)
    d5 = float((g.get("content_depth") or {}).get("score") or 0.0)
    return {
        "scale5": {"wt": round(wt5, 4), "core": round(c5, 4), "writ": round(w5, 4), "depth": round(d5, 4)},
        "scale10": {"wt": round(wt5 * 2, 2), "core": round(c5 * 2, 2), "writ": round(w5 * 2, 2), "depth": round(d5 * 2, 2)},
    }


def main() -> int:
    api_key, api_url = _load_kimi_creds()
    seed_map = _discover_seed_map()

    staged_dir = WORK_DIR / "sf_new2_staged"
    ev_dir = WORK_DIR / "sf_new2_evidence"
    rub_new2_dir = WORK_DIR / "sf_new2_rubric"
    cite_new2_dir = WORK_DIR / "sf_new2_cite"
    for d in (staged_dir, ev_dir, rub_new2_dir, cite_new2_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Stage ONLY the 2 newly generated SurveyForge topics (#06 & #07)
    for topic in NEW_TOPICS:
        src_md = EXT_SF / f"{topic}.md"
        assert src_md.is_file() and src_md.stat().st_size > 2000, f"Missing {src_md}"
        shutil.copy2(src_md, staged_dir / f"{topic}.md")
        pj = seed_map.get(topic.lower()) or seed_map.get(_norm_key(topic))
        assert pj and pj.is_file(), f"Missing seed papers.jsonl for {topic}"
        shutil.copy2(pj, ev_dir / f"{topic}.papers.jsonl")
    print(f"[STAGE] Staged {len(list(staged_dir.glob('*.md')))} SurveyForge topics + evidence.", flush=True)

    # 2. Run Kimi-k3.1-Pro Rubric on ONLY #06 & #07
    t0 = time.time()
    print("\n=== [STEP 1/3] Kimi-k3.1-Pro Rubric on SurveyForge #06 & #07 ONLY ===", flush=True)
    old_argv = sys.argv
    try:
        sys.argv = [
            "deepsurvey_rubric_eval.py",
            "--survey-dir", str(staged_dir),
            "--output-dir", str(rub_new2_dir),
            "--model", "kimi-k3.1-pro",
            "--api-key", api_key,
            "--api-url", api_url,
            "--concurrency", "2",
        ]
        ds_eval.main()
    finally:
        sys.argv = old_argv
    print(f"[RUBRIC #06 & #07 DONE in {time.time()-t0:.1f}s]", flush=True)

    # Zero-drift merge with frozen 13/15 migrated SurveyForge rubric
    mig_rub_p = (
        WORK_DIR / "migrated" / "SEER" / "outputs"
        / "baselines_qwen35_35b_a3b_20261220" / "surveyforge_Qwen3_5-35B-A3B"
        / "eval_kimi" / "deepsurvey" / "deepsurvey_rubric.json"
    )
    mig_rub = json.loads(mig_rub_p.read_text(encoding="utf-8"))
    new2_rub = json.loads((rub_new2_dir / "deepsurvey_rubric.json").read_text(encoding="utf-8"))
    new_names = {t["topic"] for t in new2_rub["topics"]}
    base_topics = [t for t in mig_rub["topics"] if t["topic"] not in new_names]
    merged_topics = sorted(base_topics + list(new2_rub["topics"]), key=lambda x: x["topic"])
    assert len(merged_topics) == 15, f"Expected 15 SurveyForge rubric topics, got {len(merged_topics)}"
    sf_agg_15 = ds_eval.aggregate(merged_topics)
    sf_rub_merged = {
        "n_topics": 15,
        "method": "Exact frozen 13/15 migrated Kimi-k3.1-Pro judgments + newly judged Topics #06 & #07 (same kimi-k3.1-pro judge)",
        "new2_topics_scale10": {
            t["topic"]: {
                "wt": round(t["weighted_total"] * 2, 2),
                "core": round(t["groups"]["core_quality"]["score"] * 2, 2),
                "writ": round(t["groups"]["writing_quality"]["score"] * 2, 2),
                "depth": round(t["groups"]["content_depth"]["score"] * 2, 2),
            }
            for t in new2_rub["topics"]
        },
        "merged_15of15_summary": _rubric_summary_from_agg(sf_agg_15),
        "aggregate": sf_agg_15,
        "topics": merged_topics,
    }
    (WORK_DIR / "surveyforge_qwen35_rubric_15of15_exact_merged.json").write_text(
        json.dumps(sf_rub_merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("SurveyForge 15/15 Rubric Merged:", json.dumps(sf_rub_merged["merged_15of15_summary"], ensure_ascii=False), flush=True)

    # 3. Run Kimi-k3.1-Pro Citation NLI on ONLY #06 & #07
    t1 = time.time()
    print("\n=== [STEP 2/3] Kimi-k3.1-Pro Citation NLI on SurveyForge #06 & #07 ONLY ===", flush=True)
    new_cite_rows: list[dict[str, Any]] = []
    for topic in NEW_TOPICS:
        sf = staged_dir / f"{topic}.md"
        doc = batch_eval.evaluate_document_batch(
            survey_file=sf,
            output_dir=cite_new2_dir,
            model="kimi-k3.1-pro",
            api_key=api_key,
            api_url=api_url,
            evidence_dir=ev_dir,
            source_max_chars=12000,
            source_chunk_chars=3000,
            batch_size=12,
            batch_max_chars=90000,
            parse_attempts=3,
            resume=True,
        )
        m = doc["metrics"]
        cnt = doc.get("counts") or {}
        row = {
            "document": sf.name,
            "Citation Recall": m["Citation Recall"],
            "Citation Precision": m["Citation Precision"],
            "Valid Ratio": m["Valid Ratio"],
            "claims": int(cnt.get("claims") or 0),
            "supported_claims": int(cnt.get("supported_claims") or 0),
            "total_citations": int(cnt.get("total_citations") or 0),
            "valid_citations": int(cnt.get("valid_citations") or 0),
            "useful_citations": int(cnt.get("useful_citations") or 0),
        }
        new_cite_rows.append(row)
        print(f"[CITE DONE] {sf.name}: {row}", flush=True)
    print(f"[CITATION #06 & #07 DONE in {time.time()-t1:.1f}s]", flush=True)

    # Zero-drift merge with frozen 13/15 migrated SurveyForge citation_quality.jsonl
    mig_cite_p = (
        WORK_DIR / "migrated" / "SEER" / "outputs"
        / "citation_eval_kimi_20261218" / "surveyforge_qwen35_35b_a3b" / "citation_quality.jsonl"
    )
    orig_crows = [json.loads(x) for x in mig_cite_p.read_text(encoding="utf-8").splitlines() if x.strip()]
    new_doc_names = {r["document"] for r in new_cite_rows}
    all_sf_crows = sorted([r for r in orig_crows if r.get("document") not in new_doc_names] + new_cite_rows, key=lambda r: r["document"])
    assert len(all_sf_crows) == 15, f"Expected 15 SurveyForge citation rows, got {len(all_sf_crows)}"
    (WORK_DIR / "surveyforge_qwen35_citation_15of15.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_sf_crows) + "\n", encoding="utf-8"
    )
    sf_cite_stats = _macro_micro_citation(all_sf_crows)
    sf_cite_summary = {
        "arm": "surveyforge_qwen35_35b_a3b",
        "n": 15,
        "new2_topics": new_cite_rows,
        "macro_15": sf_cite_stats["macro"],
        "micro_15": sf_cite_stats["micro"],
        "counts_15": sf_cite_stats["counts"],
    }
    (WORK_DIR / "surveyforge_qwen35_citation_15of15_summary.json").write_text(
        json.dumps(sf_cite_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 4. Build Complete 6-System 15/15 Qwen3.5-35B-A3B Main Table
    print("\n=== [STEP 3/3] Building Complete 6-System 15/15 Qwen3.5-35B-A3B Main Table ===", flush=True)
    systems_spec = [
        ("SEER", "seer", True),
        ("SurveyGen", "surveygen", False),
        ("LIRA", "lira", False),
        ("SurveyForge", "surveyforge", True),
        ("AutoSurvey", "autosurvey", False),
        ("SurveyX", "surveyx", False),
    ]
    rows_table: list[dict[str, Any]] = []
    with tarfile.open(LIGHT_EXP_TAR, "r:gz") as tf:
        for disp, key, is_merged in systems_spec:
            if key == "seer":
                rub_obj = json.loads((WORK_DIR / "seer_qwen35_rubric_15of15_exact_merged.json").read_text(encoding="utf-8"))
                agg = ds_eval.aggregate(rub_obj["topics"])
                crows = [json.loads(x) for x in (WORK_DIR / "seer_qwen35_citation_15of15.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                prov = "14 frozen migrated + #08 Colab A100 (zero-drift merged)"
            elif key == "surveyforge":
                agg = sf_agg_15
                crows = all_sf_crows
                prov = "13 frozen migrated + #06/#07 Colab A100 (zero-drift merged)"
            else:
                rub_m = f"SEER/outputs/baselines_qwen35_35b_a3b_20261220/{key}_Qwen3_5-35B-A3B/eval_kimi/deepsurvey/deepsurvey_rubric.json"
                cite_m = f"SEER/outputs/citation_eval_kimi_20261218/{key}_qwen35_35b_a3b/citation_quality.jsonl"
                rub_obj = json.loads(tf.extractfile(rub_m).read().decode("utf-8"))
                agg = rub_obj["aggregate"]
                crows = [json.loads(x) for x in tf.extractfile(cite_m).read().decode("utf-8").splitlines() if x.strip()]
                prov = "15/15 frozen migrated"
            rsum = _rubric_summary_from_agg(agg)
            csum = _macro_micro_citation(crows)
            rows_table.append({
                "system": disp,
                "key": key,
                "n_rubric": 15,
                "n_citation": csum["n"],
                "rubric_5": rsum["scale5"],
                "rubric_10": rsum["scale10"],
                "citation_macro": csum["macro"],
                "citation_micro": csum["micro"],
                "provenance": prov,
            })

    rows_table.sort(key=lambda r: r["rubric_5"]["wt"], reverse=True)
    table_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backbone": "Qwen3.5-35B-A3B",
        "judge": "kimi-k3.1-pro",
        "n_topics": 15,
        "systems": rows_table,
    }
    (WORK_DIR / "QWEN35_35B_A3B_15OF15_MAIN_TABLE.json").write_text(
        json.dumps(table_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# Complete 15/15 Main Table — Backbone `Qwen3.5-35B-A3B` (Judge: `kimi-k3.1-pro`)",
        "",
        f"Generated: `{table_payload['generated_at']}` | All 6 systems evaluated on the exact 15 DeepSurveyBench topics (zero-drift incremental merge for newly completed SEER `#08` and SurveyForge `#06`/`#07`).",
        "",
        "| System | N | Weighted Total (5-pt / 10-pt) | Core (5 / 10) | Writing (5 / 10) | Depth (5 / 10) | Cit. Recall (Micro) | Cit. Prec. (Micro) | Valid Ratio | Provenance |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows_table:
        r5, r10, cm = r["rubric_5"], r["rubric_10"], r["citation_micro"]
        b = "**" if r["key"] == "seer" else ""
        md_lines.append(
            f"| {b}{r['system']}{b} | {r['n_rubric']}/15 | {b}{r5['wt']:.3f} / {r10['wt']:.2f}{b} | "
            f"{r5['core']:.3f} / {r10['core']:.2f} | {r5['writ']:.3f} / {r10['writ']:.2f} | {r5['depth']:.3f} / {r10['depth']:.2f} | "
            f"{cm['recall']*100:.2f}% | {cm['precision']*100:.2f}% | {cm['valid']*100:.2f}% | {r['provenance']} |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (WORK_DIR / "QWEN35_35B_A3B_15OF15_MAIN_TABLE.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
