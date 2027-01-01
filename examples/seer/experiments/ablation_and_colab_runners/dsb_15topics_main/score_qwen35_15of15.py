#!/usr/bin/env python3
"""Merge newly completed Colab Qwen3.5-35B-A3B runs (#08 SEER, #06/#07 SurveyForge) with
migrated 14/15 & 13/15 baselines and compute exact 15/15 Kimi-k3.1-Pro Rubric + Citation NLI scores
with 100% cache reuse for all previously judged topics."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path
from typing import Any

from dotenv import dotenv_values

EXP_ROOT = Path(__file__).resolve().parents[3] / 'outputs'
WORK_DIR = EXP_ROOT / "colab_qwen35_finish" / "merged_15of15"
COLAB_EXT = EXP_ROOT / "colab_qwen35_finish" / "extracted_colab" / "qwen35_finish"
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


def _load_kimi_creds() -> tuple[str, str]:
    kv = dotenv_values(SEER_REPO / ".env")
    api_key = (kv.get("WRITER_API_KEY") or os.getenv("WRITER_API_KEY") or "").strip()
    api_url = (kv.get("WRITER_BASE_URL") or os.getenv("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1").strip()
    assert api_key, "Missing WRITER_API_KEY in SEER/.env"
    return api_key, api_url


def _extract_prefix(tar_path: Path, prefixes: tuple[str, ...], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if any(m.name.startswith(px) for px in prefixes)]
        tf.extractall(dest, members=members)


TOPICS_15: dict[int, str] = {
    1: "Microbial Enzymes in Pollutant Bioremediation",
    2: "Lactic Acid Bacteria and Bacteriocins",
    3: "Dietary Sugars and Body Weight in Randomised Controlled Trials",
    4: "Flavonoids and Phenolic Compounds from Medicinal Plants",
    5: "Neuroimaging Studies of Internet and Gaming Addiction",
    6: "Technology-Delivered Interventions for Youth Depression and Anxiety",
    7: "Multimodal Machine Learning Taxonomy",
    8: "Deep Learning Applications in Computer Vision",
    9: "3D Gaussian Splatting",
    10: "Hallucination in LLMs",
    11: "Instruction Tuning for LLMs",
    12: "Acceleration for LLMs",
    13: "LLMs-based Agents",
    14: "LLMs in Medicine",
    15: "Challenges of LLMs in Education",
}


def _norm_key(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _discover_seed_map() -> dict[str, Path]:
    import re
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
            for t in TOPICS_15.values():
                nt = _norm_key(t)
                if clean == nt or clean[:28] == nt[:28]:
                    out[t.lower()] = pj
                    out[nt] = pj
    return out


def _score_arm(arm_id: str, label: str, survey_dir: Path, rubric_out: Path, cite_out: Path, evidence_dir: Path, api_key: str, api_url: str) -> dict[str, Any]:
    rubric_out.mkdir(parents=True, exist_ok=True)
    cite_out.mkdir(parents=True, exist_ok=True)

    # 1. Kimi-k3.1-Pro Rubric (100% cache reuse for already-scored topics)
    print(f"\n=== [RUBRIC] {label} (n_md={len(list(survey_dir.glob('*.md')))}) ===", flush=True)
    old_argv = sys.argv
    try:
        sys.argv = [
            "deepsurvey_rubric_eval.py",
            "--survey-dir", str(survey_dir),
            "--output-dir", str(rubric_out),
            "--model", "kimi-k3.1-pro",
            "--api-key", api_key,
            "--api-url", api_url,
            "--concurrency", "2",
        ]
        ds_eval.main()
    finally:
        sys.argv = old_argv

    rub_json = json.loads((rubric_out / "deepsurvey_rubric.json").read_text(encoding="utf-8"))
    topics_r = rub_json.get("topics") or []
    agg_r = rub_json.get("aggregate") or {}

    # 2. Kimi-k3.1-Pro Citation NLI (100% cache reuse via citation_quality.jsonl)
    print(f"\n=== [CITATION NLI] {label} ===", flush=True)
    cite_res = cite_mod._evaluate_arm(
        arm_id=arm_id,
        label=label,
        survey_dir=survey_dir,
        evidence_dir=evidence_dir,
        output_dir=cite_out,
        model="kimi-k3.1-pro",
        api_key=api_key,
        api_url=api_url,
        topic_concurrency=2,
        batch_size=12,
    )
    return {
        "arm_id": arm_id,
        "label": label,
        "rubric_n": len(topics_r),
        "rubric_aggregate": agg_r,
        "citation": cite_res,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("seer", "surveyforge", "both"), default="seer")
    args = ap.parse_args()

    api_key, api_url = _load_kimi_creds()
    seed_map = _discover_seed_map()
    print(f"Seed papers discovered: {len(seed_map)}/15", flush=True)

    # Extract migrated 14/15 SEER & 13/15 SurveyForge baselines + cached evals once
    base_ext = WORK_DIR / "migrated"
    if not (base_ext / "SEER").is_dir():
        print("Extracting Qwen3.5 baselines & cached Kimi evaluations from seer_experiments_light.tar.gz ...", flush=True)
        _extract_prefix(
            LIGHT_EXP_TAR,
            (
                "SEER/outputs/main_table_qwen35_35b_a3b_20261220/",
                "SEER/outputs/baselines_qwen35_35b_a3b_20261220/surveyforge_Qwen3_5-35B-A3B/",
                "SEER/outputs/citation_eval_kimi_20261218/seer_qwen35_35b_a3b/",
                "SEER/outputs/citation_eval_kimi_20261218/surveyforge_qwen35_35b_a3b/",
            ),
            base_ext,
        )

    out_summary: dict[str, Any] = {}

    if args.arm in ("seer", "both"):
        seer_root = base_ext / "SEER" / "outputs" / "main_table_qwen35_35b_a3b_20261220"
        arm_sub = seer_root / "Qwen3_5-35B-A3B_seer_refactored"
        # Merge newly generated Topic #08 from Colab
        colab_t8 = COLAB_EXT / "main_table_qwen35_35b_a3b_20261220" / "Qwen3_5-35B-A3B_seer_refactored" / "08_deep_learning_applications_in_computer_vision"
        assert colab_t8.is_dir(), f"Missing Colab SEER #08 dir: {colab_t8}"
        dst_t8 = arm_sub / "08_deep_learning_applications_in_computer_vision"
        if dst_t8.exists():
            shutil.rmtree(dst_t8)
        shutil.copytree(colab_t8, dst_t8)

        # Stage all 15 surveys & evidence papers.jsonl (copy, Windows-safe)
        staged = WORK_DIR / "seer_qwen35_staged_15"
        ev_dir = WORK_DIR / "seer_qwen35_evidence_15"
        staged.mkdir(parents=True, exist_ok=True)
        ev_dir.mkdir(parents=True, exist_ok=True)
        for td in sorted(arm_sub.iterdir()):
            if not td.is_dir():
                continue
            mds = [p for p in sorted(td.glob("survey-*.md")) if p.name != "survey-partial.md" and p.stat().st_size > 2000]
            if not mds:
                continue
            topic = ""
            ot = td / "outline_tree.json"
            if ot.is_file():
                topic = str(json.loads(ot.read_text(encoding="utf-8")).get("topic") or "").strip()
            if not topic and td.name[:2].isdigit():
                topic = TOPICS_15.get(int(td.name[:2]), "")
            if not topic:
                continue
            shutil.copy2(mds[-1], staged / f"{topic}.md")
            pj = td / "papers.jsonl" if (td / "papers.jsonl").is_file() else (seed_map.get(topic.lower()) or seed_map.get(_norm_key(topic)))
            if pj and pj.is_file():
                shutil.copy2(pj, ev_dir / f"{topic}.papers.jsonl")

        print(f"Staged SEER Qwen3.5 surveys: {len(list(staged.glob('*.md')))}/15 | evidence: {len(list(ev_dir.glob('*.papers.jsonl')))}/15", flush=True)
        rubric_out = seer_root / "eval_kimi" / "deepsurvey"
        cite_out = base_ext / "SEER" / "outputs" / "citation_eval_kimi_20261218" / "seer_qwen35_35b_a3b"
        out_summary["seer_qwen35_35b_a3b"] = _score_arm(
            "seer_qwen35_35b_a3b", "SEER (Qwen3.5-35B-A3B, 15/15)", staged, rubric_out, cite_out, ev_dir, api_key, api_url
        )

    if args.arm in ("surveyforge", "both"):
        sf_root = base_ext / "SEER" / "outputs" / "baselines_qwen35_35b_a3b_20261220" / "surveyforge_Qwen3_5-35B-A3B"
        sf_gen = sf_root / "generated"
        sf_gen.mkdir(parents=True, exist_ok=True)
        colab_sf = EXP_ROOT / "colab_qwen35_finish" / "extracted_sf" / "surveyforge_Qwen3_5-35B-A3B" / "generated"
        assert colab_sf.is_dir(), f"Missing extracted Colab SurveyForge dir: {colab_sf}"
        for md in colab_sf.glob("*.md"):
            if md.stat().st_size > 2000:
                shutil.copy2(md, sf_gen / md.name)
        ev_dir = WORK_DIR / "shared_seed_evidence_15"
        ev_dir.mkdir(parents=True, exist_ok=True)
        for md in sf_gen.glob("*.md"):
            pj = seed_map.get(md.stem.lower()) or seed_map.get(_norm_key(md.stem))
            if pj and pj.is_file():
                shutil.copy2(pj, ev_dir / f"{md.stem}.papers.jsonl")
        print(f"Staged SurveyForge Qwen3.5 surveys: {len(list(sf_gen.glob('*.md')))}/15", flush=True)
        rubric_out = sf_root / "eval_kimi" / "deepsurvey"
        cite_out = base_ext / "SEER" / "outputs" / "citation_eval_kimi_20261218" / "surveyforge_qwen35_35b_a3b"
        out_summary["surveyforge_qwen35_35b_a3b"] = _score_arm(
            "surveyforge_qwen35_35b_a3b", "SurveyForge (Qwen3.5-35B-A3B, 15/15)", sf_gen, rubric_out, cite_out, ev_dir, api_key, api_url
        )

    res_p = WORK_DIR / f"qwen35_15of15_scores_{args.arm}.json"
    res_p.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FINAL 15/15 SCORES SUMMARY ===")
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
