#!/usr/bin/env python3
"""Step E3: Deterministic 15-Topic DeepSurveyBench Multimodal Richness Calculator (Eq. 6).

Reads exclusively from `experiments/results_archive/dsb_15topics_main/` (zero personal paths,
zero hardcoded arrays) and writes `experiments/results_archive/table3_dsb15_multimodal_richness.json`.
"""
from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_ROOT = REPO_ROOT / "experiments" / "results_archive"
DSB_MAIN = ARCHIVE_ROOT / "dsb_15topics_main"


def split_body_before_references(md_text: str) -> str:
    m = re.search(
        r"(?mi)^(?:#{1,3}\s*(?:\d+\.?\s*)?(?:references|bibliography|works\s+cited)\s*$|\\bibliography\{|\\begin\{thebibliography\})",
        md_text,
    )
    return md_text[: m.start()] if m else md_text


def count_valid_tables(body: str) -> int:
    lines = body.splitlines()
    tables = 0
    i = 0
    sep_re = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
    while i < len(lines) - 1:
        if "|" in lines[i] and sep_re.match(lines[i + 1]):
            tables += 1
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                i += 1
        else:
            i += 1
    return tables + len(re.findall(r"\\begin\{table\*?\}|\\begin\{tabular\}", body))


def count_existing_figures(body: str, md_parent: Path, asset_dirs: list[Path]) -> tuple[int, int]:
    img_matches = re.findall(r"!\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", body)
    latex_matches = re.findall(r"\\begin\{figure\*?\}", body)
    valid = 0
    for raw_ref in img_matches:
        ref = raw_ref.strip().strip("<>")
        if ref.startswith(("http://", "https://")):
            valid += 1
            continue
        for base in [md_parent, *asset_dirs]:
            if (base / ref).is_file() and (base / ref).stat().st_size > 100:
                valid += 1
                break
            if (base / Path(ref).name).is_file() and (base / Path(ref).name).stat().st_size > 100:
                valid += 1
                break
    valid += len(latex_matches)
    return valid, len(img_matches) + len(latex_matches)


def main() -> int:
    systems = [
        ("SEER (DeepSeek-V4.1-Flash)", "seer_deepseek_v4_1_flash", "seer_topics"),
        ("SEER (GLM-5.3-Flash)", "seer_glm_5_3_flash", "seer_topics"),
        ("SurveyX (GLM-5.3-Flash)", "baselines_glm53/surveyx_glm53/generated", "flat_md"),
        ("SurveyForge (GLM-5.3-Flash)", "baselines_glm53/surveyforge_glm53/generated", "flat_md"),
        ("AutoSurvey (GLM-5.3-Flash)", "baselines_glm53/autosurvey_glm53/generated", "flat_md"),
        ("SurveyGen (GLM-5.3-Flash)", "baselines_glm53/surveygen_glm53/generated", "flat_md"),
        ("LiRA (GLM-5.3-Flash)", "baselines_glm53/lira_glm53/generated", "flat_md"),
    ]
    rows = []
    for label, rel, mode in systems:
        per_doc = []
        if mode == "seer_topics":
            for td in sorted((DSB_MAIN / rel / "topics").iterdir()):
                if not td.is_dir():
                    continue
                mds = sorted((p for p in td.glob("survey-*.md") if p.stat().st_size > 2000), key=lambda p: p.stat().st_mtime, reverse=True)
                if not mds:
                    continue
                md = mds[0]
                body = split_body_before_references(md.read_text(encoding="utf-8", errors="ignore"))
                n_fig, n_tags = count_existing_figures(body, md.parent, [td / "mm-assets", td])
                n_tab = count_valid_tables(body)
                per_doc.append({
                    "topic_key": td.name,
                    "l_text_chars": len(body),
                    "n_figures_valid": n_fig,
                    "n_figure_tags_total": n_tags,
                    "n_tables": n_tab,
                    "richness_eq6": round((n_fig + n_tab) / max(1, len(body)) * 1e5, 3),
                })
        else:
            for md in sorted((DSB_MAIN / rel).glob("*.md")):
                if md.stat().st_size <= 2000:
                    continue
                body = split_body_before_references(md.read_text(encoding="utf-8", errors="ignore"))
                n_fig, n_tags = count_existing_figures(body, md.parent, [md.parent])
                n_tab = count_valid_tables(body)
                per_doc.append({
                    "topic_key": md.stem,
                    "l_text_chars": len(body),
                    "n_figures_valid": n_fig,
                    "n_figure_tags_total": n_tags,
                    "n_tables": n_tab,
                    "richness_eq6": round((n_fig + n_tab) / max(1, len(body)) * 1e5, 3),
                })
        n = len(per_doc)
        row = {
            "system": label,
            "n_topics": n,
            "mean_figures": round(statistics.mean(x["n_figures_valid"] for x in per_doc), 2) if n else 0.0,
            "total_figures": sum(x["n_figures_valid"] for x in per_doc),
            "total_figure_tags": sum(x["n_figure_tags_total"] for x in per_doc),
            "mean_tables": round(statistics.mean(x["n_tables"] for x in per_doc), 2) if n else 0.0,
            "total_tables": sum(x["n_tables"] for x in per_doc),
            "mean_body_chars": round(statistics.mean(x["l_text_chars"] for x in per_doc), 1) if n else 0.0,
            "richness_macro_eq6": round(statistics.mean(x["richness_eq6"] for x in per_doc), 2) if n else 0.0,
            "richness_micro_eq6": round((sum(x["n_figures_valid"] + x["n_tables"] for x in per_doc) / max(1, sum(x["l_text_chars"] for x in per_doc))) * 1e5, 2) if n else 0.0,
            "per_topic": per_doc,
        }
        rows.append(row)
        print(f"{label:28s} | n={n:2d} | Figs={row['mean_figures']:5.2f} ({row['total_figures']}/{row['total_figure_tags']}) | Tabs={row['mean_tables']:5.2f} | Richness(macro)={row['richness_macro_eq6']:5.2f} (micro={row['richness_micro_eq6']:5.2f})")

    out_p = ARCHIVE_ROOT / "table3_dsb15_multimodal_richness.json"
    out_p.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "benchmark": "DeepSurveyBench 15 topics (multimodal enabled for SEER; DRB excluded)",
                "formula": "Richness_i = ((N_figures_valid_i + N_tables_i) / L_text_before_refs_i) * 1e5",
                "systems": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
