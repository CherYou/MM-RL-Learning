"""Shared artifact IO helpers for standalone phase debugging."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from seer.core.config import CONFIG
from seer.schemas.outline import Outline, render_audit_report
from seer.retrieval.paper_db import Paper, PaperDB
from seer.prompts.language import resolve_output_language


def slugify(text: str, n: int = 60) -> str:
    return re.sub(r"[^\w\s-]", "", text[:n]).strip().replace(" ", "_") or "survey"


def setup_run_dir(question: str, resume: Path | None = None) -> tuple[Path, str]:
    if resume is not None:
        run_dir = Path(resume).expanduser().resolve()
        if not run_dir.exists():
            raise FileNotFoundError(f"resume directory not found: {run_dir}")
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        return run_dir, ts
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = CONFIG.outputs_root / f"{ts}_{slugify(question)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, ts


def save_outline_md(
    outline: Outline,
    db: PaperDB,
    path: Path,
    checklist: list[str] | None = None,
) -> None:
    lines = ["# Generated Outline\n"]
    if checklist:
        lines.append("\n## Coverage Checklist\n")
        for i, item in enumerate(checklist, 1):
            lines.append(f"- **[{i}]** {item}")
        lines.append("")
    for h1 in outline.h1_sections:
        lines.append(f"\n## {h1.h1}\n")
        for h2 in h1.h2_sections:
            lines.append(f"\n### {h2.h2}\n")
            if h2.brief and not h2.h3_sections:
                lines.append(f"> {h2.brief}\n")
            if h2.checklist_ids and not h2.h3_sections:
                lines.append(f"*Covers checklist items: {h2.checklist_ids}*\n")
            if h2.h3_sections:
                for h3 in h2.h3_sections:
                    lines.append(f"\n#### {h3.get('h3') or ''}\n")
                    if h3.get("brief"):
                        lines.append(f"> {h3['brief']}\n")
                    if h3.get("checklist_ids"):
                        lines.append(
                            f"*Covers checklist items: {h3['checklist_ids']}*\n"
                        )
                    if h3.get("paper_ids"):
                        lines.append(f"\n*Papers ({len(h3['paper_ids'])}):*")
                        for pid in h3["paper_ids"][:30]:
                            paper = db.get(pid)
                            title = paper.title if paper else "(unknown)"
                            lines.append(f"- `{pid}` — {title}")
                        if len(h3["paper_ids"]) > 30:
                            lines.append(
                                f"- *(+{len(h3['paper_ids']) - 30} more)*"
                            )
                        lines.append("")
            else:
                if h2.paper_ids:
                    lines.append(f"\n*Papers ({len(h2.paper_ids)}):*")
                    for pid in h2.paper_ids[:30]:
                        paper = db.get(pid)
                        title = paper.title if paper else "(unknown)"
                        lines.append(f"- `{pid}` — {title}")
                    if len(h2.paper_ids) > 30:
                        lines.append(f"- *(+{len(h2.paper_ids) - 30} more)*")
                    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def save_checklist(
    run_dir: Path,
    question: str,
    checklist: list[str],
    plan: list[str] | None = None,
) -> None:
    plan = list(plan or [])
    if not checklist and not plan:
        return
    lines = [f"# Step 0 Planning: {question}\n"]
    if plan:
        lines.append("## Plan\n")
        for i, item in enumerate(plan, 1):
            lines.append(f"{i}. {item}")
        lines.append("")
    lines.append("## Coverage Checklist\n")
    for i, item in enumerate(checklist, 1):
        lines.append(f"- [ ] **{i}.** {item}")
    (run_dir / "checklist.md").write_text("\n".join(lines), encoding="utf-8")


def load_history(run_dir: Path) -> dict:
    path = run_dir / "history.json"
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def upsert_history(
    run_dir: Path,
    *,
    phase1_payload: dict | None = None,
    phase2_payload: dict | None = None,
) -> dict:
    obj = load_history(run_dir)
    if phase1_payload is not None:
        obj["phase1"] = phase1_payload
    if phase2_payload is not None:
        obj["phase2"] = phase2_payload
    (run_dir / "history.json").write_text(
        json.dumps(obj, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return obj


def load_meta(run_dir: Path) -> dict:
    path = run_dir / "meta.json"
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def upsert_meta(run_dir: Path, updates: dict) -> dict:
    meta = load_meta(run_dir)
    meta.update(updates)
    (run_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta


def load_question_from_run_dir(run_dir: Path, fallback: str = "") -> str:
    meta = load_meta(run_dir)
    question = str(meta.get("question") or "").strip()
    if question:
        return question
    history = load_history(run_dir)
    question = str(history.get("question") or "").strip()
    if question:
        return question
    return fallback.strip()


def serialize_phase1_history(question: str, result: Any) -> dict:
    return {
        "question": question,
        "rounds_used": int(getattr(result, "rounds_used", 0) or 0),
        "stop_reason": str(getattr(result, "stop_reason", "") or ""),
        "complexity": str(getattr(result, "complexity", "complex") or "complex"),
        "synthesis": str(getattr(result, "synthesis", "") or ""),
        "key_insights": list(getattr(result, "key_insights", []) or []),
        "history": list(getattr(result, "history", []) or []),
    }


def serialize_phase2_history(result: Any) -> dict:
    return {
        "checklist": list(getattr(result, "checklist", []) or []),
        "checklist_details": list(getattr(result, "checklist_details", []) or []),
        "planning_plan": list(getattr(result, "planning_plan", []) or []),
        "planning_survey_titles": list(
            getattr(result, "planning_survey_titles", []) or []
        ),
        "planning_survey_history": list(
            getattr(result, "planning_survey_history", []) or []
        ),
        "planning_perf": dict(getattr(result, "planning_perf", {}) or {}),
        "iterations": int(getattr(result, "iterations", 0) or 0),
        "gap_history": list(getattr(result, "gap_history", []) or []),
        "sub_search_history": list(getattr(result, "sub_search_history", []) or []),
        "review_history": list(getattr(result, "review_history", []) or []),
        "section_polish_history": list(
            getattr(result, "section_polish_history", []) or []
        ),
        "critic_history": list(getattr(result, "critic_history", []) or []),
        "primary_host": dict(getattr(result, "primary_host", {}) or {}),
        "db_filter_result": getattr(result, "db_filter_result", None),
    }


def load_phase1_context(run_dir: Path) -> tuple[str, list[str]]:
    history = load_history(run_dir)
    phase1 = history.get("phase1") or {}
    synthesis = str(phase1.get("synthesis") or "").strip()
    insights = [
        str(item).strip()
        for item in (phase1.get("key_insights") or [])
        if str(item).strip()
    ]
    return synthesis, insights


def load_phase2_context(run_dir: Path) -> tuple[list[str], dict[str, str]]:
    history = load_history(run_dir)
    phase2 = history.get("phase2") or {}
    checklist = [
        str(item).strip()
        for item in (phase2.get("checklist") or [])
        if str(item).strip()
    ]
    primary_host_raw = phase2.get("primary_host") or {}
    primary_host = {
        str(k): str(v)
        for k, v in primary_host_raw.items()
        if str(k).strip() and str(v).strip()
    } if isinstance(primary_host_raw, dict) else {}
    return checklist, primary_host


def load_outline_and_db_from_run_dir(run_dir: Path) -> tuple[Outline, PaperDB]:
    outline_path = run_dir / "outline.json"
    papers_path = run_dir / "papers.jsonl"
    if not outline_path.exists():
        raise FileNotFoundError(f"outline.json not found: {outline_path}")
    if not papers_path.exists():
        raise FileNotFoundError(f"papers.jsonl not found: {papers_path}")
    outline_obj = json.loads(outline_path.read_text(encoding="utf-8"))
    outline = Outline.from_json(outline_obj)
    db = PaperDB()
    db.load_jsonl(papers_path)
    return outline, db


def save_phase1_artifacts(run_dir: Path, question: str, result: Any) -> None:
    upsert_history(
        run_dir,
        phase1_payload=serialize_phase1_history(question, result),
    )
    upsert_meta(
        run_dir,
        {
            "question": question,
            "n_papers": len(getattr(result, "db")),
            "phase1_rounds": int(getattr(result, "rounds_used", 0) or 0),
            "phase1_complexity": str(
                getattr(result, "complexity", "complex") or "complex"
            ),
            "phase1_stop_reason": str(getattr(result, "stop_reason", "") or ""),
        },
    )


def save_phase2_artifacts(
    run_dir: Path,
    question: str,
    db: PaperDB,
    result: Any,
) -> None:
    save_checklist(
        run_dir,
        question,
        list(getattr(result, "checklist", []) or []),
        plan=list(getattr(result, "planning_plan", []) or []),
    )
    save_outline_md(
        getattr(result, "outline"),
        db,
        run_dir / "outline.md",
        checklist=list(getattr(result, "checklist", []) or []),
    )
    (run_dir / "outline.json").write_text(
        json.dumps(getattr(result, "outline").to_json(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (run_dir / "outline-audit.txt").write_text(
        render_audit_report(
            getattr(result, "outline"),
            list(getattr(result, "checklist", []) or []),
        ),
        encoding="utf-8",
    )
    db_filter_result = getattr(result, "db_filter_result", None)
    if db_filter_result is not None:
        (run_dir / "db-filter.json").write_text(
            json.dumps(db_filter_result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    planning_trace = dict(getattr(result, "planning_trace", {}) or {})
    if planning_trace:
        (run_dir / "phase2-step0-planning.json").write_text(
            json.dumps(planning_trace, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    upsert_history(
        run_dir,
        phase2_payload=serialize_phase2_history(result),
    )
    if getattr(result, "review_history", None):
        (run_dir / "leaf-reviews.json").write_text(
            json.dumps(getattr(result, "review_history"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if getattr(result, "section_polish_history", None):
        (run_dir / "section-polish-history.json").write_text(
            json.dumps(
                getattr(result, "section_polish_history"),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    upsert_meta(
        run_dir,
        {
            "question": question,
            "n_leaves": len(getattr(result, "outline").leaves()),
            "phase2_iters": int(getattr(result, "iterations", 0) or 0),
            "phase2_checklist_size": len(list(getattr(result, "checklist", []) or [])),
            "phase2_planning_plan_size": len(
                list(getattr(result, "planning_plan", []) or [])
            ),
            "phase2_planning_survey_refs": len(
                list(getattr(result, "planning_survey_titles", []) or [])
            ),
            "phase2_step0_elapsed_sec": float(
                (getattr(result, "planning_perf", {}) or {}).get(
                    "step0_total_elapsed_sec", 0.0
                ) or 0.0
            ),
            "phase2_step0_prompt_tokens": int(
                (getattr(result, "planning_perf", {}) or {}).get(
                    "planning_survey_prompt_tokens", 0
                ) or 0
            ) + int(
                (getattr(result, "planning_perf", {}) or {}).get(
                    "checklist_prompt_tokens", 0
                ) or 0
            ),
            "phase2_step0_completion_tokens": int(
                (getattr(result, "planning_perf", {}) or {}).get(
                    "planning_survey_completion_tokens", 0
                ) or 0
            ) + int(
                (getattr(result, "planning_perf", {}) or {}).get(
                    "checklist_completion_tokens", 0
                ) or 0
            ),
            "phase2_primary_hosts": len(
                dict(getattr(result, "primary_host", {}) or {})
            ),
            "phase2_section_polish_leaves": len(
                list(getattr(result, "section_polish_history", []) or [])
            ),
        },
    )


def save_phase3_artifacts(
    run_dir: Path,
    question: str,
    result: Any,
    *,
    report_stem_prefix: str = "survey",
) -> Path:
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    title = str(getattr(result, "title", "") or "").strip()
    report_slug = slugify(title or question)
    report_path = run_dir / f"{report_stem_prefix}-{ts}-{report_slug}.md"
    report_path.write_text(str(getattr(result, "report", "") or ""), encoding="utf-8")
    draft_payload = getattr(result, "draft_payload", {}) or {}
    draft_path = run_dir / "draft.json"
    if isinstance(draft_payload, dict) and draft_payload:
        draft_path.write_text(
            json.dumps(draft_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    abstract = str(getattr(result, "abstract", "") or "").strip()
    if abstract:
        abstract_label = (
            "摘要"
            if resolve_output_language("auto", question) == "zh"
            else "Abstract"
        )
        abstract_md = f"# {abstract_label} — {title or question}\n\n{abstract}\n"
        (run_dir / "abstract.md").write_text(abstract_md, encoding="utf-8")
    mm_records = list(getattr(result, "mm_records", []) or [])
    if mm_records:
        (run_dir / "mm-records.json").write_text(
            json.dumps(mm_records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    upsert_meta(
        run_dir,
        {
            "question": question,
            "report_title": title,
            "report_path": str(report_path),
            "draft_path": str(draft_path) if draft_path.exists() else "",
            "draft_schema_version": str(draft_payload.get("schema_version") or "")
            if isinstance(draft_payload, dict)
            else "",
            "report_abstract_words": len(abstract.split()) if abstract else 0,
            "report_chars": len(str(getattr(result, "report", "") or "")),
            "report_words_estimate": len(
                str(getattr(result, "report", "") or "").split()
            ),
            "mm_total": len(mm_records),
            "mm_rendered": sum(1 for r in mm_records if r.get("rendered")),
        },
    )
    return report_path


def save_phase4_artifacts(
    run_dir: Path,
    result: Any,
) -> None:
    compile_log = str(getattr(result, "compile_log", "") or "")
    if compile_log:
        (run_dir / "latex-build.log").write_text(compile_log, encoding="utf-8")
    upsert_meta(
        run_dir,
        {
            "phase4_tex_path": str(getattr(result, "tex_path", "") or ""),
            "phase4_bib_path": str(getattr(result, "bib_path", "") or ""),
            "phase4_pdf_path": str(getattr(result, "pdf_path", "") or ""),
            "phase4_pdf_compiled": bool(getattr(result, "compiled", False)),
            "phase4_used_refs": len(
                list(getattr(result, "used_reference_numbers", []) or [])
            ),
            "phase4_chunk_fallbacks": len(
                list(getattr(result, "section_fallbacks", []) or [])
            ),
        },
    )
