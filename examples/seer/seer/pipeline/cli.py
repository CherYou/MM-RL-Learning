from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import json
import os
import re
from datetime import datetime
from pathlib import Path
from time import perf_counter

from seer.agents.outline_react import build_outline_tree, refresh_outline_tool_definitions
from seer.agents.outline_restructure_agent import (
    DEFAULT_MAX_ROUNDS as RESTRUCTURE_AGENT_DEFAULT_MAX_ROUNDS,
    restructure_outline_with_agent,
)
from seer.core.config import CONFIG
from seer.core.env import LOADED_ENV_PATH
from seer.core.settings import OUTLINE_CONFIG
from seer.core.token_usage import configure_task_token_usage
from seer.pipeline.adapter import build_auto_outline_draft_bundle
from seer.pipeline.artifacts import (
    infer_topic,
    load_phase3_outline,
    load_seed_paper_db,
    read_json_object,
    resolve_outline_result_dir,
    set_common_section_injection_override,
)
from seer.pipeline.citations import has_substantive_citation_evidence, source_quality
from seer.pipeline.drafting import Phase3Result, run_phase3, run_phase3_from_run_dir
from seer.pipeline.latex import run_phase4
from seer.pipeline.task_profile import ensure_task_profile
from seer.retrieval.paper_db import Paper
from seer.retrieval.search import browse_url, deepxiv_search_raw, dict_to_paper, web_search_raw
from seer.schemas.outline import OutlineLeaf

DEFAULT_OUTPUT_DIR = "outputs/auto_outline_runs"
MIN_SECTION_PAPERS = int(os.getenv("SURVEY_AUTO_SECTION_MIN_PAPERS", "20"))
MIN_COMMON_SECTION_PAPERS = int(os.getenv("SURVEY_AUTO_COMMON_SECTION_MIN_PAPERS", "50"))
MIN_TOTAL_PAPERS = int(os.getenv("SURVEY_AUTO_MIN_TOTAL_PAPERS", "500"))
SEED_SEARCH_TOP_K = int(os.getenv("SURVEY_AUTO_SEED_SEARCH_TOP_K", "50"))
SEED_SEARCH_CONCURRENCY = int(os.getenv("SURVEY_AUTO_SEED_SEARCH_CONCURRENCY", "3"))
SEED_USE_DEEPXIV = os.getenv(
    "SURVEY_AUTO_SEED_USE_DEEPXIV",
    os.getenv("SURVEY_AUTO_ENABLE_DEEPXIV_SEARCH", "0"),
).strip().lower() in {"1", "true", "yes", "on"}

_COMMON_SECTION_TITLES = (
    "foundations and scope",
    "data resources and evaluation",
    "challenges and future directions",
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recursive ReAct survey outline and draft runner")
    parser.add_argument(
        "--stage",
        choices=("outline", "restructure-agent", "draft", "latex", "pipeline"),
        default="outline",
        help=(
            "Run outline generation, restructure an existing outline with "
            "the agent-loop architecture, "
            "resume drafting, export LaTeX/PDF, "
            "or run outline -> draft -> LaTeX/PDF"
        ),
    )
    parser.add_argument("--topic", default="", help="Target topic for outline generation")
    parser.add_argument(
        "--min-depth",
        type=int,
        default=OUTLINE_CONFIG.min_depth,
        help=f"Minimum planning depth (default {OUTLINE_CONFIG.min_depth})",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=OUTLINE_CONFIG.max_depth,
        help=f"Maximum planning depth (default {OUTLINE_CONFIG.max_depth})",
    )
    parser.add_argument(
        "--no-backtracking",
        action="store_true",
        help="Disable recursive parent-level backtracking structural adjudication (for ablation).",
    )
    parser.add_argument(
        "--enable-global-restructure",
        action="store_true",
        help="Run the optional post-hoc global outline restructure pass after recursive tree construction.",
    )
    parser.add_argument(
        "--task-context",
        choices=("on", "off"),
        default=None,
        help=(
            "Override SURVEY_TASK_CONTEXT_ENABLED for drafting. 'off' keeps "
            "full tool results and replays all evidence; PaperDB and citation "
            "validation are preserved. Default: on unless set in the env file."
        ),
    )
    parser.add_argument(
        "--thinking",
        choices=("default", "on", "off"),
        default=None,
        help="Override the DeepSeek thinking mode for this run; default preserves the provider setting.",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for outline traces and final artifacts",
    )
    parser.add_argument(
        "--exact-run-dir",
        default="",
        help="Use this exact directory as run_dir instead of creating a timestamped subdirectory.",
    )
    parser.add_argument(
        "--no-latex",
        action="store_true",
        help="Skip Phase 4 LaTeX/PDF export during --stage pipeline (produce Markdown survey only).",
    )
    parser.add_argument(
        "--outline-result",
        default="",
        help=(
            "Existing auto-outline run directory, outline_tree.json, outline.json, "
            "or draft_input.json used when --stage draft or latex"
        ),
    )
    parser.add_argument(
        "--report-path",
        default="",
        help="Existing markdown report to export when --stage latex",
    )
    parser.add_argument(
        "--no-latex-polish",
        action="store_true",
        help="Skip the Phase 4 LLM LaTeX polish pass (already the default)",
    )
    parser.add_argument(
        "--latex-polish",
        action="store_true",
        help="Run the optional Phase 4 LLM LaTeX polish pass (off by default; or SEER_LATEX_POLISH=1)",
    )
    parser.add_argument(
        "--latex-converter",
        choices=["deterministic", "llm"],
        default=None,
        help=(
            "Phase 4 markdown->LaTeX converter: deterministic (default, no LLM "
            "tokens) or llm (old per-unit LLM conversion); or SEER_LATEX_CONVERTER"
        ),
    )
    parser.add_argument(
        "--no-multimodal-render",
        action="store_true",
        help=(
            "Skip Phase 3 multimodal rendering and remove mm_content markers "
            "without calling router, image, Python-render, or review backends"
        ),
    )
    parser.add_argument(
        "--no-common-sections",
        action="store_true",
        help=(
            "Disable automatic planning and injection of Introduction, "
            "Foundations and Scope, Data Resources and Evaluation, Challenges "
            "and Future Directions, and Conclusion for this process."
        ),
    )
    parser.add_argument(
        "--restructure-input",
        default="",
        help=(
            "Markdown file fed to --stage restructure-agent. May be outline.md, "
            "outline_title.md, or another heading-only outline. Defaults to "
            "outline_title.md if present, otherwise outline.md."
        ),
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=RESTRUCTURE_AGENT_DEFAULT_MAX_ROUNDS,
        help="Maximum think/act/reflect rounds for --stage restructure-agent",
    )
    return parser


def _slugify(text: str, n: int = 60) -> str:
    return re.sub(r"[^\w\s-]", "", text[:n]).strip().replace(" ", "_") or "survey"


def _setup_outline_run_dir(topic: str, outputs_root: Path) -> tuple[Path, str]:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = outputs_root / f"{timestamp}_{_slugify(topic)}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, timestamp


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


@contextmanager
def _stage_timer(label: str):
    start = perf_counter()
    start_at = datetime.now()
    print(
        f"[seer][timer] {label} start "
        f"at {start_at:%Y-%m-%d %H:%M:%S}",
        flush=True,
    )
    try:
        yield
    except Exception:
        elapsed = perf_counter() - start
        end_at = datetime.now()
        print(
            f"[seer][timer] {label} failed "
            f"at {end_at:%Y-%m-%d %H:%M:%S} "
            f"elapsed={_format_elapsed(elapsed)} ({elapsed:.1f}s)",
            flush=True,
        )
        raise
    else:
        elapsed = perf_counter() - start
        end_at = datetime.now()
        print(
            f"[seer][timer] {label} done "
            f"at {end_at:%Y-%m-%d %H:%M:%S} "
            f"elapsed={_format_elapsed(elapsed)} ({elapsed:.1f}s)",
            flush=True,
        )


def _write_outline_run_metadata(
    *,
    run_dir: Path,
    topic: str,
    run_id: str,
    min_depth: int,
    max_depth: int,
) -> None:
    _write_json(
        run_dir / "meta.json",
        {
            "topic": topic,
            "question": topic,
            "run_id": run_id,
            "min_depth": min_depth,
            "max_depth": max_depth,
            "outline_requirements": {
                "min_h1": max(1, int(OUTLINE_CONFIG.min_subtopics)),
                "max_h1": max(1, int(OUTLINE_CONFIG.max_subtopics)),
            },
            "created_at": run_id,
            "env_path": str(LOADED_ENV_PATH) if LOADED_ENV_PATH is not None else "",
        },
    )


def _write_outline_artifacts(run_dir: Path, tree) -> None:
    tree_payload = tree.to_dict()
    _write_json(run_dir / "outline_tree.json", tree_payload)
    _write_json(run_dir / "outline.json", tree.to_survey_outline_json())
    _write_json(run_dir / "draft_input.json", build_auto_outline_draft_bundle(tree))
    (run_dir / "outline.md").write_text(tree.to_markdown(), encoding="utf-8")
    load_seed_paper_db(run_dir, tree_payload)


async def _apply_task_profile_and_routing(topic: str, run_dir: Path) -> dict:
    """Classify/load task profile and apply adaptive DeepXiv/Web source routing."""
    global SEED_USE_DEEPXIV
    profile = await ensure_task_profile(topic, run_dir)
    mode = os.getenv("SURVEY_AUTO_DEEPXIV_MODE", "").strip().lower()
    if mode == "auto":
        use_arxiv = bool(profile.get("use_arxiv_search", False))
        SEED_USE_DEEPXIV = use_arxiv
        object.__setattr__(OUTLINE_CONFIG, "enable_deepxiv_search", use_arxiv)
        refresh_outline_tool_definitions()
        try:
            from seer.agents.draft_leaf import refresh_draft_tool_definitions
            refresh_draft_tool_definitions()
        except Exception:
            pass
    elif mode in {"on", "1", "true", "yes"}:
        SEED_USE_DEEPXIV = True
        object.__setattr__(OUTLINE_CONFIG, "enable_deepxiv_search", True)
        refresh_outline_tool_definitions()
        try:
            from seer.agents.draft_leaf import refresh_draft_tool_definitions
            refresh_draft_tool_definitions()
        except Exception:
            pass
    elif mode in {"off", "0", "false", "no"}:
        SEED_USE_DEEPXIV = False
        object.__setattr__(OUTLINE_CONFIG, "enable_deepxiv_search", False)
        refresh_outline_tool_definitions()
        try:
            from seer.agents.draft_leaf import refresh_draft_tool_definitions
            refresh_draft_tool_definitions()
        except Exception:
            pass
    print(
        f"[seer] Task profile: genre={profile.get('report_genre')} "
        f"audience={profile.get('target_audience')} "
        f"use_arxiv={bool(OUTLINE_CONFIG.enable_deepxiv_search)} "
        f"(mode={mode or 'static'})",
        flush=True,
    )
    return profile


async def _run_outline_stage(args: argparse.Namespace) -> Path:
    with _stage_timer("outline"):
        topic = args.topic.strip()
        if not topic:
            raise ValueError("--topic is required when --stage outline or pipeline")

        exact_raw = getattr(args, "exact_run_dir", "").strip()
        if exact_raw:
            run_dir = Path(exact_raw).expanduser().resolve()
            run_dir.mkdir(parents=True, exist_ok=True)
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        else:
            outputs_root = Path(args.out_dir).expanduser().resolve()
            outputs_root.mkdir(parents=True, exist_ok=True)
            run_dir, run_id = _setup_outline_run_dir(topic, outputs_root)
        _write_outline_run_metadata(
            run_dir=run_dir,
            topic=topic,
            run_id=run_id,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        )
        token_usage_path = configure_task_token_usage(
            run_dir,
            task_id=run_dir.name,
            question=topic,
            stage="outline",
        )

        env_path = str(LOADED_ENV_PATH) if LOADED_ENV_PATH is not None else "<default process environment>"
        print(f"[seer] Loaded env: {env_path}")
        print(f"[seer] Run dir: {run_dir}")
        print(f"[seer] Task token usage: {token_usage_path}")

        await _apply_task_profile_and_routing(topic, run_dir)

        tree = await build_outline_tree(
            topic=topic,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            out_dir=run_dir,
        )
        _write_outline_artifacts(run_dir, tree)
        stats = tree.tree_stats or tree.compute_tree_stats()
        print(
            f"[seer] Tree stats: max_depth={stats.get('max_tree_edge_depth')} "
            f"uneven={stats.get('has_uneven_branch_depth')} "
            f"nodes={stats.get('total_nodes_including_root')} "
            f"leaves={stats.get('leaf_section_nodes')} "
            f"adaptive_rate={stats.get('adaptive_decision_rate')} "
            f"backtrack_freq={stats.get('backtracking_parent_frequency')} "
            f"mean_adj_iters={stats.get('mean_adjudication_iterations')} "
            f"edits={stats.get('structural_edits_by_op')}"
        )

        print(f"[seer] Wrote tree JSON: {run_dir / 'outline_tree.json'}")
        print(f"[seer] Wrote Phase 3 outline JSON: {run_dir / 'outline.json'}")
        print(f"[seer] Wrote draft input bundle: {run_dir / 'draft_input.json'}")
        print(f"[seer] Wrote outline markdown: {run_dir / 'outline.md'}")
        return run_dir


def _report_from_run_dir(run_dir: Path, explicit_path: str = "") -> Path:
    if explicit_path.strip():
        report_path = Path(explicit_path).expanduser().resolve()
        if not report_path.exists():
            raise FileNotFoundError(f"Markdown report not found: {report_path}")
        return report_path

    meta_path = run_dir / "meta.json"
    if meta_path.exists():
        report_raw = str(read_json_object(meta_path).get("report_path") or "").strip()
        if report_raw:
            report_path = Path(report_raw).expanduser()
            if not report_path.is_absolute():
                report_path = run_dir / report_path
            if report_path.exists():
                return report_path.resolve()

    reports = sorted(
        run_dir.glob("survey-*.md"),
        key=lambda candidate: candidate.stat().st_mtime,
        reverse=True,
    )
    if reports:
        return reports[0].resolve()
    raise FileNotFoundError(
        f"No final survey markdown found under {run_dir}; run --stage draft first "
        "or pass --report-path"
    )


def _clean_heading(text: str) -> str:
    return re.sub(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*", "", text or "").strip()


def _is_common_leaf(leaf) -> bool:
    h1 = _clean_heading(getattr(leaf, "h1", "")).lower()
    return any(title in h1 for title in _COMMON_SECTION_TITLES)


def _target_paper_count(leaf) -> int:
    if _is_common_leaf(leaf):
        return max(50, MIN_COMMON_SECTION_PAPERS)
    return max(20, MIN_SECTION_PAPERS)


def _dedupe_paper_ids(paper_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for pid in paper_ids:
        pid = str(pid or "").strip()
        if pid and pid not in seen:
            seen.add(pid)
            out.append(pid)
    return out


def _iter_mutable_leaf_refs(outline) -> list[tuple[OutlineLeaf, object, object]]:
    """Return leaf snapshots plus get/set callbacks into the real outline tree."""
    refs: list[tuple[OutlineLeaf, object, object]] = []
    for h1 in outline.h1_sections:
        for h2 in h1.h2_sections:
            if h2.h3_sections:
                for h3 in h2.h3_sections:
                    leaf = OutlineLeaf(
                        h1=h1.h1,
                        h2=h2.h2,
                        h3=str(h3.get("h3") or ""),
                        brief=str(h3.get("brief") or ""),
                        paper_ids=[str(x) for x in (h3.get("paper_ids") or [])],
                        checklist_ids=[
                            int(x) for x in (h3.get("checklist_ids") or [])
                            if str(x).strip().lstrip("-").isdigit()
                        ],
                    )

                    def _get(h3_ref=h3) -> list[str]:
                        return [str(x) for x in (h3_ref.get("paper_ids") or [])]

                    def _set(ids: list[str], h3_ref=h3) -> None:
                        h3_ref["paper_ids"] = list(ids)

                    refs.append((leaf, _get, _set))
            else:
                leaf = OutlineLeaf(
                    h1=h1.h1,
                    h2=h2.h2,
                    h3="",
                    brief=h2.brief,
                    paper_ids=list(h2.paper_ids),
                    checklist_ids=list(h2.checklist_ids),
                )

                def _get(h2_ref=h2) -> list[str]:
                    return list(h2_ref.paper_ids)

                def _set(ids: list[str], h2_ref=h2) -> None:
                    h2_ref.paper_ids = list(ids)

                refs.append((leaf, _get, _set))
    return refs


def _is_cjk_text(text: str) -> bool:
    return bool(re.search(r"[\u4e00-\u9fff]", text or ""))


def _compact_topic_anchor(question: str, max_chars: int = 80) -> str:
    cleaned = re.sub(r"\s+", " ", (question or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    # Prefer the first sentence/clause when the prompt is long so web search stays focused.
    first_clause = re.split(r"[。！？\n]|(?<=[.!?])\s+", cleaned, maxsplit=1)[0].strip()
    if 16 <= len(first_clause) <= max_chars:
        return first_clause
    return cleaned[:max_chars].rsplit(" ", 1)[0] if " " in cleaned[:max_chars] else cleaned[:max_chars]


def _seed_queries(question: str, leaf, target: int) -> list[str]:
    heading_parts = [
        _clean_heading(part)
        for part in (getattr(leaf, "h1", ""), getattr(leaf, "h2", ""), getattr(leaf, "h3", ""))
        if str(part).strip()
    ]
    heading = " ".join(heading_parts).strip()
    leaf_focus = heading_parts[-1] if heading_parts else ""
    brief = re.sub(r"\s+", " ", str(getattr(leaf, "brief", "") or "")).strip()
    anchor = _compact_topic_anchor(question, max_chars=90)
    is_zh = _is_cjk_text(question) or _is_cjk_text(heading)

    queries: list[str] = []
    if is_zh:
        if heading:
            queries.append(f"{anchor} {heading}")
        if leaf_focus and leaf_focus != heading:
            queries.append(f"{anchor} {leaf_focus} 架构 方案 对比 数据")
        if brief:
            queries.append(f"{leaf_focus or anchor} {brief[:120]}")
        queries.append(f"{anchor} {leaf_focus or heading} 行业报告 实践 案例")
        # Include a concise Latin-term query when technical acronyms exist so arXiv/English docs also match.
        ascii_terms = " ".join(dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z0-9._+-]{1,}", f"{question} {heading} {brief[:120]}")))
        if ascii_terms:
            queries.append(f"{ascii_terms[:120]} architecture benchmark report")
    else:
        base = " ".join(part for part in (anchor, heading) if part).strip()
        if base:
            queries.append(base)
        if leaf_focus and leaf_focus != heading:
            queries.append(f"{anchor} {leaf_focus} analysis data comparison")
        if brief:
            queries.append(f"{leaf_focus or anchor} {brief[:140]}")
        if SEED_USE_DEEPXIV:
            queries.append(f"{anchor} {leaf_focus or heading} research paper benchmark")
        else:
            queries.append(f"{anchor} {leaf_focus or heading} technical documentation case study")

    h1 = _clean_heading(getattr(leaf, "h1", "")).lower()
    if "data resources" in h1 or "evaluation" in h1:
        queries.extend([
            f"{anchor} datasets benchmarks evaluation metrics",
            f"{anchor} benchmark suite dataset leaderboard",
            f"{anchor} evaluation protocol metrics comparison",
        ])
    elif "foundations" in h1 or "scope" in h1:
        queries.extend([
            f"{anchor} foundations definitions background overview",
            f"{anchor} taxonomy terminology conceptual framework",
        ])
    elif "challenges" in h1 or "future" in h1:
        queries.extend([
            f"{anchor} challenges limitations open problems",
            f"{anchor} future directions risks gaps",
        ])

    limit = 6 if target >= 20 else 4
    return _dedupe_paper_ids([re.sub(r"\s+", " ", q).strip()[:240] for q in queries if q.strip()])[:limit]


def _search_seed_raw(query: str, top_k: int) -> list[dict]:
    """Search web plus arXiv (when enabled and query contains Latin tokens)."""
    raw: list[dict] = []
    if SEED_USE_DEEPXIV and re.search(r"[A-Za-z]{2,}", query or ""):
        try:
            raw.extend(deepxiv_search_raw(query, num=top_k, source="arxiv"))
        except Exception as exc:
            print(f"[seer] DeepXiv seed search failed: {exc}")
    try:
        raw.extend(web_search_raw(query, top_k=top_k))
    except Exception as exc:
        print(f"[seer] Web seed search failed: {exc}")
    return raw


async def _prebrowse_leaf_web_papers(outline, db, run_dir: Path) -> None:
    """Concurrently pre-browse top unbrowsed web candidates per leaf before drafting.

    Web search records start with only search snippets, which do not satisfy
    strict claim-level citation evidence until browsed. Pre-browsing a bounded
    set of primary web pages per leaf eliminates Phase-3 evidence starvation
    and avoids round exhaustion from sequential one-by-one browsing.
    """
    per_leaf = max(
        0,
        int(os.getenv("SURVEY_AUTO_PREBROWSE_PER_LEAF", str(CONFIG.prebrowse_per_leaf)) or "0"),
    )
    if per_leaf <= 0:
        return
    if not SEED_USE_DEEPXIV:
        # Web-primary tasks rely exclusively on browsed web pages; boost per-leaf depth slightly.
        per_leaf = min(10, per_leaf + 2)
    concurrency = max(
        1,
        int(os.getenv("SURVEY_AUTO_PREBROWSE_CONCURRENCY", str(CONFIG.prebrowse_concurrency)) or "8"),
    )
    url_timeout = max(
        10,
        int(os.getenv("SURVEY_AUTO_PREBROWSE_URL_TIMEOUT", "45") or "45"),
    )

    quality_rank = {
        "official_or_academic": 0,
        "scholarly": 1,
        "web": 2,
        "secondary_or_community": 3,
    }
    selected_ids: list[str] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()

    for leaf in outline.leaves():
        leaf_cands = []
        for pid in _dedupe_paper_ids(list(leaf.paper_ids)):
            paper = db.get(pid)
            if paper is None or has_substantive_citation_evidence(paper):
                continue
            url = (paper.url or "").strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                continue
            leaf_cands.append((quality_rank.get(source_quality(paper), 2), pid, url))
        leaf_cands.sort(key=lambda item: item[0])
        picked_for_leaf = 0
        for _, pid, url in leaf_cands:
            if picked_for_leaf >= per_leaf:
                break
            norm_url = url.rstrip("/")
            if pid in seen_ids or norm_url in seen_urls:
                continue
            seen_ids.add(pid)
            seen_urls.add(norm_url)
            selected_ids.append(pid)
            picked_for_leaf += 1

    if not selected_ids:
        return

    t0 = perf_counter()
    print(
        f"[seer] Pre-browsing {len(selected_ids)} web sources "
        f"(per_leaf={per_leaf}, concurrency={concurrency})..."
    )
    sem = asyncio.Semaphore(concurrency)
    succeeded = 0

    async def _fetch_one(pid: str) -> None:
        nonlocal succeeded
        paper = db.get(pid)
        if paper is None or has_substantive_citation_evidence(paper):
            return
        url = (paper.url or "").strip()
        try:
            async with sem:
                raw_text = await asyncio.wait_for(
                    asyncio.to_thread(browse_url, url, ""),
                    timeout=url_timeout,
                )
        except Exception:
            return
        text = (raw_text or "").strip()
        if not text:
            return
        candidate_check = Paper(
            paper_id=paper.paper_id,
            title=paper.title,
            tldr=paper.tldr,
            abstract=paper.abstract,
            authors=paper.authors,
            year=paper.year,
            url=paper.url,
            arxiv_id=paper.arxiv_id,
            source=paper.source,
            full_text=text[:36000],
        )
        if has_substantive_citation_evidence(candidate_check):
            if db.update_full_text(pid, text[:36000]):
                succeeded += 1

    await asyncio.gather(*[_fetch_one(pid) for pid in selected_ids])
    if succeeded > 0:
        db.dump_jsonl(run_dir / "papers.jsonl")
    total_browsed = sum(1 for p in db.all() if has_substantive_citation_evidence(p))
    print(
        f"[seer] Pre-browse done: attempted={len(selected_ids)} "
        f"succeeded={succeeded} citable_in_db={total_browsed}/{len(db)} "
        f"({perf_counter() - t0:.1f}s)"
    )


async def _seed_missing_leaf_papers(question: str, outline, db, run_dir: Path) -> None:
    """Ensure each real outline leaf has enough local references for drafting."""
    leaf_refs = _iter_mutable_leaf_refs(outline)
    if not leaf_refs:
        return
    needs = [
        ref for ref in leaf_refs
        if len(_dedupe_paper_ids(ref[1]())) < _target_paper_count(ref[0])
        or len(db) < MIN_TOTAL_PAPERS
    ]
    if not needs:
        await _prebrowse_leaf_web_papers(outline, db, run_dir)
        return

    print(
        f"[seer] Reference seeding: leaves={len(leaf_refs)} "
        f"needs={len(needs)} db={len(db)} target_total={MIN_TOTAL_PAPERS} "
        f"section_min={MIN_SECTION_PAPERS} common_min={MIN_COMMON_SECTION_PAPERS} "
        f"top_k={SEED_SEARCH_TOP_K} deepxiv={'on' if SEED_USE_DEEPXIV else 'off'}"
    )
    semaphore = asyncio.Semaphore(max(1, SEED_SEARCH_CONCURRENCY))
    candidates_by_idx: dict[int, tuple[Any, int, list[str], list[str]]] = {}

    async def _fetch_candidates(idx: int, ref) -> None:
        leaf, get_ids, _set_ids = ref
        target = _target_paper_count(leaf)
        existing = _dedupe_paper_ids(list(get_ids()))
        candidate_ids = _dedupe_paper_ids([pid for pid in existing if db.get(pid) is not None])

        for query in _seed_queries(question, leaf, target):
            if len(candidate_ids) >= target and len(db) >= MIN_TOTAL_PAPERS:
                break
            try:
                async with semaphore:
                    raw = await asyncio.to_thread(
                        _search_seed_raw,
                        query,
                        max(SEED_SEARCH_TOP_K, target),
                    )
            except Exception as exc:
                print(f"[seer] Reference seed search failed for {leaf.path}: {exc}")
                raw = []
            added = db.bulk_add(dict_to_paper(item) for item in raw if item.get("title"))
            candidate_ids = _dedupe_paper_ids(candidate_ids + [paper.paper_id for paper in added])
            if len(candidate_ids) < target:
                candidate_ids = _dedupe_paper_ids(
                    candidate_ids + [paper.paper_id for paper in db.search(query, target * 3)]
                )

        if len(candidate_ids) < target:
            fallback_query = " ".join(
                part for part in (question, leaf.heading, leaf.brief) if str(part).strip()
            )
            candidate_ids = _dedupe_paper_ids(
                candidate_ids + [paper.paper_id for paper in db.search(fallback_query, target * 4)]
            )
        if len(candidate_ids) < target:
            candidate_ids = _dedupe_paper_ids(candidate_ids + [paper.paper_id for paper in db.all()])
        candidates_by_idx[idx] = (ref, target, existing, candidate_ids)

    await asyncio.gather(*[_fetch_candidates(i, ref) for i, ref in enumerate(needs)])

    # Assign papers deterministically in outline leaf order (no async race on
    # globally_assigned) so repeated --stage draft restarts preserve leaf pools.
    globally_assigned: set[str] = set()
    for ref in leaf_refs:
        for pid in _dedupe_paper_ids(list(ref[1]())):
            if db.get(pid) is not None:
                globally_assigned.add(pid)
    all_db_ids = [paper.paper_id for paper in db.all()]
    for i in range(len(needs)):
        ref, target, existing, candidate_ids = candidates_by_idx[i]
        leaf, _get_ids, set_ids = ref
        selected = _dedupe_paper_ids([pid for pid in existing if db.get(pid) is not None])
        for pid in candidate_ids:
            if len(selected) >= target:
                break
            if pid not in selected and pid not in globally_assigned:
                selected.append(pid)
        if len(selected) < target:
            for pid in candidate_ids + all_db_ids:
                if len(selected) >= target:
                    break
                if pid not in selected:
                    selected.append(pid)
        selected = selected[:target]
        set_ids(selected)
        globally_assigned.update(selected)

        if len(selected) < target:
            print(
                f"[seer] Warning: only {len(selected)}/{target} "
                f"papers available for {leaf.path}"
            )

    db.dump_jsonl(run_dir / "papers.jsonl")
    # Persist seeded leaf.paper_ids back to outline.json (and restructured outline
    # when present) so resumed runs reuse the exact seeded pools and match traces.
    _write_json(run_dir / "outline.json", outline.to_json())
    restructured_path = run_dir / "outline_restructured_agent.json"
    if restructured_path.exists():
        _write_json(restructured_path, outline.to_json())
    final_refs = _iter_mutable_leaf_refs(outline)
    unique_assigned = len(set(outline.all_paper_ids()))
    assigned_total = sum(len(_dedupe_paper_ids(ref[1]())) for ref in final_refs)
    print(
        f"[seer] Reference seeding done: db={len(db)} "
        f"unique_assigned={unique_assigned} assigned_total={assigned_total}"
    )
    if unique_assigned < MIN_TOTAL_PAPERS:
        print(
            f"[seer] Warning: unique assigned papers {unique_assigned} "
            f"< target_total {MIN_TOTAL_PAPERS}; upstream search returned too few unique records."
        )
    await _prebrowse_leaf_web_papers(outline, db, run_dir)


async def _draft_from_run_dir(
    args: argparse.Namespace,
    run_dir: Path,
) -> tuple[Phase3Result, object, dict, object]:
    with _stage_timer("draft"):
        _write_json(run_dir / "task_context_config.json", {
            "task_context_enabled": CONFIG.task_context_enabled,
            "deepseek_thinking": CONFIG.deepseek_thinking,
            "scope": "DraftLeafAgent tool results and submission evidence presentation",
            "shared_paper_db_preserved": True,
            "citation_validation_enabled": CONFIG.citation_validation_enabled,
            "citation_grounding_enabled": CONFIG.citation_grounding_enabled,
            "citation_quality_guard_enabled": CONFIG.citation_quality_guard_enabled,
        })
        outline, tree_payload = load_phase3_outline(run_dir)
        question = infer_topic(run_dir, tree_payload, args.topic)
        configure_task_token_usage(
            run_dir,
            task_id=run_dir.name,
            question=question,
            stage="draft",
        )
        await _apply_task_profile_and_routing(question, run_dir)
        db = load_seed_paper_db(run_dir, tree_payload, enable_dense=True)
        _write_json(run_dir / "outline.json", outline.to_json())

        # Fill sparse historical/restructured outlines before section agents run.
        # This makes the SURVEY_AUTO_* seeding knobs effective and gives every
        # leaf a bounded, citable local pool before the concurrent draft phase.
        await _seed_missing_leaf_papers(question, outline, db, run_dir)

        from seer.pipeline.helpers import load_phase1_context, load_phase2_context

        synthesis, insights = load_phase1_context(run_dir)
        checklist, primary_host = load_phase2_context(run_dir)

        result = await run_phase3(
            question=question,
            outline=outline,
            db=db,
            checklist=checklist,
            primary_host=primary_host,
            synthesis=synthesis,
            insights=insights,
            images_dir=run_dir / "mm-assets",
            run_dir=run_dir,
        )
        print(f"[seer] Wrote Phase 3 report: {result.report_path}")
        print(f"[seer] Wrote Phase 3 draft JSON: {result.draft_path}")
        return result, outline, tree_payload, db


async def _run_draft_stage(args: argparse.Namespace) -> Phase3Result:
    run_dir = resolve_outline_result_dir(args.outline_result)
    result, _outline, _tree_payload, _db = await _draft_from_run_dir(args, run_dir)
    return result



async def _run_restructure_agent_stage(args: argparse.Namespace) -> Path:
    with _stage_timer("restructure-agent"):
        run_dir = resolve_outline_result_dir(args.outline_result)
        configure_task_token_usage(
            run_dir,
            task_id=run_dir.name,
            question=args.topic.strip(),
            stage="restructure-agent",
        )
        input_path: Path | None = None
        if args.restructure_input.strip():
            input_path = Path(args.restructure_input).expanduser()
            if not input_path.is_absolute():
                input_path = (run_dir / input_path).resolve()
            if not input_path.exists():
                raise FileNotFoundError(f"--restructure-input not found: {input_path}")
        return await restructure_outline_with_agent(
            run_dir,
            input_path=input_path,
            max_rounds=args.max_rounds,
        )


async def _run_latex_stage(
    args: argparse.Namespace,
    *,
    run_dir: Path | None = None,
    report_path: Path | None = None,
    outline=None,
    tree_payload: dict | None = None,
    db=None,
) -> None:
    with _stage_timer("latex"):
        if report_path is None and args.report_path.strip():
            report_path = Path(args.report_path).expanduser().resolve()
            run_dir = run_dir or report_path.parent
        if run_dir is None:
            run_dir = resolve_outline_result_dir(args.outline_result)
        report_path = report_path or _report_from_run_dir(run_dir, args.report_path)

        if outline is None:
            common_outline_path = run_dir / "outline.with-common-sections.json"
            if common_outline_path.exists():
                from seer.schemas.outline import Outline
                outline = Outline.from_json(read_json_object(common_outline_path))
                loaded_tree_payload = read_json_object(run_dir / "outline_tree.json") if (run_dir / "outline_tree.json").exists() else {}
            else:
                outline, loaded_tree_payload = load_phase3_outline(run_dir)
            tree_payload = tree_payload or loaded_tree_payload
        tree_payload = tree_payload or {}
        if db is None:
            db = load_seed_paper_db(run_dir, tree_payload)
        topic = infer_topic(run_dir, tree_payload, args.topic)
        configure_task_token_usage(
            run_dir,
            task_id=run_dir.name,
            question=topic,
            stage="latex",
        )

        print(f"[seer] LaTeX source: {report_path}")
        result = await run_phase4(
            question=topic,
            report_path=report_path,
            run_dir=run_dir,
            outline=outline,
            db=db,
            polish_latex=(
                False if args.no_latex_polish else (True if args.latex_polish else None)
            ),
            latex_converter=args.latex_converter,
        )
        print(f"[seer] Wrote Phase 4 LaTeX: {result.tex_path}")
        print(f"[seer] Wrote Phase 4 BibTeX: {result.bib_path}")
        if result.compiled:
            print(f"[seer] Wrote Phase 4 PDF: {result.pdf_path}")
        else:
            print("[seer] Phase 4 PDF was not compiled; see latex-build.log")


async def _run_pipeline_stage(args: argparse.Namespace) -> None:
    with _stage_timer("pipeline"):
        run_dir = await _run_outline_stage(args)
        if getattr(args, "enable_global_restructure", False):
            try:
                with _stage_timer("restructure-agent"):
                    configure_task_token_usage(
                        run_dir,
                        task_id=run_dir.name,
                        question=args.topic.strip(),
                        stage="restructure-agent",
                    )
                    await restructure_outline_with_agent(
                        run_dir,
                        input_path=None,
                        max_rounds=args.max_rounds,
                    )
            except Exception as exc:
                print(
                    f"[seer][warn] restructure-agent failed ({exc}); "
                    "falling back to validated Phase 2 outline and continuing to Phase 3 drafting.",
                    flush=True,
                )
        draft_result, outline, tree_payload, db = await _draft_from_run_dir(args, run_dir)
        if draft_result.report_path is None:
            raise RuntimeError("Phase 3 did not produce a report path for Phase 4")
        if not getattr(args, "no_latex", False):
            await _run_latex_stage(
                args,
                run_dir=run_dir,
                report_path=draft_result.report_path,
                outline=outline,
                tree_payload=tree_payload,
                db=db,
            )


def apply_runtime_overrides(args: argparse.Namespace) -> None:
    thinking = getattr(args, "thinking", None)
    if thinking is not None:
        CONFIG.deepseek_thinking = {"default": "default", "on": "enabled", "off": "disabled"}[thinking]
        print(f"[seer] DeepSeek thinking: {CONFIG.deepseek_thinking}")
    task_context = getattr(args, "task_context", None)
    if task_context is not None:
        CONFIG.task_context_enabled = task_context == "on"
        print(f"[seer] Task context management: {task_context}")
    if getattr(args, "no_multimodal_render", False):
        CONFIG.mm_render_enabled = False
        print("[seer] Multimodal rendering disabled by CLI")
    if getattr(args, "no_common_sections", False):
        set_common_section_injection_override(False)
        print("[seer] Automatic common sections disabled by CLI")
    if getattr(args, "no_backtracking", False):
        object.__setattr__(OUTLINE_CONFIG, "strict_parent_review", False)
        print("[seer] Recursive parent backtracking adjudication disabled by CLI")


async def _main() -> None:
    args = build_arg_parser().parse_args()
    apply_runtime_overrides(args)
    if args.stage == "draft":
        await _run_draft_stage(args)
    elif args.stage == "restructure-agent":
        await _run_restructure_agent_stage(args)
    elif args.stage == "latex":
        await _run_latex_stage(args)
    elif args.stage == "pipeline":
        await _run_pipeline_stage(args)
    else:
        await _run_outline_stage(args)


def main() -> None:
    """Run the SEER command-line interface."""
    asyncio.run(_main())


if __name__ == "__main__":
    main()
