"""Offline end-to-end quality metrics for a finished SEER survey.

No LLM calls. Everything is computed from files that a SEER run directory
already contains (survey-*.md, outline.json, papers.jsonl, citation_audit.json,
abstract.md, draft-traces/), plus an optional reference survey markdown.

Usage:
    python -m seer.eval.survey_e2e --run-dir RUN_DIR [--report PATH]
        [--reference-md REF.md] [--out RUN_DIR/e2e_quality.json]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlsplit

SCHEMA_VERSION = "seer-e2e-quality-v1"

# Leaves shorter/longer than these word counts are flagged.
SHORT_LEAF_WORDS = 300
LONG_LEAF_WORDS = 2000
# A chapter counts as having an intro when this many words precede its first child.
CHAPTER_INTRO_MIN_WORDS = 40

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_CITE_RE = re.compile(r"\[(\d+(?:\s*(?:,|;|–|-|—)\s*\d+)*)\]")
_REF_LINE_RE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$")
_URL_RE = re.compile(r"https?://[^\s)>\]]+")
_ARXIV_RE = re.compile(r"(?:arxiv[:/ ]|abs/|pdf/)\s*(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*|[一-鿿]")
_NUM_RE = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*(%|percent|papers|studies|trials|sections|chapters|works|articles)?", re.I)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+(?=[A-Z一-鿿\[(])")
_QUANT_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:%|percent|kg|g\b|mg|fold|×|x\b)|\bp\s*[<=>]\s*0?\.\d+|\b(?:OR|RR|HR|CI|SMD|MD)\b\s*[=:]?\s*-?\d", re.I)

NON_CONTENT_TITLES = {
    "references", "reference", "bibliography", "abstract", "参考文献", "摘要",
}


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))


def norm_title(text: str) -> str:
    t = re.sub(r"^\s*(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.)\s+", "", text or "")
    t = t.replace("…", " ").replace("...", " ")
    t = re.sub(r"[^0-9a-z一-鿿]+", " ", t.lower())
    return " ".join(t.split())


def norm_url(url: str) -> str:
    url = (url or "").strip().rstrip(".,;")
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url.lower()
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    path = parts.path.rstrip("/")
    path = re.sub(r"\.pdf$", "", path)
    path = re.sub(r"v\d+$", "", path) if "arxiv.org" in host else path
    return f"{host}{path}".lower()


def ref_keys(text: str = "", url: str = "", title: str = "", arxiv_id: str = "") -> set[str]:
    """Matching keys for a bibliographic record (url / arxiv / doi / title)."""
    keys: set[str] = set()
    blob = " ".join([text or "", url or ""])
    for u in _URL_RE.findall(blob) + ([url] if url and not url.startswith("http") else []):
        nu = norm_url(u)
        if nu:
            keys.add("u:" + nu)
    for m in _ARXIV_RE.findall(blob):
        keys.add("a:" + m)
    if arxiv_id:
        keys.add("a:" + re.sub(r"v\d+$", "", str(arxiv_id).strip()))
    for m in _DOI_RE.findall(blob):
        keys.add("d:" + m.lower().rstrip(".,;)"))
    nt = norm_title(title)
    if len(nt) >= 25:
        keys.add("t:" + nt[:60])
    return keys


# ---------------------------------------------------------------------------
# Markdown structure
# ---------------------------------------------------------------------------

@dataclass
class Section:
    level: int
    title: str
    line: int
    own_text: str = ""          # text directly under this heading, before any child heading
    children: list["Section"] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def subtree_text(self) -> str:
        return "\n".join([self.own_text] + [c.subtree_text() for c in self.children])


def parse_sections(md: str) -> tuple[str, list[Section]]:
    """Returns (title, top-level content sections). '# ' is treated as the
    document title when it occurs once; chapters are then '## '."""
    lines = md.splitlines()
    headings: list[tuple[int, int, str]] = []
    in_code = False
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        m = _HEADING_RE.match(line)
        if m:
            headings.append((i, len(m.group(1)), m.group(2).strip()))
    doc_title = ""
    if headings and sum(1 for h in headings if h[1] == 1) == 1 and headings[0][1] == 1:
        doc_title = headings[0][2]
        headings = headings[1:]
    sections: list[Section] = []
    stack: list[Section] = []
    for idx, (line_no, level, title) in enumerate(headings):
        end = headings[idx + 1][0] if idx + 1 < len(headings) else len(lines)
        sec = Section(level=level, title=title, line=line_no + 1,
                      own_text="\n".join(lines[line_no + 1:end]).strip())
        while stack and stack[-1].level >= level:
            stack.pop()
        if stack:
            stack[-1].children.append(sec)
        else:
            sections.append(sec)
        stack.append(sec)
    return doc_title, sections


def _is_non_content(title: str) -> bool:
    return norm_title(title) in NON_CONTENT_TITLES


def iter_leaves(sections: Iterable[Section], path: tuple[str, ...] = ()) -> Iterable[tuple[tuple[str, ...], Section]]:
    for s in sections:
        if _is_non_content(s.title):
            continue
        p = path + (s.title,)
        if s.is_leaf:
            yield p, s
        else:
            yield from iter_leaves(s.children, p)


def split_references(md: str) -> tuple[str, dict[int, str]]:
    """Split body from the trailing References list."""
    lines = md.splitlines()
    ref_start = None
    for i in range(len(lines) - 1, -1, -1):
        m = _HEADING_RE.match(lines[i])
        if m and norm_title(m.group(2)) in {"references", "reference", "bibliography", "参考文献"}:
            ref_start = i
            break
    if ref_start is None:
        return md, {}
    body = "\n".join(lines[:ref_start])
    refs: dict[int, str] = {}
    cur: int | None = None
    for line in lines[ref_start + 1:]:
        m = _REF_LINE_RE.match(line)
        if m:
            cur = int(m.group(1))
            refs[cur] = m.group(2).strip()
        elif cur is not None and line.strip():
            refs[cur] += " " + line.strip()
    return body, refs


def expand_citation(group: str) -> list[int]:
    out: list[int] = []
    for part in re.split(r"\s*[,;]\s*", group):
        rng = re.split(r"\s*[–\-—]\s*", part)
        try:
            if len(rng) == 2:
                a, b = int(rng[0]), int(rng[1])
                if 0 < b - a <= 50:
                    out.extend(range(a, b + 1))
                    continue
            out.extend(int(x) for x in rng if x.strip())
        except ValueError:
            continue
    return out


def cited_numbers(text: str) -> list[int]:
    nums: list[int] = []
    for m in _CITE_RE.finditer(text or ""):
        nums.extend(expand_citation(m.group(1)))
    return nums


def _ref_title(ref_text: str) -> str:
    t = _URL_RE.sub("", ref_text)
    t = re.split(r"\s+—\s+|\.\s+(?:https?|\(|\d{4})", t)[0]
    return t.strip(" .")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def gini(values: list[float]) -> float:
    vals = sorted(v for v in values if v >= 0)
    n = len(vals)
    if n == 0 or sum(vals) == 0:
        return 0.0
    cum = sum((i + 1) * v for i, v in enumerate(vals))
    return round((2 * cum) / (n * sum(vals)) - (n + 1) / n, 4)


def length_balance(leaves: list[tuple[tuple[str, ...], Section]]) -> dict[str, Any]:
    words = [count_words(s.own_text) for _, s in leaves]
    if not words:
        return {"leaf_count": 0}
    mean = statistics.mean(words)
    return {
        "leaf_count": len(words),
        "total_leaf_words": sum(words),
        "mean": round(mean, 1),
        "median": statistics.median(words),
        "min": min(words),
        "max": max(words),
        "cv": round(statistics.pstdev(words) / mean, 4) if mean else 0.0,
        "gini": gini(words),
        "max_min_ratio": round(max(words) / max(min(words), 1), 2),
        "short_leaves": [" > ".join(p) for (p, s), w in zip(leaves, words) if w < SHORT_LEAF_WORDS],
        "long_leaves": [" > ".join(p) for (p, s), w in zip(leaves, words) if w > LONG_LEAF_WORDS],
        "per_leaf": [{"path": " > ".join(p), "words": w} for (p, _), w in zip(leaves, words)],
    }


def chapter_intros(sections: list[Section]) -> dict[str, Any]:
    rows = []
    for s in sections:
        if _is_non_content(s.title) or s.is_leaf:
            continue
        w = count_words(re.sub(r"!\[.*?\]\(.*?\)", "", s.own_text))
        rows.append({"chapter": s.title, "intro_words": w,
                     "has_intro": w >= CHAPTER_INTRO_MIN_WORDS,
                     "children": len(s.children)})
    n = len(rows)
    return {
        "container_chapters": n,
        "with_intro": sum(r["has_intro"] for r in rows),
        "intro_rate": round(sum(r["has_intro"] for r in rows) / n, 4) if n else None,
        "missing": [r["chapter"] for r in rows if not r["has_intro"]],
        "per_chapter": rows,
    }


def _sentences(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n\s*\n", text):
        p = para.strip()
        if not p or p.startswith(("#", "|", "```", "![", "<")) or p.startswith(("- ", "* ")) and len(p) < 40:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT_RE.split(p) if count_words(s) >= 6)
    return out


def citation_metrics(body: str, refs: dict[int, str], leaves) -> dict[str, Any]:
    nums = cited_numbers(body)
    cited = set(nums)
    listed = set(refs)
    sents = _sentences(body)
    cited_sents = [s for s in sents if _CITE_RE.search(s)]
    quant = [s for s in sents if _QUANT_RE.search(s)]
    quant_uncited = [s for s in quant if not _CITE_RE.search(s)]
    words = count_words(body)
    per_leaf_unique = [len(set(cited_numbers(s.own_text))) for _, s in leaves]
    return {
        "citation_mentions": len(nums),
        "unique_cited": len(cited),
        "references_listed": len(listed),
        "dangling_citations": sorted(cited - listed),      # cited but not in the list
        "unused_references": sorted(listed - cited),       # listed but never cited
        "citations_per_1k_words": round(1000 * len(nums) / words, 2) if words else 0.0,
        "sentences": len(sents),
        "sentence_citation_rate": round(len(cited_sents) / len(sents), 4) if sents else None,
        "quantitative_sentences": len(quant),
        "quantitative_uncited_rate": round(len(quant_uncited) / len(quant), 4) if quant else None,
        "quantitative_uncited_examples": [s[:220] for s in quant_uncited[:8]],
        "leaves_without_citations": sum(1 for n in per_leaf_unique if n == 0),
        "unique_cited_per_leaf_mean": round(statistics.mean(per_leaf_unique), 2) if per_leaf_unique else 0,
    }


def load_papers(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _paper_keys(p: dict[str, Any]) -> set[str]:
    pid = str(p.get("paper_id") or "")
    url = str(p.get("url") or "") or (pid[4:] if pid.startswith("url:") else "")
    arx = str(p.get("arxiv_id") or "") or (pid[6:] if pid.startswith("arxiv:") else "")
    return ref_keys(url=url, title=str(p.get("title") or ""), arxiv_id=arx)


def match_sets(a: dict[Any, set[str]], b: dict[Any, set[str]]) -> set[Any]:
    """Return keys of `a` that share any matching key with an item of `b`."""
    index: dict[str, list[Any]] = {}
    for k, ks in b.items():
        for x in ks:
            index.setdefault(x, []).append(k)
    title_keys_b = [x for ks in b.values() for x in ks if x.startswith("t:")]
    hit = set()
    for k, ks in a.items():
        if any(x in index for x in ks):
            hit.add(k)
            continue
        # truncated titles ("Sugar-sweetened beverages and ...") → prefix match
        for x in ks:
            if x.startswith("t:") and len(x) >= 32:
                if any(y.startswith(x[:32]) or x.startswith(y[:32]) for y in title_keys_b if len(y) >= 32):
                    hit.add(k)
                    break
    return hit


def pool_metrics(refs: dict[int, str], body: str, papers: list[dict], outline: dict | None) -> dict[str, Any]:
    cited = set(cited_numbers(body))
    ref_k = {n: ref_keys(text=t, title=_ref_title(t)) for n, t in refs.items() if n in cited}
    pool_k = {i: _paper_keys(p) for i, p in enumerate(papers)}
    in_pool = match_sets(ref_k, pool_k) if pool_k else set()
    out: dict[str, Any] = {
        "pool_size": len(papers),
        "cited_refs_in_pool": len(in_pool),
        "cited_refs_in_pool_rate": round(len(in_pool) / len(ref_k), 4) if ref_k else None,
        "pool_cited_rate": round(len(match_sets(pool_k, ref_k)) / len(pool_k), 4) if pool_k and ref_k else None,
    }
    if outline:
        assigned = set()
        for pid in _walk_paper_ids(outline):
            assigned.add(pid)
        a_keys = {}
        by_id = {str(p.get("paper_id")): p for p in papers}
        for pid in assigned:
            p = by_id.get(pid) or {"paper_id": pid}
            a_keys[pid] = _paper_keys(p)
        hit = match_sets(a_keys, ref_k)
        out["outline_assigned_papers"] = len(assigned)
        out["outline_assigned_cited_rate"] = round(len(hit) / len(assigned), 4) if assigned else None
    return out


def _walk_paper_ids(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "paper_ids" and isinstance(v, list):
                yield from (str(x) for x in v)
            else:
                yield from _walk_paper_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_paper_ids(v)


def outline_leaf_titles(outline: dict) -> list[str]:
    """Leaf titles of outline.json (h1_sections → h2_sections → deeper 'children')."""
    titles: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, dict):
            return
        kids = []
        for key in ("h2_sections", "h3_sections", "children", "subsections", "sections"):
            if isinstance(node.get(key), list):
                kids.extend(node[key])
        if kids:
            for k in kids:
                walk(k)
        else:
            t = next((node.get(k) for k in ("h3", "h2", "h1", "title", "name") if node.get(k)), "")
            if t:
                titles.append(str(t))

    for h1 in (outline or {}).get("h1_sections", []) or []:
        walk(h1)
    return titles


def coverage_metrics(outline: dict | None, leaves, run_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    md_titles = {norm_title(p[-1]) for p, _ in leaves}
    md_titles |= {norm_title(t) for p, _ in leaves for t in p}
    if outline:
        planned = outline_leaf_titles(outline)
        written = [t for t in planned if norm_title(t) in md_titles]
        out["outline_leaves"] = len(planned)
        out["outline_leaves_written"] = len(written)
        out["outline_leaf_coverage"] = round(len(written) / len(planned), 4) if planned else None
        out["outline_leaves_missing"] = [t for t in planned if norm_title(t) not in md_titles][:40]
    traces = run_dir / "draft-traces"
    if traces.is_dir():
        ok = err = 0
        for p in traces.glob("section-*.json"):
            try:
                kind = json.loads(p.read_text(encoding="utf-8")).get("kind")
            except Exception:
                kind = None
            ok += kind == "draft_leaf_agent_trace"
            err += kind == "write_leaf_trace"
        out["draft_traces_ok"] = ok
        out["draft_traces_error"] = err
    return out


def grounding_metrics(audit: Any) -> dict[str, Any]:
    """Aggregate verdicts written by the pipeline's own citation grounding judge."""
    counts = {"supported": 0, "partially_supported": 0, "unsupported": 0, "unknown": 0}

    def walk(o: Any) -> None:
        if isinstance(o, dict):
            v = o.get("verdict")
            if isinstance(v, str) and v.lower() in counts and ("claim" in o or "citation_number" in o or "paper_id" in o):
                counts[v.lower()] += 1
            for x in o.values():
                walk(x)
        elif isinstance(o, list):
            for x in o:
                walk(x)

    walk(audit)
    judged = counts["supported"] + counts["partially_supported"] + counts["unsupported"]
    total = judged + counts["unknown"]
    res: dict[str, Any] = {"verdicts": counts, "pairs_total": total}
    if judged:
        res["precision_strict"] = round(counts["supported"] / judged, 4)
        res["precision_lenient"] = round((counts["supported"] + 0.5 * counts["partially_supported"]) / judged, 4)
        res["unsupported_rate"] = round(counts["unsupported"] / judged, 4)
    if total:
        res["unknown_rate"] = round(counts["unknown"] / total, 4)
    if isinstance(audit, dict) and isinstance(audit.get("summary"), dict):
        res["pipeline_summary"] = audit["summary"]
    return res


def abstract_consistency(abstract: str, body: str) -> dict[str, Any]:
    """Numbers stated in the abstract that never appear in the body."""
    if not abstract.strip():
        return {"abstract_found": False}
    body_nums = {m.group(1).replace(",", "") for m in _NUM_RE.finditer(body)}
    rows = []
    for m in _NUM_RE.finditer(abstract):
        n = m.group(1).replace(",", "")
        if re.fullmatch(r"(19|20)\d\d", n) and not m.group(2):
            continue  # years
        rows.append({"value": m.group(0).strip(), "in_body": n in body_nums})
    bad = [r["value"] for r in rows if not r["in_body"]]
    return {"abstract_found": True, "abstract_numbers": len(rows),
            "abstract_numbers_not_in_body": bad,
            "consistent": not bad}


def reference_overlap(gen_refs: dict[int, str], gen_body: str, ref_md: str) -> dict[str, Any]:
    _, rrefs = split_references(ref_md)
    cited = set(cited_numbers(gen_body))
    gk = {n: ref_keys(text=t, title=_ref_title(t)) for n, t in gen_refs.items() if n in cited}
    rk = {n: ref_keys(text=t, title=_ref_title(t)) for n, t in rrefs.items()}
    if not rk:
        return {"reference_refs": 0}
    hit_r = match_sets(rk, gk)
    hit_g = match_sets(gk, rk)
    return {
        "reference_refs": len(rk),
        "generated_cited_refs": len(gk),
        "reference_recall": round(len(hit_r) / len(rk), 4),
        "generated_in_reference_rate": round(len(hit_g) / len(gk), 4) if gk else None,
    }


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------

def find_report(run_dir: Path) -> Path | None:
    meta = run_dir / "meta.json"
    if meta.exists():
        try:
            rp = str(json.loads(meta.read_text(encoding="utf-8")).get("report_path") or "")
            if rp:
                p = Path(rp)
                p = p if p.is_absolute() else run_dir / p
                if p.exists():
                    return p
        except Exception:
            pass
    cands = sorted(run_dir.glob("survey-*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    cands = [c for c in cands if "partial" not in c.name] or cands
    return cands[0] if cands else None


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def evaluate_survey(report: Path, run_dir: Path | None = None, reference_md: Path | None = None) -> dict[str, Any]:
    md = report.read_text(encoding="utf-8", errors="replace")
    body, refs = split_references(md)
    doc_title, sections = parse_sections(body)
    abstract_text = ""
    content_sections = []
    for s in sections:
        if norm_title(s.title) in {"abstract", "摘要"}:
            abstract_text = s.subtree_text()
        else:
            content_sections.append(s)
    leaves = list(iter_leaves(content_sections))
    content_body = "\n".join(s.subtree_text() for s in content_sections if not _is_non_content(s.title))

    run_dir = run_dir or report.parent
    outline = _read_json(run_dir / "outline.json")
    if not isinstance(outline, dict) or "h1_sections" not in outline:
        outline = None
    papers = load_papers(run_dir / "papers.jsonl")
    if not abstract_text and (run_dir / "abstract.md").exists():
        abstract_text = (run_dir / "abstract.md").read_text(encoding="utf-8", errors="replace")

    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "report": str(report),
        "title": doc_title,
        "total_words": count_words(content_body),
        "chapters": sum(1 for s in content_sections if not _is_non_content(s.title)),
        "length_balance": length_balance(leaves),
        "chapter_intros": chapter_intros(content_sections),
        "citations": citation_metrics(content_body, refs, leaves),
        "pool": pool_metrics(refs, content_body, papers, outline),
        "coverage": coverage_metrics(outline, leaves, run_dir),
        "abstract": abstract_consistency(abstract_text, content_body),
    }
    audit = _read_json(run_dir / "citation_audit.json")
    if audit is not None:
        result["grounding"] = grounding_metrics(audit)
    if reference_md and reference_md.exists():
        result["reference_overlap"] = reference_overlap(
            refs, content_body, reference_md.read_text(encoding="utf-8", errors="replace"))
    result["headline"] = headline(result)
    return result


def headline(r: dict[str, Any]) -> dict[str, Any]:
    """Flat row for tables / cross-topic aggregation."""
    lb, ci, ch = r["length_balance"], r["citations"], r["chapter_intros"]
    g, cov, ab = r.get("grounding", {}), r["coverage"], r["abstract"]
    ro, pool = r.get("reference_overlap", {}), r["pool"]
    return {
        "total_words": r["total_words"],
        "leaves": lb.get("leaf_count"),
        "leaf_words_cv": lb.get("cv"),
        "leaf_words_gini": lb.get("gini"),
        "short_leaves": len(lb.get("short_leaves", [])),
        "chapter_intro_rate": ch.get("intro_rate"),
        "unique_cited": ci["unique_cited"],
        "dangling_citations": len(ci["dangling_citations"]),
        "sentence_citation_rate": ci["sentence_citation_rate"],
        "quantitative_uncited_rate": ci["quantitative_uncited_rate"],
        "grounding_precision_strict": g.get("precision_strict"),
        "grounding_precision_lenient": g.get("precision_lenient"),
        "cited_refs_in_pool_rate": pool.get("cited_refs_in_pool_rate"),
        "outline_assigned_cited_rate": pool.get("outline_assigned_cited_rate"),
        "outline_leaf_coverage": cov.get("outline_leaf_coverage"),
        "reference_recall": ro.get("reference_recall"),
        "abstract_consistent": ab.get("consistent"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=False)
    ap.add_argument("--report", type=Path, default=None)
    ap.add_argument("--reference-md", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not a.run_dir and not a.report:
        ap.error("need --run-dir or --report")
    run_dir = a.run_dir or a.report.parent
    report = a.report or find_report(run_dir)
    if report is None:
        raise SystemExit(f"no survey-*.md under {run_dir}")
    res = evaluate_survey(report, run_dir, a.reference_md)
    out = a.out or (run_dir / "e2e_quality.json")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["headline"], ensure_ascii=False, indent=2))
    print(f"[e2e] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
