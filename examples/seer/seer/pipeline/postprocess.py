"""Phase-3 draft post-processing helpers.

  - global reference numbering (top-down, left-to-right across the outline);
  - global reference map construction for the assembled report;
  - polish / summarize / title+abstract LLM passes after leaf drafting;
  - citation hyperlinks and the end-of-report reference list.
"""

from __future__ import annotations
from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)

import json
import logging
import re
from datetime import datetime
from typing import Iterable

logger = logging.getLogger("survey_draft_postprocess")
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)

from seer.utils.llm import chat_completions_create, log_llm_response

from seer.core.config import CONFIG
from seer.schemas.outline import Outline, OutlineLeaf
from seer.retrieval.paper_db import Paper, PaperDB
from seer.prompts.draft_post import (
    build_polish_system_prompt,
    build_global_polish_system_prompt,
    build_title_abstract_system_prompt,
    build_title_system_prompt,
    get_global_polish_user_prompt,
    get_polish_user_prompt,
    get_summarize_leaf_system_prompt,
    get_summarize_leaf_user_prompt,
    get_title_abstract_user_prompt,
    get_title_user_prompt,
)
from seer.prompts.language import resolve_output_language


# ---------------------------------------------------------------------------
# Markdown post-processing helpers (previously in writeragent.py).
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Defensive sanitation for leaked ReAct/tool-call artifacts.
# ---------------------------------------------------------------------------

_DSML_BODY_PARAM_RE = re.compile(
    r"<[^>\n]*DSML[^>\n]*parameter\s+name=[\"']body[\"'][^>]*>(.*?)</[^>\n]*DSML[^>\n]*parameter>",
    flags=re.S | re.I,
)
_DSML_NON_BODY_PARAM_RE = re.compile(
    r"<[^>\n]*DSML[^>\n]*parameter\s+name=[\"'](?!body[\"'])[^\"']+[\"'][^>]*>.*?</[^>\n]*DSML[^>\n]*parameter>\s*",
    flags=re.S | re.I,
)
_DSML_TAG_LINE_RE = re.compile(
    r"^\s*</?[^>\n]*DSML[^>\n]*(?:tool_calls?|invoke|parameter)[^>\n]*>\s*$",
    flags=re.I,
)
_XML_TOOL_BLOCK_RE = re.compile(r"<tool_calls?>.*?</tool_calls?>", flags=re.S | re.I)
_META_LINE_RE = re.compile(
    r"^\s*(?:"
    r"Now I have\b.*|"
    r"I now have\b.*|"
    r"Good,?\s+I have\b.*(?:evidence|papers).*|"
    r"Let me\b.*(?:draft|section|submit|write).*$|"
    r".*tool calls? are disabled.*$|"
    r".*This recovery request requires plain Markdown body text only.*$"
    r")\s*$",
    flags=re.I,
)
_INLINE_META_CITATION_RE = re.compile(
    r"`?\[[^\]\n]*(?:not\s+sure|but\s+not\s+in\s+list|re-?use\s+citation|actually)[^\]\n]*\]`?\s*(?:[—–-]\s*)?",
    flags=re.I,
)
_META_SENTENCE_RE = re.compile(
    r"(?:^|(?<=[.!?])\s+)(?:Actually|Use|Re-use|Reuse)\b[^.?!\n]*(?:not\s+sure|citation|paper_ids|candidate list|arxiv:)[^.?!\n]*[.?!]?",
    flags=re.I,
)
_BACKTICKED_CITATION_RE = re.compile(r"`(\[\[\d+\]\]\([^)]+\))`")


_MM_FAILED_PLACEHOLDER_LINE_RE = re.compile(
    r"^\s*[_*]\([A-Za-z0-9_\- ]+ placeholder\s*[—–-]\s*[^\n]+\)[_*]\s*$",
    flags=re.I,
)
_CODE_SPAN_OR_LINK_SPLIT_RE = re.compile(
    r"(```[\s\S]*?```|`[^`\n]+`|\[\[?\d+\]?\]\([^)]+\)|https?://\S+)"
)
_XREF_GROUP_RE = re.compile(
    r"(?P<prefix>(?:§§?|Sections?|Secs?\.?)\s*)"
    r"(?P<body_nums>\d+(?:\.\d+)+(?:\s*(?:[–—-]|to|and|,|&)\s*\d+(?:\.\d+)*)*)",
    flags=re.I,
)
_ZH_XREF_GROUP_RE = re.compile(
    r"(?P<prefix>第\s*)"
    r"(?P<body_nums>\d+(?:\.\d+)+(?:\s*(?:[–—-]|至|和|、|,)\s*\d+(?:\.\d+)*)*)"
    r"(?P<suffix>\s*节)",
)
_HEADING_NUM_EXTRACT_RE = re.compile(r"^#{2,4}\s+(\d+(?:\.\d+)*)\b", flags=re.M)
_POST_HEADING_STRIP_RE = re.compile(r"^\s*\d+(?:\.\d+)*\s*[.)]?\s*")


def build_valid_section_numbers(outline: Outline) -> set[str]:
    """Return all final section numbers emitted by ``_assemble`` for ``outline``."""
    valid: set[str] = set()
    for h1_idx, h1 in enumerate(outline.h1_sections, 1):
        valid.add(str(h1_idx))
        for h2_idx, h2 in enumerate(h1.h2_sections, 1):
            is_mirror = (
                len(h1.h2_sections) == 1
                and not h2.h3_sections
                and _POST_HEADING_STRIP_RE.sub("", h2.h2 or "").strip().lower()
                == _POST_HEADING_STRIP_RE.sub("", h1.h1 or "").strip().lower()
            )
            if not is_mirror:
                valid.add(f"{h1_idx}.{h2_idx}")
            for h3_idx, _h3 in enumerate(h2.h3_sections, 1):
                valid.add(f"{h1_idx}.{h2_idx}.{h3_idx}")
    return valid


def _shift_section_num_token(
    token: str,
    *,
    last_h1: int | None,
    valid_sections: set[str],
    h1_shift_map: dict[int, int] | None,
    prefix_shift: int,
    only_if_invalid: bool,
) -> tuple[str, int | None, bool]:
    """Shift a single section number like ``1.2`` or ``1.2.3`` (or range tail ``3``)."""
    parts = token.split(".")
    if len(parts) == 1:
        # Shorthand tail in ranges like ``§1.2–3`` (means ``1.3`` -> keep tail ``3``).
        return token, last_h1, False
    try:
        old_h1 = int(parts[0])
    except ValueError:
        return token, last_h1, False
    if only_if_invalid and token in valid_sections:
        return token, old_h1, False
    new_h1: int | None = None
    if h1_shift_map and old_h1 in h1_shift_map:
        new_h1 = h1_shift_map[old_h1]
    elif prefix_shift:
        new_h1 = old_h1 + prefix_shift
    if new_h1 is None or new_h1 == old_h1:
        return token, old_h1, False
    candidate = ".".join([str(new_h1), *parts[1:]])
    if valid_sections and candidate not in valid_sections:
        return token, old_h1, False
    return candidate, old_h1, True


def remap_section_cross_references(
    text: str,
    *,
    valid_sections: set[str],
    h1_shift_map: dict[int, int] | None = None,
    prefix_shift: int = 0,
    only_if_invalid: bool = True,
) -> tuple[str, int]:
    """Deterministically remap shifted multi-level ``§X.Y`` / ``Section X.Y`` cross-references.

    Protects fenced code blocks, inline code, URLs, and citation hyperlinks.
    When ``only_if_invalid=True`` (default), only remaps cross-references whose
    number does not exist in ``valid_sections`` and whose shifted target does.
    """
    if not text or (not h1_shift_map and not prefix_shift):
        return text, 0

    remapped_count = 0

    def _rewrite_body(body_nums: str) -> str:
        nonlocal remapped_count
        tokens = re.split(r"(\d+(?:\.\d+)*)", body_nums)
        last_h1: int | None = None
        out: list[str] = []
        for idx, tok in enumerate(tokens):
            if idx % 2 == 1:
                new_tok, last_h1, changed = _shift_section_num_token(
                    tok,
                    last_h1=last_h1,
                    valid_sections=valid_sections,
                    h1_shift_map=h1_shift_map,
                    prefix_shift=prefix_shift,
                    only_if_invalid=only_if_invalid,
                )
                if changed:
                    remapped_count += 1
                out.append(new_tok)
            else:
                out.append(tok)
        return "".join(out)

    def _sub_en(m: re.Match) -> str:
        return m.group("prefix") + _rewrite_body(m.group("body_nums"))

    def _sub_zh(m: re.Match) -> str:
        return m.group("prefix") + _rewrite_body(m.group("body_nums")) + m.group("suffix")

    segments = _CODE_SPAN_OR_LINK_SPLIT_RE.split(text)
    for i in range(0, len(segments), 2):
        seg = segments[i]
        if not seg:
            continue
        seg = _XREF_GROUP_RE.sub(_sub_en, seg)
        seg = _ZH_XREF_GROUP_RE.sub(_sub_zh, seg)
        segments[i] = seg
    return "".join(segments), remapped_count


def find_broken_section_cross_references(
    body: str,
    *,
    valid_sections: set[str] | None = None,
) -> list[str]:
    """Return sorted unique multi-level cross-reference numbers missing from document headings."""
    if not body:
        return []
    valid = (
        set(valid_sections)
        if valid_sections is not None
        else set(_HEADING_NUM_EXTRACT_RE.findall(body))
    )
    if not valid:
        return []
    broken: set[str] = set()
    segments = _CODE_SPAN_OR_LINK_SPLIT_RE.split(body)
    for i in range(0, len(segments), 2):
        seg = segments[i]
        for pattern in (_XREF_GROUP_RE, _ZH_XREF_GROUP_RE):
            for m in pattern.finditer(seg):
                for num in re.findall(r"\d+(?:\.\d+)+", m.group("body_nums")):
                    if num not in valid:
                        broken.add(num)
    return sorted(broken)


def sanitize_survey_markdown(text: str) -> str:
    """Remove leaked ReAct/tool-call protocol text from report markdown.

    The section writer can occasionally return a textual rendering of its tool
    call instead of an actual tool call.  In that failure mode the useful prose is
    often inside a DSML ``parameter name=\"body\"`` wrapper.  This sanitizer keeps
    that body, drops protocol-only parameters such as ``selected_paper_ids``, and
    removes obvious agent meta-comments and failed visual placeholders.  It is
    intentionally deterministic and is applied both before polish prompts and
    before saving the final report.
    """
    s = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not s.strip():
        return ""

    # Unwrap body payloads first so we preserve the actual prose inside leaked
    # submit_section_draft calls.
    prev = None
    while prev != s:
        prev = s
        s = _DSML_BODY_PARAM_RE.sub(lambda m: "\n" + m.group(1).strip() + "\n", s)

    # Remove non-body tool-call payloads and remaining wrapper tags.
    s = _DSML_NON_BODY_PARAM_RE.sub("\n", s)
    s = _XML_TOOL_BLOCK_RE.sub("\n", s)
    lines = []
    for line in s.split("\n"):
        if _DSML_TAG_LINE_RE.match(line):
            continue
        if re.match(r"^\s*</?[^>\n]*(?:tool_call|submit_section_draft|finalize_section|self_critique|invoke|parameter)[^>\n]*>\s*$", line, flags=re.I):
            continue
        if _META_LINE_RE.match(line):
            continue
        if _MM_FAILED_PLACEHOLDER_LINE_RE.match(line):
            continue
        lines.append(line)
    s = "\n".join(lines)

    # Clean inline citation-planning chatter that sometimes leaks into prose.
    s = _INLINE_META_CITATION_RE.sub("", s)
    s = _META_SENTENCE_RE.sub("", s)
    s = _BACKTICKED_CITATION_RE.sub(r"\1", s)
    s = re.sub(r"`(\[arxiv:[^`\]]+\])`", r"\1", s, flags=re.I)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip() + ("\n" if s.strip() else "")


def find_survey_artifacts(text: str) -> list[str]:
    """Return human-readable warnings for residual report artifacts."""
    checks = {
        "DSML/tool-call markup": r"DSML|<tool_calls?>|</tool_calls?>|submit_section_draft|selected_paper_ids|finalize_section",
        "agent meta narration": r"\b(?:Now I have|I now have|Let me submit|Let me write|tool calls? are disabled)\b",
        "citation-planning chatter": r"\b(?:not sure|but not in list|re-?use citation|Actually\s+`?\[?arxiv:)\b",
        "failed figure placeholder": r"[_*]\([A-Za-z0-9_\- ]+ placeholder\s*[—–-]\s*[^\n]+\)[_*]",
    }
    warnings: list[str] = []
    for label, pattern in checks.items():
        count = len(re.findall(pattern, text or "", flags=re.I))
        if count:
            warnings.append(f"residual {label}: {count} occurrence(s)")
    broken_xrefs = find_broken_section_cross_references(text or "")
    if broken_xrefs:
        preview = ", ".join(broken_xrefs[:10])
        suffix = f" ... (+{len(broken_xrefs) - 10})" if len(broken_xrefs) > 10 else ""
        warnings.append(f"broken section cross-references: {preview}{suffix}")
    return warnings


def find_future_arxiv_ids(text: str, *, today: datetime | None = None) -> list[str]:
    """Find arXiv identifiers whose YYMM prefix is after the current month."""
    today = today or datetime.utcnow()
    out: list[str] = []
    seen: set[str] = set()
    for aid in re.findall(r"\b(?:arxiv:|arxiv\.org/(?:abs|html|pdf)/)(\d{4}\.\d{4,5})(?:v\d+)?", text or "", flags=re.I):
        yy = int(aid[:2])
        mm = int(aid[2:4])
        if not 1 <= mm <= 12:
            continue
        year = 2000 + yy if yy < 90 else 1900 + yy
        if (year, mm) > (today.year, today.month) and aid not in seen:
            seen.add(aid)
            out.append(aid)
    return out



def _build_ref_map(papers_lookup: dict[str, dict]) -> dict[str, dict]:
    """Assign global reference numbers to all papers in insertion order.

    Returns {paper_id: {"num": int, "link": str}} where link is the URL used
    for in-text hyperlinks.
    """
    ref_map: dict[str, dict] = {}
    for i, (pid, paper) in enumerate(papers_lookup.items(), 1):
        arxiv_id = (paper.get("arxiv_id") or "").strip()
        url = (paper.get("url") or "").strip()
        if arxiv_id:
            link = f"https://arxiv.org/pdf/{arxiv_id}"
        elif url:
            link = url
        else:
            link = ""
        ref_map[pid] = {"num": i, "link": link}
    return ref_map


def _fix_unclosed_backticks(text: str) -> str:
    """Close any unclosed inline backtick spans in a markdown text."""
    parts = re.split(r"(```[\s\S]*?```)", text)
    outside_bt_count = sum(
        part.count("`")
        for i, part in enumerate(parts)
        if i % 2 == 0
    )
    if outside_bt_count % 2 != 0:
        text = text + "`"
    return text


def _strip_duplicate_heading(content: str, leaf: OutlineLeaf) -> tuple[str, bool]:
    """Remove a leading markdown heading that duplicates the section title.

    Returns (cleaned_content, was_stripped).
    """
    lines = content.split("\n")
    first_idx: int | None = None
    for i, line in enumerate(lines):
        if line.strip():
            first_idx = i
            break
    if first_idx is None:
        return content, False

    first_line = lines[first_idx].strip()
    heading_text = re.sub(r"^#+\s*", "", first_line).strip()

    for title in (leaf.heading, leaf.h2, leaf.h1):
        if not title:
            continue
        if heading_text.lower() == title.lower():
            remaining = "\n".join(lines[first_idx + 1:]).lstrip("\n")
            return remaining, True

    return content, False


def _add_hyperlinks(text: str, num_to_link: dict[int, str]) -> str:
    """Convert citation blocks like [N], [N, M] and [N-M] into links."""
    def _expand(token: str) -> list[int]:
        s = token.strip().replace("\u2013", "-").replace("\u2014", "-")
        if s.isdigit():
            return [int(s)]
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s)
        if not m:
            return []
        start, end = int(m.group(1)), int(m.group(2))
        if end < start or end - start > 1000:
            return []
        return list(range(start, end + 1))

    def _link(num: int) -> str:
        link = num_to_link.get(num, "")
        return f"[[{num}]]({link})" if link else f"[{num}]"

    def _replace(m: re.Match) -> str:
        inner = m.group(1)
        nums: list[int] = []
        for part in inner.split(","):
            nums.extend(_expand(part))
        if not nums:
            return m.group(0)
        return ", ".join(_link(num) for num in nums)

    return re.sub(r"(?<!\[)\[([0-9,\s\u2013\u2014-]+)\](?!\]\()", _replace, text)


def _build_reference_list(
    ref_map: dict[str, dict],
    papers_lookup: dict[str, dict],
    *,
    output_language: str = "en",
    language_source_text: str = "",
) -> str:
    """Build the global reference list for the end of the report."""
    resolved_language = resolve_output_language(
        output_language,
        language_source_text,
    )
    reference_title = "参考文献" if resolved_language == "zh" else "References"
    header = ["---", f"## {reference_title}", ""]
    ref_entries = []
    sorted_items = sorted(ref_map.items(), key=lambda x: x[1]["num"])
    for pid, info in sorted_items:
        paper = papers_lookup.get(pid, {})
        num = info["num"]
        title = (paper.get("title") or pid or "N/A").strip()
        authors = (paper.get("authors") or "").strip()
        year = str(paper.get("year") or "").strip()
        arxiv_id = (paper.get("arxiv_id") or "").strip()
        url = (paper.get("url") or "").strip()

        lines = [f"[{num}] {title}"]
        if authors and authors.lower() not in ("n/a", ""):
            lines.append(f"   — {authors}")
        if year and year.lower() not in ("n/a", ""):
            lines.append(f"   ({year})")
        if arxiv_id:
            lines.append(f"   arXiv:{arxiv_id}")
        elif url:
            lines.append(f"   {url}" + "\n")
        ref_entries.append("\n".join(lines))
    return "\n".join(header) + "\n\n".join(ref_entries)


# ---------------------------------------------------------------------------
# Adapters: Paper → flat dict expected by writeragent helpers
# ---------------------------------------------------------------------------

def papers_to_flat_lookup(papers: Iterable[Paper]) -> dict[str, dict]:
    """``_build_ref_map`` expects {paper_id: flat_dict}.

    The ``source`` field (``arxiv``/``biorxiv``/``medrxiv``/``web``) is
    propagated so phase4's bib generator can dispatch entry shapes.
    """
    out: dict[str, dict] = {}
    for p in papers:
        out[p.paper_id] = {
            "arxiv_id": p.arxiv_id,
            "url": p.url,
            "title": p.title,
            "authors": p.authors,
            "year": p.year,
            "abstract": p.abstract,
            "tldr": p.tldr,
            "browse_content": p.full_text,
            "source": p.source,
        }
    return out


def build_global_ref_map(outline: Outline, db: PaperDB) -> tuple[dict, dict, dict]:
    """Top-down, left-to-right ref numbering across the outline."""
    ordered: list[Paper] = []
    seen: set[str] = set()
    for leaf in outline.leaves():
        for pid in leaf.paper_ids:
            if pid in seen:
                continue
            paper = db.get(pid)
            if paper is None:
                continue
            seen.add(pid)
            ordered.append(paper)
    papers_lookup = papers_to_flat_lookup(ordered)
    ref_map = _build_ref_map(papers_lookup)
    num_to_link = {info["num"]: info["link"] for info in ref_map.values() if info["link"]}
    return ref_map, num_to_link, papers_lookup


def _split_primary_secondary(
    leaf: OutlineLeaf,
    primary_host: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Split a leaf's papers into full-detail and cross-reference lists."""
    cap = CONFIG.section_papers_full_detail
    if not primary_host:
        return leaf.paper_ids[:cap], leaf.paper_ids[cap:]

    primaries: list[str] = []
    secondaries: list[str] = []
    for pid in leaf.paper_ids:
        if primary_host.get(pid) == leaf.path:
            primaries.append(pid)
        else:
            secondaries.append(pid)

    if len(primaries) > cap:
        secondaries = primaries[cap:] + secondaries
        primaries = primaries[:cap]
    elif not primaries:
        # Keep the polish prompt grounded even if ownership data is stale.
        primaries = secondaries[:cap]
        secondaries = secondaries[cap:]
    return primaries, secondaries


# ---------------------------------------------------------------------------
# Phase 3 sequential polish: per-leaf revise + per-leaf summarize
# ---------------------------------------------------------------------------

async def polish_leaf(
    client,
    model: str,
    question: str,
    leaf: OutlineLeaf,
    draft: str,
    prior_digest: str,
    primary_host: dict[str, str],
    ref_map: dict,
    papers_lookup: dict,
    outline_map: str = "",
) -> str:
    """Rewrite ``draft`` so it composes cleanly with ``prior_digest``.

    Drops content already covered upstream, swaps it for short cross-references,
    and sharpens this leaf's unique angle. Inline ``[N]`` citations and
    ``<mm_content>`` placeholders are preserved.
    """
    full_detail_ids, secondary_ids = _split_primary_secondary(leaf, primary_host)
    primary_lines = []
    for pid in full_detail_ids:
        if pid not in ref_map or pid not in papers_lookup:
            continue
        num = ref_map[pid]["num"]
        title = (papers_lookup[pid].get("title") or pid)[:140]
        primary_lines.append(f"- [{num}] {title}")
    primary_block = "\n".join(primary_lines)
    secondary_lines = []
    for pid in secondary_ids:
        if pid not in ref_map or pid not in papers_lookup:
            continue
        num = ref_map[pid]["num"]
        title = (papers_lookup[pid].get("title") or pid)[:140]
        host = primary_host.get(pid, "")
        host_hint = f" → primary in: {host}" if host else ""
        secondary_lines.append(f"- [{num}] {title}{host_hint}")
    secondary_block = "\n".join(secondary_lines)

    draft = sanitize_survey_markdown(draft) or draft
    user = get_polish_user_prompt(
        question=question,
        leaf_path=leaf.path,
        leaf_brief=leaf.brief,
        prior_digest=prior_digest,
        primary_block=primary_block,
        secondary_block=secondary_block,
        draft=draft,
        outline_map=outline_map,
    )
    resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {"role": "system", "content": build_polish_system_prompt(question)},
            {"role": "user", "content": user},
        ],
        temperature=CONFIG.polish_temperature,
        max_tokens=CONFIG.polish_max_tokens,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    log_llm_response("polish_leaf", resp, text_preview=200)
    choice = resp.choices[0]
    finish_reason = getattr(choice, "finish_reason", None)
    raw = (choice.message.content or "").strip()
    if not raw or finish_reason == "length":
        if finish_reason == "length":
            logger.warning(
                f"[Phase3] polish truncated (finish=length) for {leaf.path}; keeping verified draft"
            )
        return draft
    raw = _fix_unclosed_backticks(raw)
    pseudo = leaf
    cleaned, _ = _strip_duplicate_heading(raw, pseudo)
    cleaned = sanitize_survey_markdown(cleaned) or cleaned
    # Safety guards: reject catastrophic shrinkage or fabricated/wiped citations
    if len(draft) > 1200 and len(cleaned) < int(len(draft) * 0.45):
        logger.warning(
            f"[Phase3] polish shrank {leaf.path} ({len(draft)} -> {len(cleaned)} chars); keeping draft"
        )
        return draft
    old_nums = {int(n) for n in re.findall(r"\[(\d+)\]", draft)}
    new_nums = {int(n) for n in re.findall(r"\[(\d+)\]", cleaned)}
    valid_global_nums = {int(info["num"]) for info in ref_map.values() if info.get("num")}
    if old_nums and not new_nums:
        logger.warning(f"[Phase3] polish dropped all citations for {leaf.path}; keeping draft")
        return draft
    if valid_global_nums and not new_nums.issubset(old_nums | valid_global_nums):
        logger.warning(f"[Phase3] polish introduced out-of-range citations for {leaf.path}; keeping draft")
        return draft
    return cleaned


async def summarize_leaf(
    client,
    model: str,
    leaf: OutlineLeaf,
    body: str,
    max_words: int,
) -> str:
    """Compress a polished leaf into a dense bullet digest used as redundancy
    context by downstream polish calls."""
    if not body.strip():
        return ""
    user = get_summarize_leaf_user_prompt(
        leaf_path=leaf.path,
        leaf_brief=leaf.brief,
        body=body,
        max_words=max_words,
    )
    try:
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system",
                 "content": get_summarize_leaf_system_prompt(max_words)},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=CONFIG.polish_summary_max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response("summarize_leaf", resp, text_preview=160)
    except Exception:
        # On failure, fall back to a coarse extract — first ~max_words words.
        words = body.split()
        return " ".join(words[:max_words])
    return (resp.choices[0].message.content or "").strip()


_GLOBAL_SECTION_RE = re.compile(
    r"(?ms)^\[\[\[SECTION:(\d+)\]\]\]\n(.*?)"
    r"^\[\[\[END SECTION:\1\]\]\]\s*$"
)
_PLAIN_CITATION_RE = re.compile(r"(?<!\[)\[(\d+(?:\s*,\s*\d+)*)\](?!\])")


def _global_polish_chunks(
    sections: list[tuple[str, str]],
    max_chars: int,
) -> list[list[tuple[int, str, str]]]:
    chunks: list[list[tuple[int, str, str]]] = []
    current: list[tuple[int, str, str]] = []
    current_chars = 0
    for index, (path, body) in enumerate(sections):
        marker_size = len(path) + len(body) + 64
        if current and current_chars + marker_size > max_chars:
            chunks.append(current)
            current = []
            current_chars = 0
        current.append((index, path, body))
        current_chars += marker_size
    if current:
        chunks.append(current)
    return chunks


def _render_global_polish_chunk(
    chunk: list[tuple[int, str, str]],
) -> str:
    parts: list[str] = []
    for index, _path, body in chunk:
        parts.append(
            f"[[[SECTION:{index}]]]\n{body.strip()}\n"
            f"[[[END SECTION:{index}]]]"
        )
    return "\n\n".join(parts)


def _parse_global_polish_chunk(
    raw: str,
    original: list[tuple[int, str, str]],
) -> dict[int, str] | None:
    matches = list(_GLOBAL_SECTION_RE.finditer((raw or "").strip()))
    expected = {index for index, _path, _body in original}
    received = {int(match.group(1)) for match in matches}
    if received != expected or len(matches) != len(expected):
        return None
    original_by_index = {index: body for index, _path, body in original}
    parsed: dict[int, str] = {}
    for match in matches:
        index = int(match.group(1))
        body = sanitize_survey_markdown(match.group(2).strip())
        if not body:
            return None
        old_numbers = {
            int(number)
            for number in re.findall(r"\[(\d+)\]", original_by_index[index])
        }
        new_numbers = {
            int(number)
            for number in re.findall(r"\[(\d+)\]", body)
        }
        # A document editor may remove a redundant duplicate citation, but it
        # must never introduce a source or erase the only citation of a body.
        if not new_numbers.issubset(old_numbers):
            return None
        if old_numbers and not new_numbers:
            return None
        if len(body) > max(256, int(len(original_by_index[index]) * 1.15)):
            return None
        parsed[index] = body
    return parsed


async def global_polish_sections(
    client,
    model: str,
    *,
    question: str,
    sections: list[tuple[str, str]],
) -> dict[str, str]:
    """Polish adjacent leaves with immutable boundaries and safe fallback.

    Chunks are document-ordered and independently bounded so a long report
    does not require a single context window. Any malformed or unsafe response
    leaves that complete chunk unchanged.
    """
    if not sections or not getattr(CONFIG, "global_polish_enabled", True):
        return {path: body for path, body in sections}
    max_chars = max(
        4000,
        int(getattr(CONFIG, "global_polish_chunk_chars", 60000)),
    )
    section_map = "\n".join(
        f"{index}: {path}" for index, (path, _body) in enumerate(sections)
    )
    result = {path: body for path, body in sections}
    for chunk in _global_polish_chunks(sections, max_chars):
        user = get_global_polish_user_prompt(
            question=question,
            section_map=section_map,
            chunk=_render_global_polish_chunk(chunk),
        )
        try:
            response = await chat_completions_create(
                client,
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": build_global_polish_system_prompt(question),
                    },
                    {"role": "user", "content": user},
                ],
                temperature=float(
                    getattr(CONFIG, "global_polish_temperature", 0.25)
                ),
                max_tokens=int(
                    getattr(CONFIG, "global_polish_max_tokens", 81920)
                ),
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            log_llm_response("global_polish_sections", response, text_preview=220)
            raw = (response.choices[0].message.content or "").strip()
            parsed = _parse_global_polish_chunk(raw, chunk)
        except Exception as exc:
            logger.warning("[Phase3] global polish chunk failed: %s", exc)
            parsed = None
        if parsed is None:
            logger.warning(
                "[Phase3] global polish rejected a chunk; original sections kept"
            )
            continue
        for index, path, _body in chunk:
            result[path] = parsed[index]
    return result


# ---------------------------------------------------------------------------
# Phase 3 title + abstract generation
# ---------------------------------------------------------------------------

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _safe_extract_json_obj(raw: str) -> dict:
    text = (raw or "").strip()
    if not text:
        return {}
    text = _JSON_FENCE_RE.sub("", text).strip()
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start:end + 1])
    for cand in candidates:
        for variant in (cand, re.sub(r",\s*([}\]])", r"\1", cand)):
            try:
                obj = json.loads(variant, strict=False)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
    # Lenient field recovery for malformed {"title": "...", "abstract": "..."} JSON
    recovered: dict[str, str] = {}
    m_title = re.search(r'"title"\s*:\s*"((?:[^"\\]|\\.)*)"', text, flags=re.S)
    if m_title:
        recovered["title"] = m_title.group(1).replace('\\"', '"').replace("\\n", " ").strip()
    m_abs = re.search(r'"abstract"\s*:\s*"([\s\S]*?)"\s*(?:,\s*"[a-zA-Z_]+"\s*:|,?\s*\}\s*$)', text)
    if m_abs:
        val = m_abs.group(1).replace('\\"', '"').replace("\\n", "\n").strip()
        if val:
            recovered["abstract"] = val
    return recovered


_TITLE_PREFIX_STRIPS = (
    "please ", "kindly ", "could you ",
    "write me ", "write a ", "wirte a ", "write ", "wirte ",
    "give me ", "produce ", "generate ", "compose ",
)

# CJK prefixes that often have NO trailing space (e.g. "帮我写一份关于…").
_TITLE_PREFIX_STRIPS_CJK = (
    "请帮我", "麻烦", "帮我写一份", "帮我写一篇", "帮我写", "给我写一份",
    "给我写一篇", "给我写", "请", "帮我", "给我", "写一份", "写一篇", "写",
)


def _clean_question_for_title(question: str) -> str:
    """Strip common instruction phrasing so a fallback title is at least readable."""
    s = (question or "").strip()
    if not s:
        return "Survey"
    lower = s.lower()
    for prefix in _TITLE_PREFIX_STRIPS:
        if lower.startswith(prefix):
            s = s[len(prefix):].strip()
            lower = s.lower()
    for prefix in _TITLE_PREFIX_STRIPS_CJK:
        if s.startswith(prefix):
            s = s[len(prefix):].lstrip(" :：,，")
    s = s.rstrip(" ?。.！!").strip()
    if s and s[0].islower():
        s = s[0].upper() + s[1:]
    return s or "Survey"


def _outline_h1_block(outline: Outline) -> str:
    lines = []
    for h1 in outline.h1_sections:
        lines.append(f"- {h1.h1}")
        for h2 in h1.h2_sections[:6]:
            lines.append(f"    - {h2.h2}")
    return "\n".join(lines)


async def generate_title(
    client,
    model: str,
    question: str,
    synthesis: str,
    outline: Outline,
) -> str:
    """Produce a polished journal-style title. Falls back to a cleaned-up
    version of ``question`` on any failure or empty response."""
    fallback = _clean_question_for_title(question)
    user = get_title_user_prompt(
        question=question,
        synthesis=(synthesis or "")[:2000],
        outline_h1_block=_outline_h1_block(outline),
    )
    try:
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system", "content": build_title_system_prompt(question)},
                {"role": "user", "content": user},
            ],
            temperature=0.4,
            max_tokens=2560,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response("generate_title", resp, text_preview=160)
    except Exception:
        return fallback
    raw = (resp.choices[0].message.content or "").strip()
    obj = _safe_extract_json_obj(raw)
    title = str(obj.get("title") or "").strip().strip('"').strip("「」“”")
    # Sanity guard — drop pathological outputs (too long / contains newlines /
    # still starts with "please").
    if not title or len(title) > 200 or "\n" in title:
        return fallback
    if title.lower().startswith(("please ", "wirte ", "write ")):
        return fallback
    return title


_ABSTRACT_HEADING_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?abstract(?:\*\*)?\s*[:：.]?\s*",
    re.IGNORECASE,
)


def _coerce_abstract_text(raw: str) -> str:
    """Best-effort cleanup when the model ignores the strict-JSON contract."""
    text = (raw or "").strip()
    if not text:
        return ""
    text = _JSON_FENCE_RE.sub("", text).strip()
    # Never leak raw JSON objects (e.g. malformed {"title": ..., "abstract": ...}) into report prose.
    if text.startswith("{") or re.search(r'"(?:title|abstract)"\s*:', text):
        obj = _safe_extract_json_obj(text)
        extracted = str(obj.get("abstract") or "").strip()
        if extracted and not extracted.startswith("{") and not re.search(r'"(?:title|abstract)"\s*:', extracted):
            text = extracted
        else:
            return ""
    text = _ABSTRACT_HEADING_RE.sub("", text).strip()
    text = text.strip().strip("`").strip('"').strip()
    # Collapse internal whitespace runs but keep paragraph breaks.
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Heuristic length / content sanity guards.
    if len(text) < 80 or len(text) > 5000:
        return ""
    return text


async def generate_abstract(
    client,
    model: str,
    *,
    title: str,
    question: str,
    synthesis: str,
    insights: list[str] | None,
    outline: Outline,
    digests: list[tuple[str, str]] | None,
) -> str:
    """Produce a 200–350 word single-paragraph abstract grounded in the
    polished body's per-section digests. Returns "" on irrecoverable failure;
    falls back to a cleaned-up natural-language paragraph if the model
    ignores the strict-JSON contract.

    The legacy abstract-only prompt was removed when title+abstract generation
    was unified, so this fallback path now reuses the combined prompt and
    extracts just the ``abstract`` field.
    """
    insights_block = "\n".join(f"- {i}" for i in (insights or []) if i) or "(none)"
    digest_lines: list[str] = []
    for path, digest in (digests or []):
        if not digest:
            continue
        snippet = digest.strip().replace("\n\n", "\n")
        digest_lines.append(f"- **{path}**\n{snippet[:600]}")
    digests_block = "\n\n".join(digest_lines)
    user = get_title_abstract_user_prompt(
        question=question,
        synthesis=(synthesis or "")[:3000],
        insights_block=insights_block,
        outline_h1_block=_outline_h1_block(outline),
        digests_block=digests_block,
    )
    try:
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system", "content": build_title_abstract_system_prompt(question)},
                {"role": "user", "content": user},
            ],
            temperature=0.4,
            max_tokens=12000,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response("generate_abstract", resp, text_preview=200)
    except Exception as e:
        logger.warning(f"[Phase3] abstract LLM call failed: {e}")
        return ""
    raw = (resp.choices[0].message.content or "").strip()
    obj = _safe_extract_json_obj(raw)
    abstract = str(obj.get("abstract") or "").strip()
    if not abstract:
        # Model ignored the JSON contract — coerce a usable paragraph from raw.
        abstract = _coerce_abstract_text(raw)
        if abstract:
            logger.info(f"[Phase3] Abstract recovered from non-JSON output: {abstract} "
                        f"({len(abstract.split())} words)")
    return abstract


async def generate_title_and_abstract(
    client,
    model: str,
    *,
    question: str,
    synthesis: str,
    insights: list[str] | None,
    outline: Outline,
    digests: list[tuple[str, str]] | None,
) -> tuple[str, str]:
    """Generate a semantically aligned title+abstract pair in one call.

    Falls back to the legacy per-field generators when the combined response is
    missing either field.
    """
    fallback_title = _clean_question_for_title(question)
    insights_block = "\n".join(f"- {i}" for i in (insights or []) if i) or "(none)"
    digest_lines: list[str] = []
    for path, digest in (digests or []):
        if not digest:
            continue
        snippet = digest.strip().replace("\n\n", "\n")
        digest_lines.append(f"- **{path}**\n{snippet[:600]}")
    digests_block = "\n\n".join(digest_lines)
    user = get_title_abstract_user_prompt(
        question=question,
        synthesis=(synthesis or "")[:3000],
        insights_block=insights_block,
        outline_h1_block=_outline_h1_block(outline),
        digests_block=digests_block,
    )
    try:
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system", "content": build_title_abstract_system_prompt(question)},
                {"role": "user", "content": user},
            ],
            temperature=0.3,
            max_tokens=12000,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response("generate_title_and_abstract", resp, text_preview=220)
    except Exception as e:
        logger.warning(f"[Phase3] title+abstract LLM call failed: {e}")
        title = await generate_title(client, model, question, synthesis, outline)
        abstract = await generate_abstract(
            client, model,
            title=title,
            question=question,
            synthesis=synthesis,
            insights=insights,
            outline=outline,
            digests=digests,
        )
        return title or fallback_title, abstract

    raw = (resp.choices[0].message.content or "").strip()
    obj = _safe_extract_json_obj(raw)
    title = str(obj.get("title") or "").strip().strip('"').strip("「」“”")
    abstract = str(obj.get("abstract") or "").strip()

    if not title or len(title) > 200 or "\n" in title:
        title = ""
    if title.lower().startswith(("please ", "wirte ", "write ")):
        title = ""
    if not abstract:
        abstract = _coerce_abstract_text(raw)
        if abstract:
            logger.info("[Phase3] Abstract recovered from non-JSON title+abstract output "
                        f"({len(abstract.split())} words)")

    if not title:
        title = await generate_title(client, model, question, synthesis, outline)
    if not abstract:
        abstract = await generate_abstract(
            client, model,
            title=title or fallback_title,
            question=question,
            synthesis=synthesis,
            insights=insights,
            outline=outline,
            digests=digests,
        )
    return title or fallback_title, abstract
