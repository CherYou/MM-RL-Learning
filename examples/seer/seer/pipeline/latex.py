"""Phase 4 — markdown survey report -> LaTeX / BibTeX / PDF.

This phase is intentionally independent from phases 1-3: it consumes the
final markdown report plus the run's outline / paper DB artifacts, generates a
LaTeX version based on the NeurIPS 2026 template, writes a run-local
``custom.bib`` with only the references actually cited in the report body, and
then attempts to compile the PDF.
"""

from __future__ import annotations
from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)

import asyncio
import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from seer.schemas.outline import Outline
from seer.retrieval.paper_db import Paper, PaperDB
from seer.pipeline.helpers import save_phase4_artifacts
from seer.pipeline.postprocess import build_global_ref_map
from seer.prompts.latex import (
    LATEX_CONVERTER_SYSTEM_PROMPT as P4_LATEX_CONVERTER_SYSTEM_PROMPT,
    LATEX_POLISH_SYSTEM_PROMPT as P4_LATEX_POLISH_SYSTEM_PROMPT,
    MERMAID_TO_FOREST_SYSTEM_PROMPT as P4_MERMAID_TO_FOREST_SYSTEM_PROMPT,
    MERMAID_TO_IMAGE_PROMPT_SYSTEM as P4_MERMAID_TO_IMAGE_PROMPT_SYSTEM,
    MERMAID_BACKEND_ROUTER_SYSTEM_PROMPT as P4_MERMAID_BACKEND_ROUTER_SYSTEM_PROMPT,
    MERMAID_BACKEND_ROUTER_USER_TEMPLATE as P4_MERMAID_BACKEND_ROUTER_USER_TEMPLATE,
)
from seer.utils.llm import (
    chat_completions_create,
    get_latex_client,
    get_multimodal_client,
    log_llm_response,
)


logger = logging.getLogger("survey_phase_latex")
if not logger.handlers:
    h = logging.StreamHandler()
    h.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(h)
    logger.setLevel(logging.INFO)


LATEX_ASSETS_DIR = Path(__file__).resolve().parents[1] / "resources" / "latex"
LATEX_TEMPLATE_PATH = LATEX_ASSETS_DIR / "neurips_2026.tex"
LATEX_STYLE_PATH = LATEX_ASSETS_DIR / "neurips_2026.sty"


# Table width policy: every tabular uses fixed p{<width>cm} columns whose
# widths sum to ``TABLE_TEXT_WIDTH_CM`` (the NeurIPS preprint single-column
# text width). Going through \resizebox produced unreadable shrunken fonts
# on wide tables; fixed p columns let LaTeX wrap long cells onto multiple
# lines at the normal body font size instead.
TABLE_TEXT_WIDTH_CM = 14.0
MIN_COL_WIDTH_CM = 1.5




@dataclass
class Phase4Result:
    tex_path: Path
    bib_path: Path
    pdf_path: Optional[Path] = None
    compiled: bool = False
    used_reference_numbers: list[int] = field(default_factory=list)
    used_reference_keys: list[str] = field(default_factory=list)
    section_fallbacks: list[str] = field(default_factory=list)
    compile_log: str = ""


def _escape_tex(text: str) -> str:
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


# ---------------------------------------------------------------------------
# Unicode -> LaTeX sanitisation (defensive layer; the LLM is also told
# explicitly never to emit raw Unicode symbols).
# ---------------------------------------------------------------------------

UNICODE_TO_LATEX: dict[str, str] = {
    "\u00a0": "~",
    "\u202f": "~",
    "\u2009": r"\,",
    "\u200a": r"\,",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",

    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "--",
    "\u2014": "---",
    "\u2015": "---",
    "\u2212": "-",

    "\u2018": "`",
    "\u2019": "'",
    "\u201a": ",",
    "\u201b": "'",
    "\u201c": "``",
    "\u201d": "''",
    "\u201e": ",,",
    "\u201f": "``",
    "\u00ab": "<<",
    "\u00bb": ">>",
    "\u2039": "<",
    "\u203a": ">",

    "\u2026": r"\ldots{}",
    "\u2022": r"\textbullet{}",
    "\u00b7": r"$\cdot$",
    "\u00b0": r"$^{\circ}$",
    "\u00ae": r"\textregistered{}",
    "\u00a9": r"\textcopyright{}",
    "\u2122": r"\texttrademark{}",
    "\u00a7": r"\S{}",
    "\u00b6": r"\P{}",
    "\u00a3": r"\pounds{}",
    "\u20ac": r"\euro{}",

    "\u00d7": r"$\times$",
    "\u00f7": r"$\div$",
    "\u00b1": r"$\pm$",
    "\u2213": r"$\mp$",
    "\u2248": r"$\approx$",
    "\u2243": r"$\simeq$",
    "\u2245": r"$\cong$",
    "\u223c": r"$\sim$",
    "\u2260": r"$\neq$",
    "\u2261": r"$\equiv$",
    "\u2264": r"$\leq$",
    "\u2265": r"$\geq$",
    "\u226a": r"$\ll$",
    "\u226b": r"$\gg$",
    "\u221e": r"$\infty$",
    "\u2192": r"$\to$",
    "\u2190": r"$\leftarrow$",
    "\u2191": r"$\uparrow$",
    "\u2193": r"$\downarrow$",
    "\u2194": r"$\leftrightarrow$",
    "\u21d2": r"$\Rightarrow$",
    "\u21d0": r"$\Leftarrow$",
    "\u21d4": r"$\Leftrightarrow$",
    "\u21a6": r"$\mapsto$",
    "\u2208": r"$\in$",
    "\u2209": r"$\notin$",
    "\u220b": r"$\ni$",
    "\u2282": r"$\subset$",
    "\u2283": r"$\supset$",
    "\u2286": r"$\subseteq$",
    "\u2287": r"$\supseteq$",
    "\u2229": r"$\cap$",
    "\u222a": r"$\cup$",
    "\u2200": r"$\forall$",
    "\u2203": r"$\exists$",
    "\u2204": r"$\nexists$",
    "\u2207": r"$\nabla$",
    "\u2202": r"$\partial$",
    "\u221a": r"$\sqrt{\cdot}$",
    "\u222b": r"$\int$",
    "\u222c": r"$\iint$",
    "\u2211": r"$\sum$",
    "\u220f": r"$\prod$",
    "\u2295": r"$\oplus$",
    "\u2297": r"$\otimes$",
    "\u2299": r"$\odot$",
    "\u22c5": r"$\cdot$",
    "\u2218": r"$\circ$",
    "\u2227": r"$\wedge$",
    "\u2228": r"$\vee$",
    "\u00ac": r"$\neg$",
    "\u22a4": r"$\top$",
    "\u22a5": r"$\bot$",
    "\u2225": r"$\parallel$",
    "\u22a2": r"$\vdash$",
    "\u22a8": r"$\vDash$",

    "\u00b2": r"$^{2}$",
    "\u00b3": r"$^{3}$",
    "\u00b9": r"$^{1}$",
    "\u2070": r"$^{0}$",
    "\u2074": r"$^{4}$",
    "\u2075": r"$^{5}$",
    "\u2076": r"$^{6}$",
    "\u2077": r"$^{7}$",
    "\u2078": r"$^{8}$",
    "\u2079": r"$^{9}$",
    "\u207a": r"$^{+}$",
    "\u207b": r"$^{-}$",
    "\u207f": r"$^{n}$",
    "\u2080": r"$_{0}$",
    "\u2081": r"$_{1}$",
    "\u2082": r"$_{2}$",
    "\u2083": r"$_{3}$",
    "\u2084": r"$_{4}$",
    "\u2085": r"$_{5}$",
    "\u2086": r"$_{6}$",
    "\u2087": r"$_{7}$",
    "\u2088": r"$_{8}$",
    "\u2089": r"$_{9}$",
    "\u208a": r"$_{+}$",
    "\u208b": r"$_{-}$",

    "\u00bd": r"$\frac{1}{2}$",
    "\u00bc": r"$\frac{1}{4}$",
    "\u00be": r"$\frac{3}{4}$",
    "\u2153": r"$\frac{1}{3}$",
    "\u2154": r"$\frac{2}{3}$",

    "\u03b1": r"$\alpha$",
    "\u03b2": r"$\beta$",
    "\u03b3": r"$\gamma$",
    "\u03b4": r"$\delta$",
    "\u03b5": r"$\varepsilon$",
    "\u03b6": r"$\zeta$",
    "\u03b7": r"$\eta$",
    "\u03b8": r"$\theta$",
    "\u03b9": r"$\iota$",
    "\u03ba": r"$\kappa$",
    "\u03bb": r"$\lambda$",
    "\u03bc": r"$\mu$",
    "\u03bd": r"$\nu$",
    "\u03be": r"$\xi$",
    "\u03c0": r"$\pi$",
    "\u03c1": r"$\rho$",
    "\u03c3": r"$\sigma$",
    "\u03c4": r"$\tau$",
    "\u03c5": r"$\upsilon$",
    "\u03c6": r"$\varphi$",
    "\u03c7": r"$\chi$",
    "\u03c8": r"$\psi$",
    "\u03c9": r"$\omega$",
    "\u0393": r"$\Gamma$",
    "\u0394": r"$\Delta$",
    "\u0398": r"$\Theta$",
    "\u039b": r"$\Lambda$",
    "\u039e": r"$\Xi$",
    "\u03a0": r"$\Pi$",
    "\u03a3": r"$\Sigma$",
    "\u03a6": r"$\Phi$",
    "\u03a8": r"$\Psi$",
    "\u03a9": r"$\Omega$",
}


_UNICODE_REPL_RE = re.compile(
    "(" + "|".join(re.escape(k) for k in sorted(UNICODE_TO_LATEX, key=len, reverse=True)) + ")"
)


_SAFE_REGION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # math first (longest / fenced first so we don't break $..$)
    re.compile(r"\\\[[\s\S]*?\\\]"),
    re.compile(r"\\\([\s\S]*?\\\)"),
    re.compile(r"\$\$[\s\S]*?\$\$"),
    re.compile(r"\$[^\n$]*\$"),
    re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray|displaymath|math)\*?\}[\s\S]*?\\end\{\1\*?\}"),
    re.compile(r"\\begin\{(verbatim|lstlisting|minted|alltt)\}[\s\S]*?\\end\{\1\}"),
    re.compile(r"\\verb\*?(.)[^\n]*?\1"),
    re.compile(r"\\begin\{(tikzpicture|forest)\}[\s\S]*?\\end\{\1\}"),
    re.compile(r"\\(?:url|href|nolinkurl|path|texttt|cite[a-zA-Z]*|ref|label|input|include|includegraphics)(?:\[[^\]]*\])?\{[^{}]*\}"),
)


def _stash_safe_regions(text: str) -> tuple[str, list[str]]:
    """Replace math/verbatim/tikz/forest/url/cite/href/label/etc. spans with
    opaque placeholders so a downstream Unicode-substitution pass cannot
    accidentally corrupt them. Returns ``(masked_text, stash)``.

    Placeholders are alphanumeric (``\\x00U<i>\\x00``) so they survive any
    simple character substitution and are restored verbatim by
    ``_restore_safe_regions``.
    """
    stash: list[str] = []

    def _do_one(s: str, pat: re.Pattern[str]) -> str:
        def _repl(m: re.Match) -> str:
            stash.append(m.group(0))
            return f"\x00U{len(stash) - 1}\x00"

        return pat.sub(_repl, s)

    masked = text
    for pat in _SAFE_REGION_PATTERNS:
        masked = _do_one(masked, pat)
    return masked, stash


def _restore_safe_regions(text: str, stash: list[str]) -> str:
    if not stash:
        return text
    return re.sub(
        r"\x00U(\d+)\x00",
        lambda m: stash[int(m.group(1))],
        text,
    )


def _sanitize_unicode_for_tex(text: str) -> str:
    """Replace problematic Unicode characters with LaTeX-safe equivalents.

    Math, verbatim, tikz, forest, and citation/URL/label arguments are
    stashed first so their contents are preserved verbatim. The remaining
    body text is then rewritten using ``UNICODE_TO_LATEX``, and a final
    sweep strips any other non-ASCII characters that would otherwise reach
    pdflatex (with the exception of accented Latin letters in the U+00C0
    Latin-1 / U+0100 Latin Extended ranges, which ``inputenc[utf8]``
    handles correctly for proper names).
    """
    if not text:
        return text or ""
    masked, stash = _stash_safe_regions(text)
    masked = _UNICODE_REPL_RE.sub(lambda m: UNICODE_TO_LATEX[m.group(0)], masked)

    def _strip_unknown(ch: str) -> str:
        cp = ord(ch)
        if cp < 0x80:
            return ch
        # Allow accented Latin characters in proper names (e.g. é, ñ, ü).
        # Latin-1 Supplement: U+00C0–U+00FF
        # Latin Extended-A:  U+0100–U+017F
        # Latin Extended-B:  U+0180–U+024F
        if 0x00C0 <= cp <= 0x024F:
            return ch
        return ""

    masked = "".join(_strip_unknown(ch) for ch in masked)
    return _restore_safe_regions(masked, stash)


def _sanitize_unicode_for_bib_field(text: str) -> str:
    """Same Unicode normalisation, but used for bib field VALUES (titles,
    authors). Bib values must avoid bare math wrappers in unprotected
    positions; we still emit ``$...$`` for math symbols since pdflatex
    needs them, but braces are added so BibTeX style files don't lower-case
    inside them.
    """
    return _sanitize_unicode_for_tex(text)


def _escape_bib_title(text: str) -> str:
    """Escape a bibliography title while preserving inline LaTeX math.

    Bare ``\\alpha`` or ``{\\alpha}`` in a paper title would otherwise be left
    in text mode by ``_escape_tex``, triggering "Missing $ inserted" at
    pdflatex time. Wrap such commands in ``$...$`` so they compile.
    """
    if not text:
        return ""
    text = re.sub(r"\{(\\[A-Za-z]+\*?)\}", r"$\1$", text)
    placeholders: list[str] = []

    def _stash(value: str) -> str:
        placeholders.append(value)
        return f"\x00MATH{len(placeholders) - 1}\x00"

    text = re.sub(r"\$[^$]+\$", lambda m: _stash(m.group(0)), text)
    text = re.sub(r"\\[A-Za-z]+\*?", lambda m: _stash(f"${m.group(0)}$"), text)
    text = _escape_tex(text)
    for i, p in enumerate(placeholders):
        text = text.replace(f"\x00MATH{i}\x00", p)
    return text


def _sanitize_authors_for_bib(authors: str) -> str:
    """Canonicalise an author string for BibTeX. Returns ``""`` (empty) when
    no usable author is present so the caller can drop the field instead of
    emitting a literal ``author = {Unknown}`` (which ``unsrt`` would print).
    """
    a = (authors or "").strip()
    if not a:
        return ""
    if a.lower() in {"unknown", "n/a", "anonymous", "anon.", "anon", "none", "null"}:
        return ""
    parts = [p.strip() for p in re.split(r"\s*,\s*", a) if p.strip()]
    parts = [p for p in parts if p.lower() not in {"et al.", "et al", "..."}]
    if not parts:
        return ""
    if len(parts) <= 1:
        return parts[0]
    return " and ".join(parts)


_YEAR_RE = re.compile(r"(19|20)\d{2}")


def _normalize_year_for_bib(year: str) -> str:
    """Extract a 4-digit year from messy strings like ``Sep 11, 2024`` or
    ``2024-05-13``. Returns ``""`` when no plausible year is found.
    """
    s = (year or "").strip()
    if not s or s.lower() in {"n.d.", "nd", "n/a", "unknown", "none"}:
        return ""
    m = _YEAR_RE.search(s)
    return m.group(0) if m else ""


def _hostname_from_url(url: str) -> str:
    """Pull a clean publisher-ish hostname out of a URL (no scheme, no www)."""
    s = (url or "").strip()
    if not s:
        return ""
    m = re.match(r"^https?://([^/]+)", s, flags=re.IGNORECASE)
    host = m.group(1).strip().lower() if m else ""
    if host.startswith("www."):
        host = host[4:]
    return host


_KNOWN_HOSTS: dict[str, str] = {
    "github.com": "GitHub",
    "huggingface.co": "Hugging Face",
    "arxiv.org": "arXiv",
    "openreview.net": "OpenReview",
    "biorxiv.org": "bioRxiv",
    "medrxiv.org": "medRxiv",
    "youtube.com": "YouTube",
    "youtu.be": "YouTube",
    "medium.com": "Medium",
    "wikipedia.org": "Wikipedia",
    "stackoverflow.com": "Stack Overflow",
    "nature.com": "Nature",
    "science.org": "Science",
    "sciencedirect.com": "ScienceDirect",
    "springer.com": "Springer",
    "link.springer.com": "Springer",
    "ieee.org": "IEEE",
    "ieeexplore.ieee.org": "IEEE Xplore",
    "acm.org": "ACM",
    "dl.acm.org": "ACM Digital Library",
    "aclanthology.org": "ACL Anthology",
    "openai.com": "OpenAI",
    "deepmind.com": "DeepMind",
    "google.com": "Google",
    "research.google": "Google Research",
    "blog.google": "Google Blog",
    "anthropic.com": "Anthropic",
    "microsoft.com": "Microsoft",
    "research.microsoft.com": "Microsoft Research",
    "facebook.com": "Meta",
    "ai.meta.com": "Meta AI",
    "nvidia.com": "NVIDIA",
    "developer.nvidia.com": "NVIDIA Developer",
    "blogs.nvidia.com": "NVIDIA Blog",
    "nlpsummit.org": "NLP Summit",
    "twitter.com": "Twitter",
    "x.com": "X",
}


def _publisher_from_url(url: str) -> str:
    """Best-effort human-readable publisher / venue label for a URL."""
    host = _hostname_from_url(url)
    if not host:
        return ""
    if host in _KNOWN_HOSTS:
        return _KNOWN_HOSTS[host]
    for known, label in _KNOWN_HOSTS.items():
        if host.endswith("." + known):
            return label
    parts = host.split(".")
    if len(parts) >= 2:
        return parts[-2].capitalize()
    return host


def _strip_citation_hyperlinks(text: str) -> str:
    text = re.sub(r"\[\[(\d+)\]\]\([^)]+\)", r"[\1]", text)
    text = re.sub(r"(?<!\[)\[(\d+)\]\((https?://[^)]+)\)", r"[\1]", text)
    return text


def _expand_citation_token(token: str) -> list[int]:
    s = (token or "").strip()
    if not s:
        return []
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    if s.isdigit():
        return [int(s)]
    m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", s)
    if not m:
        return []
    start = int(m.group(1))
    end = int(m.group(2))
    if end < start or end - start > 1000:
        return []
    return list(range(start, end + 1))


def _extract_used_reference_numbers(report_body: str) -> list[int]:
    nums: list[int] = []
    seen: set[int] = set()
    text = _strip_citation_hyperlinks(report_body)
    for m in re.finditer(r"(?<!\[)\[([0-9,\s\u2013\u2014-]+)\](?!\])", text):
        for part in m.group(1).split(","):
            for num in _expand_citation_token(part):
                if num not in seen:
                    seen.add(num)
                    nums.append(num)
    return nums


def _validate_used_reference_numbers(used_numbers: list[int], ref_map: dict) -> tuple[list[int], list[int]]:
    available = {info.get("num") for info in ref_map.values() if isinstance(info.get("num"), int)}
    kept: list[int] = []
    missing: list[int] = []
    for num in used_numbers:
        if num in available:
            kept.append(num)
        else:
            missing.append(num)
    return kept, missing


def _extract_title_abstract_body(report_text: str) -> tuple[str, str, str]:
    text = report_text.replace("\r\n", "\n")
    lines = text.splitlines()
    title = ""
    body_start_idx = 0
    for i, line in enumerate(lines):
        if line.startswith("# "):
            title = line[2:].strip()
            body_start_idx = i + 1
            break

    remainder = "\n".join(lines[body_start_idx:]).lstrip()
    abstract = ""
    if remainder.startswith("**Abstract.**"):
        after = remainder[len("**Abstract.**"):].lstrip()
        split_marker = "\n---\n"
        if split_marker in after:
            abstract, remainder = after.split(split_marker, 1)
            abstract = abstract.strip()
        else:
            abstract = after.strip()
            remainder = ""

    ref_marker = "\n## References"
    if ref_marker in remainder:
        body, _refs = remainder.split(ref_marker, 1)
    else:
        body = remainder
    return title.strip(), abstract.strip(), body.strip()


def _load_clean_abstract_from_run_dir(run_dir: Path) -> tuple[str, str]:
    abstract_path = run_dir / "abstract.md"
    if not abstract_path.exists():
        return "", ""
    text = abstract_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    title = ""
    body = text.strip()
    m = re.match(r"^#\s+Abstract\s+[—-]\s+(.+?)\n+", body)
    if m:
        title = m.group(1).strip()
        body = body[m.end():].strip()
    return title, body


def _load_outline_and_db_from_run_dir(run_dir: Path) -> tuple[Outline, PaperDB]:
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


def _classify_paper_source(paper: dict) -> str:
    """Return a coarse bib-routing label: ``arxiv`` / ``biorxiv`` /
    ``medrxiv`` / ``web``.

    The Paper.source field is the primary signal, with a sensible fallback
    for legacy records that didn't set it: any record with an arXiv id is
    treated as arXiv; anything with a URL but no arXiv id is treated as a
    web page.
    """
    src = (paper.get("source") or "").strip().lower()
    arxiv_id = (paper.get("arxiv_id") or "").strip()
    url = (paper.get("url") or "").strip()

    if src in {"arxiv", "biorxiv", "medrxiv", "web"}:
        return src
    if arxiv_id:
        return "arxiv"
    host = _hostname_from_url(url)
    if "biorxiv" in host:
        return "biorxiv"
    if "medrxiv" in host:
        return "medrxiv"
    if "arxiv" in host:
        return "arxiv"
    if url:
        return "web"
    return "web"


def _build_bib_entry(num: int, paper: dict) -> str:
    """Render one BibTeX entry for ``paper`` numbered ``num``.

    Output is dispatched on ``Paper.source`` so that arXiv preprints, bio /
    med preprints, and web pages each carry the fields that ``unsrt`` (and
    most other styles) expect to render them legibly:

    - arXiv  → ``@misc`` with ``eprint`` + ``archivePrefix`` + ``url``.
    - bioRxiv / medRxiv → ``@misc`` with ``howpublished = {bioRxiv preprint}``
      (or medRxiv) and ``url``; falls back to ``eprint`` if an arxiv-style
      id is present.
    - web    → ``@misc`` with ``howpublished = {<Publisher> [\\url{host}]}``
      and ``note = {Online; accessed <YYYY-MM-DD>.}``; the publisher label
      is derived from the hostname (e.g. ``medium.com`` → ``Medium``).

    Unknown / empty author values are dropped instead of being printed as
    literal "Unknown"; year strings are normalised to a plain 4-digit year
    when one can be extracted, and the field is omitted otherwise.
    """
    import datetime

    key = f"ref{num}"
    title_raw = (paper.get("title") or "Untitled").strip()
    title = _sanitize_unicode_for_bib_field(_escape_bib_title(title_raw))
    authors_clean = _sanitize_authors_for_bib(str(paper.get("authors") or ""))
    authors = _sanitize_unicode_for_bib_field(_escape_tex(authors_clean)) if authors_clean else ""
    year = _normalize_year_for_bib(str(paper.get("year") or ""))
    url = str(paper.get("url") or "").strip()
    arxiv_id = str(paper.get("arxiv_id") or "").strip()
    classification = _classify_paper_source(paper)

    fields: list[str] = [f"  title = {{{title}}}"]
    if authors:
        fields.append(f"  author = {{{authors}}}")
    if year:
        fields.append(f"  year = {{{year}}}")

    if classification == "arxiv":
        if arxiv_id:
            fields.append(f"  eprint = {{{_escape_tex(arxiv_id)}}}")
            fields.append("  archivePrefix = {arXiv}")
            if not url:
                url = f"https://arxiv.org/abs/{arxiv_id}"
        if url:
            fields.append(f"  url = {{{_escape_tex(url)}}}")
    elif classification in {"biorxiv", "medrxiv"}:
        venue = "bioRxiv preprint" if classification == "biorxiv" else "medRxiv preprint"
        fields.append(f"  howpublished = {{{venue}}}")
        if arxiv_id:
            fields.append(f"  eprint = {{{_escape_tex(arxiv_id)}}}")
        if url:
            fields.append(f"  url = {{{_escape_tex(url)}}}")
    else:
        publisher = _publisher_from_url(url)
        host = _hostname_from_url(url)
        if publisher and host and publisher.lower() != host:
            howpublished = f"{publisher}, \\url{{{url}}}"
        elif url:
            howpublished = f"\\url{{{url}}}"
        else:
            howpublished = ""
        if howpublished:
            fields.append(f"  howpublished = {{{howpublished}}}")
        if publisher and not authors:
            fields.append(f"  organization = {{{_escape_tex(publisher)}}}")
        if url:
            fields.append(f"  url = {{{_escape_tex(url)}}}")
        accessed = datetime.date.today().isoformat()
        fields.append(f"  note = {{Online; accessed {accessed}.}}")

    return "@misc{" + key + ",\n" + ",\n".join(fields) + "\n}\n"


def _build_bib_file(used_numbers: list[int], ref_map: dict, papers_lookup: dict) -> str:
    key_to_paper = {
        info["num"]: papers_lookup.get(pid, {})
        for pid, info in ref_map.items()
    }
    entries = []
    for num in used_numbers:
        paper = key_to_paper.get(num)
        if not paper:
            continue
        entries.append(_build_bib_entry(num, paper))
    return "\n".join(entries).strip() + ("\n" if entries else "")


def _replace_citations_for_tex(text: str) -> str:
    text = _strip_citation_hyperlinks(text)

    def _repl(m: re.Match) -> str:
        nums = [p.strip() for p in m.group(1).split(",") if p.strip().isdigit()]
        if not nums:
            return m.group(0)
        keys = ",".join(f"ref{n}" for n in nums)
        return rf"\cite{{{keys}}}"

    return re.sub(r"(?<!\[)\[([0-9,\s]+)\](?!\])", _repl, text)


_INLINE_MATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\$\$(.+?)\$\$", re.DOTALL),
    re.compile(r"\\\[(.+?)\\\]", re.DOTALL),
    re.compile(r"\\\((.+?)\\\)", re.DOTALL),
    # $...$: not escaped, non-empty, no leading/trailing space (so "costs $5
    # and $10" is not taken as math), single line.
    re.compile(r"(?<![\\$])\$(?=\S)([^$\n]+?)(?<=\S)\$(?!\$)"),
)


def _escape_tex_text(text: str) -> str:
    """Escape prose for LaTeX, including stray backslashes."""
    text = text.replace("\\", "\x01BS\x01")
    text = _escape_tex(text)
    return text.replace("\x01BS\x01", r"\textbackslash{}")


def _format_inline_text(text: str) -> str:
    """Deterministically convert one line/paragraph of markdown to LaTeX.

    Math, inline code, citations and links are stashed before escaping so
    they survive verbatim; the rest is escaped and gets bold/italic/quote
    markup.
    """
    text = _strip_citation_hyperlinks(text)
    placeholders: dict[str, str] = {}

    def _stash(value: str) -> str:
        token = f"ZQPH{len(placeholders)}QZ"
        placeholders[token] = value
        return token

    def _code_repl(m: re.Match) -> str:
        return _stash(r"\texttt{" + _escape_tex_text(m.group(1)) + "}")

    def _math_repl(m: re.Match) -> str:
        whole = m.group(0)
        if whole.startswith("$$") or whole.startswith(r"\["):
            return _stash(r"\[" + m.group(1).strip() + r"\]")
        return _stash("$" + m.group(1).strip() + "$")

    def _cite_repl(m: re.Match) -> str:
        nums: list[str] = []
        for part in m.group(1).split(","):
            part = part.strip()
            rng = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part)
            if rng and int(rng.group(1)) <= int(rng.group(2)) and int(rng.group(2)) - int(rng.group(1)) < 50:
                nums.extend(str(n) for n in range(int(rng.group(1)), int(rng.group(2)) + 1))
            elif part.isdigit():
                nums.append(part)
            else:
                return m.group(0)
        if not nums:
            return m.group(0)
        return _stash(r"\cite{" + ",".join(f"ref{n}" for n in nums) + "}")

    def _link_repl(m: re.Match) -> str:
        label = _escape_tex_text(m.group(1))
        url = m.group(2).replace("%", r"\%").replace("#", r"\#")
        return _stash(rf"\href{{{url}}}{{{label}}}")

    def _url_repl(m: re.Match) -> str:
        url = m.group(0).rstrip(".,;:)")
        tail = m.group(0)[len(url):]
        return _stash(r"\url{" + url.replace("%", r"\%").replace("#", r"\#") + "}") + tail

    text = re.sub(r"`([^`]+)`", _code_repl, text)
    for pat in _INLINE_MATH_PATTERNS:
        text = pat.sub(_math_repl, text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", _link_repl, text)
    text = re.sub(r"(?<!\[)\[([0-9][0-9,\s\-–]*)\](?!\])", _cite_repl, text)
    text = re.sub(r"(?<![\w{])https?://[^\s<>{}]+", _url_repl, text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<!--.*?-->", "", text)
    text = _escape_tex_text(text)
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: rf"\textbf{{{m.group(1)}}}", text)
    text = re.sub(r"(?<![\w\\])\\_\\_(.+?)\\_\\_(?!\w)", lambda m: rf"\textbf{{{m.group(1)}}}", text)
    text = re.sub(r"(?<![*\w])\*(?=\S)([^*]+?)(?<=\S)\*(?![*\w])", lambda m: rf"\emph{{{m.group(1)}}}", text)
    text = re.sub(r'(?<![\w\\])"(?=\S)([^"\n]+?)(?<=\S)"', lambda m: f"``{m.group(1)}''", text)
    # Placeholders can nest (e.g. a citation inside a link label), so
    # restore until nothing changes.
    for _ in range(4):
        before = text
        for token, value in placeholders.items():
            text = text.replace(token, value)
        if text == before:
            break
    return text


def _parse_table_rows(lines: list[str]) -> list[list[str]]:
    rows: list[list[str]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        protected = stripped.replace(r"\|", "\x02")
        cells = [c.strip().replace("\x02", "|") for c in protected.strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
            continue
        rows.append(cells)
    return rows


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split ``text`` on ``sep`` at brace depth 0.

    Treats ``\\{`` / ``\\}`` as escaped characters (not brace tokens) so
    they don't perturb depth tracking. Used to slice tabular bodies into
    rows and cells without breaking on ``&`` or ``\\`` that lives inside
    ``{...}`` groups (e.g. ``\\multicolumn{2}{c}{a & b}``).
    """
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    L = len(text)
    sep_len = len(sep)
    while i < L:
        ch = text[i]
        if ch == "\\" and i + 1 < L:
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue
        if ch == "{":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue
        if depth == 0 and text.startswith(sep, i):
            parts.append("".join(buf))
            buf = []
            i += sep_len
            continue
        buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _count_tabular_columns(spec: str) -> int:
    """Count the number of columns described by a tabular column spec.

    Handles ``l`` / ``c`` / ``r`` / ``X`` bare columns, ``p{...}`` /
    ``m{...}`` / ``b{...}`` fixed-width columns, ``>{...}`` / ``<{...}``
    decorators (which attach to the next column and produce none of their
    own), ``@{...}`` / ``!{...}`` separators (no column), and the
    ``*{N}{<spec>}`` repeater. Used when reallocating widths so each
    rebuilt spec keeps the original column count.
    """
    n = 0
    i = 0
    L = len(spec)
    while i < L:
        ch = spec[i]
        if ch.isspace() or ch == "|":
            i += 1
            continue
        if ch in "lcrX":
            n += 1
            i += 1
            continue
        if ch in "pmb":
            j = i + 1
            while j < L and spec[j].isspace():
                j += 1
            if j < L and spec[j] == "{":
                close = _find_matching_brace(spec, j)
                if close == -1:
                    return n
                n += 1
                i = close + 1
                continue
            i = j
            continue
        if ch in "><@!":
            j = i + 1
            while j < L and spec[j].isspace():
                j += 1
            if j < L and spec[j] == "{":
                close = _find_matching_brace(spec, j)
                if close == -1:
                    return n
                i = close + 1
                continue
            i = j
            continue
        if ch == "*":
            j = i + 1
            while j < L and spec[j].isspace():
                j += 1
            if j >= L or spec[j] != "{":
                i = j
                continue
            close1 = _find_matching_brace(spec, j)
            if close1 == -1:
                return n
            count_str = spec[j + 1:close1].strip()
            k = close1 + 1
            while k < L and spec[k].isspace():
                k += 1
            if k >= L or spec[k] != "{":
                i = k
                continue
            close2 = _find_matching_brace(spec, k)
            if close2 == -1:
                return n
            inner = spec[k + 1:close2]
            try:
                count = int(count_str)
            except ValueError:
                count = 1
            n += _count_tabular_columns(inner) * count
            i = close2 + 1
            continue
        i += 1
    return n


_TABULAR_RULE_RE = re.compile(
    r"\\(?:toprule|midrule|bottomrule|hline|"
    r"cmidrule(?:\([^)]*\))?(?:\[[^\]]*\])?\{[^}]*\}|"
    r"cline\{[^}]*\})"
)


def _parse_tabular_body_for_widths(body: str, n_cols: int) -> list[list[str]]:
    """Split a tabular body into rows x cells for column-width estimation.

    Rule commands (``\\toprule``, ``\\hline``, ...) and trailing row-height
    options (``\\\\[1em]``) are stripped before splitting; rows are then
    obtained by splitting on top-level ``\\`` and cells on top-level
    ``&`` (so ``&`` / ``\\`` inside ``{...}`` groups are preserved).
    The returned cells are raw strings suitable for ``len()``-based content
    weighting; ``\\multicolumn`` / ``\\multirow`` wrappers are intentionally
    left intact because they only marginally affect the longest-cell
    estimate that the width allocator uses.
    """
    if n_cols <= 0:
        n_cols = 1
    cleaned = _TABULAR_RULE_RE.sub(" ", body)
    rows: list[list[str]] = []
    parts = re.split(r"\\\\(?:\s*\[[^\]]*\])?", cleaned)
    for part in parts:
        part = part.strip()
        if not part:
            continue
        cells = _split_top_level(part, "&")
        cells = [c.strip() for c in cells]
        if not any(cells):
            continue
        cells = cells + [""] * max(0, n_cols - len(cells))
        rows.append(cells[:n_cols])
    return rows


def _allocate_p_column_widths(
    rows: list[list[str]],
    *,
    n_cols: int | None = None,
    total_cm: float = TABLE_TEXT_WIDTH_CM,
    min_cm: float = MIN_COL_WIDTH_CM,
) -> list[str]:
    """Distribute ``total_cm`` across ``n_cols`` p-columns by content length.

    The width of each column is proportional to the longest stripped cell
    string it carries, with a ``min_cm`` floor so short fixed columns
    don't collapse and with rounding to the nearest 0.5cm. Any drift from
    rounding is reabsorbed into the widest column so the spec always sums
    to exactly ``total_cm``. Returns a list of ``"<w>cm"`` strings ready
    to drop into a ``p{...}`` column spec.
    """
    if n_cols is None:
        n_cols = max((len(r) for r in rows), default=0)
    if n_cols <= 0:
        return []
    weights = [1.0] * n_cols
    for row in rows:
        for i, cell in enumerate(row[:n_cols]):
            weights[i] = max(weights[i], float(len((cell or "").strip())))
    total_w = sum(weights) or 1.0
    raw = [w / total_w * total_cm for w in weights]
    widths = [max(min_cm, w) for w in raw]
    for _ in range(8):
        s = sum(widths) or 1.0
        if abs(s - total_cm) <= 0.001:
            break
        scale = total_cm / s
        widths = [max(min_cm, w * scale) for w in widths]
    rounded = [max(min_cm, round(w * 2) / 2) for w in widths]
    drift = total_cm - sum(rounded)
    steps = int(round(drift / 0.5))
    order = sorted(range(n_cols), key=lambda idx: -rounded[idx])
    k = 0
    while steps != 0 and k < n_cols * 8:
        idx = order[k % n_cols]
        if steps > 0:
            rounded[idx] += 0.5
            steps -= 1
        elif rounded[idx] - 0.5 >= min_cm:
            rounded[idx] -= 0.5
            steps += 1
        k += 1
    return [f"{w:g}cm" for w in rounded]


def _equal_p_widths(
    n_cols: int,
    *,
    total_cm: float = TABLE_TEXT_WIDTH_CM,
    min_cm: float = MIN_COL_WIDTH_CM,
) -> list[str]:
    """Allocate ``n_cols`` equal p-column widths summing to ``total_cm``.

    Fallback for cases where per-cell content lengths are unavailable
    (e.g. when rewriting an empty or unparseable tabular body). Widths
    are rounded to 0.5cm and the rounding drift is corrected on the
    leftmost columns so the spec sums to exactly ``total_cm``.
    """
    if n_cols <= 0:
        return []
    per = total_cm / n_cols
    base = max(min_cm, round(per * 2) / 2)
    widths = [base] * n_cols
    drift = total_cm - sum(widths)
    steps = int(round(drift / 0.5))
    k = 0
    while steps != 0 and k < n_cols * 8:
        i = k % n_cols
        if steps > 0:
            widths[i] += 0.5
            steps -= 1
        elif widths[i] - 0.5 >= min_cm:
            widths[i] -= 0.5
            steps += 1
        k += 1
    return [f"{w:g}cm" for w in widths]


def _table_to_latex(lines: list[str], caption: str = "") -> str:
    rows = _parse_table_rows(lines)
    if not rows:
        return ""
    n_cols = max(len(r) for r in rows)
    norm_rows = [r + [""] * (n_cols - len(r)) for r in rows]
    widths = _allocate_p_column_widths(norm_rows, n_cols=n_cols)
    col_spec = "".join(f"p{{{w}}}" for w in widths)
    out = [
        r"\begin{table*}[!htbp]",
        r"\centering",
        r"\resizebox{\linewidth}{!}{%",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(_format_inline_text(c) for c in norm_rows[0]) + r" \\",
        r"\midrule",
    ]
    for row in norm_rows[1:]:
        out.append(" & ".join(_format_inline_text(c) for c in row) + r" \\")
    out.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
    ])
    if caption:
        out.append(rf"\caption{{{_escape_tex(caption)}}}")
    out.append(r"\end{table*}")
    return "\n".join(out)


def _image_to_latex(alt: str, path: str) -> str:
    img_path = path.strip()
    caption = _escape_tex(alt.strip() or "Illustration from the survey report")
    return "\n".join([
        r"\begin{figure}[!htbp]",
        r"\centering",
        rf"\includegraphics[width=0.92\linewidth,keepaspectratio]{{{img_path}}}",
        rf"\caption{{{caption}}}",
        r"\end{figure}",
    ])


def _stable_label(prefix: str, text: str) -> str:
    digest = hashlib.sha1((text or prefix).encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^A-Za-z0-9]+", "-", (prefix or "fig").strip().lower()).strip("-")
    return f"{slug or 'fig'}-{digest}"


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Return the index of the `}` matching the `{` at ``open_idx``.

    Treats ``\\{`` / ``\\}`` as literal characters (not brace tokens).
    Returns -1 when no balanced match exists.
    """
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != "{":
        return -1
    depth = 1
    i = open_idx + 1
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


_BALANCED_CMD_CACHE: dict[str, re.Pattern[str]] = {}


def _balanced_cmd_pattern(command: str) -> re.Pattern[str]:
    pat = _BALANCED_CMD_CACHE.get(command)
    if pat is None:
        pat = re.compile(r"\\" + re.escape(command) + r"(?![A-Za-z@])")
        _BALANCED_CMD_CACHE[command] = pat
    return pat


def _find_balanced_command(
    text: str,
    command: str,
    start_pos: int = 0,
) -> tuple[int, int, str] | None:
    """Find the first ``\\<command>{...}`` with balanced braces.

    Returns ``(cmd_start_idx, close_brace_idx, content)`` where ``content``
    is the text between the outer ``{`` and ``}``. Returns ``None`` if no
    match is found.
    """
    pat = _balanced_cmd_pattern(command)
    pos = start_pos
    while True:
        m = pat.search(text, pos)
        if m is None:
            return None
        i = m.end()
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text) or text[i] != "{":
            pos = m.end()
            continue
        close_idx = _find_matching_brace(text, i)
        if close_idx == -1:
            return None
        return (m.start(), close_idx, text[i + 1:close_idx])


def _remove_balanced_command(text: str, command: str) -> str:
    """Strip every ``\\<command>{...}`` occurrence with balanced braces."""
    result = text
    while True:
        found = _find_balanced_command(result, command)
        if found is None:
            return result
        start, close_idx, _ = found
        result = result[:start] + result[close_idx + 1:]


def _extract_caption_label(text: str) -> tuple[str, str]:
    """Extract ``(caption, label)`` from a block, robust to either order.

    Handles ``\\caption{Foo}`` + ``\\label{bar}`` written separately and
    the longtable idiom ``\\caption{Foo\\label{bar}}`` where ``\\label`` is
    nested inside the caption argument; in the latter case the nested
    ``\\label{...}`` is stripped from the returned caption text so that
    downstream code does not emit it twice.
    """
    caption = ""
    label = ""
    found_cap = _find_balanced_command(text, "caption")
    if found_cap is not None:
        caption_raw = found_cap[2]
        inner_lab = _find_balanced_command(caption_raw, "label")
        if inner_lab is not None:
            label = inner_lab[2].strip()
            caption = (
                caption_raw[: inner_lab[0]]
                + caption_raw[inner_lab[1] + 1 :]
            ).strip()
        else:
            caption = caption_raw.strip()
    if not label:
        found_lab = _find_balanced_command(text, "label")
        if found_lab is not None:
            label = found_lab[2].strip()
    return caption, label


def _extract_caption(text: str, default: str) -> str:
    caption, _ = _extract_caption_label(text)
    return caption or default


def _standardize_tikz_figure(raw: str, *, caption_hint: str, label_hint: str) -> str:
    text = _extract_latex_body(raw)
    m = re.search(r"\\begin\{tikzpicture\}[\s\S]*?\\end\{tikzpicture\}", text)
    if not m:
        return ""
    tikz = m.group(0).strip()
    caption = _extract_caption(text, caption_hint)
    label = _stable_label(f"fig-{label_hint}", tikz)
    return "\n".join([
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\resizebox{0.96\linewidth}{!}{%",
        tikz,
        r"}",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\end{figure}",
    ])


def _standardize_forest_figure(raw: str, *, caption_hint: str, label_hint: str) -> str:
    """Wrap a forest tree in a figure*/adjustbox shell with stable caption/label.

    The LLM is asked to emit a full figure* environment, but is occasionally
    sloppy: missing the figure* wrapper, returning code fences, missing the
    adjustbox, or emitting a caption/label that we want to override. This
    function extracts the forest tree, reapplies the canonical wrapper, and
    guarantees a single stable label.
    """
    text = _extract_latex_body(raw)
    m = re.search(r"\\begin\{forest\}[\s\S]*?\\end\{forest\}", text)
    if not m:
        return ""
    forest_body = m.group(0).strip()
    forest_body = _sanitize_forest_body(forest_body)
    caption = _extract_caption(text, caption_hint)
    label = _stable_label(f"fig-{label_hint}", forest_body)
    return "\n".join([
        r"\begin{figure*}[!htbp]",
        r"  \centering",
        r"  \begin{adjustbox}{max width=\textwidth}",
        forest_body,
        r"  \end{adjustbox}",
        rf"  \caption{{{caption}}}",
        rf"  \label{{{label}}}",
        r"\end{figure*}",
    ])


def _sanitize_forest_body(text: str) -> str:
    r"""Patch common forest-tree mistakes that crash pdflatex.

    Two failure modes seen in practice:

    1. A bare ```` inside a node label (e.g. ``\rotatebox{90}{Foo \\ Bar}``)
       confuses forest's bracket parser and pdflatex reports
       "Missing } inserted" at the closing ``\end{forest}``. Replace such
       ```` with a single space.
    2. A node label that contains a ``,`` outside ``{}`` (typically inside
       a parenthesised qualifier like ``[Explicit stores (vector DB, graph)]``)
       is interpreted by forest as ``label = "Explicit stores (vector DB",
       option = "graph)"``, which crashes pgfkeys. Wrap the offending
       label in ``{...}`` so forest treats the whole bracket content as
       the label.
    """
    text = re.sub(
        r"(\\rotatebox\{[^}]*\}\{)([^{}]*?)\\\\([^{}]*?)\}",
        lambda m: m.group(1) + (m.group(2) + " " + m.group(3)).strip() + "}",
        text,
    )
    text = _brace_forest_unsafe_leaf_labels(text)
    return text


def _brace_forest_unsafe_leaf_labels(text: str) -> str:
    r"""Wrap forest leaf-node labels that contain unsafe top-level commas.

    Targets ``[content]`` whose ``content`` has no nested ``[``/``]`` and
    contains a ``,`` inside a ``(...)`` span (i.e. a parenthesised label
    qualifier). ``content`` is wrapped in ``{...}`` to escape it from
    forest's option parser. Skips content that already starts with ``{``,
    or that contains an ``=`` (options syntax) before the first ``,``
    so genuine ``[label, key=value]`` nodes are left alone.
    """

    def _has_paren_comma(s: str) -> bool:
        return bool(re.search(r"\([^()]*,[^()]*\)", s))

    def _has_top_level_options(s: str) -> bool:
        # Treat the segment up to the first unbraced `,` as the label.
        # If that segment is followed by a `,key=...` tail, this is a
        # node-with-options and we should not brace it.
        depth_paren = 0
        depth_brace = 0
        for i, ch in enumerate(s):
            if ch == "\\" and i + 1 < len(s):
                continue
            if ch == "{":
                depth_brace += 1
            elif ch == "}":
                depth_brace = max(0, depth_brace - 1)
            elif ch == "(":
                depth_paren += 1
            elif ch == ")":
                depth_paren = max(0, depth_paren - 1)
            elif ch == "," and depth_paren == 0 and depth_brace == 0:
                return "=" in s[i + 1:]
        return False

    def _repl(m: re.Match) -> str:
        content = m.group(1)
        stripped = content.strip()
        if not stripped:
            return m.group(0)
        if stripped.startswith("{") and stripped.endswith("}"):
            return m.group(0)
        if not _has_paren_comma(content):
            return m.group(0)
        if _has_top_level_options(content):
            return m.group(0)
        return "[{" + content + "}]"

    return re.sub(r"\[([^\[\]]+)\]", _repl, text)


def _mermaid_block_to_latex(lines: list[str]) -> str:
    kept = lines[:18]
    content = r" \\ ".join(_format_inline_text(line) for line in kept if line.strip())
    if len(lines) > len(kept):
        content += r" \\ \emph{(truncated for LaTeX robustness)}"
    return "\n".join([
        r"\begin{figure}[!htbp]",
        r"\centering",
        r"\fbox{%",
        r"\begin{minipage}{0.94\linewidth}",
        r"\small",
        r"\textbf{Diagram summary from markdown source.}\\",
        content or r"\emph{Mermaid diagram omitted in the LaTeX fallback conversion.}",
        r"\end{minipage}}",
        r"\caption{Mermaid diagram content retained as a textual summary.}",
        r"\end{figure}",
    ])


_HEADING_NUMBER_RE = re.compile(r"^(?:[0-9]+(?:\.[0-9]+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+")
_LIST_ITEM_RE = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:\*\*|\*|_)?\s*Table\s*\d*\s*[:.\-–—]\s*(.+?)\s*(?:\*\*|\*|_)?\s*$",
    re.IGNORECASE,
)


def _clean_heading_title(title: str) -> str:
    title = title.strip().strip("#").strip()
    title = re.sub(r"^\*\*(.+)\*\*$", r"\1", title)
    return _HEADING_NUMBER_RE.sub("", title).strip() or title


def _list_block_to_latex(items: list[tuple[int, str, str]]) -> list[str]:
    """Render (indent, marker, text) list items, nesting by indentation."""
    out: list[str] = []
    stack: list[tuple[int, str]] = []  # (indent, env)

    def _env_for(marker: str) -> str:
        return "enumerate" if marker[0].isdigit() else "itemize"

    for indent, marker, text in items:
        env = _env_for(marker)
        while stack and indent < stack[-1][0]:
            out.append(rf"\end{{{stack.pop()[1]}}}")
        if stack and indent == stack[-1][0] and env != stack[-1][1]:
            out.append(rf"\end{{{stack.pop()[1]}}}")
        if not stack or indent > stack[-1][0]:
            if len(stack) >= 4:  # LaTeX nests at most 4 list levels
                indent = stack[-1][0]
            else:
                out.append(rf"\begin{{{env}}}[leftmargin=*]")
                stack.append((indent, env))
        out.append(r"\item " + _format_inline_text(text))
    while stack:
        out.append(rf"\end{{{stack.pop()[1]}}}")
    return out


def _markdown_to_latex_deterministic(markdown: str) -> str:
    """Deterministic markdown -> LaTeX body conversion (no LLM).

    Handles the markdown subset SEER's writer emits: ``##``-``#####``
    headings (numeric prefixes stripped, the template auto-numbers),
    paragraphs, nested bullet/numbered lists, block quotes, pipe tables
    (fixed p-column tabular), images, display/inline math, inline code,
    numeric citations (``[3]``, ``[[3]](url)``, ``[3, 7]``, ``[3-5]``),
    links, bold/italic, horizontal rules, and ``MERMAIDSLOT`` placeholders,
    which are kept on their own line for the caller to substitute.
    Unicode is left for ``_sanitize_unicode_for_tex`` in the final
    document build.
    """
    text = _strip_citation_hyperlinks(markdown).replace("\r\n", "\n")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    lines = text.splitlines()
    out: list[str] = []
    i = 0
    paragraph: list[str] = []
    pending_caption = ""

    def _flush_paragraph() -> None:
        if not paragraph:
            return
        joined = " ".join(s.strip() for s in paragraph if s.strip()).strip()
        if joined:
            out.append(_format_inline_text(joined))
            out.append("")
        paragraph.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            _flush_paragraph()
            i += 1
            continue

        # Horizontal rules carry no meaning in the LaTeX layout.
        if re.fullmatch(r"(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,}", stripped):
            _flush_paragraph()
            i += 1
            continue

        if stripped.startswith(MERMAID_PLACEHOLDER_PREFIX) and _MERMAID_PLACEHOLDER_RE.fullmatch(stripped):
            _flush_paragraph()
            out.append(stripped)
            out.append("")
            i += 1
            continue

        # Display math block: $$ ... $$ (possibly spanning lines) or \[ ... \].
        if stripped.startswith("$$") or stripped.startswith(r"\["):
            closer = "$$" if stripped.startswith("$$") else r"\]"
            opener_len = 2
            body_first = stripped[opener_len:]
            if closer in body_first:
                _flush_paragraph()
                inner, _, rest = body_first.partition(closer)
                out.append(r"\[" + inner.strip() + r"\]")
                if rest.strip():
                    paragraph.append(rest.strip())
                else:
                    out.append("")
                i += 1
                continue
            j = i + 1
            block = [body_first]
            while j < len(lines) and closer not in lines[j]:
                block.append(lines[j])
                j += 1
            if j < len(lines):
                _flush_paragraph()
                last, _, rest = lines[j].partition(closer)
                block.append(last)
                out.append(r"\[")
                out.extend(b.rstrip() for b in block if b.strip())
                out.append(r"\]")
                if rest.strip():
                    paragraph.append(rest.strip())
                else:
                    out.append("")
                i = j + 1
                continue
            # Unclosed: fall through and treat as prose.

        if stripped.startswith("```"):
            _flush_paragraph()
            fence_lang = stripped[3:].strip().lower()
            block: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i].rstrip())
                i += 1
            if fence_lang == "mermaid":
                out.append(_mermaid_block_to_latex(block))
            elif fence_lang in {"math", "latex", "tex"}:
                out.append(r"\[")
                out.extend(b for b in block if b.strip())
                out.append(r"\]")
            else:
                out.append(r"\begin{quote}")
                out.append(r"\small")
                for code_line in block[:24]:
                    out.append(r"\texttt{" + _escape_tex_text(code_line) + r"}\\")
                if len(block) > 24:
                    out.append(r"\emph{(truncated)}")
                out.append(r"\end{quote}")
            out.append("")
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if m:
            _flush_paragraph()
            level = len(m.group(1))
            title = _format_inline_text(_clean_heading_title(m.group(2)))
            if level <= 2:
                out.append(rf"\section{{{title}}}")
            elif level == 3:
                out.append(rf"\subsection{{{title}}}")
            elif level == 4:
                out.append(rf"\subsubsection{{{title}}}")
            else:
                out.append(rf"\paragraph{{{title}}}")
            out.append("")
            i += 1
            continue

        img_match = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", stripped)
        if img_match:
            _flush_paragraph()
            out.append(_image_to_latex(img_match.group(1), img_match.group(2)))
            out.append("")
            i += 1
            continue

        cap_match = _TABLE_CAPTION_RE.match(stripped)
        if cap_match:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("|"):
                _flush_paragraph()
                pending_caption = cap_match.group(1).strip()
                i = j
                continue

        if stripped.startswith("|"):
            _flush_paragraph()
            tbl_lines = [line]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            caption = pending_caption
            pending_caption = ""
            if not caption:
                j = i
                while j < len(lines) and not lines[j].strip():
                    j += 1
                if j < len(lines):
                    after = _TABLE_CAPTION_RE.match(lines[j].strip())
                    if after:
                        caption = after.group(1).strip()
                        i = j + 1
            out.append(_table_to_latex(tbl_lines, caption=caption))
            out.append("")
            continue

        if _LIST_ITEM_RE.match(line) and not paragraph:
            items: list[tuple[int, str, str]] = []
            while i < len(lines):
                lm = _LIST_ITEM_RE.match(lines[i])
                if lm:
                    indent = len(lm.group(1).expandtabs(4))
                    items.append((indent, lm.group(2), lm.group(3).strip()))
                    i += 1
                    continue
                cont = lines[i]
                if cont.strip() and items and (cont.startswith((" ", "\t")) or not cont.lstrip().startswith(("#", "|", ">", "```", "!["))):
                    if not cont.startswith((" ", "\t")):
                        # A flush-left non-list line ends the list unless it
                        # is a lazy continuation directly after an item.
                        if i > 0 and not lines[i - 1].strip():
                            break
                    ind, mk, prev = items[-1]
                    items[-1] = (ind, mk, prev + " " + cont.strip())
                    i += 1
                    continue
                if not cont.strip():
                    # A blank line inside a list continues it only if the
                    # next non-blank line is another item.
                    j = i + 1
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    if j < len(lines) and _LIST_ITEM_RE.match(lines[j]):
                        i = j
                        continue
                break
            out.extend(_list_block_to_latex(items))
            out.append("")
            continue

        if stripped.startswith(">"):
            _flush_paragraph()
            quote_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(r"\begin{quote}")
            out.append(_format_inline_text(" ".join(q for q in quote_lines if q)))
            out.append(r"\end{quote}")
            out.append("")
            continue

        paragraph.append(stripped)
        i += 1

    _flush_paragraph()
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _markdown_to_latex_fallback(markdown: str) -> str:
    """Kept for backward compatibility; now the deterministic converter."""
    return _markdown_to_latex_deterministic(markdown)


def _extract_longtable_header(body: str) -> str:
    """Pull the (single) header row out of a longtable body.

    longtable repeats the header row inside both ``\\endfirsthead`` and
    ``\\endhead`` zones. We want exactly one copy: prefer ``\\endfirsthead``
    when present, fall back to ``\\endhead``, else return empty string.
    The header row is what sits between ``\\toprule`` and ``\\midrule``
    inside the chosen zone, stripped of its trailing ``\\``.
    """
    for marker in (r"\endfirsthead", r"\endhead"):
        idx = body.find(marker)
        if idx == -1:
            continue
        prefix = body[:idx]
        m = re.search(
            r"\\toprule\s*([\s\S]+?)\s*\\\\\s*\\midrule",
            prefix,
        )
        if m:
            return m.group(1).strip()
    return ""


def _strip_longtable_meta_zones(body: str) -> str:
    """Drop the longtable-specific ``\\endfirsthead``/``\\endhead``/
    ``\\endfoot``/``\\endlastfoot`` zones, leaving only the data rows.

    Strategy: cut everything up to and including the latest of those four
    markers (in document order). When none of them is present, the body
    is returned as-is.
    """
    cut_idx = -1
    for marker in (r"\endlastfoot", r"\endfoot", r"\endhead", r"\endfirsthead"):
        idx = body.rfind(marker)
        if idx != -1:
            end = idx + len(marker)
            if end > cut_idx:
                cut_idx = end
    if cut_idx == -1:
        return body
    return body[cut_idx:]


def _rewrite_longtable_to_tabular(text: str) -> str:
    """Rewrite every ``longtable`` environment as
    ``table*+resizebox+tabular`` with fixed p{<width>cm} columns summing to
    ``TABLE_TEXT_WIDTH_CM``.

    Project policy is ``table*[!htbp]+\\resizebox{\\linewidth}{!}+tabular``
    where each column is a fixed-width ``p{<X>cm}``: fixed p columns let
    long cells wrap onto multiple lines, and the outer ``\\resizebox``
    then snaps the assembled tabular to ``\\linewidth`` exactly. Whenever
    the LLM still emits a ``longtable`` block (or an earlier pipeline
    pass produced one), walk each
    ``\\begin{longtable}{<spec>} ... \\end{longtable}``, lift the caption
    out of the body, drop the ``\\endhead`` / ``\\endfoot`` /
    ``\\endlastfoot`` / ``\\endfirsthead`` zones (and the duplicated
    header rows they wrap), reallocate column widths from cell content
    so each column wraps naturally inside its fixed slice of the 14cm
    text width, and emit the canonical float wrapper.
    """
    begin_marker = r"\begin{longtable}{"
    end_marker = r"\end{longtable}"
    out: list[str] = []
    cursor = 0
    while True:
        start = text.find(begin_marker, cursor)
        if start == -1:
            out.append(text[cursor:])
            return "".join(out)

        out.append(text[cursor:start])
        spec_start = start + len(begin_marker)
        depth = 1
        j = spec_start
        while j < len(text) and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= len(text):
            out.append(text[start:])
            return "".join(out)
        spec = text[spec_start:j]
        end_idx = text.find(end_marker, j + 1)
        if end_idx == -1:
            out.append(text[start:])
            return "".join(out)
        body = text[j + 1:end_idx]
        cursor = end_idx + len(end_marker)

        caption, label = _extract_caption_label(body)

        header_row = _extract_longtable_header(body)
        data_body = _strip_longtable_meta_zones(body)
        data_body = _remove_balanced_command(data_body, "caption")
        data_body = _remove_balanced_command(data_body, "label")
        data_body = re.sub(r"\\(?:toprule|midrule|bottomrule)\s*", "", data_body)
        data_body = re.sub(r"\n\s*\\\\\s*\n", "\n", data_body)
        data_body = data_body.strip("\n").strip()

        n_cols = _count_tabular_columns(spec)
        combined_for_width = data_body
        if header_row:
            combined_for_width = header_row + r" \\" + "\n" + data_body
        rows_for_width = _parse_tabular_body_for_widths(combined_for_width, n_cols)
        if n_cols <= 0:
            n_cols = max((len(r) for r in rows_for_width), default=1)
        widths = (
            _allocate_p_column_widths(rows_for_width, n_cols=n_cols)
            if rows_for_width
            else _equal_p_widths(n_cols)
        )
        col_spec = "".join(f"p{{{w}}}" for w in widths)

        rewritten: list[str] = [r"\begin{table*}[!htbp]", r"\centering"]
        rewritten.append(r"\resizebox{\linewidth}{!}{%")
        rewritten.append(rf"\begin{{tabular}}{{{col_spec}}}")
        rewritten.append(r"\toprule")
        if header_row:
            rewritten.append(header_row + r" \\")
            rewritten.append(r"\midrule")
        if data_body:
            rewritten.append(data_body)
        rewritten.append(r"\bottomrule")
        rewritten.append(r"\end{tabular}%")
        rewritten.append(r"}")
        if caption:
            rewritten.append(rf"\caption{{{caption}}}")
        if label:
            rewritten.append(rf"\label{{{label}}}")
        rewritten.append(r"\end{table*}")
        out.append("\n".join(rewritten))


def _rewrite_tabularx_to_tabular(text: str) -> str:
    """Rewrite every ``tabularx`` environment as
    ``\\resizebox{\\linewidth}{!}{tabular}`` with fixed p{<width>cm}
    columns summing to ``TABLE_TEXT_WIDTH_CM``.

    Project policy is fixed-width p columns wrapped in
    ``\\resizebox{\\linewidth}{!}``: ``tabularx`` is fragile (X columns
    interact badly with ``\\multirow``, ``@{}``, ``\\hsize=`` decorators,
    nested floats, etc.) and we want both the per-cell wrapping that
    ``p{<X>cm}`` provides and the page-width snap that ``\\resizebox``
    provides. Whenever the LLM still emits a ``tabularx`` block,
    reallocate column widths from the cell content so each column wraps
    naturally inside its fixed slice of the 14cm text width, and wrap
    the rebuilt tabular in the canonical ``\\resizebox{\\linewidth}{!}``
    envelope. Anything outside the tabularx env (the surrounding
    ``table*``, captions, labels) is left untouched.
    """
    begin_marker = r"\begin{tabularx}{"
    out: list[str] = []
    cursor = 0
    while True:
        start = text.find(begin_marker, cursor)
        if start == -1:
            out.append(text[cursor:])
            return "".join(out)
        out.append(text[cursor:start])
        width_start = start + len(begin_marker)
        depth = 1
        i = width_start
        while i < len(text) and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if i >= len(text) or i + 1 >= len(text) or text[i + 1] != "{":
            out.append(text[start:])
            return "".join(out)
        spec_start = i + 2
        depth = 1
        j = spec_start
        while j < len(text) and depth > 0:
            ch = text[j]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if j >= len(text):
            out.append(text[start:])
            return "".join(out)
        spec = text[spec_start:j]
        end_idx = text.find(r"\end{tabularx}", j + 1)
        if end_idx == -1:
            out.append(text[start:])
            return "".join(out)
        body = text[j + 1:end_idx]
        cursor = end_idx + len(r"\end{tabularx}")

        n_cols = _count_tabular_columns(spec)
        body_clean = body.strip("\n")
        rows_for_width = _parse_tabular_body_for_widths(body_clean, n_cols)
        if n_cols <= 0:
            n_cols = max((len(r) for r in rows_for_width), default=1)
        widths = (
            _allocate_p_column_widths(rows_for_width, n_cols=n_cols)
            if rows_for_width
            else _equal_p_widths(n_cols)
        )
        col_spec = "".join(f"p{{{w}}}" for w in widths)
        rewritten = [
            r"\resizebox{\linewidth}{!}{%",
            rf"\begin{{tabular}}{{{col_spec}}}",
            body_clean,
            r"\end{tabular}%",
            r"}",
        ]
        out.append("\n".join(rewritten))


_TABULAR_OPEN_RE = re.compile(r"\\begin\{tabular\}\s*\{")

_P_WIDTH_CM_RE = re.compile(r"[pmb]\{\s*([0-9.]+)\s*cm\s*\}")


def _collapse_nested_resizebox(text: str) -> str:
    """Collapse ``\\resizebox{...}{...}{ <ws> \\resizebox{...}{...}{...} <ws> }``
    to the single inner ``\\resizebox`` envelope.

    This pattern arises when the LLM hands us a
    ``\\resizebox{\\linewidth}{!}{ \\begin{tabularx}...\\end{tabularx} }``
    block and ``_rewrite_tabularx_to_tabular`` then wraps the rebuilt
    tabular in another ``\\resizebox{\\linewidth}{!}``. Functionally the
    two layers each snap to ``\\linewidth`` and compose to identity, but
    the nested syntax is ugly and confuses downstream tooling. Walks
    every ``\\resizebox`` occurrence with balanced brace tracking so it
    doesn't accidentally collapse unrelated nested groups.
    """
    marker = r"\resizebox"
    out: list[str] = []
    cursor = 0
    while True:
        idx = text.find(marker, cursor)
        if idx == -1:
            out.append(text[cursor:])
            break
        end_marker = idx + len(marker)
        if end_marker < len(text) and (text[end_marker].isalpha() or text[end_marker] == "@"):
            out.append(text[cursor:end_marker])
            cursor = end_marker
            continue
        p = end_marker
        groups: list[tuple[int, int]] = []
        ok = True
        for _ in range(3):
            while p < len(text) and text[p].isspace():
                p += 1
            if p >= len(text) or text[p] != "{":
                ok = False
                break
            close = _find_matching_brace(text, p)
            if close == -1:
                ok = False
                break
            groups.append((p, close))
            p = close + 1
        if not ok or len(groups) < 3:
            out.append(text[cursor:end_marker])
            cursor = end_marker
            continue
        body_open, body_close = groups[2]
        body = text[body_open + 1:body_close]
        body_stripped = re.sub(r"^\s*%?\s*\n?\s*", "", body)
        body_stripped = re.sub(r"\s*%?\s*\n?\s*$", "", body_stripped)
        if body_stripped.startswith("\\resizebox") and body_stripped.endswith("}"):
            out.append(text[cursor:idx])
            out.append(body_stripped)
            cursor = body_close + 1
            continue
        out.append(text[cursor:body_close + 1])
        cursor = body_close + 1
    collapsed = "".join(out)
    if collapsed != text:
        return _collapse_nested_resizebox(collapsed)
    return collapsed


def _rebuild_p_column_spec(
    spec: str,
    body: str,
    total_cm: float = TABLE_TEXT_WIDTH_CM,
) -> str:
    """Return a column spec that consists solely of p{<width>cm} columns
    summing to roughly ``total_cm``, derived from ``body``'s cell content.

    When ``spec`` already consists of p{<width>cm} columns whose widths
    sum to within 2cm of ``total_cm``, it is returned unchanged so the
    LLM's deliberate per-column proportions are preserved (the outer
    ``\\resizebox{\\linewidth}{!}`` absorbs the small drift). Otherwise
    the spec is rebuilt from cell-content lengths via
    ``_allocate_p_column_widths`` so every column ends up with a
    sensible fixed width and the resizebox scaling factor stays near
    1.0.
    """
    n_cols = _count_tabular_columns(spec)
    if n_cols == 0:
        return spec
    matches = list(_P_WIDTH_CM_RE.finditer(spec))
    if len(matches) == n_cols:
        cm_widths = [float(m.group(1)) for m in matches]
        if abs(sum(cm_widths) - total_cm) <= 2.0 and all(w >= 0.5 for w in cm_widths):
            return spec
    rows = _parse_tabular_body_for_widths(body, n_cols)
    widths = (
        _allocate_p_column_widths(rows, n_cols=n_cols, total_cm=total_cm)
        if rows
        else _equal_p_widths(n_cols, total_cm=total_cm)
    )
    return "".join(f"p{{{w}}}" for w in widths)


def _force_p_columns_in_tabular(
    text: str,
    *,
    total_cm: float = TABLE_TEXT_WIDTH_CM,
) -> str:
    """Ensure every ``\\begin{tabular}{<spec>}`` uses p{<width>cm} columns
    summing to ``total_cm``.

    The prompt asks the LLM to emit fixed-width p columns, but compliance
    is imperfect: leftover bare ``l`` / ``c`` / ``r`` columns, ``X``
    columns, and mis-sized p{<X>cm} widths still appear. This pass walks
    each ``tabular`` env, leaves it untouched when the spec already
    matches policy, and otherwise rebuilds the spec from cell-content
    lengths so the table wraps gracefully at the body font size instead
    of overflowing the page or being shrunk under ``\\resizebox``.
    """
    out: list[str] = []
    cursor = 0
    end_marker = r"\end{tabular}"
    while True:
        m = _TABULAR_OPEN_RE.search(text, cursor)
        if m is None:
            out.append(text[cursor:])
            return "".join(out)
        spec_open = m.end() - 1
        spec_close = _find_matching_brace(text, spec_open)
        if spec_close == -1:
            out.append(text[cursor:])
            return "".join(out)
        end_idx = text.find(end_marker, spec_close + 1)
        if end_idx == -1:
            out.append(text[cursor:])
            return "".join(out)
        spec = text[spec_open + 1:spec_close]
        body = text[spec_close + 1:end_idx]
        out.append(text[cursor:m.start()])
        new_spec = _rebuild_p_column_spec(spec, body, total_cm)
        out.append(r"\begin{tabular}{" + new_spec + "}" + body + end_marker)
        cursor = end_idx + len(end_marker)


def _sanitize_latex_body(text: str) -> str:
    """Repair common LLM-generated LaTeX patterns that break compilation
    or violate the resizebox+p{<X>cm} table policy.

    Recurring failure modes seen in production runs:

    - ``>{\\hsize=0.NN\\hsize ...}p{1.8cm}`` column decorators. ``\\hsize=``
      is meaningful only on tabularx ``X`` columns; on ``p{}`` columns the
      ``array`` package raises "``>{..}`` at wrong position" and the
      document fails to compile. Strip the ``\\hsize=`` segment globally.
    - ``>{\\raggedright}`` etc. missing the trailing ``\\arraybackslash``
      makes row-break ``\\`` silently fail; add it back automatically.
    - Any ``tabularx`` environment. Project policy is
      ``\\resizebox{\\linewidth}{!}`` around a tabular with fixed
      p{<X>cm} columns; X columns are reallocated to p{<X>cm} sized
      from cell content and re-wrapped in the canonical resizebox.
    - Any ``longtable`` environment. Same policy: longtables are
      rewritten to ``table*+resizebox+tabular`` with fixed p{<X>cm}
      columns (longtable itself is not constrained by ``\\resizebox``
      and routinely overflows the text width on wide column specs).
    - Any leftover tabular with bare l/c/r columns or mis-sized p{<X>cm}
      widths is rewritten by ``_force_p_columns_in_tabular`` to fixed
      p{<X>cm} columns summing to ``TABLE_TEXT_WIDTH_CM`` (any
      surrounding ``\\resizebox`` wrapper is preserved).
    """
    text = re.sub(r"\\hsize=[0-9.]+\\hsize\s*", "", text)
    text = re.sub(r">\{\s*\}", "", text)

    def _fix_decorator(m: re.Match) -> str:
        body = m.group(1)
        if (
            re.search(r"\\(raggedright|raggedleft|centering)", body)
            and r"\arraybackslash" not in body
        ):
            body = body.rstrip() + r"\arraybackslash"
        return ">{" + body + "}"

    text = re.sub(r">\{([^}]*)\}", _fix_decorator, text)

    text = _rewrite_tabularx_to_tabular(text)
    text = _rewrite_longtable_to_tabular(text)
    text = _collapse_nested_resizebox(text)
    text = _force_p_columns_in_tabular(text)

    text = re.sub(
        r"\\begingroup\s*\\scriptsize\s*(\\begin\{table\*\}[\s\S]*?\\end\{table\*\})\s*\\endgroup",
        lambda m: m.group(1),
        text,
    )
    text = re.sub(r"%\s*phase4-canonical-longtable\s*\n", "", text)
    return text


def _inject_float_barriers(body_latex: str) -> str:
    """Insert `\\FloatBarrier` before each top-level `\\section{...}`.

    Without barriers, `[!htbp]` floats can still slide to the very end of
    the document when they don't fit on the current page (latex defers them
    to the next eligible page). Adding `\\FloatBarrier` at every section
    boundary forces deferred floats to flush before the next section starts,
    keeping figures and tables close to the source markdown.
    """
    lines = body_latex.splitlines()
    out: list[str] = []
    seen_first = False
    for line in lines:
        if re.match(r"^\s*\\section\{", line):
            if seen_first:
                out.append(r"\FloatBarrier")
            seen_first = True
        out.append(line)
    if seen_first:
        out.append(r"\FloatBarrier")
    return "\n".join(out)


_HEREDOC_RE = re.compile(
    r"^\s*(?:cat|tee|echo)\b[^\n]*<<-?\s*['\"]?(\w+)['\"]?[^\n]*\n([\s\S]*?)^\1\s*$",
    re.MULTILINE,
)
_HEREDOC_OPEN_RE = re.compile(
    r"^\s*(?:cat|tee|echo)\b[^\n]*<<-?\s*['\"]?\w+['\"]?[^\n]*\n",
    re.MULTILINE,
)
_HEREDOC_CLOSE_RE = re.compile(
    r"^\s*(?:ENDOF[A-Z0-9_]*|EOF[A-Z0-9_]*|HERE[A-Z0-9_]*)\s*$",
    re.MULTILINE,
)
_LEADING_PROSE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:I(?:'ll| will| have| am going to| can)|Let me|Sure|Here(?:'s| is)|"
        r"Given the length|Below is|This is)\b[^\n]*\n+",
        re.IGNORECASE,
    ),
)


_TOOL_TAG_LINE_RE = re.compile(
    r"<\s*/?\s*(?:function_calls|invoke|parameter|tool_use|tool_result|tool_code)\b[^>]*>",
    re.IGNORECASE,
)


def _strip_function_call_artifacts(text: str) -> str:
    """Strip fake tool-call wrappers / heredoc envelopes emitted by some LLMs.

    Some models, when asked to produce a long LaTeX chunk, refuse to dump the
    raw text and instead synthesize a tool-use response such as::

        <function_calls>
        <invoke name="execute_command">
        <parameter name="command">cat > /tmp/chunk.tex << 'EOF'
        <ACTUAL LaTeX HERE>
        EOF
        </parameter>
        </invoke>
        </function_calls>

    Strip out the XML scaffolding and the surrounding ``cat << 'EOF'`` /
    ``EOF`` heredoc fence so only the LaTeX content survives. Robust to
    truncated / unbalanced tag pairs (the LLM frequently runs out of tokens
    mid-block, leaving e.g. an unclosed ``<function_calls>`` tail), since
    we operate by deletion rather than by structural rewriting.

    Also drop a leading conversational sentence
    (``I'll convert this markdown ...``) when one appears before the first
    LaTeX command.
    """
    if not text:
        return text
    needs_work = (
        "function_calls" in text.lower()
        or "<invoke" in text.lower()
        or "<parameter" in text.lower()
        or "<<" in text
        or _HEREDOC_CLOSE_RE.search(text) is not None
    )
    if not needs_work:
        return text

    cleaned = _TOOL_TAG_LINE_RE.sub("", text)

    while True:
        m = _HEREDOC_RE.search(cleaned)
        if m is None:
            break
        cleaned = cleaned[:m.start()] + m.group(2) + cleaned[m.end():]

    cleaned = _HEREDOC_OPEN_RE.sub("", cleaned)
    cleaned = _HEREDOC_CLOSE_RE.sub("", cleaned)

    for pat in _LEADING_PROSE_PATTERNS:
        cleaned = pat.sub("", cleaned)

    cleaned = re.sub(r"\n[ \t]+\n", "\n\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


def _extract_latex_body(raw: str) -> str:
    text = (raw or "").strip()
    text = _strip_function_call_artifacts(text)
    text = re.sub(r"^```(?:latex)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.MULTILINE).strip()
    if r"\begin{document}" in text and r"\end{document}" in text:
        text = text.split(r"\begin{document}", 1)[1].split(r"\end{document}", 1)[0]
    drop_patterns = [
        r"\\documentclass(?:\[[^\]]*\])?\{[^}]+\}",
        r"\\usepackage(?:\[[^\]]*\])?\{[^}]+\}",
        r"\\title\{[^}]*\}",
        r"\\author\{[^}]*\}",
        r"\\maketitle",
        r"\\bibliographystyle\{[^}]+\}",
        r"\\bibliography\{[^}]+\}",
    ]
    for pat in drop_patterns:
        text = re.sub(pat, "", text)
    text = re.sub(r"\\begin\{abstract\}[\s\S]*?\\end\{abstract\}", "", text)
    text = _sanitize_latex_body(text)
    return text.strip()


MERMAID_PLACEHOLDER_PREFIX = "MERMAIDSLOT"
_MERMAID_PLACEHOLDER_RE = re.compile(rf"{MERMAID_PLACEHOLDER_PREFIX}\d{{3,}}")


def _split_markdown_by_subsection(body_md: str) -> list[dict]:
    """Split markdown body into ``####``-bounded units for LaTeX conversion.

    Each unit corresponds to the smallest available heading scope: one
    ``#### `` subsubsection if present, otherwise the enclosing ``### ``
    subsection, otherwise the whole ``## `` chapter (when it has no
    ``###``/``####`` children). Higher-level headings that appear with no
    body content between them and the next heading attach to the FIRST
    deeper unit that follows them — so a ``## `` chapter heading rides
    along with the first ``###``/``####`` it contains, and a ``### ``
    subsection heading rides along with the first ``####`` it contains.
    This keeps the LLM aware of the surrounding ``\\section`` /
    ``\\subsection`` context without producing wasted heading-only units.
    Mermaid code fences inside a unit are pulled out and replaced inline
    with ``MERMAIDSLOT<NNN>`` placeholders (alphanumeric so they survive
    ``_escape_tex`` in the fallback path); each placeholder is rendered
    into a forest/figure environment separately and re-injected by the
    caller after LaTeX conversion. The chunk boundary is purely structural
    — one ``####`` (or its closest ancestor when no ``####`` exists) equals
    one LLM call regardless of length — so the model always knows what
    heading level it is inside.
    """
    lines = body_md.replace("\r\n", "\n").splitlines()
    units: list[dict] = []
    current_lines: list[str] = []
    current_mermaids: list[dict] = []
    last_seen_heading = ""
    mermaid_idx = 0

    _heading_only_re = re.compile(r"^(#{2,4})\s+")

    def _heading_level(s: str) -> int:
        mm = _heading_only_re.match(s.strip())
        return len(mm.group(1)) if mm else 0

    def _flush() -> None:
        nonlocal current_lines, current_mermaids
        body = "\n".join(current_lines).strip()
        if not body:
            current_lines = []
            current_mermaids = []
            return
        m = re.search(r"^####\s+(.+)$", body, flags=re.MULTILINE)
        if not m:
            m = re.search(r"^###\s+(.+)$", body, flags=re.MULTILINE)
        if not m:
            m = re.search(r"^##\s+(.+)$", body, flags=re.MULTILINE)
        unit_heading = m.group(1).strip() if m else ""
        units.append({
            "heading": unit_heading,
            "markdown": body,
            "mermaid_blocks": current_mermaids,
        })
        current_lines = []
        current_mermaids = []

    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        m_h4 = re.match(r"^####\s+(.*)$", stripped)
        m_h3 = re.match(r"^###\s+(.*)$", stripped)
        m_h2 = re.match(r"^##\s+(.*)$", stripped)

        if m_h4 or m_h3 or m_h2:
            new_level = 4 if m_h4 else (3 if m_h3 else 2)
            if current_lines:
                non_blank = [l for l in current_lines if l.strip()]
                headings_only = bool(non_blank) and all(
                    _heading_only_re.match(l.strip()) for l in non_blank
                )
                deepest_buffered = (
                    max((_heading_level(l) for l in non_blank), default=0)
                    if headings_only
                    else 0
                )
                if not (headings_only and new_level > deepest_buffered):
                    _flush()
            last_seen_heading = (m_h4 or m_h3 or m_h2).group(1).strip()
            current_lines.append(line)
            i += 1
            continue

        if re.match(r"^`{3,}mermaid\s*$", stripped, flags=re.IGNORECASE):
            block: list[str] = []
            i += 1
            while i < len(lines) and not re.match(r"^`{3,}\s*$", lines[i].strip()):
                block.append(lines[i].rstrip())
                i += 1
            if i < len(lines):
                i += 1
            placeholder = f"{MERMAID_PLACEHOLDER_PREFIX}{mermaid_idx:03d}"
            mermaid_idx += 1
            current_mermaids.append({
                "placeholder": placeholder,
                "code": "\n".join(block).strip(),
                "heading": last_seen_heading,
            })
            current_lines.append("")
            current_lines.append(placeholder)
            current_lines.append("")
            continue

        current_lines.append(line)
        i += 1

    _flush()
    return units


def _strip_heading_numbers(latex: str) -> str:
    """Remove manual numeric prefixes (e.g. '4.3 ') from auto-numbered heading titles.

    The NeurIPS template auto-numbers ``\\section`` / ``\\subsection`` /
    ``\\subsubsection``; if a markdown title literally contains '4.3' it
    survives into ``\\subsection{4.3 Foo}`` and renders as duplicated
    numbering ('X.4.3 4.3 Foo'). The converter prompt already asks the
    LLM to drop these prefixes, but the model is unreliable, so strip them
    here as a safety net.
    """
    return re.sub(
        r"(\\(?:sub){0,2}section\*?)\{(\d+(?:\.\d+)*\.?)\s+([^}]+)\}",
        lambda m: f"{m.group(1)}{{{m.group(3)}}}",
        latex,
    )


async def _llm_mermaid_to_forest(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    survey_title: str,
) -> str:
    user = (
        f"Survey title: {survey_title or 'Survey Report'}\n"
        f"Section title: {section_title or 'Unknown Section'}\n\n"
        "Convert the following Mermaid diagram into one compile-safe `forest` taxonomy figure that fits within two columns.\n"
        "Use the exact figure*/adjustbox/forest skeleton given in the system prompt and only substitute the node tree.\n"
        "Pick a root label that names the diagram or section topic clearly.\n\n"
        "Mermaid source:\n"
        f"```mermaid\n{mermaid_code.strip()}\n```"
    )
    resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {"role": "system", "content": P4_MERMAID_TO_FOREST_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=30720,
    )
    log_llm_response("phase4_mermaid_to_forest", resp, text_preview=200)
    raw = resp.choices[0].message.content or ""
    return _standardize_forest_figure(
        raw,
        caption_hint=_escape_tex(section_title or "Taxonomy from markdown source."),
        label_hint=section_title or "taxonomy",
    )


async def _llm_mermaid_to_image_prompt(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    survey_title: str,
) -> str:
    user = (
        f"Survey title: {survey_title or 'Survey Report'}\n"
        f"Section title: {section_title or 'Unknown Section'}\n\n"
        "Turn the following Mermaid diagram into a prompt for a scientific figure image generator.\n"
        "Keep the same entities and relations, but describe them as a clean vector infographic.\n\n"
        "Mermaid source:\n"
        f"```mermaid\n{mermaid_code.strip()}\n```"
    )
    resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {"role": "system", "content": P4_MERMAID_TO_IMAGE_PROMPT_SYSTEM},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=51200,
    )
    log_llm_response("phase4_mermaid_to_image_prompt", resp, text_preview=180)
    return (resp.choices[0].message.content or "").strip().strip('"')


_ROUTER_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


async def _llm_route_mermaid_backend(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    section_context: str,
    survey_title: str,
    image_api_available: bool,
) -> tuple[str, str]:
    """Ask the mm-router model whether the mermaid block should render as
    a ``forest`` LaTeX tree or as a generated infographic ``image_api``.

    Returns ``(backend, rationale)``. Falls back to ``forest`` whenever the
    router LLM fails, returns unparseable output, or names a backend other
    than ``forest`` / ``image_api`` — and unconditionally returns ``forest``
    when ``image_api_available`` is False, regardless of the router output.
    """
    ctx = (section_context or "").strip()
    if len(ctx) > 4000:
        ctx = ctx[:4000] + "\n... [truncated]"
    user = P4_MERMAID_BACKEND_ROUTER_USER_TEMPLATE.format(
        survey_title=survey_title or "Survey Report",
        section_title=section_title or "Unknown Section",
        image_api_available="yes" if image_api_available else "no",
        section_context=ctx or "(no surrounding context available)",
        mermaid_code=mermaid_code.strip(),
    )
    try:
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system", "content": P4_MERMAID_BACKEND_ROUTER_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            max_tokens=51200,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
    except Exception as e:
        logger.warning(
            "[Phase4] mermaid backend router LLM failed in %s: %s",
            section_title or "unknown section",
            e,
        )
        return "forest", f"router LLM error: {e!s}"
    log_llm_response("phase4_mermaid_backend_router", resp, text_preview=160)
    raw = (resp.choices[0].message.content or "").strip()
    raw_clean = _ROUTER_JSON_FENCE_RE.sub("", raw).strip()
    backend = ""
    rationale = ""
    try:
        obj = json.loads(raw_clean)
        if isinstance(obj, dict):
            backend = str(obj.get("backend") or "").strip().lower()
            rationale = str(obj.get("rationale") or "").strip()
    except Exception:
        start = raw_clean.find("{")
        end = raw_clean.rfind("}")
        if 0 <= start < end:
            try:
                obj = json.loads(raw_clean[start : end + 1])
                if isinstance(obj, dict):
                    backend = str(obj.get("backend") or "").strip().lower()
                    rationale = str(obj.get("rationale") or "").strip()
            except Exception:
                pass
        if not backend:
            m = re.search(r'"backend"\s*:\s*"([^"]+)"', raw_clean)
            if m:
                backend = m.group(1).strip().lower()
                rationale = rationale or "router parsed via regex fallback"
    if backend not in {"forest", "image_api"}:
        backend = "forest"
        rationale = rationale or "router output unparseable; defaulting to forest"
    if not image_api_available and backend == "image_api":
        backend = "forest"
        rationale = (rationale + " | image_api unavailable; forced forest").strip(" |")
    return backend, rationale or "no rationale provided"


async def _try_render_forest(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    survey_title: str,
) -> Optional[str]:
    try:
        forest = await _llm_mermaid_to_forest(
            client,
            model,
            mermaid_code=mermaid_code,
            section_title=section_title,
            survey_title=survey_title,
        )
        if forest.strip():
            return forest.strip()
    except Exception as e:
        logger.warning("[Phase4] mermaid->forest failed in %s: %s", section_title or "unknown section", e)
    return None


async def _try_render_image(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    survey_title: str,
    image_out_dir: Optional[Path],
) -> Optional[str]:
    try:
        from seer.tools.images import generate_image, is_available

        if not is_available():
            return None
        prompt = await _llm_mermaid_to_image_prompt(
            client,
            model,
            mermaid_code=mermaid_code,
            section_title=section_title,
            survey_title=survey_title,
        )
        if not prompt:
            return None
        image_path = await generate_image(prompt, out_dir=image_out_dir)
        if not image_path:
            return None
        alt = section_title or "Diagram from mermaid source"
        return _image_to_latex(alt, image_path)
    except Exception as e:
        logger.warning("[Phase4] mermaid image render failed in %s: %s", section_title or "unknown section", e)
        return None


async def _render_mermaid_block(
    client,
    model: str,
    *,
    mermaid_code: str,
    section_title: str,
    survey_title: str,
    image_out_dir: Optional[Path],
    preferred_backend: str = "forest",
) -> tuple[str, bool, str]:
    """Render one mermaid block, honoring ``preferred_backend``.

    Returns ``(latex, used_fallback, final_backend)`` where ``final_backend``
    is one of ``"forest"``, ``"image_api"``, or ``"mermaid_fence"`` (the
    raw-fence last-ditch fallback). ``used_fallback`` is True iff the final
    backend differs from the preferred one OR the raw fence was emitted.
    """
    preferred = (preferred_backend or "forest").strip().lower()
    if preferred not in {"forest", "image_api"}:
        preferred = "forest"

    primary_fn = _try_render_forest if preferred == "forest" else _try_render_image
    primary_kwargs = dict(
        mermaid_code=mermaid_code,
        section_title=section_title,
        survey_title=survey_title,
    )
    if preferred == "image_api":
        primary_kwargs["image_out_dir"] = image_out_dir

    primary_result = await primary_fn(client, model, **primary_kwargs)
    if primary_result:
        return primary_result, False, preferred

    secondary = "image_api" if preferred == "forest" else "forest"
    secondary_fn = _try_render_image if secondary == "image_api" else _try_render_forest
    secondary_kwargs = dict(
        mermaid_code=mermaid_code,
        section_title=section_title,
        survey_title=survey_title,
    )
    if secondary == "image_api":
        secondary_kwargs["image_out_dir"] = image_out_dir
    secondary_result = await secondary_fn(client, model, **secondary_kwargs)
    if secondary_result:
        return secondary_result, True, secondary

    return _mermaid_block_to_latex(mermaid_code.splitlines()), True, "mermaid_fence"


async def _llm_markdown_chunk_to_latex(
    client,
    model: str,
    *,
    chunk_markdown: str,
    chunk_idx: int,
    n_chunks: int,
) -> str:
    user = (
        f"Chunk {chunk_idx}/{n_chunks}\n\n"
        "Convert the following survey markdown chunk into compile-safe LaTeX body.\n"
        "Preserve the heading hierarchy and the factual content.\n"
        "Use \\cite{refN} for citations.\n"
        "Do not emit any preamble/document/bibliography commands.\n\n"
        "Markdown chunk:\n"
        f"{chunk_markdown}"
    )
    resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {"role": "system", "content": P4_LATEX_CONVERTER_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=81920,
    )
    log_llm_response("phase4_markdown_chunk_to_latex", resp, text_preview=220)
    raw = resp.choices[0].message.content or ""
    return _extract_latex_body(raw)


_POLISH_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE | re.MULTILINE)


def _extract_polished_latex(raw: str, *, fallback: str) -> str:
    """Pull the rewritten LaTeX out of the polisher's JSON response.

    The polish prompt asks the model to return a single JSON object of the
    form ``{"latex": "...", "modification_log": "..."}``. We strip any
    accidental ```json fences, parse it leniently, pull out the ``latex``
    field, and run it through ``_extract_latex_body`` so any stray preamble
    or document scaffolding is cleaned up. If parsing fails for any reason
    we return ``fallback`` (the un-polished chunk) so the pipeline never
    loses content — and never leaks the model's commentary into the
    document — when the polisher misbehaves.
    """
    text = (raw or "").strip()
    if not text:
        return fallback
    candidate = _POLISH_JSON_FENCE_RE.sub("", text).strip()

    def _try_load(payload: str) -> dict | None:
        try:
            obj = json.loads(payload)
        except json.JSONDecodeError:
            return None
        return obj if isinstance(obj, dict) else None

    obj = _try_load(candidate)
    if obj is None:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if 0 <= start < end:
            obj = _try_load(candidate[start:end + 1])
    if obj is None:
        logger.warning("[Phase4] polish response was not valid JSON; keeping unpolished chunk")
        return fallback

    latex_field = obj.get("latex")
    if not isinstance(latex_field, str) or not latex_field.strip():
        logger.warning("[Phase4] polish JSON missing/empty 'latex' field; keeping unpolished chunk")
        return fallback

    cleaned = _extract_latex_body(latex_field)
    return cleaned or fallback


async def _llm_polish_latex_chunk(client, model: str, *, latex_chunk: str) -> str:
    user = (
        "Polish the following LaTeX snippet according to the system instructions.\n"
        "Reply with ONLY a single JSON object of the form "
        '{"latex": "...", "modification_log": "..."} and nothing else '
        "(no prose, no Markdown fences).\n\n"
        "LaTeX snippet:\n"
        f"{latex_chunk}"
    )
    resp = await chat_completions_create(
        client,
        model=model,
        messages=[
            {"role": "system", "content": P4_LATEX_POLISH_SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=0.8,
        max_tokens=81920,
    )
    log_llm_response("phase4_polish_latex_chunk", resp, text_preview=220)
    raw = resp.choices[0].message.content or ""
    return _extract_polished_latex(raw, fallback=latex_chunk)


LATEX_CONVERTER_MODES = ("deterministic", "llm")


def _resolve_latex_converter(mode: Optional[str]) -> str:
    """Pick the markdown->LaTeX converter.

    ``deterministic`` (default) converts prose, lists, tables, math and
    citations with ``_markdown_to_latex_deterministic`` and spends no LLM
    tokens; only Mermaid figures still go through the LLM. ``llm`` restores
    the old per-unit LLM conversion. Override with ``SEER_LATEX_CONVERTER``.
    """
    value = (mode or os.environ.get("SEER_LATEX_CONVERTER") or "deterministic").strip().lower()
    if value not in LATEX_CONVERTER_MODES:
        logger.warning("[Phase4] unknown SEER_LATEX_CONVERTER=%r; using deterministic", value)
        value = "deterministic"
    return value


def _resolve_latex_polish(polish: Optional[bool]) -> bool:
    """LLM polish is off unless asked for (CLI ``--latex-polish`` or
    ``SEER_LATEX_POLISH=1``); it rewrote every unit at temperature 0.8."""
    if polish is not None:
        return bool(polish)
    return os.environ.get("SEER_LATEX_POLISH", "0").strip().lower() in {"1", "true", "yes", "on"}


async def _convert_markdown_body_to_latex(
    body_md: str,
    *,
    on_event,
    survey_title: str,
    image_out_dir: Optional[Path],
    polish_latex: Optional[bool] = None,
    converter: Optional[str] = None,
) -> tuple[str, list[str]]:
    converter = _resolve_latex_converter(converter)
    polish_latex = _resolve_latex_polish(polish_latex)
    logger.info("[Phase4] markdown->LaTeX converter=%s polish=%s", converter, polish_latex)
    client, model = get_latex_client()
    try:
        mm_client, mm_model = get_multimodal_client()
    except Exception as e:
        logger.warning(
            "[Phase4] multimodal router client unavailable (%s); routing all mermaid blocks to forest",
            e,
        )
        mm_client, mm_model = None, ""

    try:
        from seer.tools.images import is_available as _img_available
        image_api_available = bool(_img_available())
    except Exception:
        image_api_available = False

    units = _split_markdown_by_subsection(body_md)
    parts: list[str] = []
    fallbacks: list[str] = []
    total_units = max(1, len(units))
    mermaid_render_counter = 0
    routing_records: list[dict] = []

    for unit_idx, unit in enumerate(units, 1):
        markdown_with_placeholders = unit["markdown"]
        mermaid_blocks = unit["mermaid_blocks"]

        rendered_blocks: dict[str, str] = {}
        for mblock in mermaid_blocks:
            mermaid_render_counter += 1

            if mm_client is not None and image_api_available:
                chosen_backend, rationale = await _llm_route_mermaid_backend(
                    mm_client,
                    mm_model,
                    mermaid_code=mblock["code"],
                    section_title=mblock["heading"],
                    section_context=markdown_with_placeholders,
                    survey_title=survey_title,
                    image_api_available=image_api_available,
                )
            else:
                chosen_backend = "forest"
                rationale = (
                    "image_api unavailable; routing skipped"
                    if mm_client is not None
                    else "mm router client unavailable; routing skipped"
                )

            rendered, used_fallback, final_backend = await _render_mermaid_block(
                client,
                model,
                mermaid_code=mblock["code"],
                section_title=mblock["heading"],
                survey_title=survey_title,
                image_out_dir=image_out_dir,
                preferred_backend=chosen_backend,
            )
            rendered_blocks[mblock["placeholder"]] = rendered.strip()
            if used_fallback:
                fallbacks.append(f"mermaid_{mermaid_render_counter}")

            mermaid_preview = (mblock["code"] or "").strip()
            if len(mermaid_preview) > 400:
                mermaid_preview = mermaid_preview[:400] + "..."
            routing_records.append({
                "mermaid_index": mermaid_render_counter,
                "unit_index": unit_idx,
                "section_heading": mblock["heading"],
                "placeholder": mblock["placeholder"],
                "chosen_backend": chosen_backend,
                "final_backend": final_backend,
                "fallback_used": used_fallback,
                "image_api_available": image_api_available,
                "router_rationale": rationale,
                "mermaid_preview": mermaid_preview,
            })

        used_fallback = False
        if converter == "deterministic":
            converted = _markdown_to_latex_deterministic(markdown_with_placeholders)
        else:
            try:
                converted = await _llm_markdown_chunk_to_latex(
                    client,
                    model,
                    chunk_markdown=markdown_with_placeholders,
                    chunk_idx=unit_idx,
                    n_chunks=total_units,
                )
                if not converted.strip():
                    raise ValueError("empty LaTeX chunk from LLM")
            except Exception as e:
                logger.warning(
                    "[Phase4] unit %d LLM conversion failed: %s; using fallback",
                    unit_idx,
                    e,
                )
                converted = _markdown_to_latex_deterministic(markdown_with_placeholders)
                fallbacks.append(f"unit_{unit_idx}")
                used_fallback = True

        converted = converted.strip()

        for placeholder, rendered_latex in rendered_blocks.items():
            converted = converted.replace(placeholder, rendered_latex)

        polished = False
        if polish_latex and converted and not used_fallback:
            try:
                refined = await _llm_polish_latex_chunk(
                    client,
                    model,
                    latex_chunk=converted,
                )
                if refined.strip():
                    converted = refined.strip()
                    polished = True
            except Exception as e:
                logger.warning(
                    "[Phase4] unit %d polish failed: %s; keeping unpolished version",
                    unit_idx,
                    e,
                )

        converted = _strip_heading_numbers(converted)

        parts.append(converted)
        if callable(on_event):
            try:
                on_event({
                    "kind": "latex_chunk_done",
                    "chunk": unit_idx,
                    "total": total_units,
                    "fallback": used_fallback,
                    "polished": polished,
                    "converter": converter,
                })
            except Exception:
                pass
    merged = "\n\n".join(p for p in parts if p).strip()
    stray = _MERMAID_PLACEHOLDER_RE.findall(merged)
    if stray:
        logger.warning(
            "[Phase4] stripping %d hallucinated mermaid placeholder(s) from final LaTeX: %s",
            len(stray),
            sorted(set(stray))[:10],
        )
        merged = _MERMAID_PLACEHOLDER_RE.sub("", merged)
        merged = re.sub(r"\n{3,}", "\n\n", merged)

    if routing_records and image_out_dir is not None:
        try:
            run_dir = image_out_dir.parent
            run_dir.mkdir(parents=True, exist_ok=True)
            out_path = run_dir / "latex_mermaid2mm.json"
            out_path.write_text(
                json.dumps(
                    {
                        "image_api_available": image_api_available,
                        "router_model": mm_model,
                        "records": routing_records,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            if callable(on_event):
                try:
                    on_event({
                        "kind": "mermaid_routing_saved",
                        "path": str(out_path),
                        "count": len(routing_records),
                    })
                except Exception:
                    pass
        except Exception as e:
            logger.warning("[Phase4] failed to write latex_mermaid2mm.json: %s", e)

    return merged, fallbacks


def _build_tex_document(title: str, abstract: str, body_latex: str) -> str:
    safe_title = _sanitize_unicode_for_tex(_escape_tex(title or "Survey Report"))
    safe_abstract = _sanitize_unicode_for_tex(
        _format_inline_text(abstract or "Abstract unavailable.")
    )
    body_latex = _sanitize_unicode_for_tex(body_latex)
    return rf"""\documentclass{{article}}
\usepackage[preprint]{{neurips_2026}}
\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{hyperref}}
\usepackage{{url}}
\usepackage{{booktabs}}
\usepackage{{amsfonts}}
\usepackage{{amsmath}}
\usepackage{{amssymb}}
\usepackage{{microtype}}
\usepackage{{xcolor}}
\usepackage{{graphicx}}
\usepackage{{float}}
\usepackage{{tabularx}}
\usepackage{{array}}
\usepackage{{enumitem}}
\usepackage{{multirow}}
\usepackage{{adjustbox}}
\usepackage{{placeins}}
\usepackage{{tikz}}
\usetikzlibrary{{positioning,arrows.meta}}
\usepackage{{forest}}

\title{{{safe_title}}}
\author{{Automated Survey Generator}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{safe_abstract}
\end{{abstract}}

{body_latex}

\bibliographystyle{{unsrt}}
\bibliography{{custom}}

\end{{document}}
"""


def _compile_latex(tex_path: Path) -> tuple[bool, Optional[Path], str]:
    cwd = tex_path.parent
    pdf_path = tex_path.with_suffix(".pdf")
    logs: list[str] = []

    latexmk = shutil.which("latexmk")
    if latexmk:
        cmd = [
            latexmk,
            "-pdf",
            "-bibtex",
            "-interaction=nonstopmode",
            tex_path.name,
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            logs.append(proc.stdout)
            logs.append(proc.stderr)
            return pdf_path.exists(), (pdf_path if pdf_path.exists() else None), "\n".join(logs)
        except Exception as e:
            logs.append(f"latexmk failed: {e}")

    pdflatex = shutil.which("pdflatex")
    bibtex = shutil.which("bibtex")
    if not pdflatex:
        logs.append("pdflatex not found in PATH")
        return False, None, "\n".join(logs)

    commands = [
        [pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name],
    ]
    if bibtex:
        commands.append([bibtex, tex_path.stem])
        commands.append([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name])
        commands.append([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name])

    for cmd in commands:
        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
            logs.append(f"$ {' '.join(cmd)}")
            logs.append(proc.stdout)
            logs.append(proc.stderr)
            if proc.returncode != 0:
                return False, None, "\n".join(logs)
        except Exception as e:
            logs.append(f"{cmd[0]} failed: {e}")
            return False, None, "\n".join(logs)
    return pdf_path.exists(), (pdf_path if pdf_path.exists() else None), "\n".join(logs)


async def run_phase4(
    *,
    question: str,
    report_path: Path,
    run_dir: Path,
    title: str = "",
    abstract: str = "",
    used_reference_numbers: Optional[list[int]] = None,
    outline: Outline | None = None,
    db: PaperDB | None = None,
    on_event: Optional[callable] = None,  # type: ignore[valid-type]
    polish_latex: Optional[bool] = None,
    latex_converter: Optional[str] = None,
) -> Phase4Result:
    report_path = Path(report_path).resolve()
    run_dir = Path(run_dir).resolve()
    tex_path = report_path.with_suffix(".tex")
    bib_path = run_dir / "custom.bib"

    if outline is None or db is None:
        outline_loaded, db_loaded = _load_outline_and_db_from_run_dir(run_dir)
        outline = outline or outline_loaded
        db = db or db_loaded

    report_text = report_path.read_text(encoding="utf-8")
    parsed_title, parsed_abstract, body_md = _extract_title_abstract_body(report_text)
    title = title or parsed_title or question
    abstract = abstract or parsed_abstract
    if (not abstract or abstract.startswith("{") or '"abstract' in abstract[:80]) and (run_dir / "abstract.md").exists():
        clean_title, clean_abstract = _load_clean_abstract_from_run_dir(run_dir)
        if clean_title and not title:
            title = clean_title
        if clean_abstract:
            abstract = clean_abstract

    ref_map, _num_to_link, papers_lookup = build_global_ref_map(outline, db)
    resolved_used_numbers = list(used_reference_numbers or [])
    if not resolved_used_numbers:
        resolved_used_numbers = _extract_used_reference_numbers(body_md)
    resolved_used_numbers, missing_used_numbers = _validate_used_reference_numbers(
        resolved_used_numbers,
        ref_map,
    )
    if missing_used_numbers:
        logger.warning(
            "[Phase4] dropping %d citation numbers missing from ref_map: %s",
            len(missing_used_numbers),
            missing_used_numbers[:20],
        )
    bib_text = _build_bib_file(resolved_used_numbers, ref_map, papers_lookup)
    bib_entry_count = len(re.findall(r"(?m)^@misc\{", bib_text))
    if bib_entry_count != len(resolved_used_numbers):
        logger.warning(
            "[Phase4] custom.bib entry count (%d) != used reference count (%d)",
            bib_entry_count,
            len(resolved_used_numbers),
        )

    run_dir.mkdir(parents=True, exist_ok=True)
    if LATEX_STYLE_PATH.exists():
        shutil.copy2(LATEX_STYLE_PATH, run_dir / LATEX_STYLE_PATH.name)
    if callable(on_event):
        try:
            on_event({
                "kind": "phase4_started",
                "report_path": str(report_path),
                "used_refs": len(resolved_used_numbers),
            })
        except Exception:
            pass

    bib_path.write_text(bib_text, encoding="utf-8")
    if callable(on_event):
        try:
            on_event({"kind": "bib_written", "path": str(bib_path), "entries": len(resolved_used_numbers)})
        except Exception:
            pass

    body_latex, fallbacks = await _convert_markdown_body_to_latex(
        body_md,
        on_event=on_event,
        survey_title=title,
        image_out_dir=run_dir / "mm-assets",
        polish_latex=polish_latex,
        converter=latex_converter,
    )
    if not body_latex.strip():
        body_latex = _markdown_to_latex_deterministic(body_md)
        fallbacks.append("full_document")

    body_latex = _inject_float_barriers(body_latex)

    tex_text = _build_tex_document(title=title, abstract=abstract, body_latex=body_latex)
    tex_path.write_text(tex_text, encoding="utf-8")
    if callable(on_event):
        try:
            on_event({"kind": "latex_written", "path": str(tex_path)})
        except Exception:
            pass

    compiled, pdf_path, compile_log = _compile_latex(tex_path)
    if compiled:
        logger.info("[Phase4] PDF compiled: %s", pdf_path)
    else:
        if "pdflatex not found in PATH" in compile_log:
            logger.warning(
                "[Phase4] PDF compilation skipped for %s: pdflatex not found in PATH",
                tex_path.name,
            )
        else:
            logger.warning("[Phase4] PDF compilation failed for %s", tex_path.name)
    if callable(on_event):
        try:
            on_event({
                "kind": "pdf_compiled",
                "compiled": compiled,
                "path": str(pdf_path) if pdf_path else "",
            })
        except Exception:
            pass

    result = Phase4Result(
        tex_path=tex_path,
        bib_path=bib_path,
        pdf_path=pdf_path,
        compiled=compiled,
        used_reference_numbers=resolved_used_numbers,
        used_reference_keys=[f"ref{n}" for n in resolved_used_numbers],
        section_fallbacks=fallbacks,
        compile_log=compile_log,
    )
    save_phase4_artifacts(run_dir, result)
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description="Run phase 4 (markdown -> LaTeX/PDF) for an existing survey run.")
    parser.add_argument("report_path", help="Path to the markdown survey report.")
    parser.add_argument("--question", default="", help="Optional survey question/topic override.")
    args = parser.parse_args()

    report_path = Path(args.report_path).expanduser().resolve()
    run_dir = report_path.parent
    question = args.question or report_path.stem.replace("_", " ")

    result = asyncio.run(
        run_phase4(
            question=question,
            report_path=report_path,
            run_dir=run_dir,
        )
    )
    print(json.dumps({
        "tex_path": str(result.tex_path),
        "bib_path": str(result.bib_path),
        "pdf_path": str(result.pdf_path) if result.pdf_path else "",
        "compiled": result.compiled,
        "used_reference_numbers": result.used_reference_numbers,
        "section_fallbacks": result.section_fallbacks,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
