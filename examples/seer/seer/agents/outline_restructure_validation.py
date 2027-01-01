"""Deterministic structural checks for restructured survey outlines."""

from __future__ import annotations

import re
from collections import Counter

try:
    from seer.agents.outline_restructure import extract_headings, get_fixed_sections
except ImportError:  # pragma: no cover - script-style execution
    from seer.agents.outline_restructure import extract_headings, get_fixed_sections


_HEADING_LINE_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_MANUAL_NUMBER_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*[.)]?|[IVXLCDM]+[.)])\s+",
    flags=re.IGNORECASE,
)
_NORMALIZE_TITLE_RE = re.compile(r"[\W_]+", flags=re.UNICODE)


def strip_manual_heading_numbers(md: str) -> tuple[str, list[str]]:
    """Remove display-number prefixes from H2-H4; downstream owns numbering."""
    lines: list[str] = []
    notes: list[str] = []
    for line in md.splitlines():
        match = _HEADING_LINE_RE.match(line.rstrip())
        if not match or len(match.group(1)) == 1:
            lines.append(line.rstrip())
            continue
        title = match.group(2).strip()
        clean_title = _MANUAL_NUMBER_RE.sub("", title).strip()
        if clean_title != title:
            notes.append(f"removed manual number from `{title}`")
        lines.append(f"{match.group(1)} {clean_title}")
    return "\n".join(lines).rstrip() + "\n", notes


def _normalized_title(title: str) -> str:
    return _NORMALIZE_TITLE_RE.sub(" ", title.lower()).strip()


def find_outline_structure_issues(
    md: str,
    output_language: str = "auto",
    require_fixed_sections: bool = True,
) -> list[str]:
    """Return hard structural defects that must block rewrite/finalization."""
    headings = extract_headings(md)
    issues: list[str] = []
    if not headings:
        return ["outline contains no Markdown headings"]

    h1_titles = [title for level, title in headings if level == 1]
    if len(h1_titles) != 1:
        issues.append(f"expected exactly one H1, found {len(h1_titles)}")

    previous_level: int | None = None
    for level, title in headings:
        if previous_level is not None and level > previous_level + 1:
            issues.append(
                f"heading hierarchy jumps from H{previous_level} to H{level} at `{title}`"
            )
        previous_level = level

    counted = Counter(
        _normalized_title(title)
        for level, title in headings
        if level > 1 and _normalized_title(title)
    )
    duplicates = sorted(title for title, count in counted.items() if count > 1)
    if duplicates:
        issues.append("duplicate headings: " + ", ".join(f"`{title}`" for title in duplicates))

    if not require_fixed_sections:
        return issues

    h2_titles = [title for level, title in headings if level == 2]
    leading_h2, trailing_h2 = get_fixed_sections(
        output_language,
        source_text=md,
    )
    expected_leading = list(leading_h2)
    expected_trailing = list(trailing_h2)
    if h2_titles[: len(expected_leading)] != expected_leading:
        issues.append("fixed leading H2 sections are missing, duplicated, or out of order")
    if h2_titles[-len(expected_trailing) :] != expected_trailing:
        issues.append("fixed trailing H2 sections are missing, duplicated, or out of order")
    for fixed in (*leading_h2, *trailing_h2):
        count = h2_titles.count(fixed)
        if count != 1:
            issues.append(f"fixed H2 `{fixed}` must occur once, found {count}")

    return issues
