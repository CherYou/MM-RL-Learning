"""Shared heading helpers for the ReAct outline-restructure agent."""

from __future__ import annotations

import re

from seer.prompts.language import get_fixed_section_titles

try:
    from seer.core.settings import OUTLINE_CONFIG as CONFIG
except ImportError:  # pragma: no cover - script-style execution
    from seer.core.settings import OUTLINE_CONFIG as CONFIG  # type: ignore


LEADING_H2: tuple[str, ...] = (
    "Introduction",
    "Backgrounds and Foundation",
)
TRAILING_H2: tuple[str, ...] = (
    "Benchmarks and Evaluation",
    "Challenges and Future Directions",
    "Conclusion",
)


def get_fixed_sections(
    output_language: str = "auto",
    *,
    source_text: str = "",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    titles = get_fixed_section_titles(output_language, source_text=source_text)
    return titles[:2], titles[2:]

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")


def extract_headings(md_text: str) -> list[tuple[int, str]]:
    """Return (level, title) pairs for #/##/###/#### lines, skipping fences."""
    headings: list[tuple[int, str]] = []
    in_fence = False
    for line in md_text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line.rstrip())
        if not match:
            continue
        level = len(match.group(1))
        title = match.group(2).strip()
        if title:
            headings.append((level, title))
    return headings


def build_outline_title(
    headings: list[tuple[int, str]],
    output_language: str = "auto",
) -> str:
    """Render the padded heading-only skeleton used by the agent."""
    h1_titles = [title for level, title in headings if level == 1]
    title = h1_titles[0] if h1_titles else "Survey"
    body = [(level, heading) for level, heading in headings if 2 <= level <= 4]
    leading_h2, trailing_h2 = get_fixed_sections(
        output_language,
        source_text=title,
    )

    lines: list[str] = [f"# {title}", ""]
    if CONFIG.inject_common_sections:
        for heading in leading_h2:
            lines.extend((f"## {heading}", ""))
    for level, heading in body:
        lines.extend((f"{'#' * level} {heading}", ""))
    if CONFIG.inject_common_sections:
        for heading in trailing_h2:
            lines.extend((f"## {heading}", ""))
    return "\n".join(lines).rstrip() + "\n"
