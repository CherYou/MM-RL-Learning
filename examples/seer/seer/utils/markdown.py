"""Shared markdown preprocessing helpers.

These functions were previously duplicated between ``outline_restructure.py``
and ``outline_restructure_agent.py``.
"""

from __future__ import annotations

import re


_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*```")


def strip_code_fence(text: str) -> str:
    """If the model wrapped the output in a code fence, peel it."""
    s = text.strip()
    if not s.startswith("```"):
        return s
    lines = s.splitlines()
    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def keep_only_headings(text: str) -> str:
    """Defensive filter: keep heading lines and the blank separators around them.

    Skips content inside fenced code blocks.
    """
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if _HEADING_RE.match(line.rstrip()) or not line.strip():
            out.append(line.rstrip())
    cleaned: list[str] = []
    prev_blank = False
    for line in out:
        is_blank = not line
        if is_blank and prev_blank:
            continue
        cleaned.append(line)
        prev_blank = is_blank
    return "\n".join(cleaned).strip() + "\n"
