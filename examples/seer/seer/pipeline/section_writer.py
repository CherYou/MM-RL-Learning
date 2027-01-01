"""Backward-compatible re-exports for draft post-processing helpers.

Prefer importing from :mod:`draft_postprocess` in new code.
"""

from __future__ import annotations

from seer.pipeline.postprocess import (  # noqa: F401
    _add_hyperlinks,
    _build_reference_list,
    build_global_ref_map,
    generate_title,
    generate_title_and_abstract,
    generate_abstract,
    papers_to_flat_lookup,
    polish_leaf,
    summarize_leaf,
)

__all__ = [
    "_add_hyperlinks",
    "_build_reference_list",
    "build_global_ref_map",
    "generate_title",
    "generate_title_and_abstract",
    "generate_abstract",
    "papers_to_flat_lookup",
    "polish_leaf",
    "summarize_leaf",
]
