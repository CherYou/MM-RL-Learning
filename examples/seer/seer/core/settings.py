"""Configuration for the survey auto agent.

All settings are read from environment variables after ``env_loader`` has
selected the local survey env file. Outline generation and draft writing have
separate dataclasses, but they share the parsing helpers and naming scheme here.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from seer.core import env as env_loader  # noqa: F401
except ImportError:
    from seer.core import env as env_loader  # type: ignore # noqa: F401


def _read_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _read_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _read_bool(name: str, default: bool) -> bool:
    value = str(os.getenv(name, "1" if default else "0")).strip().lower()
    return value in {"1", "true", "yes", "on"}


def _read_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return default
    values = tuple(part.strip() for part in raw.split(",") if part.strip())
    return values or default


@dataclass(frozen=True)
class OutlineAgentConfig:
    max_rounds: int = 8
    min_depth: int = 1
    max_depth: int = 3
    search_temperature: float = 0.4
    search_max_tokens: int = 40960
    force_submit_max_tokens: int = 16384

    enable_deepxiv_search: bool = False
    deepxiv_top_k: int = 8
    web_top_k: int = 5
    db_overview_max_n: int = 24
    child_concurrency: int = 3
    max_expanded_children_per_node: int = 2
    max_total_leaves: int = 30
    max_planning_calls: int = 10
    min_evidence_papers_to_expand: int = 10
    min_evidence_papers_to_expand_deep: int = 16
    evidence_density_guard_min_db_size: int = 20
    auto_finalize_on_ready_critique: bool = True

    min_subtopics: int = 4
    max_subtopics: int = 8
    min_papers_per_subtopic: int = 4
    min_recent_papers_per_subtopic: int = 2
    min_academic_papers_per_subtopic: int = 3
    min_total_browses: int = 3
    min_browsed_papers_per_subtopic: int = 1
    max_paper_reuse_per_level: int = 2
    recent_year_window: int = 4

    non_leaf_min_papers_per_subtopic: int = 1
    non_leaf_min_recent_papers_per_subtopic: int = 0
    non_leaf_min_academic_papers_per_subtopic: int = 1
    non_leaf_min_browsed_papers_per_subtopic: int = 0
    non_leaf_min_total_browses: int = 0

    concept_judge_enabled: bool = True
    concept_judge_max_tokens: int = 2048
    strict_parent_review: bool = True
    max_adjudication_rounds: int = 3
    adjudication_max_tokens: int = 6144
    relevance_judge_enabled: bool = True
    relevance_judge_max_tokens: int = 1024
    relevance_min_keep: int = 3
    inject_common_sections: bool = True
    trace_write_enabled: bool = True


@dataclass(frozen=True)
class DraftAgentConfig:
    max_rounds: int = 8
    closeout_rounds: int = 3
    external_evidence_enabled: bool = True
    temperature: float = 0.2
    max_tokens: int = 40960
    db_overview_max_n: int = 80
    section_concurrency: int = 3
    trace_write_enabled: bool = True
    full_draft_filename: str = "full_draft.json"
    core_modules_order: tuple[str, ...] = ("abstract", "introduction", "conclusion")

    # Compatibility properties for the original draft config field names.
    @property
    def draft_max_rounds(self) -> int:
        return self.max_rounds

    @property
    def draft_temperature(self) -> float:
        return self.temperature

    @property
    def draft_max_tokens(self) -> int:
        return self.max_tokens


def load_outline_config() -> OutlineAgentConfig:
    return OutlineAgentConfig(
        max_rounds=_read_int("SURVEY_AUTO_MAX_ROUNDS", 8),
        min_depth=_read_int("SURVEY_AUTO_MIN_DEPTH", 1),
        max_depth=_read_int("SURVEY_AUTO_MAX_DEPTH", 3),
        search_temperature=_read_float("SURVEY_AUTO_TEMPERATURE", 0.4),
        search_max_tokens=_read_int("SURVEY_AUTO_MAX_TOKENS", 40960),
        force_submit_max_tokens=_read_int("SURVEY_AUTO_FORCE_SUBMIT_MAX_TOKENS", 16384),
        enable_deepxiv_search=_read_bool("SURVEY_AUTO_ENABLE_DEEPXIV_SEARCH", False),
        deepxiv_top_k=_read_int("SURVEY_AUTO_DEEPXIV_TOP_K", 8),
        web_top_k=_read_int("SURVEY_AUTO_WEB_TOP_K", 5),
        db_overview_max_n=_read_int("SURVEY_AUTO_DB_OVERVIEW_MAX_N", 24),
        child_concurrency=_read_int("SURVEY_AUTO_CHILD_CONCURRENCY", 3),
        max_expanded_children_per_node=_read_int("SURVEY_AUTO_MAX_EXPANDED_CHILDREN_L2", 2),
        max_total_leaves=_read_int("SURVEY_AUTO_MAX_TOTAL_LEAVES", 30),
        max_planning_calls=_read_int("SURVEY_AUTO_MAX_PLANNING_CALLS", 10),
        min_evidence_papers_to_expand=_read_int(
            "SURVEY_AUTO_MIN_EVIDENCE_PAPERS_TO_EXPAND", 10
        ),
        min_evidence_papers_to_expand_deep=_read_int(
            "SURVEY_AUTO_MIN_EVIDENCE_PAPERS_TO_EXPAND_DEEP", 16
        ),
        evidence_density_guard_min_db_size=_read_int(
            "SURVEY_AUTO_EVIDENCE_GUARD_MIN_DB_SIZE", 20
        ),
        auto_finalize_on_ready_critique=_read_bool("SURVEY_AUTO_FINALIZE_ON_READY_CRITIQUE", True),
        min_subtopics=_read_int("SURVEY_AUTO_MIN_SUBTOPICS", 4),
        max_subtopics=_read_int("SURVEY_AUTO_MAX_SUBTOPICS", 8),
        min_papers_per_subtopic=_read_int("SURVEY_AUTO_MIN_PAPERS_PER_SUBTOPIC", 4),
        min_recent_papers_per_subtopic=_read_int("SURVEY_AUTO_MIN_RECENT_PAPERS", 2),
        min_academic_papers_per_subtopic=_read_int("SURVEY_AUTO_MIN_ACADEMIC_PAPERS", 3),
        min_total_browses=_read_int("SURVEY_AUTO_MIN_TOTAL_BROWSES", 3),
        min_browsed_papers_per_subtopic=_read_int("SURVEY_AUTO_MIN_BROWSED_PER_SUBTOPIC", 1),
        max_paper_reuse_per_level=_read_int("SURVEY_AUTO_MAX_PAPER_REUSE", 2),
        recent_year_window=_read_int("SURVEY_AUTO_RECENT_YEAR_WINDOW", 4),
        non_leaf_min_papers_per_subtopic=_read_int("SURVEY_AUTO_NON_LEAF_MIN_PAPERS", 1),
        non_leaf_min_recent_papers_per_subtopic=_read_int(
            "SURVEY_AUTO_NON_LEAF_MIN_RECENT_PAPERS", 0
        ),
        non_leaf_min_academic_papers_per_subtopic=_read_int(
            "SURVEY_AUTO_NON_LEAF_MIN_ACADEMIC_PAPERS", 1
        ),
        non_leaf_min_browsed_papers_per_subtopic=_read_int(
            "SURVEY_AUTO_NON_LEAF_MIN_BROWSED_PER_SUBTOPIC", 0
        ),
        non_leaf_min_total_browses=_read_int("SURVEY_AUTO_NON_LEAF_MIN_TOTAL_BROWSES", 0),
        concept_judge_enabled=_read_bool("SURVEY_AUTO_CONCEPT_JUDGE_ENABLED", True),
        concept_judge_max_tokens=_read_int("SURVEY_AUTO_CONCEPT_JUDGE_MAX_TOKENS", 2048),
        strict_parent_review=_read_bool("SURVEY_AUTO_STRICT_PARENT_REVIEW", True),
        max_adjudication_rounds=_read_int("SURVEY_AUTO_MAX_ADJUDICATION_ROUNDS", 3),
        adjudication_max_tokens=_read_int("SURVEY_AUTO_ADJUDICATION_MAX_TOKENS", 6144),
        relevance_judge_enabled=_read_bool("SURVEY_AUTO_RELEVANCE_JUDGE_ENABLED", True),
        relevance_judge_max_tokens=_read_int("SURVEY_AUTO_RELEVANCE_JUDGE_MAX_TOKENS", 1024),
        relevance_min_keep=_read_int("SURVEY_AUTO_RELEVANCE_MIN_KEEP", 3),
        inject_common_sections=_read_bool("SURVEY_AUTO_INJECT_COMMON_SECTIONS", True),
        trace_write_enabled=_read_bool("SURVEY_AUTO_TRACE_WRITE", True),
    )


def load_draft_config() -> DraftAgentConfig:
    return DraftAgentConfig(
        max_rounds=_read_int("SURVEY_AUTO_DRAFT_MAX_ROUNDS", 8),
        closeout_rounds=_read_int("SURVEY_AUTO_DRAFT_CLOSEOUT_ROUNDS", 3),
        external_evidence_enabled=_read_bool(
            "SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED", True
        ),
        temperature=_read_float("SURVEY_AUTO_DRAFT_TEMPERATURE", 0.2),
        max_tokens=_read_int("SURVEY_AUTO_DRAFT_MAX_TOKENS", 40960),
        db_overview_max_n=_read_int(
            "SURVEY_AUTO_DRAFT_DB_OVERVIEW_MAX_N",
            _read_int("SURVEY_AUTO_DB_OVERVIEW_MAX_N", 80),
        ),
        section_concurrency=_read_int("SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY", 3),
        trace_write_enabled=_read_bool(
            "SURVEY_AUTO_DRAFT_TRACE_WRITE",
            _read_bool("SURVEY_AUTO_TRACE_WRITE", True),
        ),
        full_draft_filename=str(
            os.getenv("SURVEY_AUTO_DRAFT_FILENAME", "full_draft.json")
        ).strip()
        or "full_draft.json",
        core_modules_order=_read_csv(
            "SURVEY_AUTO_DRAFT_CORE_MODULES",
            ("abstract", "introduction", "conclusion"),
        ),
    )


OUTLINE_CONFIG = load_outline_config()
DRAFT_CONFIG = load_draft_config()

# Backward-compatible type names used by early seer modules.
AutoOutlineConfig = OutlineAgentConfig
AutoDraftConfig = DraftAgentConfig
