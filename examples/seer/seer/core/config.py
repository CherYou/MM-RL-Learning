"""Vendored survey support configuration loaded from the local env profile.

The defaults here are tuned for **long-horizon survey runs**: hours-long
search loops, ~1k+ collected papers, and 100+ page reports. They can all be
overridden via environment variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name, "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def _env_str(name: str, default: str = "") -> str:
    v = os.getenv(name, "")
    return v if v else default


@dataclass
class SurveyConfig:
    # ── Shared retrieval & search defaults ───────────────────────────────
    deepxiv_top_k: int = _env_int("SURVEY_DEEPXIV_TOP_K", 5)
    web_top_k: int = _env_int("SURVEY_WEB_TOP_K", 4)
    search_temperature: float = _env_float("SURVEY_SEARCH_TEMPERATURE", 1.0)
    search_max_tokens: int = _env_int("SURVEY_SEARCH_MAX_TOKENS", 2048)
    leaf_min_papers: int = _env_int("SURVEY_LEAF_MIN_PAPERS", 4)

    # ── Parallel section writing & context management ────────────────────
    # DraftLeafAgent context presentation only. The PaperDB, candidate pool,
    # evidence ledger, tool workflow and citation gates remain enabled.
    task_context_enabled: bool = _env_flag("SURVEY_TASK_CONTEXT_ENABLED", True)
    # Process-local DeepSeek policy; default preserves the provider setting.
    deepseek_thinking: str = _env_str("SURVEY_DEEPSEEK_THINKING", "default")
    section_max_tokens: int = _env_int("SURVEY_SECTION_MAX_TOKENS", 4096)
    section_temperature: float = _env_float("SURVEY_SECTION_TEMPERATURE", 0.6)
    section_concurrency: int = _env_int(
        "SURVEY_SECTION_CONCURRENCY",
        _env_int("SURVEY_AUTO_DRAFT_SECTION_CONCURRENCY", 3),
    )
    # Word target per leaf; the prompt biases the writer towards this band.
    section_min_words: int = _env_int("SURVEY_SECTION_MIN_WORDS", 900)
    section_max_words: int = _env_int("SURVEY_SECTION_MAX_WORDS", 1400)
    # Query-aware document-level word budget W_doc (Eq. 5). Set 0 to disable dynamic allocation.
    target_doc_words: int = _env_int("SURVEY_TARGET_DOC_WORDS", 28000)
    framing_words: int = _env_int("SURVEY_FRAMING_WORDS", 2000)
    # How many full-detail papers to inline per section prompt (extra papers
    # only appear by id in the reference index to bound prompt size).
    section_papers_full_detail: int = _env_int("SURVEY_SECTION_PAPERS_FULL_DETAIL", 6)

    # Citation-density controls. Defaults preserve historical behavior; a
    # citation-focused profile can reduce padding and require atomic sourcing.
    # Ablation runs disable this process-locally so citation syntax, coverage,
    # and source support can never reject an otherwise usable section draft.
    citation_validation_enabled: bool = _env_flag(
        "SURVEY_CITATION_VALIDATION_ENABLED", True
    )
    introduction_min_cited_papers: int = _env_int(
        "SURVEY_INTRODUCTION_MIN_CITED_PAPERS", 20
    )
    citation_max_sources_per_claim: int = _env_int(
        "SURVEY_CITATION_MAX_SOURCES_PER_CLAIM", 0
    )
    citation_fallback_max_attempts: int = max(
        1, _env_int("SURVEY_CITATION_FALLBACK_MAX_ATTEMPTS", 2)
    )
    citation_finalize_repair_max_attempts: int = max(
        1, _env_int("SURVEY_CITATION_FINALIZE_REPAIR_MAX_ATTEMPTS", 1)
    )
    # Opt-in escape hatch for experiments where a strict semantic judge may
    # reject every full-body repair. The trace remains explicitly marked.
    citation_preserve_local_fallback_on_grounding_failure: bool = _env_flag(
        "SURVEY_CITATION_PRESERVE_LOCAL_FALLBACK_ON_GROUNDING_FAILURE", True
    )
    # Reuse complete, schema-validated leaf traces from an interrupted Phase 3
    # run (same leaf path, initial papers and model). Enabled by default: a
    # crash/restart must not rewrite leaves that were already finished.
    # Set SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES=0 for a deliberately fresh run.
    draft_resume_successful_traces: bool = _env_flag(
        "SURVEY_DRAFT_RESUME_SUCCESSFUL_TRACES", True
    )
    # Recover the retained evidence and last rejected candidate from a strict
    # fallback failure. This intentionally resumes a partial model trajectory.
    draft_resume_failed_traces: bool = _env_flag(
        "SURVEY_DRAFT_RESUME_FAILED_TRACES", False
    )

    # ── Phase 3: sequential polish pass (cross-section coherence) ───────
    # After parallel drafting, walk leaves in document order and rewrite
    # each one with awareness of every prior section's polished body —
    # cuts redundant paper re-introductions and adds cross-references.
    polish_enabled: bool = _env_flag("SURVEY_POLISH_ENABLED", True)
    # How many prior leaf summaries to include in the polish prompt
    # (rolling window, in document order).
    polish_prior_window: int = _env_int("SURVEY_POLISH_PRIOR_WINDOW", 6)
    polish_summary_words: int = _env_int("SURVEY_POLISH_SUMMARY_WORDS", 80)
    polish_temperature: float = _env_float("SURVEY_POLISH_TEMPERATURE", 0.4)
    polish_max_tokens: int = _env_int("SURVEY_POLISH_MAX_TOKENS", 6144)
    polish_summary_max_tokens: int = _env_int(
        "SURVEY_POLISH_SUMMARY_MAX_TOKENS", 192
    )
    # Use zero-token deterministic extractive digests for rolling-window polish
    # and abstract synthesis instead of 25-50 sequential LLM summary calls.
    polish_extractive_digest: bool = _env_flag(
        "SURVEY_POLISH_EXTRACTIVE_DIGEST", True
    )
    # Polish leaves concurrently, using extractive digests of the preceding
    # *drafts* as the rolling window (requires polish_extractive_digest). Set
    # SURVEY_POLISH_PARALLEL=0 to restore strictly sequential polish.
    polish_parallel: bool = _env_flag("SURVEY_POLISH_PARALLEL", True)
    polish_concurrency: int = _env_int("SURVEY_POLISH_CONCURRENCY", 2)
    # Optional second global chunkwise polish pass. Disabled by default when
    # rolling-window section polish is already active to avoid double-rewriting.
    global_polish_enabled: bool = _env_flag(
        "SURVEY_GLOBAL_POLISH_ENABLED", False
    )
    global_polish_chunk_chars: int = _env_int(
        "SURVEY_GLOBAL_POLISH_CHUNK_CHARS", 60000
    )
    global_polish_temperature: float = _env_float(
        "SURVEY_GLOBAL_POLISH_TEMPERATURE", 0.25
    )
    global_polish_max_tokens: int = _env_int(
        "SURVEY_GLOBAL_POLISH_MAX_TOKENS", 81920
    )

    # ── Phase 3: claim-level citation grounding and repair ──────────────
    # Normal runs screen every citation, semantically judge bounded batches,
    # and recursively split malformed responses. The task-wide call and token
    # limits below prevent unbounded postprocessing cost.
    citation_grounding_enabled: bool = _env_flag(
        "SURVEY_CITATION_GROUNDING_ENABLED", True
    )
    citation_grounding_temperature: float = _env_float(
        "SURVEY_CITATION_GROUNDING_TEMPERATURE", 0.0
    )
    citation_grounding_task_max_calls: int = _env_int(
        "SURVEY_CITATION_GROUNDING_TASK_MAX_CALLS", 160
    )
    citation_grounding_task_max_attempts: int = _env_int(
        "SURVEY_CITATION_GROUNDING_TASK_MAX_ATTEMPTS", 480
    )
    citation_grounding_task_token_budget: int = _env_int(
        "SURVEY_CITATION_GROUNDING_TASK_TOKEN_BUDGET", 800000
    )
    citation_grounding_section_max_calls: int = _env_int(
        "SURVEY_CITATION_GROUNDING_SECTION_MAX_CALLS", 4
    )
    citation_grounding_batch_max_groups: int = _env_int(
        "SURVEY_CITATION_GROUNDING_BATCH_MAX_GROUPS", 5
    )
    citation_grounding_overlap_threshold: float = _env_float(
        "SURVEY_CITATION_GROUNDING_OVERLAP_THRESHOLD", 0.16
    )
    citation_grounding_deterministic_evidence_chars: int = _env_int(
        "SURVEY_CITATION_GROUNDING_DETERMINISTIC_EVIDENCE_CHARS", 1000
    )
    citation_grounding_compact_evidence_chars: int = _env_int(
        "SURVEY_CITATION_GROUNDING_COMPACT_EVIDENCE_CHARS", 900
    )
    citation_grounding_section_judge_max_tokens: int = _env_int(
        "SURVEY_CITATION_GROUNDING_SECTION_JUDGE_MAX_TOKENS", 8192
    )
    citation_grounding_section_verify_max_tokens: int = _env_int(
        "SURVEY_CITATION_GROUNDING_SECTION_VERIFY_MAX_TOKENS", 4096
    )
    citation_grounding_length_retry_attempts: int = _env_int(
        "SURVEY_CITATION_GROUNDING_LENGTH_RETRY_ATTEMPTS", 1
    )
    citation_grounding_json_retry_attempts: int = _env_int(
        "SURVEY_CITATION_GROUNDING_JSON_RETRY_ATTEMPTS", 1
    )
    citation_grounding_length_retry_max_tokens: int = _env_int(
        "SURVEY_CITATION_GROUNDING_LENGTH_RETRY_MAX_TOKENS", 16384
    )
    citation_grounding_alternative_top_k: int = _env_int(
        "SURVEY_CITATION_GROUNDING_ALTERNATIVE_TOP_K", 1
    )
    citation_grounding_alternative_search_top_k: int = _env_int(
        "SURVEY_CITATION_GROUNDING_ALTERNATIVE_SEARCH_TOP_K", 6
    )
    citation_grounding_alternative_evidence_chars: int = _env_int(
        "SURVEY_CITATION_GROUNDING_ALTERNATIVE_EVIDENCE_CHARS", 300
    )
    citation_grounding_unresolved_fallback: str = _env_str(
        "SURVEY_CITATION_GROUNDING_UNRESOLVED_FALLBACK",
        "retain_supported_or_delete",
    )
    # Skip the final-pass semantic judge for sentences whose exact wording and
    # cited papers were already verified as fully supported (leaf finalize
    # gate or an earlier final pass). Changed sentences are always re-judged.
    # Leaves grounded concurrently in the final citation pass.
    citation_grounding_concurrency: int = _env_int(
        "SURVEY_CITATION_GROUNDING_CONCURRENCY", 2
    )
    citation_grounding_skip_verified_sentences: bool = _env_flag(
        "SURVEY_CITATION_GROUNDING_SKIP_VERIFIED_SENTENCES", True
    )
    citation_quality_guard_enabled: bool = _env_flag(
        "SURVEY_CITATION_QUALITY_GUARD_ENABLED", True
    )
    citation_quality_guard_max_deleted_claim_ratio: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MAX_DELETED_CLAIM_RATIO", 0.05
    )
    citation_quality_guard_min_soften_information_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_SOFTEN_INFORMATION_RETENTION", 0.55
    )
    citation_quality_guard_min_report_length_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_REPORT_LENGTH_RETENTION", 0.90
    )
    citation_quality_guard_min_entity_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_ENTITY_RETENTION", 0.90
    )
    citation_quality_guard_min_numeric_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_NUMERIC_RETENTION", 0.80
    )
    citation_quality_guard_min_citation_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_CITATION_RETENTION", 0.70
    )
    citation_quality_guard_min_source_retention: float = _env_float(
        "SURVEY_CITATION_QUALITY_GUARD_MIN_SOURCE_RETENTION", 0.70
    )
    citation_finalize_gate_enabled: bool = _env_flag(
        "SURVEY_CITATION_FINALIZE_GATE_ENABLED", True
    )
    citation_finalize_gate_max_groups: int = _env_int(
        "SURVEY_CITATION_FINALIZE_GATE_MAX_GROUPS", 5
    )

    # ── Phase 3: multimodal content rendering ────────────────────────────
    # When true, scan section bodies for <mm_content type="..." description="..." />
    # markers and replace them with Python-rendered or generated-image assets.
    mm_render_enabled: bool = _env_flag("SURVEY_MM_RENDER_ENABLED", True)
    # Marker policy for section drafts.  Keep one visual by default when it is
    # useful, but do not reject text-only sections; rendering still caps output
    # through mm_max_per_section below.
    mm_min_per_section: int = _env_int("SURVEY_MM_MIN_PER_SECTION", 0)
    # Soft cap per leaf — extra markers beyond this are kept but not rendered
    # (so the report stays readable even if the outline went overboard).
    mm_max_per_section: int = _env_int("SURVEY_MM_MAX_PER_SECTION", 1)
    mm_concurrency: int = _env_int("SURVEY_MM_CONCURRENCY", 2)
    mm_max_tokens: int = _env_int("SURVEY_MM_MAX_TOKENS", 4096)
    mm_temperature: float = _env_float("SURVEY_MM_TEMPERATURE", 0.4)
    # ── Multimodal backend selection ─────────────────────────────────────
    # Comma-separated list of backends the router is allowed to choose from.
    # Recognised: python, image_api. Order does NOT matter;
    # presence/absence acts as a hard whitelist.
    mm_allowed_backends: str = _env_str(
        "SURVEY_MM_ALLOWED_BACKENDS", "python,image_api"
    )
    # Used when (a) the LLM router is disabled, (b) routing fails, or (c)
    # the chosen backend is not in mm_allowed_backends.
    mm_default_backend: str = _env_str("SURVEY_MM_DEFAULT_BACKEND", "python")
    # When true, an LLM router agent picks the best backend per marker
    # based on (type, description, section context). Disabling falls back to
    # a deterministic type→backend mapping (see DEFAULT_TYPE_TO_BACKEND in
    # mm_tools.py).
    mm_router_enabled: bool = _env_flag("SURVEY_MM_ROUTER_ENABLED", True)
    mm_router_temperature: float = _env_float("SURVEY_MM_ROUTER_TEMPERATURE", 0.2)
    mm_router_max_tokens: int = _env_int("SURVEY_MM_ROUTER_MAX_TOKENS", 256)
    # ── External image generation API (OpenAI-compatible images endpoint) ─
    # Leave both base_url and key empty to disable; image_api backend will then
    # fall back to mm_default_backend whenever it is selected.
    mm_image_api_url: str = _env_str("SURVEY_MM_IMAGE_API_URL", "")
    mm_image_api_key: str = _env_str("SURVEY_MM_IMAGE_API_KEY", "")
    mm_image_api_model: str = _env_str("SURVEY_MM_IMAGE_API_MODEL", "gpt-image-1.5")
    mm_image_api_timeout: int = _env_int("SURVEY_MM_IMAGE_API_TIMEOUT", 45)
    # ── MLLM figure reviewer for generated images ────────────────────────
    mm_review_enabled: bool = _env_flag("SURVEY_MM_REVIEW_ENABLED", True)
    mm_review_api_url: str = _env_str("SURVEY_MM_REVIEW_API_URL", "https://api.moonshot.cn/v1")
    mm_review_api_key: str = _env_str("SURVEY_MM_REVIEW_API_KEY", "")
    mm_review_model: str = _env_str("SURVEY_MM_REVIEW_MODEL", "kimi-k2.6")
    mm_review_timeout: int = _env_int("SURVEY_MM_REVIEW_TIMEOUT", 90)
    mm_review_threshold: int = _env_int("SURVEY_MM_REVIEW_THRESHOLD", 30)
    mm_review_max_regen: int = _env_int("SURVEY_MM_REVIEW_MAX_REGEN", 2)

    # ── Retriever (Paper DB hybrid search) ───────────────────────────────
    embedding_api_key: str = _env_str(
        "SURVEY_EMBEDDING_API_KEY",
        os.getenv("DASHSCOPE_API_KEY", "").strip(),
    )
    embedding_base_url: str = _env_str("SURVEY_EMBEDDING_BASE_URL", "")
    embedding_model: str = _env_str("SURVEY_EMBEDDING_MODEL", "text-embedding-v4")
    embedding_batch_size: int = _env_int("SURVEY_EMBEDDING_BATCH", 10)
    embedding_dimension: int = _env_int("SURVEY_EMBEDDING_DIMENSION", 1024)
    prebrowse_per_leaf: int = _env_int("SURVEY_AUTO_PREBROWSE_PER_LEAF", 0)
    prebrowse_concurrency: int = _env_int("SURVEY_AUTO_PREBROWSE_CONCURRENCY", 8)

    # ── Output ───────────────────────────────────────────────────────────
    outputs_root: Path = field(
        default_factory=lambda: Path(
            os.getenv(
                "SURVEY_OUTPUTS_DIR",
                str(Path(__file__).resolve().parents[2] / "outputs" / "survey_runs"),
            )
        )
    )

CONFIG = SurveyConfig()

