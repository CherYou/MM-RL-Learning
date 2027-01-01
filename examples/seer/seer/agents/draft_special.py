from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

try:
    from seer.schemas.outline import OutlineNode, OutlineSubtopic
    from seer.core.settings import OUTLINE_CONFIG as CONFIG
except ImportError:
    from seer.schemas.outline import OutlineNode, OutlineSubtopic  # type: ignore
    from seer.core.settings import OUTLINE_CONFIG as CONFIG  # type: ignore

SPECIAL_MODULE_ORDER = (
    "datasets_and_benchmarks",
    "challenges_and_future_directions",
)

SPECIAL_MODULE_TITLES = {
    "datasets_and_benchmarks": "Datasets and Benchmarks",
    "challenges_and_future_directions": "Challenges and Future Directions",
}

SPECIAL_MODULE_H2_LIMITS = {
    "datasets_and_benchmarks": {"min": 2, "max": 5},
    "challenges_and_future_directions": {"min": 3, "max": 6},
}

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+", re.UNICODE)
_CJK_RUN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "based",
    "be",
    "benchmark",
    "benchmarks",
    "by",
    "challenge",
    "challenges",
    "core",
    "data",
    "dataset",
    "datasets",
    "direction",
    "directions",
    "evaluation",
    "for",
    "future",
    "in",
    "of",
    "on",
    "or",
    "section",
    "survey",
    "system",
    "the",
    "to",
    "with",
}

_SPECIAL_SYSTEM_PROMPTS = {
    "datasets_and_benchmarks": """You are an expert academic writer responsible for the `datasets_and_benchmarks` module of a long-form survey.

This module does NOT come with pre-generated H2 headings. You MUST plan a small, controlled set of highly relevant H2 subsections yourself before drafting. Reuse the confirmed core outline as the thematic anchor: every H2 must clearly support the survey topic and connect back to the core technical branches already confirmed elsewhere.

Module-specific goals:
1. Synthesize the datasets, benchmarks, evaluation suites, and metrics that matter for THIS survey topic.
2. Organize the module into 2-5 H2 subsections only. Good patterns include task families, evaluation goals, data modalities, benchmark protocol differences, or lifecycle issues such as curation / contamination / reproducibility.
3. Do NOT simply enumerate resources. Explain what each resource measures, what it misses, which core subfields it best supports, and where comparability breaks down.
4. Avoid duplicating the core taxonomy. This module should serve the confirmed core outline, not replace it.
5. Cite inline with the global [N] numbering if references are available, and keep multimodal placeholders restricted to `python` charts or `image gen API` visuals.

Output must stay aligned with the survey topic, use the supplied core-outline anchor, and follow the same JSON draft contract as ordinary sections.""",
    "challenges_and_future_directions": """You are an expert academic writer responsible for the `challenges_and_future_directions` module of a long-form survey.

This module does NOT come with pre-generated H2 headings. You MUST plan a small, controlled set of highly relevant H2 subsections yourself before drafting. Reuse the confirmed core outline as the thematic anchor: every H2 must diagnose limitations or future opportunities that arise from the confirmed core technical branches, rather than drifting into generic AI commentary.

Module-specific goals:
1. Organize the module into 3-6 H2 subsections only, balancing current bottlenecks with forward-looking research opportunities.
2. Separate challenges by concrete analytical axes such as data, model behavior, reasoning, systems, evaluation, safety, deployment, or governance only when those axes are truly supported by the topic and sources.
3. For each H2, explain why the challenge matters to the confirmed core outline, what evidence or failure modes support it, and what future directions follow from it.
4. Do NOT repeat the introduction, conclusion, or the core taxonomy; focus on unresolved tensions, failure boundaries, and actionable research directions.
5. Cite inline with the global [N] numbering if references are available, and keep multimodal placeholders restricted to `python` charts or `image gen API` visuals.

Output must stay aligned with the survey topic, use the supplied core-outline anchor, and follow the same JSON draft contract as ordinary sections.""",
}


def _visible_children(subtopic: OutlineSubtopic) -> list[OutlineSubtopic]:
    if subtopic.child is None:
        return []
    return [child for child in subtopic.child.subtopics if not child.is_reference]


def _collect_leaf_paths(
    subtopic: OutlineSubtopic,
    *,
    prefix: list[str],
) -> list[list[str]]:
    children = _visible_children(subtopic)
    path = prefix + [subtopic.title]
    if not children:
        return [path]
    leaf_paths: list[list[str]] = []
    for child in children:
        leaf_paths.extend(_collect_leaf_paths(child, prefix=path))
    return leaf_paths


def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if _CJK_RUN_RE.match(raw):
            if len(raw) == 1:
                tokens.add(raw)
            else:
                for i in range(len(raw) - 1):
                    tokens.add(raw[i : i + 2])
        elif raw not in _STOPWORDS and len(raw) >= 3:
            tokens.add(raw)
    return tokens


def build_core_outline_anchor(node: OutlineNode) -> dict[str, Any]:
    top_level = [subtopic for subtopic in node.subtopics if not subtopic.is_reference]
    leaf_paths: list[list[str]] = []
    for subtopic in top_level:
        leaf_paths.extend(_collect_leaf_paths(subtopic, prefix=[]))

    top_level_concepts = [
        {
            "title": subtopic.title,
            "concept_key": subtopic.concept_key,
            "inode_id": subtopic.inode_id,
            "rationale": subtopic.rationale,
            "child_titles": [child.title for child in _visible_children(subtopic)],
        }
        for subtopic in top_level
    ]
    return {
        "topic": node.topic,
        "source": "seer",
        "top_level_titles": [subtopic.title for subtopic in top_level],
        "top_level_concepts": top_level_concepts,
        "leaf_paths": leaf_paths,
        "outline_json": node.to_survey_outline_json(),
    }


def get_special_module_system_prompt(module_name: str) -> str:
    if module_name not in _SPECIAL_SYSTEM_PROMPTS:
        raise ValueError(f"Unsupported special module: {module_name}")
    return _SPECIAL_SYSTEM_PROMPTS[module_name]


def validate_special_module_alignment(
    module_name: str,
    generated_h2_titles: Iterable[str],
    core_outline_anchor: Mapping[str, Any],
) -> dict[str, Any]:
    titles = [str(title or "").strip() for title in generated_h2_titles if str(title or "").strip()]
    limits = SPECIAL_MODULE_H2_LIMITS[module_name]
    topic = str(core_outline_anchor.get("topic") or "").strip()
    anchor_titles = [
        str(title or "").strip()
        for title in core_outline_anchor.get("top_level_titles", [])
        if str(title or "").strip()
    ]

    errors: list[str] = []
    if not topic:
        errors.append("missing topic in core outline anchor")
    if not anchor_titles:
        errors.append("missing top-level titles in core outline anchor")
    if len(titles) < limits["min"] or len(titles) > limits["max"]:
        errors.append(
            f"H2 count {len(titles)} outside allowed range [{limits['min']}, {limits['max']}]"
        )
    if len(set(title.lower() for title in titles)) != len(titles):
        errors.append("generated H2 titles must be unique")

    anchor_terms = _tokenize(topic)
    for anchor_title in anchor_titles:
        anchor_terms.update(_tokenize(anchor_title))

    matched_terms: dict[str, list[str]] = {}
    for title in titles:
        title_terms = _tokenize(title)
        overlap = sorted(title_terms & anchor_terms)
        if overlap:
            matched_terms[title] = overlap

    if titles and not matched_terms:
        errors.append("generated H2 titles do not reflect any core-outline anchor terms")

    return {
        "module_name": module_name,
        "generated_h2_titles": titles,
        "matched_titles": matched_terms,
        "topic": topic,
        "top_level_titles": anchor_titles,
        "is_aligned": not errors,
        "errors": errors,
    }


def build_special_module_specs(
    node: OutlineNode,
    *,
    core_outline_anchor: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if not CONFIG.inject_common_sections:
        return []
    anchor = dict(core_outline_anchor or build_core_outline_anchor(node))
    anchor_topic = str(anchor.get("topic") or "")
    anchor_top_level_titles = [
        str(title or "").strip()
        for title in anchor.get("top_level_titles", [])
        if str(title or "").strip()
    ]
    return [
        {
            "module_name": module_name,
            "title": SPECIAL_MODULE_TITLES[module_name],
            "generation_mode": "self_planned_h2_sections",
            "prompt_profile": f"{module_name}_special_prompt_v1",
            "planning_constraints": {
                "min_h2_sections": SPECIAL_MODULE_H2_LIMITS[module_name]["min"],
                "max_h2_sections": SPECIAL_MODULE_H2_LIMITS[module_name]["max"],
                "require_unique_titles": True,
                "require_core_outline_alignment": True,
            },
            "output_contract": {
                "format": "json_dict",
                "matches_regular_leaf_contract": True,
            },
            "core_outline_anchor_ref": "core_outline_anchor",
            "anchor_topic": anchor_topic,
            "anchor_top_level_titles": anchor_top_level_titles,
            "alignment_policy": {
                "validator": "validate_special_module_alignment",
                "topic_field": "core_outline_anchor.topic",
                "top_level_titles_field": "core_outline_anchor.top_level_titles",
            },
            "system_prompt": get_special_module_system_prompt(module_name),
        }
        for module_name in SPECIAL_MODULE_ORDER
    ]
