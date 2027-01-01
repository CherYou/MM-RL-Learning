"""Content-preservation metrics and gates for citation grounding.

The local guard prevents citation scores from improving by deleting claims,
citations, or source-specific detail. Recall/precision and RACE remain external
evaluation requirements because they require benchmark judges.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Iterable

from seer.pipeline.citations import (
    _claim_terms,
    _global_numbers,
    extract_citation_groups,
)
from seer.core.config import CONFIG


_CITATION_RE = re.compile(r"(?<!\[)\[[0-9,\s\u2013\u2014-]+\](?!\])")
_FENCE_RE = re.compile(r"```.*?```", flags=re.S)
_LINK_RE = re.compile(r"!?\[[^\]]*\]\([^)]+\)")
_TAG_RE = re.compile(r"<[^>]+>")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？!?;；])\s*|(?<=\.)\s+"
)
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}")
_NUMBER_RE = re.compile(
    r"(?<![A-Za-z])(?:\d{4}\.\d{4,5}|\d+(?:\.\d+)?(?:\s*[%％×x])?)"
)
_ENTITY_RE = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9+#.-]*|[A-Za-z]+[-_]?\d+[A-Za-z0-9_.-]*)"
    r"(?:\s+(?:[A-Z][A-Za-z0-9+#.-]*|of|for|and|in|on|to)){0,4}\b"
)
_CJK_NAMED_RE = re.compile(r"[《「“]([^》」”]{2,40})[》」”]")
_NON_FACTUAL_PREFIXES = (
    "this section ",
    "this survey ",
    "we discuss ",
    "we review ",
    "we organize ",
    "本节",
    "本文",
    "下文",
)


def _cfg_float(name: str, default: float) -> float:
    try:
        return float(getattr(CONFIG, name, default))
    except (TypeError, ValueError):
        return default


def _plain_text(text: str) -> str:
    value = _FENCE_RE.sub(" ", text or "")
    value = _LINK_RE.sub(" ", value)
    value = _TAG_RE.sub(" ", value)
    value = _CITATION_RE.sub(" ", value)
    value = re.sub(r"[*_~`#>]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def extract_factual_units(text: str) -> list[str]:
    """Return a deterministic, conservative proxy for factual prose units."""
    units: list[str] = []
    in_fence = False
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line or line.startswith("#"):
            continue
        if _TABLE_SEPARATOR_RE.match(line):
            continue
        candidates = (
            [line] if "|" in line else _SENTENCE_SPLIT_RE.split(line)
        )
        for candidate in candidates:
            plain = _plain_text(candidate).strip(" |-:")
            lowered = plain.lower()
            if len(plain) < 12 or candidate.rstrip().endswith(("?", "？")):
                continue
            if any(lowered.startswith(prefix) for prefix in _NON_FACTUAL_PREFIXES):
                continue
            if re.search(r"[A-Za-z0-9\u4e00-\u9fff]", plain):
                units.append(plain)
    return units


def _citation_assignments(text: str) -> list[int]:
    assignments: list[int] = []
    for match in _CITATION_RE.finditer(text or ""):
        assignments.extend(_global_numbers(match.group(0)))
    return assignments


def _multiset_retention(before: Iterable[str], after: Iterable[str]) -> float:
    baseline = Counter(before)
    if not baseline:
        return 1.0
    current = Counter(after)
    kept = sum(min(count, current[item]) for item, count in baseline.items())
    return kept / sum(baseline.values())


def _numbers(text: str) -> list[str]:
    return [re.sub(r"\s+", "", item) for item in _NUMBER_RE.findall(text or "")]


def _entities(text: str) -> list[str]:
    values = [re.sub(r"\s+", " ", item).strip() for item in _ENTITY_RE.findall(text or "")]
    values.extend(match.strip() for match in _CJK_NAMED_RE.findall(text or ""))
    return [item for item in values if len(item) >= 2]


def _information_retention(before: str, after: str) -> float:
    baseline = _claim_terms(_plain_text(before))
    if not baseline:
        return 1.0
    current = _claim_terms(_plain_text(after))
    return len(baseline.intersection(current)) / len(baseline)


def compute_grounding_quality_metrics(
    *,
    before: str,
    after: str,
    records: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    records = list(records)
    factual_before = extract_factual_units(before)
    factual_after = extract_factual_units(after)
    supported_before = sum(
        record.get("status") == "llm_supported" for record in records
    )
    supported_after = sum(
        record.get("status") == "llm_supported"
        or (
            record.get("status") == "repaired"
            and record.get("action") != "delete"
            and bool(str(record.get("revised_text") or "").strip())
        )
        for record in records
    )
    unresolved_after = sum(
        record.get("status") in {"unresolved", "judge_failed", "budget_skipped"}
        for record in records
    )
    deleted = sum(
        record.get("status") == "repaired" and record.get("action") == "delete"
        for record in records
    )
    softened = [
        record for record in records
        if record.get("status") == "repaired" and record.get("action") == "soften"
    ]
    soften_retentions = [
        _information_retention(
            str(record.get("original_text") or ""),
            str(record.get("revised_text") or ""),
        )
        for record in softened
    ]
    before_assignments = _citation_assignments(before)
    after_assignments = _citation_assignments(after)
    factual_denominator = max(1, len(factual_before))
    published_denominator = max(1, len(factual_after))
    cited_factual_after = len(
        extract_factual_units(
            "\n".join(group.text for group in extract_citation_groups(after))
        )
    )
    uncited_after = max(0, len(factual_after) - cited_factual_after)

    return {
        "factual_claim_extraction": (
            "deterministic declarative sentence/table-row proxy; headings, "
            "questions, code fences, and structural narration are excluded"
        ),
        "factual_claims_before": len(factual_before),
        "factual_claims_after": len(factual_after),
        "supported_factual_claims_before": supported_before,
        "supported_factual_claims_after": supported_after,
        "supported_factual_coverage_before": supported_before / factual_denominator,
        "supported_factual_coverage_after": supported_after / factual_denominator,
        "unresolved_cited_claims_after": unresolved_after,
        "uncited_factual_claims_after": uncited_after,
        "unsupported_factual_claim_rate_before": (
            max(0, len(factual_before) - supported_before) / factual_denominator
        ),
        "unsupported_factual_claim_rate_after": (
            max(0, len(factual_after) - supported_after) / published_denominator
        ),
        "deleted_factual_claims": deleted,
        "deleted_factual_claim_ratio": deleted / factual_denominator,
        "softened_claims": len(softened),
        "soften_information_retention": (
            sum(soften_retentions) / len(soften_retentions)
            if soften_retentions else 1.0
        ),
        "citation_assignments_before": len(before_assignments),
        "citation_assignments_after": len(after_assignments),
        "citation_retention": (
            len(after_assignments) / len(before_assignments)
            if before_assignments else 1.0
        ),
        "unique_sources_before": len(set(before_assignments)),
        "unique_sources_after": len(set(after_assignments)),
        "unique_source_retention": (
            len(set(after_assignments)) / len(set(before_assignments))
            if before_assignments else 1.0
        ),
        "report_chars_before": len(before),
        "report_chars_after": len(after),
        "report_length_retention": len(after) / len(before) if before else 1.0,
        "key_entity_retention": _multiset_retention(
            _entities(before), _entities(after)
        ),
        "numeric_retention": _multiset_retention(
            _numbers(before), _numbers(after)
        ),
        "lexical_information_retention": _information_retention(before, after),
    }


def evaluate_local_quality_guard(metrics: dict[str, Any]) -> dict[str, Any]:
    failures: list[str] = []

    def require(condition: bool, name: str) -> None:
        if not condition:
            failures.append(name)

    require(
        metrics["supported_factual_coverage_after"]
        >= metrics["supported_factual_coverage_before"],
        "supported_factual_coverage_decreased",
    )
    require(
        metrics["unsupported_factual_claim_rate_after"]
        <= metrics["unsupported_factual_claim_rate_before"],
        "unsupported_factual_claim_rate_increased",
    )
    thresholds = {
        "deleted_factual_claim_ratio": (
            "<=",
            _cfg_float("citation_quality_guard_max_deleted_claim_ratio", 0.05),
        ),
        "soften_information_retention": (
            ">=",
            _cfg_float(
                "citation_quality_guard_min_soften_information_retention", 0.55
            ),
        ),
        "report_length_retention": (
            ">=",
            _cfg_float("citation_quality_guard_min_report_length_retention", 0.90),
        ),
        "key_entity_retention": (
            ">=",
            _cfg_float("citation_quality_guard_min_entity_retention", 0.90),
        ),
        "numeric_retention": (
            ">=",
            _cfg_float("citation_quality_guard_min_numeric_retention", 0.80),
        ),
        "citation_retention": (
            ">=",
            _cfg_float("citation_quality_guard_min_citation_retention", 0.70),
        ),
        "unique_source_retention": (
            ">=",
            _cfg_float("citation_quality_guard_min_source_retention", 0.70),
        ),
    }
    for name, (operator, threshold) in thresholds.items():
        value = float(metrics[name])
        require(
            value <= threshold if operator == "<=" else value >= threshold,
            f"{name}_{'above' if operator == '<=' else 'below'}_threshold",
        )
    return {
        "passed": not failures,
        "failures": failures,
        "thresholds": {
            name: {"operator": operator, "value": threshold}
            for name, (operator, threshold) in thresholds.items()
        },
        "external_optimization_gate": {
            "status": "required",
            "required_metrics": [
                "citation_recall",
                "citation_precision",
                "race_comprehensiveness",
                "race_readability",
            ],
            "rule": (
                "An optimization may be declared only when external citation "
                "and RACE metrics are present and do not regress beyond their "
                "predeclared uncertainty tolerance."
            ),
        },
    }


def evaluate_optimization_gate(
    *,
    local_guard: dict[str, Any],
    baseline: dict[str, float | int | None],
    candidate: dict[str, float | int | None],
    tolerances: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Require citation, content-retention, and RACE metrics simultaneously."""
    tolerances = tolerances or {}
    higher_is_better = (
        "citation_recall",
        "citation_precision",
        "race_comprehensiveness",
        "race_readability",
    )
    required_local_metrics = (
        "supported_factual_coverage_after",
        "unsupported_factual_claim_rate_after",
        "deleted_factual_claim_ratio",
        "soften_information_retention",
        "citation_assignments_after",
        "unique_sources_after",
        "report_length_retention",
        "key_entity_retention",
        "numeric_retention",
    )
    missing = [
        name
        for name in higher_is_better
        if baseline.get(name) is None or candidate.get(name) is None
    ]
    metrics = local_guard.get("metrics") or {}
    missing.extend(
        name for name in required_local_metrics if metrics.get(name) is None
    )
    failures = list(local_guard.get("failures") or [])
    if not local_guard.get("passed", False):
        failures.append("local_content_guard_failed")
    if not local_guard.get("output_applied", True):
        failures.append("grounding_output_not_applied")
    if not local_guard.get("grounding_complete", False):
        failures.append("grounding_has_unresolved_groups")
    for name in higher_is_better:
        if name in missing:
            continue
        before = float(baseline[name])
        after = float(candidate[name])
        tolerance = max(0.0, float(tolerances.get(name, 0.0)))
        if after < before - tolerance:
            failures.append(f"{name}_regressed")
    status = "incomplete" if missing else ("passed" if not failures else "rejected")
    return {
        "passed": status == "passed",
        "status": status,
        "missing_metrics": sorted(set(missing)),
        "failures": list(dict.fromkeys(failures)),
        "baseline": baseline,
        "candidate": candidate,
        "tolerances": tolerances,
        "local_metrics": {
            name: metrics.get(name) for name in required_local_metrics
        },
    }
