"""Budgeted section-level citation grounding for normal draft runs."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from seer.pipeline.citations import (
    CitationGroup,
    _GLOBAL_CITATION_RE,
    _claim_terms,
    _ensure_reference,
    _global_numbers,
    _number_to_paper,
    _parse_json_object,
    _response_text,
    cited_sentence_identity,
    extract_citation_groups,
    is_sentence_verified,
    mark_sentence_verified,
    find_uncited_material_claims,
    select_evidence,
    source_quality,
)
from seer.core.config import CONFIG
from seer.schemas.outline import OutlineLeaf
from seer.retrieval.paper_db import Paper, PaperDB
from seer.core.token_usage import normalize_response_usage
from seer.utils.llm import chat_completions_create, log_llm_response


AUDIT_STATUSES = {
    "llm_supported",
    "repaired",
    "unresolved",
    "budget_skipped",
    "judge_failed",
}
_VERDICTS = {
    "s": "supported",
    "supported": "supported",
    "p": "partially_supported",
    "partial": "partially_supported",
    "partially_supported": "partially_supported",
    "u": "unsupported",
    "unsupported": "unsupported",
    "?": "unknown",
    "unknown": "unknown",
}
_ACTIONS = {"keep", "split", "replace_source", "soften", "delete"}
_NUMBER_OR_DATE_RE = re.compile(
    r"\d|%|percent|percentage|year|month|day|世纪|年代|年|月|日|百分",
    flags=re.I,
)
_COMPOUND_RE = re.compile(
    r"[;；]|\b(?:and|but|while|whereas|respectively)\b|"
    r"(?:并且|而且|但是|同时|分别|一方面|另一方面|不仅|以及)",
    flags=re.I,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"[;；]+|\s+(?:and|but|while|whereas)\s+|"
    r"(?<=[，,])\s*(?=(?:并且|而且|但是|同时|其中|而|但))",
    flags=re.I,
)
_PLACEHOLDER_RE = re.compile(r"\[\[paper:(.+?)\]\]")
_ALT_PLACEHOLDER_RE = re.compile(r"\[\[alt:([^\]]+)\]\]")


@dataclass
class CitationGroundingBudget:
    """Shared hard budget for one report's selective citation processing."""

    max_calls: int = field(
        default_factory=lambda: CONFIG.citation_grounding_task_max_calls
    )
    max_attempts: int = field(
        default_factory=lambda: CONFIG.citation_grounding_task_max_attempts
    )
    max_tokens: int = field(
        default_factory=lambda: CONFIG.citation_grounding_task_token_budget
    )
    max_calls_per_section: int = field(
        default_factory=lambda: CONFIG.citation_grounding_section_max_calls
    )
    calls_used: int = 0
    attempts_used: int = 0
    truncated_attempts: int = 0
    tokens_charged: int = 0
    reported_tokens: int = 0
    estimated_tokens: int = 0
    section_calls: Counter[str] = field(default_factory=Counter)
    skip_reasons: Counter[str] = field(default_factory=Counter)

    @staticmethod
    def estimate_tokens(messages: list[dict[str, str]], max_tokens: int) -> int:
        serialized = json.dumps(messages, ensure_ascii=False, separators=(",", ":"))
        ascii_chars = sum(ord(char) < 128 for char in serialized)
        non_ascii_chars = len(serialized) - ascii_chars
        prompt_estimate = math.ceil(ascii_chars / 4) + non_ascii_chars
        return prompt_estimate + max(1, int(max_tokens))

    def begin(
        self,
        *,
        section: str,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> tuple[int, str]:
        estimate = self.estimate_tokens(messages, max_tokens)
        if self.section_calls[section] >= self.max_calls_per_section:
            reason = "section_call_limit"
        elif self.calls_used >= self.max_calls:
            reason = "task_call_limit"
        elif self.attempts_used >= self.max_attempts:
            reason = "task_attempt_limit"
        elif self.tokens_charged + estimate > self.max_tokens:
            reason = "task_token_budget"
        else:
            self.calls_used += 1
            self.attempts_used += 1
            self.section_calls[section] += 1
            self.estimated_tokens += estimate
            return estimate, ""
        self.skip_reasons[reason] += 1
        return estimate, reason

    def begin_retry(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int,
    ) -> tuple[int, str]:
        estimate = self.estimate_tokens(messages, max_tokens)
        if self.attempts_used >= self.max_attempts:
            reason = "task_attempt_limit"
        elif self.tokens_charged + estimate > self.max_tokens:
            reason = "task_token_budget"
        else:
            self.attempts_used += 1
            self.estimated_tokens += estimate
            return estimate, ""
        self.skip_reasons[reason] += 1
        return estimate, reason

    def finish(self, response: Any, estimate: int) -> None:
        usage = normalize_response_usage(response) if response is not None else {}
        actual = int(usage.get("total_tokens") or 0)
        if actual:
            self.reported_tokens += actual
            self.tokens_charged += actual
        else:
            self.tokens_charged += estimate


    @classmethod
    def from_snapshot(
        cls, payload: dict[str, Any] | None
    ) -> "CitationGroundingBudget":
        if not payload:
            return cls()
        budget = cls(
            max_calls=int(
                payload.get("max_calls")
                or CONFIG.citation_grounding_task_max_calls
            ),
            max_attempts=int(
                payload.get("max_attempts")
                or CONFIG.citation_grounding_task_max_attempts
            ),
            max_tokens=int(
                payload.get("max_tokens")
                or CONFIG.citation_grounding_task_token_budget
            ),
            max_calls_per_section=int(
                payload.get("max_calls_per_section")
                or CONFIG.citation_grounding_section_max_calls
            ),
        )
        budget.calls_used = int(payload.get("calls_used") or 0)
        budget.attempts_used = int(payload.get("attempts_used") or 0)
        budget.truncated_attempts = int(payload.get("truncated_attempts") or 0)
        budget.tokens_charged = int(payload.get("tokens_charged") or 0)
        budget.reported_tokens = int(payload.get("reported_tokens") or 0)
        budget.estimated_tokens = int(payload.get("estimated_tokens") or 0)
        budget.section_calls.update(payload.get("section_calls") or {})
        budget.skip_reasons.update(payload.get("skip_reasons") or {})
        return budget

    def snapshot(self) -> dict[str, Any]:
        return {
            "max_calls": self.max_calls,
            "max_attempts": self.max_attempts,
            "max_tokens": self.max_tokens,
            "max_calls_per_section": self.max_calls_per_section,
            "calls_used": self.calls_used,
            "attempts_used": self.attempts_used,
            "truncated_attempts": self.truncated_attempts,
            "tokens_charged": self.tokens_charged,
            "reported_tokens": self.reported_tokens,
            "estimated_tokens": self.estimated_tokens,
            "remaining_calls": max(0, self.max_calls - self.calls_used),
            "remaining_attempts": max(0, self.max_attempts - self.attempts_used),
            "remaining_tokens": max(0, self.max_tokens - self.tokens_charged),
            "section_calls": dict(self.section_calls),
            "skip_reasons": dict(self.skip_reasons),
        }


def _strip_citations(text: str) -> str:
    return " ".join(_GLOBAL_CITATION_RE.sub("", text or "").split())


def split_atomic_claims(group: CitationGroup) -> list[dict[str, Any]]:
    """Split citation-bearing text and preserve local citation placement."""
    raw_pieces = [
        piece.strip(" ,，")
        for piece in _CLAUSE_SPLIT_RE.split(group.text)
        if _strip_citations(piece).strip()
    ]
    if not raw_pieces:
        raw_pieces = [group.text]
    local_numbers = [_global_numbers(piece) for piece in raw_pieces]
    claims: list[dict[str, Any]] = []
    for index, piece in enumerate(raw_pieces):
        numbers = local_numbers[index]
        if not numbers:
            numbers = next(
                (
                    candidate
                    for candidate in local_numbers[index + 1 :]
                    if candidate
                ),
                [],
            )
        if not numbers:
            numbers = list(group.citation_numbers)
        claims.append(
            {
                "claim_id": f"{group.group_id}-c{index + 1:02d}",
                "text": _strip_citations(piece),
                "citation_numbers": list(dict.fromkeys(numbers)),
            }
        )
    return claims


def _overlap_ratio(claim: str, evidence: str) -> float:
    claim_terms = _claim_terms(claim)
    if not claim_terms:
        return 0.0
    return len(claim_terms.intersection(_claim_terms(evidence))) / len(claim_terms)


def deterministic_screen_group(
    group: CitationGroup,
    *,
    number_to_paper: dict[int, Paper],
) -> dict[str, Any]:
    """Map sources and identify groups that require semantic judgment."""
    claims = split_atomic_claims(group)
    group_reasons: set[str] = set()
    if len(group.citation_numbers) > 1:
        group_reasons.add("multiple_sources")
    if len(claims) > 1 or _COMPOUND_RE.search(_strip_citations(group.text)):
        group_reasons.add("compound_claim")

    threshold = CONFIG.citation_grounding_overlap_threshold
    evidence_limit = CONFIG.citation_grounding_deterministic_evidence_chars
    for claim in claims:
        reasons = set(group_reasons)
        if _NUMBER_OR_DATE_RE.search(claim["text"]):
            reasons.add("numeric_or_date_claim")
        checks: list[dict[str, Any]] = []
        for number in claim["citation_numbers"]:
            paper = number_to_paper.get(number)
            if paper is None:
                reasons.add("missing_source_mapping")
                checks.append(
                    {
                        "citation_number": number,
                        "paper_id": "",
                        "mapped": False,
                        "source_quality": "missing",
                        "evidence_present": False,
                        "keyword_overlap": 0.0,
                        "evidence": "",
                    }
                )
                continue
            evidence = select_evidence(
                paper, claim["text"], max_chars=evidence_limit
            )
            quality = source_quality(paper)
            overlap = _overlap_ratio(claim["text"], evidence)
            if not evidence:
                reasons.add("empty_evidence")
            if overlap < threshold:
                reasons.add("low_keyword_overlap")
            if quality == "secondary_or_community":
                reasons.add("weak_source")
            checks.append(
                {
                    "citation_number": number,
                                "mapped": True,
                    "title": paper.title,
                    "source_quality": quality,
                    "evidence_present": bool(evidence),
                    "keyword_overlap": round(overlap, 4),
                    "evidence": evidence,
                }
            )
        claim["deterministic_checks"] = checks
        claim["risk_reasons"] = sorted(reasons)
        claim["screen_status"] = (
            "deterministic_low_risk" if not reasons else "high_risk"
        )
        claim["status"] = "pending_judge"
        group_reasons.update(reasons)

    screen_status = (
        "deterministic_low_risk" if not group_reasons else "high_risk"
    )
    return {
        "group_id": group.group_id,
        "start": group.start,
        "end": group.end,
        "original_text": group.text,
        "citation_numbers": list(group.citation_numbers),
        "claims": claims,
        "risk_reasons": sorted(group_reasons),
        "screen_status": screen_status,
        "status": "pending_judge",
        "action": "keep",
        "revised_text": group.text,
    }


def _retrieve_alternatives(
    *,
    db: PaperDB,
    claim: str,
    excluded_ids: set[str],
) -> list[Paper]:
    limit = max(1, CONFIG.citation_grounding_alternative_top_k)
    selected: list[Paper] = []
    search_top_k = max(
        limit, CONFIG.citation_grounding_alternative_search_top_k
    )
    for paper in db.search(claim, search_top_k):
        if paper.paper_id in excluded_ids:
            continue
        if not select_evidence(
            paper,
            claim,
            max_chars=CONFIG.citation_grounding_alternative_evidence_chars,
        ):
            continue
        selected.append(paper)
        if len(selected) >= limit:
            break
    return selected


def _compact_source(paper: Paper, claim: str, ref: str | int) -> dict[str, Any]:
    return {
        "ref": ref,
        "title": paper.title[:120],
        "quality": source_quality(paper),
        "evidence": select_evidence(
            paper,
            claim,
            max_chars=CONFIG.citation_grounding_compact_evidence_chars,
        ),
    }


def _compact_source_multi(
    paper: Paper, claim_texts: list[str], ref: str | int
) -> dict[str, Any]:
    """Select evidence covering every citing claim in the batch for ``paper``.

    Avoids snippet collision when multiple groups in one batch cite the same
    source for different facts: each citing claim pulls its most relevant
    source chunks and the unique chunks are merged within a bounded budget.
    """
    base_limit = max(220, int(CONFIG.citation_grounding_compact_evidence_chars or 900))
    unique_claims = [c for c in dict.fromkeys(c.strip() for c in claim_texts if c and c.strip())]
    if len(unique_claims) <= 1:
        return _compact_source(paper, unique_claims[0] if unique_claims else "", ref)

    total_budget = min(2400, max(base_limit, 550 * len(unique_claims)))
    per_claim_budget = max(350, total_budget // len(unique_claims))
    merged_lines: list[str] = []
    seen_lines: set[str] = set()
    used = 0
    for claim in unique_claims:
        snippet = select_evidence(paper, claim, max_chars=per_claim_budget)
        for line in snippet.splitlines():
            cleaned = line.strip()
            if not cleaned or cleaned in seen_lines:
                continue
            remaining = total_budget - used
            if remaining <= 0:
                break
            piece = cleaned[:remaining]
            merged_lines.append(piece)
            seen_lines.add(cleaned)
            used += len(piece) + 1
        if used >= total_budget:
            break
    return {
        "ref": ref,
        "title": paper.title[:120],
        "quality": source_quality(paper),
        "evidence": "\n".join(merged_lines),
    }


def _build_section_payload(
    records: list[dict[str, Any]],
    *,
    number_to_paper: dict[int, Paper],
    db: PaperDB,
) -> tuple[dict[str, Any], dict[str, dict[str, Paper]]]:
    sources: dict[str, dict[str, Any]] = {}
    alternatives_by_group: dict[str, dict[str, Paper]] = {}
    alternative_aliases: dict[str, str] = {}
    groups_payload: list[dict[str, Any]] = []
    claims_by_number: dict[int, list[str]] = {}
    for record in records:
        claim_text = " ".join(claim["text"] for claim in record["claims"])
        for number in record["citation_numbers"]:
            claims_by_number.setdefault(number, []).append(claim_text)
    for number, claim_texts in claims_by_number.items():
        paper = number_to_paper.get(number)
        if paper is not None:
            sources[f"n:{number}"] = _compact_source_multi(paper, claim_texts, number)

    for record in records:
        group_id = record["group_id"]
        claim_text = " ".join(claim["text"] for claim in record["claims"])
        excluded: set[str] = set()
        for number in record["citation_numbers"]:
            paper = number_to_paper.get(number)
            if paper is None:
                continue
            excluded.add(paper.paper_id)
        alternatives = _retrieve_alternatives(
            db=db, claim=claim_text, excluded_ids=excluded
        )
        alias_map: dict[str, Paper] = {}
        for paper in alternatives:
            alias = alternative_aliases.get(paper.paper_id)
            if alias is None:
                alias = f"a{len(alternative_aliases) + 1}"
                alternative_aliases[paper.paper_id] = alias
            alias_map[alias] = paper
        alternatives_by_group[group_id] = alias_map
        for alias, paper in alias_map.items():
            sources.setdefault(
                f"a:{alias}",
                _compact_source(paper, claim_text, f"[[alt:{alias}]]"),
            )
        claim_payloads = []
        for claim in record["claims"]:
            item = {
                "id": claim["claim_id"],
                "refs": claim["citation_numbers"],
            }
            if len(record["claims"]) > 1:
                item["text"] = claim["text"]
            claim_payloads.append(item)
        groups_payload.append(
            {
                "id": group_id,
                "text": record["original_text"],
                "claims": claim_payloads,
                "alternatives": list(alias_map),
            }
        )
    for record in records:
        numbers = set(record["citation_numbers"])
        aliases = set(alternatives_by_group[record["group_id"]])
        record["_alternatives"] = alternatives_by_group[record["group_id"]]
        record["_verification_sources"] = [
            source
            for source in sources.values()
            if (
                isinstance(source.get("ref"), int)
                and source["ref"] in numbers
            )
            or (
                isinstance(source.get("ref"), str)
                and source["ref"].startswith("[[alt:")
                and source["ref"][6:-2] in aliases
            )
        ]
    return (
        {
            "claim_text_rule": "missing claim text means the full group text",
            "groups": groups_payload,
            "sources": list(sources.values()),
        },
        alternatives_by_group,
    )



def _judge_repair_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    schema = {
        "groups": [
            {
                "id": "g001",
                "claims": [
                    {
                        "id": "g001-c01",
                        "verdict": "supported|partially_supported|unsupported|unknown",
                        "refs": [1],
                        "quote": "short exact evidence or empty",
                    }
                ],
                "action": "keep|split|replace_source|soften|delete",
                "revised_text": "text with [N] or [[alt:ALIAS]], or empty",
            }
        ]
    }
    system = (
        "You are a strict, concise citation judge and repairer. Judge every "
        "atomic claim only from supplied evidence. Unknown means insufficient "
        "evidence. Unknown is never a final publishable state: propose an "
        "evidence-conservative rewrite, source replacement, or deletion for "
        "verification instead of keeping unverifiable factual text. Preserve "
        "valid analytical synthesis, comparisons, architectural trade-offs, and "
        "supported clauses whenever possible: prefer keep, split, replace_source "
        "(using only listed alternative aliases), or minimal qualification via "
        "soften over delete. Use delete only when every material factual clause "
        "in the sentence lacks support or contradicts the supplied evidence. "
        "Return compact JSON only with no prose outside the schema."
    )
    user = (
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        + "\nSCHEMA:"
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _verification_messages(
    candidates: list[dict[str, Any]],
    source_payload: dict[str, Any],
) -> list[dict[str, str]]:
    compact = {
        "repairs": [
            {
                "id": record["group_id"],
                "mode": "delete" if not record["candidate_text"] else "rewrite",
                "original": record["original_text"],
                "revised": record["candidate_text"],
            }
            for record in candidates
        ],
        "sources": source_payload["sources"],
    }
    schema = {
        "groups": [
            {
                "id": "g001",
                "verdict": "supported|partially_supported|unsupported|unknown",
            }
        ]
    }
    system = (
        "Verify all proposed citation repairs in one pass using only supplied "
        "evidence. For rewrite mode, supported means every retained factual "
        "claim is supported. For delete mode, unsupported means deletion is "
        "justified because the original group lacks support. Return compact "
        "JSON only."
    )
    user = (
        json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        + "\nSCHEMA:"
        + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


async def _budgeted_json_call(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    budget: CitationGroundingBudget,
    section: str,
    log_name: str,
    retry_on_length: bool = False,
    _length_retries_left: int | None = None,
    _logical_started: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    if _length_retries_left is None:
        _length_retries_left = (
            max(0, CONFIG.citation_grounding_length_retry_attempts)
            if retry_on_length
            else 0
        )
    if _logical_started:
        estimate, skip_reason = budget.begin_retry(
            messages=messages,
            max_tokens=max_tokens,
        )
    else:
        estimate, skip_reason = budget.begin(
            section=section,
            messages=messages,
            max_tokens=max_tokens,
        )
    if skip_reason:
        return None, skip_reason
    response = None
    charged = False
    try:
        response = await chat_completions_create(
            client,
            model=model,
            messages=messages,
            temperature=CONFIG.citation_grounding_temperature,
            max_tokens=max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        log_llm_response(log_name, response, text_preview=200)
        finish_reason = str(
            getattr(response.choices[0], "finish_reason", "") or ""
        )
        if finish_reason == "length":
            budget.truncated_attempts += 1
        return _parse_json_object(_response_text(response)), ""
    except Exception as exc:
        finish_reason = str(
            getattr(response.choices[0], "finish_reason", "") or ""
        ) if response is not None else ""
        if (
            finish_reason == "length"
            and _length_retries_left > 0
        ):
            retry_cap = max(
                max_tokens,
                CONFIG.citation_grounding_length_retry_max_tokens,
            )
            next_max_tokens = min(
                retry_cap,
                max(max_tokens * 2, max_tokens + 512),
            )
            if next_max_tokens > max_tokens:
                budget.finish(response, estimate)
                charged = True
                return await _budgeted_json_call(
                    client=client,
                    model=model,
                    messages=messages,
                    max_tokens=next_max_tokens,
                    budget=budget,
                    section=section,
                    log_name=log_name,
                    retry_on_length=True,
                    _length_retries_left=_length_retries_left - 1,
                    _logical_started=True,
                )
        prefix = (
            "truncated_response"
            if finish_reason == "length"
            else "api_or_json_error"
        )
        return None, f"{prefix}:{exc}"
    finally:
        if not charged:
            budget.finish(response, estimate)


def _raw_groups(payload: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not payload:
        return {}
    return {
        str(item.get("id") or ""): item
        for item in payload.get("groups") or []
        if isinstance(item, dict) and str(item.get("id") or "")
    }


def _verdict(value: Any) -> str:
    return _VERDICTS.get(str(value or "unknown").strip().lower(), "unknown")


def _budget_status(error: str) -> str:
    if error in {
        "section_call_limit",
        "task_call_limit",
        "task_attempt_limit",
        "task_token_budget",
    }:
        return "budget_skipped"
    return "judge_failed"


def _apply_first_pass(
    records: list[dict[str, Any]],
    payload: dict[str, Any] | None,
    error: str,
) -> list[dict[str, Any]]:
    raw_by_group = _raw_groups(payload)
    candidates: list[dict[str, Any]] = []
    for record in records:
        if error:
            status = _budget_status(error)
            record.update(
                {
                    "status": status,
                    "action": "keep",
                    "llm_error": error,
                    "validation_error": error,
                }
            )
            for claim in record["claims"]:
                claim["status"] = status
                claim["validation_error"] = error
            continue

        raw = raw_by_group.get(record["group_id"]) or {}
        raw_claims = {
            str(item.get("id") or ""): item
            for item in raw.get("claims") or []
            if isinstance(item, dict)
        }
        verdicts: list[str] = []
        for claim in record["claims"]:
            raw_claim = raw_claims.get(claim["claim_id"]) or {}
            verdict = _verdict(raw_claim.get("verdict"))
            verdicts.append(verdict)
            claim["llm_judgment"] = {
                "verdict": verdict,
                "refs": list(
                    raw_claim.get("refs") or claim["citation_numbers"]
                ),
                "evidence_quote": str(raw_claim.get("quote") or "")[:400],
            }
            claim["status"] = (
                "llm_supported"
                if verdict == "supported"
                else "pending_repair"
            )
        record["llm_judgment"] = {"claim_verdicts": verdicts}

        if verdicts and all(value == "supported" for value in verdicts):
            record.update({"status": "llm_supported", "action": "keep"})
            continue
        action = str(raw.get("action") or "keep").strip().lower()
        if action not in _ACTIONS:
            action = "keep"
        candidate_text = str(raw.get("revised_text") or "").strip()
        if action == "delete":
            candidate_text = ""
        has_citation = bool(
            _global_numbers(candidate_text)
            or _ALT_PLACEHOLDER_RE.search(candidate_text)
            or _PLACEHOLDER_RE.search(candidate_text)
        )
        if candidate_text and not has_citation:
            action = "keep"
        material = (
            action != "keep"
            and candidate_text != record["original_text"].strip()
        )
        if not material:
            record.update(
                {
                    "status": "unresolved",
                    "action": "keep",
                    "repair_error": "no_material_repair",
                }
            )
            for claim in record["claims"]:
                if claim["status"] != "llm_supported":
                    claim["status"] = "unresolved"
            continue
        record.update(
            {
                "status": "pending_verification",
                "action": action,
                "candidate_text": candidate_text,
            }
        )
        candidates.append(record)
    return candidates


def _mark_unverified(
    records: list[dict[str, Any]],
    *,
    status: str,
    error: str,
) -> None:
    for record in records:
        attempted_action = record.get("action", "keep")
        attempted_text = record.get("candidate_text", "")
        record.setdefault("repair_attempts", []).append(
            {
                "action": attempted_action,
                "candidate_text": attempted_text,
                "verification_error": error,
            }
        )
        record.update(
            {
                "status": status,
                "action": "keep",
                "revised_text": record["original_text"],
                "verification_error": error,
            }
        )
        for claim in record["claims"]:
            if claim["status"] != "llm_supported":
                claim["status"] = status


def _supported_claim_fallback(record: dict[str, Any]) -> tuple[str, str]:
    """Retain judged-supported atomic claims, or delete the citation group."""
    retained: list[str] = []
    for claim in record.get("claims") or []:
        verdict = (claim.get("llm_judgment") or {}).get("verdict")
        if verdict != "supported":
            continue
        text = str(claim.get("text") or "").strip().rstrip(".。;；")
        refs = "".join(
            f"[{number}]" for number in claim.get("citation_numbers") or []
        )
        if text and refs:
            retained.append(f"{text} {refs}.")
    if retained:
        return "split", " ".join(retained)
    return "delete", ""


def _apply_unresolved_fallback(records: list[dict[str, Any]]) -> None:
    policy = CONFIG.citation_grounding_unresolved_fallback.strip().lower()
    if policy == "rollback":
        return
    if policy != "retain_supported_or_delete":
        raise ValueError(
            "Unsupported citation grounding fallback policy: " + policy
        )
    for record in records:
        if record.get("status") != "unresolved":
            continue
        action, revised = _supported_claim_fallback(record)
        record.setdefault("repair_attempts", []).append(
            {
                "action": action,
                "candidate_text": revised,
                "verification_error": "deterministic_final_fallback",
            }
        )
        record.update(
            {
                "status": "repaired",
                "action": action,
                "revised_text": revised,
                "fallback_applied": True,
            }
        )
        for claim in record.get("claims") or []:
            claim["status"] = (
                "repaired"
                if (claim.get("llm_judgment") or {}).get("verdict")
                == "supported"
                else "deleted"
            )


def _materialize_candidate(
    record: dict[str, Any],
    *,
    alternatives: dict[str, Paper],
    leaf: OutlineLeaf,
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
) -> tuple[str, list[str]]:
    alternatives_by_id = {
        paper.paper_id: paper for paper in alternatives.values()
    }
    candidate = str(record.get("candidate_text") or "")
    aliases = _ALT_PLACEHOLDER_RE.findall(candidate)
    paper_ids = _PLACEHOLDER_RE.findall(candidate)
    invalid_aliases = [
        alias for alias in aliases if alias.strip() not in alternatives
    ]
    invalid_papers = [
        paper_id
        for paper_id in paper_ids
        if paper_id.strip() not in alternatives_by_id
    ]
    allowed_numbers = set(record.get("citation_numbers") or [])
    invalid_numbers = [
        number
        for number in _global_numbers(candidate)
        if number not in allowed_numbers
    ]
    if invalid_aliases or invalid_papers or invalid_numbers:
        raise ValueError(
            "Repair used unlisted sources: "
            f"aliases={invalid_aliases}, papers={invalid_papers}, "
            f"numbers={invalid_numbers}"
        )

    used: list[str] = []

    def register(paper: Paper) -> str:
        number = _ensure_reference(
            paper,
            leaf=leaf,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
        )
        used.append(paper.paper_id)
        return f"[{number}]"

    def replace_alias(match: re.Match[str]) -> str:
        return register(alternatives[match.group(1).strip()])

    def replace_paper(match: re.Match[str]) -> str:
        return register(alternatives_by_id[match.group(1).strip()])

    text = _ALT_PLACEHOLDER_RE.sub(replace_alias, candidate)
    text = _PLACEHOLDER_RE.sub(replace_paper, text)
    return text, list(dict.fromkeys(used))


def _apply_verification(
    candidates: list[dict[str, Any]],
    payload: dict[str, Any] | None,
    error: str,
    *,
    alternatives_by_group: dict[str, dict[str, Paper]],
    leaf: OutlineLeaf,
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
) -> None:
    if error:
        _mark_unverified(
            candidates,
            status=_budget_status(error),
            error=error,
        )
        return
    verified = _raw_groups(payload)
    for record in candidates:
        verdict = _verdict(
            (verified.get(record["group_id"]) or {}).get("verdict")
        )
        is_delete = not record.get("candidate_text")
        accepted = verdict == (
            "unsupported" if is_delete else "supported"
        )
        record["verification"] = {
            "verdict": verdict,
            "accepted": accepted,
        }
        if not accepted:
            _mark_unverified(
                [record],
                status="unresolved",
                error=f"verification_{verdict}",
            )
            continue
        try:
            revised, replacement_ids = _materialize_candidate(
                record,
                alternatives=alternatives_by_group.get(
                    record["group_id"], []
                ),
                leaf=leaf,
                ref_map=ref_map,
                papers_lookup=papers_lookup,
            )
        except Exception as exc:
            _mark_unverified(
                [record],
                status="unresolved",
                error=str(exc),
            )
            continue
        record.update(
            {
                "status": "repaired",
                "revised_text": revised,
                "replacement_paper_ids": replacement_ids,
            }
        )
        for claim in record["claims"]:
            if claim["status"] != "llm_supported":
                claim["status"] = "repaired"



def _audit_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for record in records:
        counts[f"status_{record.get('status', 'unresolved')}"] += 1
        counts[f"action_{record.get('action', 'keep')}"] += 1
        if record.get("risk_reasons"):
            counts["high_risk_groups"] += 1
        for reason in record.get("risk_reasons") or []:
            counts[f"risk_{reason}"] += 1
        for claim in record.get("claims") or []:
            counts[
                f"claim_status_{claim.get('status', 'unresolved')}"
            ] += 1
    return dict(counts)


def _record_batches(
    records: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    size = max(
        1,
        CONFIG.citation_grounding_batch_max_groups,
    )
    return [
        records[index : index + size]
        for index in range(0, len(records), size)
    ]


def _complete_group_payload(
    payload: dict[str, Any] | None,
    records: list[dict[str, Any]],
    *,
    require_claims: bool = True,
) -> bool:
    raw_groups = _raw_groups(payload)
    received = set(raw_groups)
    expected = {record["group_id"] for record in records}
    if not expected.issubset(received):
        return False
    if not require_claims:
        return True
    for record in records:
        raw = raw_groups[record["group_id"]]
        received_claims = {
            str(item.get("id") or "")
            for item in raw.get("claims") or []
            if isinstance(item, dict)
        }
        expected_claims = {
            str(claim.get("claim_id") or "")
            for claim in record.get("claims") or []
        }
        if expected_claims and not expected_claims.issubset(received_claims):
            return False
    return True


async def _judge_repair_recursive(
    *,
    records: list[dict[str, Any]],
    client: Any,
    model: str,
    number_to_paper: dict[int, Paper],
    db: PaperDB,
    budget: CitationGroundingBudget,
    section: str,
) -> list[dict[str, Any]]:
    if not records:
        return []
    compact_payload, _ = _build_section_payload(
        records,
        number_to_paper=number_to_paper,
        db=db,
    )
    bundle_id = "|".join(record["group_id"] for record in records)
    for record in records:
        record["_verification_bundle"] = bundle_id
    payload, error = await _budgeted_json_call(
        client=client,
        model=model,
        messages=_judge_repair_messages(compact_payload),
        max_tokens=CONFIG.citation_grounding_section_judge_max_tokens,
        budget=budget,
        section=section,
        log_name="citation_grounding_selective_judge_repair",
        retry_on_length=len(records) == 1,
    )
    if not error and not _complete_group_payload(payload, records):
        error = "incomplete_response"
    if error:
        if len(records) > 1 and _budget_status(error) == "judge_failed":
            middle = len(records) // 2
            left = await _judge_repair_recursive(
                records=records[:middle],
                client=client,
                model=model,
                number_to_paper=number_to_paper,
                db=db,
                budget=budget,
                section=section,
            )
            right = await _judge_repair_recursive(
                records=records[middle:],
                client=client,
                model=model,
                number_to_paper=number_to_paper,
                db=db,
                budget=budget,
                section=section,
            )
            return left + right
        return _apply_first_pass(records, None, error)
    return _apply_first_pass(records, payload, "")


def _verification_source_payload(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        for source in record.get("_verification_sources") or []:
            key = json.dumps(source, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            sources.append(source)
    return {"sources": sources}


async def _verify_repairs_recursive(
    *,
    records: list[dict[str, Any]],
    client: Any,
    model: str,
    leaf: OutlineLeaf,
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
    budget: CitationGroundingBudget,
) -> None:
    if not records:
        return
    source_payload = _verification_source_payload(records)
    payload, error = await _budgeted_json_call(
        client=client,
        model=model,
        messages=_verification_messages(records, source_payload),
        max_tokens=CONFIG.citation_grounding_section_verify_max_tokens,
        budget=budget,
        section=leaf.path,
        log_name="citation_grounding_selective_verify",
        retry_on_length=len(records) == 1,
    )
    if not error and not _complete_group_payload(
        payload,
        records,
        require_claims=False,
    ):
        error = "incomplete_response"
    if error and len(records) > 1 and _budget_status(error) == "judge_failed":
        middle = len(records) // 2
        await _verify_repairs_recursive(
            records=records[:middle],
            client=client,
            model=model,
            leaf=leaf,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
            budget=budget,
        )
        await _verify_repairs_recursive(
            records=records[middle:],
            client=client,
            model=model,
            leaf=leaf,
            ref_map=ref_map,
            papers_lookup=papers_lookup,
            budget=budget,
        )
        return
    _apply_verification(
        records,
        payload,
        error,
        alternatives_by_group={
            record["group_id"]: record.get("_alternatives") or {}
            for record in records
        },
        leaf=leaf,
        ref_map=ref_map,
        papers_lookup=papers_lookup,
    )


async def ground_and_repair_leaf_selective(
    *,
    client: Any,
    model: str,
    leaf: OutlineLeaf,
    body: str,
    db: PaperDB,
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
    budget: CitationGroundingBudget | None = None,
) -> tuple[str, dict[str, Any]]:
    """Semantically verify every citation and repair evidence failures."""
    budget = budget or CitationGroundingBudget()
    calls_before = budget.calls_used
    attempts_before = budget.attempts_used
    groups = extract_citation_groups(body)
    number_to_paper = _number_to_paper(ref_map, db)
    records = [
        deterministic_screen_group(group, number_to_paper=number_to_paper)
        for group in groups
    ]
    high_risk = [
        record
        for record in records
        if record.get("screen_status") == "high_risk"
    ]
    # Skip the semantic judge for sentences already verified as fully
    # supported (by the leaf finalize gate or an earlier final pass) whose
    # wording and cited papers are unchanged after polish / renumbering.
    paper_id_by_number = {
        number: paper.paper_id for number, paper in number_to_paper.items()
    }
    identities: dict[str, str] = {}
    to_judge: list[dict[str, Any]] = []
    verified_cache_hits = 0
    for record in records:
        identity = cited_sentence_identity(
            record["original_text"], paper_id_by_number, local=False
        )
        identities[record["group_id"]] = identity
        if (
            CONFIG.citation_grounding_skip_verified_sentences
            and is_sentence_verified(identity)
        ):
            record.update(
                {
                    "status": "llm_supported",
                    "action": "keep",
                    "verification_cache_hit": True,
                }
            )
            for claim in record["claims"]:
                claim["status"] = "llm_supported"
            verified_cache_hits += 1
        else:
            to_judge.append(record)
    candidates: list[dict[str, Any]] = []
    for batch in _record_batches(to_judge):
        candidates.extend(
            await _judge_repair_recursive(
                records=batch,
                client=client,
                model=model,
                number_to_paper=number_to_paper,
                db=db,
                budget=budget,
                section=leaf.path,
            )
        )
    verification_bundles: dict[str, list[dict[str, Any]]] = {}
    for record in candidates:
        verification_bundles.setdefault(
            str(record.get("_verification_bundle") or record["group_id"]),
            [],
        ).append(record)
    for bundle in verification_bundles.values():
        for batch in _record_batches(bundle):
            await _verify_repairs_recursive(
                records=batch,
                client=client,
                model=model,
                leaf=leaf,
                ref_map=ref_map,
                papers_lookup=papers_lookup,
                budget=budget,
            )

    # Never preserve a semantically rejected claim merely because the model
    # omitted a usable rewrite. Transport and budget failures stay unresolved
    # so the report-level transaction restores the original report.
    _apply_unresolved_fallback(records)
    for record in to_judge:
        if record.get("status") == "llm_supported":
            mark_sentence_verified(identities.get(record["group_id"], ""))

    replacements: list[tuple[int, int, str]] = []
    for record in records:
        record.pop("candidate_text", None)
        record.pop("_alternatives", None)
        record.pop("_verification_sources", None)
        record.pop("_verification_bundle", None)
        revised = record.get(
            "revised_text", record["original_text"]
        )
        if record.get("status") == "repaired":
            replacements.append(
                (int(record["start"]), int(record["end"]), revised)
            )
        else:
            record["revised_text"] = record["original_text"]
    repaired_body = body
    for start, end, revised in sorted(replacements, reverse=True):
        repaired_body = (
            repaired_body[:start] + revised + repaired_body[end:]
        )
    repaired_body = re.sub(r"\n{3,}", "\n\n", repaired_body).strip()

    uncited_claims = find_uncited_material_claims(repaired_body)
    for index, claim in enumerate(uncited_claims, 1):
        claim_id = f"uncited-{index:03d}"
        records.append(
            {
                "group_id": claim_id,
                "start": -1,
                "end": -1,
                "original_text": claim,
                "citation_numbers": [],
                "claims": [
                    {
                        "claim_id": f"{claim_id}-c01",
                        "text": claim,
                        "citation_numbers": [],
                        "risk_reasons": ["uncited_material_claim"],
                        "screen_status": "high_risk",
                        "status": "unresolved",
                    }
                ],
                "risk_reasons": ["uncited_material_claim"],
                "screen_status": "high_risk",
                "status": "unresolved",
                "action": "keep",
                "revised_text": claim,
            }
        )

    audit = {
        "leaf": leaf.path,
        "status": "complete",
        "mode": "selective",
        "input_group_count": len(groups),
        "high_risk_group_count": len(high_risk),
        "semantic_judge_group_count": len(to_judge),
        "verified_cache_hit_count": verified_cache_hits,
        "uncited_material_claim_count": len(uncited_claims),
        "api_calls": budget.calls_used - calls_before,
        "api_attempts": budget.attempts_used - attempts_before,
        "records": records,
        "counts": _audit_counts(records),
        "output_group_count": len(
            extract_citation_groups(repaired_body)
        ),
        "budget": budget.snapshot(),
    }
    return repaired_body, audit


def build_citation_audit_document_selective(
    *,
    question: str,
    leaf_audits: list[dict[str, Any]],
    budget: CitationGroundingBudget | None = None,
    quality_guard: dict[str, Any] | None = None,
) -> dict[str, Any]:
    summary: Counter[str] = Counter()
    for audit in leaf_audits:
        summary[
            f"leaf_status_{audit.get('status', 'unknown')}"
        ] += 1
        summary.update(audit.get("counts") or {})
    document = {
        "schema_version": "citation-grounding-audit-v3-selective",
        "question": question,
        "mode": "selective",
        "leaf_count": len(leaf_audits),
        "summary": dict(summary),
        "budget": budget.snapshot() if budget is not None else {},
        "leaves": leaf_audits,
    }
    if quality_guard is not None:
        document["quality_guard"] = quality_guard
    return document
