"""Citation evidence helpers and the optional draft-finalize gate."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from seer.core.config import CONFIG
from seer.schemas.outline import OutlineLeaf
from seer.retrieval.paper_db import Paper, PaperDB
from seer.utils.cache import cache_get, cache_set, stable_key
from seer.utils.llm import chat_completions_create, log_llm_response


logger = logging.getLogger("survey_citation_grounding")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


VERDICTS = {"supported", "partially_supported", "unsupported", "unknown"}
_GLOBAL_CITATION_RE = re.compile(r"(?<!\[)\[([0-9,\s\u2013\u2014-]+)\](?!\])")
_LOCAL_CITATION_RE = re.compile(r"\[L(\d+)\]")
_WORD_RE = re.compile(r"[a-z0-9]+", flags=re.I)
_SENTENCE_END_RE = re.compile(r"[。！？!?；;]|\.(?=\s|$)|\n")
_ACCESS_FAILURE_RE = re.compile(
    r"security verification|verify (?:that )?you are human|checking your browser|"
    r"enable javascript and cookies|access denied|403 forbidden|cloudflare ray id|"
    r"unusual traffic|人机验证|安全验证|访问被拒绝",
    flags=re.I,
)
# Signals that a sentence reports a finding, and therefore needs a source.
#
# Split into two tiers because the single-tier list rejected most of a machine
# learning survey: bare topical nouns ("a single high-performance kernel",
# "Causal load balance is the second organizing question") are vocabulary, not
# evidence. A weak signal only counts alongside a strong one.
_STRONG_CLAIM_SIGNAL_RE = re.compile(
    r"\d|%|\b(?:stud(?:y|ies)|research|experiments?|trials?|datasets?|benchmarks?|"
    r"report(?:s|ed)|found|shows?|showed|demonstrat(?:e|es|ed)|outperform(?:s|ed)?|"
    r"associated|correlated)\b|"
    r"(?:increase[ds]?|decrease[ds]?|reduce[ds]?|improve[ds]?)\b(?!-)|"
    r"(?:研究|实验|数据集|基准|报告|发现|表明|证明|提高|降低|减少|增加)",
    flags=re.I,
)
_WEAK_CLAIM_SIGNAL_RE = re.compile(
    r"\b(?:accuracy|rates?|scores?|performance|caus(?:e|es|ed|al)|effects?)\b|"
    r"(?:结果|准确率|性能|相关|导致)",
    flags=re.I,
)
# Kept as the public name used elsewhere / by tests of the old behaviour.
_MATERIAL_CLAIM_SIGNAL_RE = _STRONG_CLAIM_SIGNAL_RE
_META_CLAIM_RE = re.compile(r"^(?:this section|we (?:discuss|review|summarize)|本节|下文|本文将)", re.I)

# Cross-references carry digits but assert nothing empirical: "(Section 2.1.5)",
# "Sections 3.1 and 3.3", "Fig. 2", "Table 1", "§4". Stripped before the
# material-claim signal test so a pointer is never mistaken for a measurement.
_CROSS_REFERENCE_RE = re.compile(
    r"(?:\b(?:sections?|subsections?|chapters?|figs?|figures?|tabs?|tables?|eqs?|equations?|"
    r"appendix|appendices|parts?|steps?)\.?\s*\d+(?:\.\d+)*"
    r"(?:\s*(?:,|and|&|through|to|–|—|-)\s*\d+(?:\.\d+)*)*"
    r"|§\s*\d+(?:\.\d+)*"
    r"|(?:第\s*\d+(?:\.\d+)*\s*(?:节|章|图|表)))",
    flags=re.I,
)

# Alphanumeric identifiers: model/method/format names whose digits are part of a
# name rather than a quantity -- "3DGS", "2D", "GPT-4", "Qwen2.5", "COVID-19",
# "BERT-base". Without this the bare `\d` branch above fires on almost every
# sentence in a machine-learning survey.
_ALNUM_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Za-z]+[.\-]?[0-9][A-Za-z0-9.\-]*|[0-9]+[A-Za-z][A-Za-z0-9.\-]*)\b"
)

# Sentences in a normative, definitional or explicitly non-measured frame are
# arguments about how research should be done, not findings that need a source.
_NON_EMPIRICAL_FRAME_RE = re.compile(
    r"\b(?:should|must|ought to|recommend(?:ed|s|ing)?|would need|would have to|need not|needs? to be|"
    r"can be defined|cannot be defined|(?:is|are) defined (?:as|by)|by definition|"
    r"as a synthesis|rather than a measured|not a measured|no measured)\b|"
    r"(?:应当|应该|应把|应将|建议|必须|按定义|并非实测|而非实测|综合推断|并非精确)",
    flags=re.I,
)

# A period glued to a following digit is a decimal point or a version/section
# number ("P<.001", "0.5", "2.1.5"), never a sentence boundary. Common Latin
# abbreviations are protected the same way.
_ABBREVIATION_RE = re.compile(
    r"\b(?:e\.g|i\.e|et al|cf|vs|resp|approx|ca|Fig|Figs|Tab|Eq|Eqs|Sec|Secs|No|Nos|"
    r"Dr|Prof|St|Mr|Ms|Mrs|Jr|Sr|Inc|Ltd|cm|mm|kg|ml|wt|vol|ed|eds|pp)\.",
    flags=re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"[^.!?。！？]+[.!?。！？]?")
_DOT_PLACEHOLDER = "\uE000"
# A split that starts on closing punctuation is a fragment of the previous
# sentence, not a claim of its own.
_FRAGMENT_START_RE = re.compile(r"^[)\]\}\"'’”,;:、，»›%+*/=<>-]")


def _protect_non_terminal_dots(text: str) -> str:
    """Mask periods that do not end a sentence (decimals, versions, abbreviations)."""
    masked = _ABBREVIATION_RE.sub(lambda m: m.group(0).replace(".", _DOT_PLACEHOLDER), text)
    return re.sub(r"\.(?=\d)", _DOT_PLACEHOLDER, masked)


def _material_claim_signal(plain: str) -> bool:
    """True when the sentence carries a quantitative or empirical-report signal.

    Cross-references and alphanumeric identifiers are removed first so that a
    pointer ("Section 2.1.5") or a model name ("3DGS", "GPT-4") is never read as
    a measurement. A weak signal alone is not enough; it must sit next to a
    strong one.
    """
    probe = _CROSS_REFERENCE_RE.sub(" ", plain)
    probe = _ALNUM_IDENTIFIER_RE.sub(" ", probe)
    if _STRONG_CLAIM_SIGNAL_RE.search(probe):
        return True
    weak = {m.group(0).lower() for m in _WEAK_CLAIM_SIGNAL_RE.finditer(probe)}
    return len(weak) >= 2


@dataclass(frozen=True)
class CitationGroup:
    group_id: str
    start: int
    end: int
    text: str
    citation_numbers: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "citation_numbers": list(self.citation_numbers),
        }


def _expand_number_token(token: str) -> list[int]:
    value = token.strip().replace("\u2013", "-").replace("\u2014", "-")
    if value.isdigit():
        return [int(value)]
    match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", value)
    if not match:
        return []
    start, end = int(match.group(1)), int(match.group(2))
    if end < start or end - start > 100:
        return []
    return list(range(start, end + 1))


def _global_numbers(text: str) -> list[int]:
    numbers: list[int] = []
    seen: set[int] = set()
    for match in _GLOBAL_CITATION_RE.finditer(text or ""):
        for part in match.group(1).split(","):
            for number in _expand_number_token(part):
                if number not in seen:
                    seen.add(number)
                    numbers.append(number)
    return numbers


def _local_numbers(text: str) -> list[int]:
    numbers: list[int] = []
    seen: set[int] = set()
    for raw in _LOCAL_CITATION_RE.findall(text or ""):
        number = int(raw)
        if number not in seen:
            seen.add(number)
            numbers.append(number)
    return numbers

def find_uncited_material_claims(
    text: str,
    *,
    local: bool = False,
    limit: int = 20,
) -> list[str]:
    """Return high-risk factual sentences that have no adjacent citation."""
    matcher = _LOCAL_CITATION_RE if local else _GLOBAL_CITATION_RE
    cleaned = re.sub(r"```.*?```", " ", text or "", flags=re.DOTALL)
    claims: list[str] = []
    for line in cleaned.splitlines():
        stripped = line.strip()
        if (
            not stripped
            or stripped.startswith(("#", "|", "<mm_content"))
            or re.fullmatch(r"[-:|\s]+", stripped)
        ):
            continue
        protected = _protect_non_terminal_dots(stripped)
        for raw in _SENTENCE_SPLIT_RE.findall(protected):
            sentence = re.sub(r"^[-*>]+\s*", "", raw.replace(_DOT_PLACEHOLDER, ".")).strip()
            if _FRAGMENT_START_RE.search(sentence):
                continue
            if len(re.sub(r"\s+", "", sentence)) < 30:
                continue
            if matcher.search(sentence):
                continue
            plain = re.sub(r"<[^>]+>|\[[^\]]+\]\([^)]*\)", " ", sentence)
            plain = " ".join(plain.split())
            if len(plain) < 30:
                continue
            if _META_CLAIM_RE.search(plain) or _NON_EMPIRICAL_FRAME_RE.search(plain):
                continue
            if _material_claim_signal(plain):
                claims.append(plain[:500])
                if len(claims) >= max(1, limit):
                    return claims
    return claims



def _sentence_span(text: str, citation_start: int, citation_end: int) -> tuple[int, int]:
    left = 0
    for match in _SENTENCE_END_RE.finditer(text, 0, citation_start):
        left = match.end()
    right_match = _SENTENCE_END_RE.search(text, citation_end)
    right = right_match.end() if right_match else len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1] in " \t":
        right -= 1
    return left, right


def extract_citation_groups(text: str, *, local: bool = False) -> list[CitationGroup]:
    """Extract citation-bearing sentence spans without changing markdown."""
    matcher = _LOCAL_CITATION_RE if local else _GLOBAL_CITATION_RE
    spans: dict[tuple[int, int], set[int]] = {}
    for match in matcher.finditer(text or ""):
        start, end = _sentence_span(text, match.start(), match.end())
        sentence = text[start:end].strip()
        if not sentence or sentence.startswith("#"):
            continue
        numbers = _local_numbers(sentence) if local else _global_numbers(sentence)
        if numbers:
            spans.setdefault((start, end), set()).update(numbers)
    groups: list[CitationGroup] = []
    for idx, ((start, end), numbers) in enumerate(sorted(spans.items()), 1):
        groups.append(
            CitationGroup(
                group_id=f"g{idx:03d}",
                start=start,
                end=end,
                text=text[start:end],
                citation_numbers=tuple(sorted(numbers)),
            )
        )
    return groups


def _claim_terms(text: str) -> set[str]:
    lowered = (text or "").lower()
    terms = {token for token in _WORD_RE.findall(lowered) if len(token) > 2}
    chinese = re.findall(r"[\u4e00-\u9fff]+", lowered)
    for run in chinese:
        terms.update(run[i : i + 2] for i in range(max(0, len(run) - 1)))
    return terms


def _evidence_chunks(text: str) -> list[str]:
    chunks = [
        " ".join(chunk.split())
        for chunk in re.split(r"\n+|(?<=[。！？!?])\s*|(?<=\.)\s+(?=[A-Z0-9])", text or "")
        if chunk.strip()
    ]
    return chunks



def citation_evidence_status(paper: Paper) -> tuple[bool, str]:
    """Classify whether a source contains inspectable citation evidence."""
    full_text = " ".join((paper.full_text or "").split())
    if full_text and _ACCESS_FAILURE_RE.search(full_text):
        return False, "access_failure_page"
    if full_text and "captcha" in full_text.lower() and len(full_text) < 1200:
        return False, "captcha_page"
    if full_text and len(full_text) >= 120:
        return True, "browsed_text"

    source = (paper.source or "").strip().lower()
    web_discovery = (
        source in {"web", "web_search", "serper", "google", "bing"}
        or str(paper.paper_id or "").startswith("url:")
    )
    if web_discovery:
        return False, "unbrowsed_web_snippet"

    summary = " ".join((paper.tldr or paper.abstract or "").split())
    if _ACCESS_FAILURE_RE.search(summary):
        return False, "access_failure_summary"
    min_chars = 40 if paper.arxiv_id or source in {"arxiv", "biorxiv", "medrxiv"} else 100
    if len(summary) < min_chars:
        return False, "insufficient_source_text"
    return True, "substantive_summary"


def has_substantive_citation_evidence(paper: Paper) -> bool:
    return citation_evidence_status(paper)[0]


def select_evidence(paper: Paper, claim: str, *, max_chars: int | None = None) -> str:
    """Select query-relevant source text while preserving inspectable evidence."""
    if not has_substantive_citation_evidence(paper):
        return ""
    limit = max_chars or CONFIG.citation_grounding_deterministic_evidence_chars
    parts = [paper.abstract, paper.tldr, paper.full_text]
    chunks = _evidence_chunks("\n".join(part for part in parts if part))
    if not chunks:
        return ""
    terms = _claim_terms(claim)
    ranked = sorted(
        enumerate(chunks),
        key=lambda item: (
            -len(terms.intersection(_claim_terms(item[1]))),
            item[0],
        ),
    )
    selected: list[str] = []
    used = 0
    for _, chunk in ranked:
        if not chunk or chunk in selected:
            continue
        remaining = limit - used
        if remaining <= 0:
            break
        selected.append(chunk[:remaining])
        used += len(selected[-1]) + 1
        if used >= limit:
            break
    return "\n".join(selected)


def source_quality(paper: Paper) -> str:
    source = (paper.source or "").lower()
    domain = urlparse(paper.url or "").netloc.lower()
    if paper.arxiv_id or source in {"arxiv", "biorxiv", "medrxiv"}:
        return "scholarly"
    if domain.endswith((".gov", ".gov.cn", ".edu", ".edu.cn", ".ac.uk")):
        return "official_or_academic"
    weak_markers = ("wikipedia.org", "baidu.com", "zhihu.com", "douban.com")
    if any(marker in domain for marker in weak_markers):
        return "secondary_or_community"
    return "web"


def paper_payload(paper: Paper, claim: str) -> dict[str, Any]:
    return {
        "paper_id": paper.paper_id,
        "title": paper.title,
        "authors": paper.authors,
        "year": paper.year,
        "url": (
            f"https://arxiv.org/pdf/{paper.arxiv_id}"
            if paper.arxiv_id
            else (paper.url or "")
        ),
        "source": paper.source,
        "source_quality": source_quality(paper),
        "has_full_text": bool(paper.full_text),
        "evidence": select_evidence(paper, claim),
    }


def _json_object_candidates(text: str) -> list[str]:
    """Extract complete JSON-object candidates from model wrapper text.

    Judge models occasionally put a valid object after a short explanation, or
    return it in a fenced block.  ``find('{')/rfind('}')`` is unsafe because a
    quoted string can contain braces and because it joins unrelated objects.
    This scanner only emits balanced objects outside quoted strings.
    """
    cleaned = (text or "").replace("\ufeff", "").strip()
    cleaned = re.sub(r"^\s*```(?:json|JSON)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```\s*$", "", cleaned).strip()
    candidates: list[str] = []
    start: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(cleaned):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char == "{" and depth == 0:
            start = index
            depth = 1
        elif char == "{" and depth:
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(cleaned[start : index + 1])
                start = None
    return candidates


def _parse_json_object(text: str) -> dict[str, Any]:
    cleaned = (text or "").replace("\ufeff", "").strip()
    if not cleaned:
        raise ValueError("Citation judge returned empty content")
    candidates = [cleaned] + _json_object_candidates(cleaned)
    errors: list[str] = []
    for candidate in candidates:
        for attempt in (candidate, re.sub(r",(\s*[}\]])", r"\1", candidate)):
            try:
                value = json.loads(attempt)
            except json.JSONDecodeError as exc:
                errors.append(str(exc))
                continue
            if not isinstance(value, dict):
                raise ValueError("Citation judge must return a JSON object")
            return value
    detail = errors[-1] if errors else "no balanced JSON object found"
    raise ValueError(f"Citation judge returned invalid JSON: {detail}")


def _response_text(response: Any) -> str:
    """Return model text across OpenAI-compatible response variants.

    Some reasoning servers put the answer in ``reasoning_content`` when
    ``content`` is empty; function/tool-call servers put JSON in arguments.
    The order keeps ordinary ``content`` authoritative and only falls back
    when it is empty.
    """
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    if message is None and isinstance(choices[0], dict):
        message = choices[0].get("message")

    def value(obj: Any, name: str) -> str:
        raw = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if isinstance(raw, list):
            return "\n".join(
                str(item.get("text") if isinstance(item, dict) else item)
                for item in raw
                if item
            ).strip()
        return str(raw or "").strip()

    if message is None:
        return ""
    for field in ("content", "reasoning_content", "refusal"):
        text = value(message, field)
        if text:
            return text
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else getattr(message, "tool_calls", None)
    for tool_call in tool_calls or []:
        function = tool_call.get("function") if isinstance(tool_call, dict) else getattr(tool_call, "function", None)
        arguments = value(function, "arguments") if function is not None else ""
        if arguments:
            return arguments
    return ""


def _number_to_paper(
    ref_map: dict[str, dict[str, Any]],
    db: PaperDB,
) -> dict[int, Paper]:
    out: dict[int, Paper] = {}
    for paper_id, info in ref_map.items():
        paper = db.get(paper_id)
        if paper is None:
            continue
        try:
            out[int(info["num"])] = paper
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _judge_system_prompt() -> str:
    return """You are a strict citation-grounding judge. Atomize each citation-bearing sentence into independently verifiable claims, attach citations to claims according to their position in the sentence, then judge every attached claim-source pair using only the supplied source metadata and evidence. Do not attach every sentence-level citation to every atomic claim. Use exactly one verdict: supported, partially_supported, unsupported, or unknown. A source title alone is never evidence. A source supporting a method does not support an unsupported historical application of that method. Negative literature-wide claims require direct review-level evidence. Return JSON only."""


def _judge_user_prompt(
    groups: list[CitationGroup],
    number_to_paper: dict[int, Paper],
) -> tuple[str, dict[str, dict[int, dict[str, Any]]]]:
    evidence_by_group: dict[str, dict[int, dict[str, Any]]] = {}
    payload_groups: list[dict[str, Any]] = []
    for group in groups:
        source_payloads = []
        evidence_by_group[group.group_id] = {}
        for number in group.citation_numbers:
            paper = number_to_paper.get(number)
            if paper is None:
                source = {
                    "citation_number": number,
                    "paper_id": "",
                    "title": "",
                    "source_quality": "missing",
                    "evidence": "",
                }
            else:
                source = {"citation_number": number, **paper_payload(paper, group.text)}
            source_payloads.append(source)
            evidence_by_group[group.group_id][number] = source
        payload_groups.append(
            {
                "group_id": group.group_id,
                "sentence": group.text,
                "citation_numbers": list(group.citation_numbers),
                "sources": source_payloads,
            }
        )
    schema = {
        "groups": [
            {
                "group_id": "g001",
                "atomic_claims": [
                    {
                        "claim": "one independently verifiable claim",
                        "source_decisions": [
                            {
                                "citation_number": 1,
                                "verdict": "supported|partially_supported|unsupported|unknown",
                                "reason": "brief evidence-based reason",
                                "evidence_quote": "short exact quote or empty string",
                            }
                        ],
                    }
                ],
            }
        ]
    }
    return (
        "Judge these citation groups. Attach citations according to their local placement. Evaluate every attached claim-source pair, and assign every listed citation number to at least one atomic claim.\n\n"
        + json.dumps(payload_groups, ensure_ascii=False)
        + "\n\nRequired JSON schema:\n"
        + json.dumps(schema, ensure_ascii=False),
        evidence_by_group,
    )


def _normalize_judgments(
    groups: list[CitationGroup],
    payload: dict[str, Any],
    evidence_by_group: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, dict[str, Any]]:
    raw_groups = {
        str(item.get("group_id") or ""): item
        for item in payload.get("groups") or []
        if isinstance(item, dict)
    }
    normalized: dict[str, dict[str, Any]] = {}
    for group in groups:
        raw_group = raw_groups.get(group.group_id) or {}
        claims: list[dict[str, Any]] = []
        seen_numbers: set[int] = set()
        for raw_claim in raw_group.get("atomic_claims") or []:
            if not isinstance(raw_claim, dict):
                continue
            decisions: list[dict[str, Any]] = []
            for raw_decision in raw_claim.get("source_decisions") or []:
                if not isinstance(raw_decision, dict):
                    continue
                try:
                    number = int(raw_decision.get("citation_number"))
                except (TypeError, ValueError):
                    continue
                if number not in group.citation_numbers:
                    continue
                verdict = str(raw_decision.get("verdict") or "unknown").lower()
                if verdict not in VERDICTS:
                    verdict = "unknown"
                seen_numbers.add(number)
                source = evidence_by_group.get(group.group_id, {}).get(number, {})
                decisions.append(
                    {
                        "citation_number": number,
                        "paper_id": source.get("paper_id", ""),
                        "verdict": verdict,
                        "reason": str(raw_decision.get("reason") or ""),
                        "evidence_quote": str(
                            raw_decision.get("evidence_quote") or ""
                        )[:800],
                    }
                )
            if not decisions:
                decisions = [
                    {
                        "citation_number": number,
                        "paper_id": evidence_by_group.get(group.group_id, {})
                        .get(number, {})
                        .get("paper_id", ""),
                        "verdict": "unknown",
                        "reason": (
                            "Judge emitted an atomic claim without attaching "
                            "a source."
                        ),
                        "evidence_quote": "",
                    }
                    for number in group.citation_numbers
                ]
                seen_numbers.update(group.citation_numbers)
            claims.append(
                {
                    "claim": str(raw_claim.get("claim") or group.text),
                    "source_decisions": decisions,
                }
            )
        for number in group.citation_numbers:
            if number in seen_numbers:
                continue
            source = evidence_by_group.get(group.group_id, {}).get(number, {})
            claims.append(
                {
                    "claim": group.text,
                    "source_decisions": [
                        {
                            "citation_number": number,
                            "paper_id": source.get("paper_id", ""),
                            "verdict": "unknown",
                            "reason": (
                                "Judge omitted this citation from all atomic "
                                "claims."
                            ),
                            "evidence_quote": "",
                        }
                    ],
                }
            )
        normalized[group.group_id] = {
            "group_id": group.group_id,
            "original_text": group.text,
            "atomic_claims": claims,
            "sources": list(evidence_by_group.get(group.group_id, {}).values()),
        }
    return normalized


_VERIFIED_CLAIMS_NAMESPACE = "verified_claims"
_VERIFIED_CLAIMS_VERSION = "verified-v1"


def cited_sentence_identity(
    text: str,
    number_to_paper_id: dict[int, str],
    *,
    local: bool,
) -> str:
    """Stable identity of a cited sentence, independent of citation numbering.

    Local ``[L3]`` markers (leaf drafting) and global ``[12]`` markers (final
    report) are both rewritten to the cited paper ids, so a sentence verified
    by the leaf finalize gate is recognised again after global renumbering and
    polish, as long as its wording and sources are unchanged. Returns "" when a
    citation cannot be mapped to a paper id.
    """
    unmapped = False
    cited: set[str] = set()

    def _ids(numbers: list[int]) -> str:
        nonlocal unmapped
        ids = []
        for number in numbers:
            pid = number_to_paper_id.get(number)
            if not pid:
                unmapped = True
                continue
            ids.append(pid)
            cited.add(pid)
        return "[" + ";".join(sorted(set(ids))) + "]"

    if local:
        normalized = _LOCAL_CITATION_RE.sub(
            lambda m: _ids([int(m.group(1))]), text or ""
        )
        normalized = re.sub(r"\](\s*)\[", ";", normalized)
    else:
        def _global(m: re.Match[str]) -> str:
            numbers: list[int] = []
            for part in m.group(1).split(","):
                numbers.extend(_expand_number_token(part))
            return _ids(numbers)

        normalized = _GLOBAL_CITATION_RE.sub(_global, text or "")
        normalized = re.sub(r"\](\s*)\[", ";", normalized)
    if unmapped or not cited:
        return ""
    normalized = re.sub(
        r"\[([^\[\]]+)\]",
        lambda m: "[" + ";".join(sorted(set(m.group(1).split(";")))) + "]",
        normalized,
    )
    normalized = " ".join(normalized.split()).strip().lower()
    return stable_key(_VERIFIED_CLAIMS_VERSION, normalized, sorted(cited))


def mark_sentence_verified(identity: str) -> None:
    if identity:
        cache_set(_VERIFIED_CLAIMS_NAMESPACE, identity, True)


def is_sentence_verified(identity: str) -> bool:
    return bool(identity) and cache_get(_VERIFIED_CLAIMS_NAMESPACE, identity) is True


_JUDGE_CACHE_NAMESPACE = "citation_judge"
_JUDGE_CACHE_VERSION = "v1"
_SYNTHETIC_UNKNOWN_PREFIXES = (
    "Judge omitted",
    "Judge emitted an atomic claim without",
)


def _judge_cache_key(
    model: str,
    group: CitationGroup,
    number_to_paper: dict[int, Paper],
) -> str:
    """Key a judgment by what the judge actually sees, not by group position.

    Group ids are positional (g001, g002...) and shift whenever a draft is
    revised, so the key uses the sentence, its citation numbers and the cited
    sources' evidence. An unchanged sentence in a revised draft is a hit.
    """
    sources = []
    for number in group.citation_numbers:
        paper = number_to_paper.get(number)
        sources.append(
            [number, paper_payload(paper, group.text) if paper is not None else None]
        )
    return stable_key(
        _JUDGE_CACHE_VERSION,
        model,
        _judge_system_prompt(),
        group.text,
        list(group.citation_numbers),
        sources,
    )


def _judgment_is_cacheable(judgment: dict[str, Any]) -> bool:
    for claim in judgment.get("atomic_claims") or []:
        for decision in claim.get("source_decisions") or []:
            reason = str(decision.get("reason") or "")
            if reason.startswith(_SYNTHETIC_UNKNOWN_PREFIXES):
                return False
    return bool(judgment.get("atomic_claims"))


def _rebind_cached_judgment(
    cached: dict[str, Any],
    group: CitationGroup,
) -> dict[str, Any]:
    rebound = json.loads(json.dumps(cached, ensure_ascii=False))
    rebound["group_id"] = group.group_id
    rebound["original_text"] = group.text
    return rebound


async def judge_citation_groups(
    *,
    client: Any,
    model: str,
    groups: list[CitationGroup],
    number_to_paper: dict[int, Paper],
) -> tuple[dict[str, dict[str, Any]], str]:
    """Judge citation groups, reusing cached judgments for unchanged sentences."""
    cached_judgments: dict[str, dict[str, Any]] = {}
    pending: list[CitationGroup] = []
    keys: dict[str, str] = {}
    for group in groups:
        key = _judge_cache_key(model, group, number_to_paper)
        keys[group.group_id] = key
        cached = cache_get(_JUDGE_CACHE_NAMESPACE, key)
        if isinstance(cached, dict) and cached.get("atomic_claims"):
            cached_judgments[group.group_id] = _rebind_cached_judgment(cached, group)
        else:
            pending.append(group)
    if cached_judgments:
        logger.info(
            "[citation-grounding] judge cache hit for %d/%d group(s)",
            len(cached_judgments),
            len(groups),
        )
    if not pending:
        return cached_judgments, ""
    judgments, error = await _judge_citation_groups_uncached(
        client=client,
        model=model,
        groups=pending,
        number_to_paper=number_to_paper,
    )
    for group in pending:
        judgment = judgments.get(group.group_id)
        if judgment and _judgment_is_cacheable(judgment):
            cache_set(_JUDGE_CACHE_NAMESPACE, keys[group.group_id], judgment)
    if error:
        return {}, error
    merged = dict(cached_judgments)
    merged.update(judgments)
    return merged, ""


async def _judge_citation_groups_uncached(
    *,
    client: Any,
    model: str,
    groups: list[CitationGroup],
    number_to_paper: dict[int, Paper],
) -> tuple[dict[str, dict[str, Any]], str]:
    async def _judge_batch(
        batch: list[CitationGroup],
    ) -> dict[str, dict[str, Any]]:
        user_prompt, evidence = _judge_user_prompt(batch, number_to_paper)
        max_tokens = max(1, CONFIG.citation_grounding_section_judge_max_tokens)
        max_retry_tokens = max(
            max_tokens,
            CONFIG.citation_grounding_length_retry_max_tokens,
        )
        max_retries = max(
            0,
            CONFIG.citation_grounding_length_retry_attempts,
            CONFIG.citation_grounding_json_retry_attempts,
        )
        last_error = "citation judge call was not attempted"

        for attempt in range(max_retries + 1):
            retry_note = ""
            if attempt:
                retry_note = (
                    "\n\nRETRY: The previous response was truncated or invalid. "
                    "Return one complete, compact JSON object only. Do not use "
                    "Markdown fences or explanatory text."
                )
            response = None
            finish_reason = ""
            try:
                response = await chat_completions_create(
                    client,
                    model=model,
                    messages=[
                        {"role": "system", "content": _judge_system_prompt()},
                        {"role": "user", "content": user_prompt + retry_note},
                    ],
                    temperature=CONFIG.citation_grounding_temperature,
                    max_tokens=max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                log_llm_response(
                    "citation_grounding_judge",
                    response,
                    text_preview=200,
                )
                finish_reason = str(
                    getattr(response.choices[0], "finish_reason", "") or ""
                )
                payload = _parse_json_object(_response_text(response))
                return _normalize_judgments(batch, payload, evidence)
            except Exception as exc:
                last_error = str(exc)
                if attempt >= max_retries:
                    break
                if finish_reason == "length":
                    max_tokens = min(
                        max_retry_tokens,
                        max(max_tokens * 2, max_tokens + 512),
                    )
                logger.warning(
                    "[citation-grounding] judge retry %d/%d for %d group(s) "
                    "after finish=%s error=%s",
                    attempt + 1,
                    max_retries,
                    len(batch),
                    finish_reason or "error",
                    last_error,
                )
        raise ValueError(last_error)

    judgments: dict[str, dict[str, Any]] = {}
    batch_size = max(
        1,
        min(len(groups), CONFIG.citation_grounding_batch_max_groups),
    )
    for offset in range(0, len(groups), batch_size):
        batch = groups[offset : offset + batch_size]
        batch_error = ""
        try:
            judgments.update(await _judge_batch(batch))
            continue
        except Exception as batch_exc:
            batch_error = str(batch_exc)
            if len(batch) == 1:
                return {}, batch_error
            logger.warning(
                "[citation-grounding] batch judge failed; retrying "
                f"{len(batch)} groups individually: {batch_error}"
            )
        for group in batch:
            try:
                judgments.update(await _judge_batch([group]))
            except Exception as group_exc:
                return {}, (
                    f"batch judge failed ({batch_error}); individual retry for "
                    f"{group.group_id} failed ({group_exc})"
                )
    return judgments, ""


def _flat_paper(paper: Paper) -> dict[str, Any]:
    return {
        "arxiv_id": paper.arxiv_id,
        "url": paper.url,
        "title": paper.title,
        "authors": paper.authors,
        "year": paper.year,
        "abstract": paper.abstract,
        "tldr": paper.tldr,
        "browse_content": paper.full_text,
        "source": paper.source,
    }


def _ensure_reference(
    paper: Paper,
    *,
    leaf: OutlineLeaf,
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
) -> int:
    if paper.paper_id in ref_map:
        return int(ref_map[paper.paper_id]["num"])
    next_number = max(
        (int(info.get("num") or 0) for info in ref_map.values()),
        default=0,
    ) + 1
    link = (
        f"https://arxiv.org/pdf/{paper.arxiv_id}"
        if paper.arxiv_id
        else paper.url
    )
    ref_map[paper.paper_id] = {"num": next_number, "link": link or ""}
    papers_lookup[paper.paper_id] = _flat_paper(paper)
    if paper.paper_id not in leaf.paper_ids:
        leaf.paper_ids.append(paper.paper_id)
    return next_number


def _gate_risk_score(group: CitationGroup, number_to_paper: dict[int, Paper]) -> tuple[int, int]:
    score = 0
    if re.search(r"\d", group.text):
        score += 3
    if len(group.citation_numbers) > 1:
        score += 2
    for number in group.citation_numbers:
        paper = number_to_paper.get(number)
        if paper is None or not (paper.full_text or paper.abstract or paper.tldr):
            score += 4
    return score, -group.start


async def lightweight_finalize_gate(
    *,
    client: Any,
    model: str,
    body: str,
    local_ref_map: dict[str, int],
    db: PaperDB,
) -> dict[str, Any]:
    uncited_claims = find_uncited_material_claims(body, local=True)
    if uncited_claims:
        return {
            "passed": False,
            "status": "rejected",
            "uncited_material_claims": uncited_claims,
            "feedback": "\n".join(f"- Uncited claim: {claim}" for claim in uncited_claims[:8]),
        }
    groups = extract_citation_groups(body, local=True)
    if not groups:
        return {"passed": True, "status": "no_citations", "feedback": ""}
    number_to_paper = {
        int(number): paper
        for paper_id, number in local_ref_map.items()
        if (paper := db.get(paper_id)) is not None
    }
    limit = max(1, CONFIG.citation_finalize_gate_max_groups)
    selected = sorted(
        groups,
        key=lambda group: _gate_risk_score(group, number_to_paper),
        reverse=True,
    )[:limit]
    judgments, error = await judge_citation_groups(
        client=client,
        model=model,
        groups=selected,
        number_to_paper=number_to_paper,
    )
    if error:
        return {
            "passed": False,
            "status": "judge_unavailable",
            "error": error,
            "feedback": "Citation gate unavailable; strict finalization is blocked.",
        }
    paper_id_by_number = {int(number): str(pid) for pid, number in local_ref_map.items()}
    for group in selected:
        judgment = judgments.get(group.group_id) or {}
        decisions = [
            decision
            for claim in judgment.get("atomic_claims") or []
            for decision in claim.get("source_decisions") or []
        ]
        if decisions and all(d.get("verdict") == "supported" for d in decisions):
            mark_sentence_verified(
                cited_sentence_identity(group.text, paper_id_by_number, local=True)
            )
    failures: list[str] = []
    for group in selected:
        judgment = judgments[group.group_id]
        for claim in judgment.get("atomic_claims") or []:
            bad = [
                decision
                for decision in claim.get("source_decisions") or []
                if decision.get("verdict") in {"unsupported", "partially_supported"}
            ]
            if bad:
                refs = ", ".join(
                    f"L{decision.get('citation_number')}={decision.get('verdict')}"
                    for decision in bad
                )
                failures.append(
                    f"- Claim: {str(claim.get('claim') or group.text)[:400]}\n  Sources: {refs}"
                )
    passed = not failures
    return {
        "passed": passed,
        "status": "passed" if passed else "rejected",
        "checked_group_count": len(selected),
        "judgments": list(judgments.values()),
        "feedback": "\n".join(failures[:8]),
    }
