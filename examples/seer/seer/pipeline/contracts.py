from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence

from seer.tools.multimodal import find_mm_markers
from seer.schemas.outline import Outline, OutlineLeaf


_NON_WORD_RE = re.compile(r"[^a-z0-9]+")
_CITATION_LINK_RE = re.compile(r"\[\[(\d+)\]\]\([^)]+\)")
_CITATION_INLINE_LINK_RE = re.compile(r"(?<!\[)\[(\d+)\]\((https?://[^)]+)\)")
_CITATION_BLOCK_RE = re.compile(r"(?<!\[)\[([0-9,\s\u2013\u2014-]+)\](?!\])")


def _slugify(text: str, *, fallback: str = "section") -> str:
    slug = _NON_WORD_RE.sub("_", (text or "").strip().lower()).strip("_")
    return slug or fallback


def build_section_id(heading_path: Sequence[str]) -> str:
    parts = [_slugify(part, fallback="section") for part in heading_path if str(part).strip()]
    return "__".join(parts) or "section"


def _strip_citation_hyperlinks(text: str) -> str:
    text = _CITATION_LINK_RE.sub(r"[\1]", text)
    text = _CITATION_INLINE_LINK_RE.sub(r"[\1]", text)
    return text


def _expand_citation_token(token: str) -> list[int]:
    token = (token or "").strip().replace("\u2013", "-").replace("\u2014", "-")
    if not token:
        return []
    if token.isdigit():
        return [int(token)]
    match = re.fullmatch(r"(\d+)\s*-\s*(\d+)", token)
    if not match:
        return []
    start = int(match.group(1))
    end = int(match.group(2))
    if end < start or end - start > 1000:
        return []
    return list(range(start, end + 1))


def extract_reference_numbers(text: str) -> list[int]:
    numbers: list[int] = []
    seen: set[int] = set()
    cleaned = _strip_citation_hyperlinks(text or "")
    for match in _CITATION_BLOCK_RE.finditer(cleaned):
        for part in match.group(1).split(","):
            for number in _expand_citation_token(part):
                if number in seen:
                    continue
                seen.add(number)
                numbers.append(number)
    return numbers


@dataclass
class DraftLeafInput:
    section_id: str
    heading_path: list[str]
    raw_heading_path: list[str]
    title: str
    heading_level: int
    brief: str = ""
    paper_ids: list[str] = field(default_factory=list)
    checklist_ids: list[int] = field(default_factory=list)
    source: str = "seer"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DraftCitation:
    number: int
    paper_id: str = ""
    title: str = ""
    url: str = ""
    year: str = ""
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DraftSection:
    section_id: str
    heading_path: list[str]
    title: str
    heading_level: int
    content_md: str
    citations: list[DraftCitation] = field(default_factory=list)
    source_paper_ids: list[str] = field(default_factory=list)
    checklist_ids: list[int] = field(default_factory=list)
    multimodal: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "heading_path": list(self.heading_path),
            "title": self.title,
            "heading_level": self.heading_level,
            "content_md": self.content_md,
            "citations": [item.to_dict() for item in self.citations],
            "source_paper_ids": list(self.source_paper_ids),
            "checklist_ids": list(self.checklist_ids),
            "multimodal": [_json_safe(item) for item in self.multimodal],
            "metadata": _json_safe(self.metadata),
        }


@dataclass
class DraftDocument:
    schema_version: str
    question: str
    title: str
    abstract: str
    report_md: str
    outline_json: dict[str, Any]
    sections: list[DraftSection] = field(default_factory=list)
    references: list[DraftCitation] = field(default_factory=list)
    used_reference_numbers: list[int] = field(default_factory=list)
    mm_records: list[dict[str, Any]] = field(default_factory=list)
    compatibility: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "question": self.question,
            "title": self.title,
            "abstract": self.abstract,
            "report_md": self.report_md,
            "outline_json": _json_safe(self.outline_json),
            "sections": [section.to_dict() for section in self.sections],
            "references": [item.to_dict() for item in self.references],
            "used_reference_numbers": list(self.used_reference_numbers),
            "mm_records": [_json_safe(item) for item in self.mm_records],
            "compatibility": _json_safe(self.compatibility),
        }


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def make_citation_lookup(ref_map: dict[str, dict[str, Any]], papers_lookup: dict[str, dict[str, Any]]) -> dict[int, DraftCitation]:
    by_number: dict[int, DraftCitation] = {}
    for paper_id, info in ref_map.items():
        try:
            number = int(info.get("num"))
        except (TypeError, ValueError):
            continue
        paper = papers_lookup.get(paper_id) or {}
        url = (
            str(info.get("link") or "").strip()
            or str(paper.get("url") or "").strip()
            or str(paper.get("arxiv_id") or "").strip()
        )
        by_number[number] = DraftCitation(
            number=number,
            paper_id=paper_id,
            title=str(paper.get("title") or ""),
            url=url,
            year=str(paper.get("year") or ""),
            source=str(paper.get("source") or ""),
        )
    return by_number


def _multimodal_for_leaf(
    leaf: OutlineLeaf,
    body: str,
    mm_records: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    matched = [
        _json_safe(record)
        for record in mm_records
        if str(record.get("leaf_path") or record.get("leaf") or "").strip() == leaf.path
    ]
    if matched:
        return matched
    return [
        {
            "type": marker.type,
            "description": marker.description,
            "backend": marker.backend,
            "raw": marker.raw,
            "extra": _json_safe(marker.extra),
        }
        for marker in find_mm_markers(body or "")
    ]


def build_draft_section(
    leaf: OutlineLeaf,
    body: str,
    *,
    citation_lookup: dict[int, DraftCitation],
    mm_records: Iterable[dict[str, Any]] = (),
) -> DraftSection:
    heading_path = [leaf.h1, leaf.h2] + ([leaf.h3] if leaf.h3 else [])
    citation_numbers = extract_reference_numbers(body)
    citations = [
        citation_lookup[number]
        for number in citation_numbers
        if number in citation_lookup
    ]
    return DraftSection(
        section_id=build_section_id(heading_path),
        heading_path=heading_path,
        title=leaf.heading,
        heading_level=leaf.heading_level,
        content_md=body,
        citations=citations,
        source_paper_ids=list(leaf.paper_ids),
        checklist_ids=list(leaf.checklist_ids),
        multimodal=_multimodal_for_leaf(leaf, body, mm_records),
        metadata={
            "leaf_path": leaf.path,
            "raw_heading_path": [leaf.h1, leaf.h2] + ([leaf.h3] if leaf.h3 else []),
        },
    )


def build_draft_document(
    *,
    question: str,
    outline: Outline,
    title: str,
    abstract: str,
    report_md: str,
    leaf_contents: Iterable[tuple[OutlineLeaf, str]],
    ref_map: dict[str, dict[str, Any]],
    papers_lookup: dict[str, dict[str, Any]],
    used_reference_numbers: Iterable[int],
    mm_records: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    mm_records_list = [_json_safe(record) for record in mm_records]
    citation_lookup = make_citation_lookup(ref_map, papers_lookup)
    sections = [
        build_draft_section(
            leaf,
            body,
            citation_lookup=citation_lookup,
            mm_records=mm_records_list,
        )
        for leaf, body in leaf_contents
    ]
    references = [
        citation_lookup[number]
        for number in used_reference_numbers
        if number in citation_lookup
    ]
    document = DraftDocument(
        schema_version="survey-draft-v1",
        question=question,
        title=title,
        abstract=abstract,
        report_md=report_md,
        outline_json=outline.to_json(),
        sections=sections,
        references=references,
        used_reference_numbers=[int(number) for number in used_reference_numbers],
        mm_records=mm_records_list,
        compatibility={
            "phase3_markdown_contract": {
                "report_md_embedded": True,
                "section_content_field": "content_md",
            },
            "phase4_boundary": {
                "can_reuse_report_markdown": True,
                "still_requires_outline_json_file": True,
                "still_requires_papers_jsonl_file": True,
            },
        },
    )
    return document.to_dict()
