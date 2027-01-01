"""General-purpose task profiling for audience-adaptive writing and source routing.

Performs one lightweight, zero-hardcoding classification pass on the user's
research prompt (cached in ``<run_dir>/task_profile.json``) to determine:
  - ``report_genre``: natural genre matching the user's request
  - ``target_audience``: intended reader persona
  - ``use_arxiv_search``: whether academic preprints (arXiv) are a primary
    source for this query or whether authoritative web sources should lead
  - ``recommended_tone``: concise readability/clarity guidance for the reader
  - ``key_deliverables``: explicit deliverables requested in the prompt
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from seer.utils.llm import chat_completions_create, get_outline_client


VALID_GENRES = (
    "academic_survey",
    "engineering_architecture",
    "market_industry",
    "practitioner_guide",
    "policy_economics",
    "humanities_cultural",
    "general_research_report",
)

_ACTIVE_TASK_PROFILE: dict[str, Any] | None = None

_CLASSIFIER_SYSTEM_PROMPT = """You classify a user's deep-research request so a writing and retrieval pipeline can match the right report genre, reader accessibility, and search sources.

Return ONLY one compact JSON object with these exact keys:
{
  "report_genre": "academic_survey | engineering_architecture | market_industry | practitioner_guide | policy_economics | humanities_cultural",
  "target_audience": "concise description of the intended reader (e.g., game developers, software architects, business analysts, K-12 educators, general readers, scientific researchers)",
  "use_arxiv_search": true or false,
  "recommended_tone": "1 concise sentence specifying the ideal tone, jargon handling, and presentation style for this reader",
  "key_deliverables": ["3 to 6 concrete deliverables or questions explicitly requested by the user"]
}

Decision rule for `use_arxiv_search`:
- Set `true` ONLY when the prompt primarily concerns scientific/academic research, mathematical/algorithmic methodology, physics/CS/ML/biomedical literature reviews, or frontier academic techniques where arXiv preprints are a primary authoritative source.
- Set `false` when the prompt primarily asks for market/industry analysis, consumer or user demographics/personas, product/vendor comparisons, practitioner/developer playbooks, protocol/cloud engineering specs, public policy/fiscal analysis, cultural/literary/historical study notes, or general-audience guides where authoritative web reports, official documentation, industry statistics, and primary articles should lead (and academic preprints would add off-topic jargon).

Return valid JSON only with no markdown fences or commentary."""


def get_active_task_profile() -> dict[str, Any] | None:
    return _ACTIVE_TASK_PROFILE


def set_active_task_profile(profile: dict[str, Any] | None) -> None:
    global _ACTIVE_TASK_PROFILE
    _ACTIVE_TASK_PROFILE = dict(profile) if isinstance(profile, dict) and profile else None


def _default_profile(topic: str) -> dict[str, Any]:
    return {
        "report_genre": "general_research_report",
        "target_audience": "informed readers",
        "use_arxiv_search": False,
        "recommended_tone": (
            "Clear, well-structured, audience-appropriate prose that explains "
            "specialized terms plainly and highlights key takeaways."
        ),
        "key_deliverables": [],
        "topic_preview": (topic or "")[:160],
        "source": "default_fallback",
    }


def _extract_json(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _normalize_profile(raw: dict[str, Any], topic: str) -> dict[str, Any]:
    base = _default_profile(topic)
    genre = str(raw.get("report_genre") or "").strip().lower()
    if genre not in VALID_GENRES:
        genre = "general_research_report"
    audience = str(raw.get("target_audience") or "").strip() or base["target_audience"]
    use_arxiv = bool(raw.get("use_arxiv_search", False))
    tone = str(raw.get("recommended_tone") or "").strip() or base["recommended_tone"]
    deliverables = [
        str(item).strip()
        for item in (raw.get("key_deliverables") or [])
        if str(item).strip()
    ][:8]
    return {
        "report_genre": genre,
        "target_audience": audience,
        "use_arxiv_search": use_arxiv,
        "recommended_tone": tone,
        "key_deliverables": deliverables,
        "topic_preview": (topic or "")[:160],
        "source": str(raw.get("source") or "llm_classifier"),
    }


async def ensure_task_profile(
    topic: str,
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Load cached task_profile.json or classify the prompt once via LLM."""
    cache_path = (run_dir / "task_profile.json") if run_dir is not None else None
    if cache_path is not None and cache_path.is_file():
        try:
            loaded = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("report_genre"):
                profile = _normalize_profile(loaded, topic)
                set_active_task_profile(profile)
                return profile
        except Exception:
            pass

    if os.getenv("SURVEY_TASK_PROFILE_ENABLED", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        set_active_task_profile(None)
        return _default_profile(topic)

    profile = _default_profile(topic)
    try:
        client, model = get_outline_client()
        resp = await chat_completions_create(
            client,
            model=model,
            messages=[
                {"role": "system", "content": _CLASSIFIER_SYSTEM_PROMPT},
                {"role": "user", "content": f"Research request:\n{(topic or '').strip()}"},
            ],
            temperature=0.0,
            max_tokens=512,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw_text = (resp.choices[0].message.content or "").strip()
        parsed = _extract_json(raw_text)
        if parsed:
            parsed["source"] = f"llm:{model}"
            profile = _normalize_profile(parsed, topic)
    except Exception as exc:
        print(f"[seer] Task profile classification fallback ({type(exc).__name__}): {exc}")

    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps(profile, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
    set_active_task_profile(profile)
    return profile


def format_task_profile_guidance(profile: dict[str, Any] | None = None) -> str:
    """Format concise audience/genre/readability guidance for prompts."""
    active = profile if profile is not None else get_active_task_profile()
    if not active:
        return ""
    genre = str(active.get("report_genre") or "general_research_report")
    audience = str(active.get("target_audience") or "informed readers")
    tone = str(active.get("recommended_tone") or "")
    deliverables = active.get("key_deliverables") or []
    lines = [
        "## Task Genre & Reader Adaptation",
        f"- Report genre: `{genre}` (target reader: {audience}).",
    ]
    if tone:
        lines.append(f"- Recommended tone & clarity: {tone}")
    if deliverables:
        lines.append("- Explicit user deliverables to cover clearly: " + "; ".join(deliverables[:6]) + ".")
    if genre != "academic_survey":
        lines.extend(
            [
                "- Write for the target reader rather than defaulting to a dense academic journal survey style.",
                "- Define specialized technical or academic terms briefly in plain language on first use; avoid unnecessary jargon.",
                "- Make key insights, metrics, and practical conclusions easy to scan via crisp paragraphs, strategic **bold emphasis** on core takeaways, and compact comparison tables where helpful.",
            ]
        )
    return "\n".join(lines)
