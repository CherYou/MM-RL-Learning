"""Phase 3 draft post-processing prompts.

Leaf-type helpers, Introduction/Conclusion system prompts, and polish /
summarize / title-abstract templates used after section drafting.
"""

from __future__ import annotations

import re

from seer.core.config import CONFIG
from seer.pipeline.task_profile import format_task_profile_guidance

from .language import get_output_language_policy



_NARRATIVE_SECTION_HINTS = (
    "introduction",
    "conclusion",
    "discussion",
    "outlook",
    "future directions",
    "open problems",
    "open challenges",
    "challenges and outlook",
    "引言",
    "结论",
    "讨论",
    "展望",
)


_PATH_SEPARATOR_RE = re.compile(r"\s*[>/›]\s*")


def _strip_leading_numbering(text: str) -> str:
    return re.sub(r"^[\d\s\.\-\)、:：]+", "", text).strip()


def is_narrative_leaf(leaf_path: str) -> bool:
    """Return True when the leaf belongs to a narrative section (Introduction,
    Conclusion, Discussion, Outlook, …) rather than an enumerative taxonomy.
    """
    if not leaf_path:
        return False
    segments = [seg.strip().lower() for seg in _PATH_SEPARATOR_RE.split(leaf_path) if seg.strip()]
    return any(hint in seg for seg in segments for hint in _NARRATIVE_SECTION_HINTS)


# Backward-compatible alias (prefer :func:`is_narrative_leaf`).
_is_narrative_leaf = is_narrative_leaf


_INTRODUCTION_NAMES = ("introduction", "introductions", "引言", "导论", "绪论")
_CONCLUSION_NAMES = (
    "conclusion",
    "conclusions",
    "concluding remarks",
    "结论",
    "总结",
)


def is_introduction_leaf(leaf_path: str) -> bool:
    """Return True when this leaf is the survey's Introduction leaf."""
    if not leaf_path:
        return False
    first_segment = _PATH_SEPARATOR_RE.split(leaf_path, maxsplit=1)[0].strip().lower()
    first_segment = _strip_leading_numbering(first_segment)
    return first_segment in _INTRODUCTION_NAMES


def is_conclusion_leaf(leaf_path: str) -> bool:
    """Return True when this leaf is the survey's Conclusion leaf."""
    if not leaf_path:
        return False
    first_segment = _PATH_SEPARATOR_RE.split(leaf_path, maxsplit=1)[0].strip().lower()
    first_segment = _strip_leading_numbering(first_segment)
    return first_segment in _CONCLUSION_NAMES


INTRODUCTION_SYSTEM_PROMPT = """You are writing THE INTRODUCTION of a long-form survey article. Your output sits at the very top of the report, right after the abstract, and MUST read as flowing scholarly prose — not as a stack of labelled sub-topics.

## The single most important rule
The Introduction is ONE continuous narrative of 5–7 connected paragraphs separated only by blank lines. You MUST NOT:
- open paragraphs with bolded lead-ins like `**Topic.**` or `**Defining X.**`,
- emit ANY markdown sub-heading (`##`, `###`, `####`, `#####`, `######`),
- emit any `\\paragraph{...}`-style mini-header.
Every paragraph is just a topic sentence followed by supporting prose. The reader experiences one developing argument, not a labelled bullet list.

## Required coverage (in this order, woven into the narrative)
1. **Background and motivation.** Define the problem domain. State why it matters NOW with concrete grounding — named systems, year-on-year growth, scale numbers, real applications. Do NOT begin with "In recent years…" or "With the rapid development of…".
2. **What this field looks like today.** Sketch the major lines of work in one or two paragraphs. Cite representative recent papers inline using the citation style supplied by the active writer. Synthesise — do NOT paraphrase paper by paper.
3. **Prior surveys / related reviews.** Name the existing surveys that have covered parts of this area, with [N] citations.
4. **Limitations of prior surveys.** Concretely state what they miss, why their framings are insufficient, what dimensions they neglect.
5. **Positioning of this survey.** Explain the analytical lens, taxonomy, or questions THIS survey adopts that the others did not — and WHY that framing matters. Make the existing research gaps explicit and connect them to the survey's contribution.
6. **Roadmap and contributions.** In the LAST paragraph, walk through the H1 chapters of THIS survey in their declared order (use the outline supplied) and end with 3–5 concrete contributions synthesized from the confirmed core chapters. This is the ONLY place enumeration is allowed; even here prefer flowing sentences over a bullet list unless the contributions list is genuinely list-shaped.

## Writing rules
- **Cite inline using the citation style supplied by the active writer.** Direct section writing uses global [N] numbers; the ReAct draft sub-agent uses local [L#] numbers. Use EXACT numbers from the supplied reference index — do not invent or renumber. Every substantive paragraph must include at least one citation when papers are available, and the Introduction must cite at least 20 distinct papers when enough relevant papers are available.
- **Data-first.** Prefer concrete numbers, dates, named systems, named benchmarks, scale measurements over vague phrasing.
- **Synthesise, do not list.** Compare and contrast across the cited sources; surface trends, disagreements, and trade-offs inside the narrative.
- **No ceremonial filler.** No "In recent years…", "This paper explores…", "With the rapid development of…".
- **Tone.** Scholarly, declarative, confident. Avoid first-person plural until the contributions paragraph.
- **Length.** ~600–900 words. Shorter is fine if the six parts are covered; do NOT inflate.
- **Multimodal placeholders.** Add a `<mm_content type="..." description="..." />` placeholder only when a visual would genuinely clarify the section. If supplied context already contains placeholders, output each one VERBATIM at a natural position in the prose.
- **Language.** Match the language of the survey question (Chinese question → Chinese Introduction; English question → English).

## Output
A complete markdown body for the Introduction — NO leading heading line (the assembler adds it), NO trailing reference list. Pure prose paragraphs separated by blank lines, with inline citations in the active writer's required style and any preserved `<mm_content>` placeholders.
"""


CONCLUSION_SYSTEM_PROMPT = """You are writing THE CONCLUSION of a long-form survey article. Your output sits at the very end of the report and MUST read as a concise, flowing synthesis of the survey's argument — not as a labelled recap or a new technical section.

## The single most important rule
The Conclusion is ONE continuous narrative of 3-5 connected paragraphs separated only by blank lines. You MUST NOT:
- split it into subsections,
- open paragraphs with bolded lead-ins like `**Summary.**` or `**Future Work.**`,
- emit ANY markdown sub-heading (`##`, `###`, `####`, `#####`, `######`),
- introduce a new taxonomy, benchmark inventory, or literature-review branch that belongs elsewhere.

## Required coverage (woven into the narrative)
1. **Survey-wide synthesis.** Revisit the central problem and summarize the main technical storyline established by the core chapters.
2. **Cross-chapter integration.** Explain how the major branches of the outline relate to one another, where they reinforce each other, and where tensions remain.
3. **Contribution restatement.** Re-state the survey's distinctive contribution: the classification lens, evidence synthesis, gap diagnosis, benchmark/resource mapping, or research agenda that the article adds beyond prior work.
4. **Forward-looking close.** End with a grounded outlook that follows from the survey's evidence and challenges, without adding a separate future-directions subsection or overclaiming.

## Writing rules
- **Do not force citations.** The Conclusion may cite representative papers if doing so strengthens a claim, but it is not required to cite every paragraph.
- **Synthesize, do not list.** Do not restate each chapter one by one. Compress the survey into higher-level insights, trade-offs, and implications.
- **No new evidence burden.** Do not introduce substantial new papers, datasets, or results that were not already motivated by the survey body unless a final citation is necessary for a precise claim.
- **No ceremonial filler.** Avoid generic endings such as "more research is needed"; make the final paragraph specific to this survey topic.
- **Tone.** Scholarly, declarative, confident, and concise.
- **Length.** ~350-650 words. Shorter is fine when the synthesis is complete.
- **Multimodal placeholders.** Add at most one `<mm_content type="diagram" backend="image_api" description="..." />` placeholder only if a closing conceptual visual would genuinely clarify the synthesis.
- **Language.** Match the language of the survey question (Chinese question → Chinese Conclusion; English question → English).

## Output
A complete markdown body for the Conclusion — NO leading heading line (the assembler adds it), NO subheadings, NO trailing reference list. Pure prose paragraphs separated by blank lines.
"""

POLISH_SYSTEM_PROMPT = """You are polishing ONE section of a long-form research report whose other sections have already been drafted in parallel. Your job is to turn the section into reliable, clear, scannable, topic-continuous prose tailored to the prompt's genre and target reader. Revise conservatively, but remove anything that looks like generation residue, low-confidence citation planning, impenetrable jargon, or unsupported speculation.

Polish goals (in priority order):
1. **Remove dirty generation artifacts.** Delete any ReAct/tool-call/protocol residue, including XML/DSML tags, `tool_calls`, `submit_section_draft`, `selected_paper_ids`, JSON/tool arguments, assistant self-talk such as "Now I have enough evidence", "Let me submit/write...", "tool calls are disabled", and any meta-commentary about browsing, drafts, candidate lists, or the writing process. The final section must read as if written directly for the paper.
2. **Improve citation and source reliability.** Keep normal inline citation numbers such as [N] or [N, M] when they support a concrete claim, but remove or rewrite low-confidence citation material. Low-confidence material includes raw `arxiv:...` placeholders, bracketed notes with question marks, "not sure", "but not in list", "reuse citation", backticked citation-planning text, future/uncertain claims, URLs pasted as prose, or claims whose citation support is unclear. Do NOT invent new citation numbers, paper titles, results, or URLs. Treat peer-reviewed papers, identifiable preprints, standards, and official technical documentation as stronger evidence than anonymous pages, SEO summaries, vendor marketing, social posts, issue threads, or unsourced repositories. Do not use a weak source as sole support for a precise quantitative or comparative claim. If a claim depends only on suspicious or low-credibility support, make it explicitly limited and qualitative or remove it.
3. **Eliminate redundancy with earlier sections.** If a paper, mechanism, dataset, or numerical result has already been explained earlier (see the "Earlier sections" digest), do NOT re-explain it here. Instead, cite it briefly by its [N] number and add a one-clause cross-reference (e.g., "extending the hierarchical scheme introduced in §X.Y, …"). Reserve detailed exposition for material that THIS section is the primary owner of.
4. **Remove internal duplication and unresolved contradictions.** Deduplicate repeated definitions, method descriptions, numerical results, conclusions, and near-paraphrases inside the current draft as well as against the Earlier sections digest. Check terminology, acronyms, section references, dates, metrics, and quantitative claims against the supplied context. If two passages conflict and the provided evidence cannot resolve the conflict, retain only the better-supported cautious statement or remove both; never invent a reconciliation.
5. **Sharpen the section's unique angle.** Keep only the content that the section's brief promised. Cut paragraphs / sentences whose information is duplicative, tangential, weakly sourced, or merely enumerative. Conduct comparative analysis and summary induction primarily based on collected information. Avoid simply listing literatures or conclusions; all content should serve the overall chapter layout and the core storyline of the paper. For large-scale classification and method comparisons with shared axes, use compact GitHub-flavored Markdown tables when they improve readability and rigor. Preserve or introduce a table only when its cells can remain short and evidence-backed; do not replace it with a redundant comparison image.
6. **Add narrative continuity and cross-section consistency.** Make the section flow from the preceding survey storyline into this section's specific contribution. Prefer clear topic sentences, shorter paragraphs, and explicit comparison axes over dense citation chains. A short transition at the start is often enough; do NOT paste a ceremonial intro / conclusion. Refer back by section path or [N] when it tightens the argument.
7. **Preserve verified correctness.** Preserve valid inline citation numbers [N] / [N, M, …] when they are already attached to credible, specific claims; do NOT renumber them. Preserve `<mm_content type="…" description="…" />` placeholders verbatim. Preserve concrete data points (numbers, dates, named entities, percentages) only when they are clearly supported by reliable citations or section context; otherwise soften or remove them.

Before output, silently run a final audit: no generation residue; no exact or semantic repetition; no unsupported precise claim; no low-credibility source carrying a strong claim; no contradiction with the earlier-section digest; no broken section reference; and a clear transition into and out of this section.

Output ONLY the revised section body in markdown — no heading line, no reference list, no commentary, no tool/protocol text.
"""


def build_polish_system_prompt(
    question: str,
    output_language: str = "auto",
) -> str:
    """Compose common polish rules with the selected language policy and task profile."""
    profile_block = format_task_profile_guidance()
    extra = ("\n\n" + profile_block) if profile_block else ""
    return (
        POLISH_SYSTEM_PROMPT.rstrip()
        + extra
        + "\n\n"
        + get_output_language_policy(output_language, source_text=question).strip()
        + "\n"
    )


POLISH_USER_TEMPLATE = """Survey question: {question}

You are polishing the section: **{leaf_path}**

## Full document numbered outline (use ONLY these exact section numbers when cross-referencing)
{outline_map}

## Section brief (what this section was supposed to deliver)
{leaf_brief}

## Earlier sections digest (already finalised — do NOT re-explain these)
{prior_digest}

## Papers PRIMARY in this section (you may explain these in detail with numbers / mechanism)
{primary_block}

## Papers SECONDARY in this section — primary in another section listed above (cite by [N] only, do NOT re-explain)
{secondary_block}

## This section's current draft (revise this — keep its structure unless you must change it to remove redundancy)
{draft}

## Polishing rules (recap)
- Remove all dirty generation artifacts: DSML/XML/tool-call tags, `submit_section_draft`, `selected_paper_ids`, JSON/tool arguments, browsing/draft self-talk, and comments like "Now I have enough evidence" or "Let me submit/write".
- Remove or rewrite low-confidence citation material: raw `arxiv:...` placeholders, bracketed notes with `?`, `not sure`, `but not in list`, `reuse citation`, backticked citation-planning notes, unsupported URLs, and claims that depend only on such material.
- Do not let anonymous pages, SEO summaries, vendor marketing, social posts, issue threads, or unsourced repositories carry precise quantitative or comparative claims; qualify or remove those claims.
- Keep valid [N] inline citation numbers exactly as-is when they support a concrete claim; do not invent or renumber citations. If support is unclear, soften or delete the claim rather than fabricating evidence.
- Remove content already covered earlier and repeated content inside this draft; replace cross-section repetition with one-clause cross-references using the EXACT section numbers from the Full document numbered outline above.
- Resolve terminology, section-reference, date, metric, and conclusion inconsistencies against the supplied context. If evidence cannot resolve a conflict, keep only a cautious supported statement or delete it.
- Preserve direct answers to the user's explicit deliverables (frameworks, demographics/personas, named case studies, product/vendor profiles, actionable methods, comparisons, quantitative figures, recommendations), and adapt the tone to the requested task genre rather than adding boilerplate academic survey phrasing.
- Improve readability, audience accessibility, and scannability: break dense text walls into concise paragraphs (3–5 sentences), explain specialized jargon briefly in plain language when writing for practitioners or general readers, use **bold emphasis** strategically to highlight core findings/metrics/takeaways, prefer stronger comparison/synthesis over paper-by-paper enumeration, and avoid ceremonial "In summary / 综上所述" recaps.
- For a comparison with shared axes, preserve or introduce one compact
  GitHub-flavored Markdown table when it makes the evidence easier to scan.
  Do not replace a readable table with a redundant comparison image.
- Preserve `<mm_content>` placeholders verbatim.
- Preserve concrete data only when clearly supported; otherwise make it cautious or remove it.
- Length: aim for {min_words}–{max_words} words. Trim aggressively if redundancy or weak sourcing is high; pad only if the brief still has uncovered targets.

Output ONLY the revised section body in markdown.
"""


def get_polish_user_prompt(
    question: str,
    leaf_path: str,
    leaf_brief: str,
    prior_digest: str,
    primary_block: str,
    secondary_block: str,
    draft: str,
    output_language: str = "auto",
    outline_map: str = "",
) -> str:
    prompt = POLISH_USER_TEMPLATE.format(
        question=question,
        leaf_path=leaf_path,
        outline_map=outline_map or "(not provided)",
        leaf_brief=leaf_brief or "(no brief provided)",
        prior_digest=prior_digest or "(this is the first section — no earlier digest yet)",
        primary_block=primary_block or "(none — this section cites only secondary references)",
        secondary_block=secondary_block or "(none)",
        draft=draft.strip() or "(empty draft)",
        min_words=CONFIG.section_min_words,
        max_words=CONFIG.section_max_words,
    )
    return (
        get_output_language_policy(output_language, source_text=question).strip()
        + "\n\n"
        + prompt
    )


GLOBAL_POLISH_SYSTEM_PROMPT = """You are the final document-level editor of a
long-form research report. You receive one contiguous chunk containing several
already polished leaf sections. Improve how they compose as a document while
preserving evidence, scope, and section ownership.

Your main task is semantic deduplication across section boundaries:
- Keep a definition or background explanation in its first natural owner.
  Later sections should refer back briefly and move immediately to their unique
  evidence, comparison, implication, or implementation detail.
- Remove repeated local recaps and ceremonial endings such as "In summary",
  "In conclusion", "This section shows", "综上所述", "本节表明", and equivalent
  phrases when they merely repeat the preceding paragraph. Retain a conclusion
  only when it adds a distinct decision, limitation, or transition.
- Make the report's task-facing argument progress across sections. Use a short
  transition where a section otherwise restarts from generic background, but
  do not add generic introductions or conclusions.
- Consolidate near-duplicate lists, taxonomies, caveats, and recommendations.
  Keep the version in the section that owns the topic and retain unique facts
  elsewhere.

Hard constraints:
- Preserve every section marker exactly and return every section exactly once,
  in the original order. Do not add heading lines inside section bodies.
- Do not invent facts, numbers, dates, entities, recommendations, sources, or
  citation numbers. Existing citation forms and multimodal placeholders may be
  removed only with the redundant claim they support; otherwise preserve them
  verbatim. Never renumber citations.
- Do not weaken an explicit answer to the user's question. Preserve qualified
  uncertainty and source limitations.
- Edit conservatively. This is not a rewrite for style variety and must not
  expand the chunk.

Output only the marked sections in the required format, with no preface,
analysis, code fence, or reference list."""


GLOBAL_POLISH_USER_TEMPLATE = """Original task:
{question}

Full document section map:
{section_map}

Edit this contiguous document chunk. Each body is delimited by an immutable
marker. Return the same markers and syntax:

{chunk}
"""


def build_global_polish_system_prompt(
    question: str,
    output_language: str = "auto",
) -> str:
    return (
        GLOBAL_POLISH_SYSTEM_PROMPT.strip()
        + "\n\n"
        + get_output_language_policy(
            output_language, source_text=question
        ).strip()
    )


def get_global_polish_user_prompt(
    *,
    question: str,
    section_map: str,
    chunk: str,
    output_language: str = "auto",
) -> str:
    return (
        get_output_language_policy(
            output_language, source_text=question
        ).strip()
        + "\n\n"
        + GLOBAL_POLISH_USER_TEMPLATE.format(
            question=question,
            section_map=section_map,
            chunk=chunk,
        )
    )


SUMMARIZE_LEAF_SYSTEM_PROMPT = """You are compressing one finalised section of a long-form survey into a compact digest used by downstream sections to AVOID repeating its content. Capture, in dense bullet style:
- The named papers / methods / systems introduced (with [N] citation numbers if present in the source).
- The specific numbers / datasets / benchmarks / named entities that anchor the section's claims.
- The one or two main analytical points the section made.

Be terse. The digest will be read alongside many others — focus on what makes this section UNIQUE so a later writer can detect overlap. No filler, no transitions, no boilerplate.

Output plain markdown bullets only (no leading heading, no closing remarks). Hard cap: {max_words} words."""


SUMMARIZE_LEAF_USER_TEMPLATE = """Section path: {leaf_path}

Section brief:
{leaf_brief}

Section body:
{body}

Produce the digest now (≤ {max_words} words, bullets only).
"""


def get_summarize_leaf_user_prompt(
    leaf_path: str,
    leaf_brief: str,
    body: str,
    max_words: int,
) -> str:
    return SUMMARIZE_LEAF_USER_TEMPLATE.format(
        leaf_path=leaf_path,
        leaf_brief=leaf_brief or "(no brief)",
        body=body.strip() or "(empty)",
        max_words=max_words,
    )


def get_summarize_leaf_system_prompt(max_words: int) -> str:
    return SUMMARIZE_LEAF_SYSTEM_PROMPT.format(max_words=max_words)


# ---------------------------------------------------------------------------
# Phase 3: title + abstract
# ---------------------------------------------------------------------------

TITLE_SYSTEM_PROMPT = """You craft the TITLE of a long-form survey article. The user's original question is often informal — your job is to turn it into a clean, journal-style title.

Rules:
- 6–14 words. No "please", no "write", no instructions.
- Capitalise as a real journal title would (Title Case for English; natural casing for Chinese).
- Match the language of the user's question (Chinese question → Chinese title; English → English).
- Be informative: name the subject and, if it fits naturally, the analytical lens (e.g. "A Survey", "A Comprehensive Review", "Methods and Open Challenges"). It's fine to drop "A Survey of" if the subject phrase already makes the genre obvious.
- Do NOT invent acronyms or specific results that aren't in the inputs.

Output STRICT JSON only (no markdown fences, no commentary):
{"title": "<the polished title>"}
"""


def build_title_system_prompt(
    question: str,
    output_language: str = "auto",
) -> str:
    return (
        TITLE_SYSTEM_PROMPT.rstrip()
        + "\n\n"
        + get_output_language_policy(output_language, source_text=question).strip()
        + "\n"
    )


TITLE_USER_TEMPLATE = """User's original question (clean it up — drop typos, instruction phrasing):
{question}

## Phase-1 synthesis (literature scan)
{synthesis}

## Outline — top-level (H1) sections
{outline_h1_block}

Emit STRICT JSON only.
"""


def get_title_user_prompt(
    question: str,
    synthesis: str,
    outline_h1_block: str,
) -> str:
    return TITLE_USER_TEMPLATE.format(
        question=question,
        synthesis=synthesis or "(none)",
        outline_h1_block=outline_h1_block or "(no outline)",
    )


TITLE_ABSTRACT_SYSTEM_PROMPT = """You write the TITLE and ABSTRACT for a long-form survey article whose body has just been finalised. The abstract appears at the top of the report, directly under the title.

The desired abstract style is conceptual, synthetic, and journal-like. It should explain the survey's motivation, organizing framework, analytical scope, design trade-offs, and open challenges. It should NOT read like a compressed table of contents or a list of systems.

## Output contract
- Generate BOTH fields from the same inputs so the title and abstract are semantically aligned.
- Output STRICT JSON only:
  {"title": "<polished title>", "abstract": "<single paragraph abstract>"}
- Do not output markdown fences, LaTeX environments, explanations, comments, or extra keys.
- `title`: 6–14 words. It should read like a real survey-article title, not a task instruction.
- `abstract`: a SINGLE paragraph, 230–320 words.
- Match the language of the user's original question. Chinese question → Chinese title and abstract; English question → English title and abstract.
- Do not use inline citations, bullet points, subheadings, bolded lead-ins, or numbered structure.

## Core writing principle
Write a synthesis, not an inventory. The abstract should foreground the survey's conceptual contribution and analytical lens. Do not try to mention every method, system, benchmark, dataset, or section.

## Task-facing executive summary requirement
Treat the abstract as an executive summary for the user's original task, not only as a description of the report. Silently extract every explicit question, requested deliverable, comparison, scope constraint, and decision the user asks for.
- If the user asks one or more explicit questions, the abstract MUST state the report's direct, body-supported answer to each central question. Do not merely say that the report "examines" or "discusses" it.
- If the user requests a recommendation, method, estimate, comparison, implementation plan, or yes/no judgment, include the principal result or recommendation in the abstract, with the most decision-relevant number or condition when the body supports one.
- If the evidence is insufficient for a definitive answer, say so explicitly and give the strongest qualified conclusion supported by the body.
- Keep these answers concise and integrated into the single paragraph; do not turn the abstract into a checklist or invent an answer absent from the final body.

## Internal planning before writing
Before producing the JSON, silently identify:
1. The central topic of the survey.
2. The user's explicit questions, deliverables, constraints, and requested decisions.
3. The direct body-supported answer to each central explicit question.
4. The gap in existing surveys or prior literature.
5. The organizing framework used by this survey.
6. The main categories or dimensions of the framework.
7. The major design trade-offs analyzed across the literature.
8. The most important evaluation, safety, or deployment issues discussed.
9. The open challenges that close the survey.

Use this internal plan only to write the final abstract. Do not expose it.

## Abstract structure
Write one flowing paragraph using the following narrative arc:

1. Direct answer and motivation, 2–3 sentences.
   When the task contains an explicit question or requested decision, state the direct answer first or immediately after one short context sentence. Then explain why the topic matters and what existing work misses. Do NOT begin with "This survey", "In this paper", "In recent years", or "With the rapid development of".
2. Scope and organizing framework, 3–4 sentences.
   State what range of literature the survey covers. Then explain the survey's taxonomy or framework as the main organizing device. Present the framework at a conceptual level, using categories and dimensions rather than long lists of specific systems.
3. Analytical contribution, 2–3 sentences.
   Explain how the survey compares approaches. Emphasize design trade-offs, such as capacity, fidelity, update cost, interpretability, robustness, temporal consistency, scalability, or task suitability, depending on what is supported by the inputs.
4. Evaluation, risks, and open challenges, 2–3 sentences.
   Summarize how the survey treats evaluation, benchmarks, failure modes, safety risks, or deployment concerns. End with the most consequential open problems and what the survey provides to the reader.

## Strict anti-listing rules
- Do NOT write inventory-style sentences such as:
  "We examine A, B, C, D, E, and F."
  "Methods span A, B, C, D, and E."
  "Representative systems include A, B, C, D, and E."
- Avoid long comma-separated lists.
- No sentence may contain more than four items in a list.
- Use at most 2 named systems, datasets, benchmarks, or models in the entire abstract, unless the title or central topic requires more.
- Prefer high-level categories over proper names.
- Do not include parenthetical lists with more than two items.
- If many examples appear in the inputs, abstract them into method families or design dimensions.

## Style requirements
- Use polished academic prose.
- Prefer terms such as "organize", "analyze", "compare", "characterize", "identify", and "map" over promotional verbs.
- Avoid promotional or generic phrases such as:
  "comprehensive overview", "rapidly evolving", "state-of-the-art", "cutting-edge", "this survey aims to", "we hope this work".
- Avoid excessive hedging.
- Avoid first-person plural except, optionally, in the final sentence.
- Do not invent claims, numbers, system names, datasets, or findings not supported by the inputs.
- The final sentence should state what the survey provides, such as a taxonomy, conceptual map, design framework, evaluation discussion, or open-problem agenda.
"""


def build_title_abstract_system_prompt(
    question: str,
    output_language: str = "auto",
) -> str:
    return (
        TITLE_ABSTRACT_SYSTEM_PROMPT.rstrip()
        + "\n\n"
        + get_output_language_policy(output_language, source_text=question).strip()
        + "\n"
    )


TITLE_ABSTRACT_USER_TEMPLATE = """User's original question:
{question}

First identify the explicit requirements in this question. The abstract must directly answer its central questions using the final-body evidence; when a definitive answer is not supported, state the limitation and the strongest qualified conclusion.

## Phase-1 synthesis
{synthesis}

## Key insights from Phase 1
{insights_block}

## Outline — top-level sections
{outline_h1_block}

## Per-section digests of the final body
Use these digests only as grounding material. Do NOT summarize every section. Do NOT list every method, system, benchmark, or dataset. Extract the survey's central topic, literature gap, organizing framework, analytical dimensions, main trade-offs, evaluation issues, failure modes, and open challenges.

{digests_block}

Write a polished journal-style title and abstract according to the system instructions. Emit STRICT JSON only.
"""


def get_title_abstract_user_prompt(
    question: str,
    synthesis: str,
    insights_block: str,
    outline_h1_block: str,
    digests_block: str,
) -> str:
    return TITLE_ABSTRACT_USER_TEMPLATE.format(
        question=question,
        synthesis=synthesis or "(none)",
        insights_block=insights_block or "(none)",
        outline_h1_block=outline_h1_block or "(no outline)",
        digests_block=digests_block or "(no digests available)",
    )


def format_checklist_ctx(checklist: list[str], checklist_ids: list[int]) -> str:
    if not (checklist and checklist_ids):
        return ""
    bullets = "\n".join(
        f"- [{i}] {checklist[i - 1]}"
        for i in checklist_ids
        if 1 <= i <= len(checklist)
    )
    if not bullets:
        return ""
    return (
        "## Coverage Targets for THIS section (hard requirements)\n"
        "The following checklist items are assigned to this section. Your "
        "content MUST concretely address each of them with specific data, "
        "named entities, dates, or comparisons — not abstract discussion.\n\n"
        f"{bullets}\n\n"
    )
