"""Prompts for the Phase-3 ReAct draft leaf agent.

This module intentionally does not import or embed the old direct section
writer system prompt. The leaf agent has a different control flow: it must call
tools, submit a draft, critique it, revise, and then finalize. The constants
below keep the useful writing constraints from the old prompt while avoiding
conflicting instructions such as "output only the section body" at the top-level
system turn before tool use has finished.
"""

from __future__ import annotations

from typing import Any

from seer.pipeline.task_profile import format_task_profile_guidance, get_active_task_profile

from .language import get_output_language_policy

from .draft_post import (
    CONCLUSION_SYSTEM_PROMPT,
    INTRODUCTION_SYSTEM_PROMPT,
    is_conclusion_leaf,
    is_introduction_leaf,
    is_narrative_leaf,
)


DRAFT_LEAF_CONCLUSION_USER_NOTE = """### Conclusion
Follow the Conclusion writing standards in **Additional Module-Specific Instructions**
when present. Citations may be omitted only for pure synthesis of earlier
chapters that introduces no new externally verifiable factual claim. Cite every
new concrete claim about a method, number, result, comparison, limitation,
cause, or effect at the smallest supported clause.
"""


DRAFT_LEAF_INTRODUCTION_USER_NOTE = """### Introduction
Follow the Introduction writing standards in **Additional Module-Specific Instructions**
when present. Use paper_id citations from the candidate list or discovered sources.
"""


DRAFT_LEAF_STRICT_CITATION_RULES = """## Strict Claim-Level Citation Grounding (mandatory)
- Citation recall is claim-level, not paragraph-level: cite every material,
  externally verifiable factual claim at the smallest sentence or clause span
  that the evidence supports. This includes claims in tables, comparisons,
  numbers, dates, mechanisms, outcomes, limitations, and boundary conditions.
- Citation precision is strict: cite a source only when inspected evidence from
  that source directly supports the exact adjacent claim under the same scope,
  entity, setting, population or dataset, metric or baseline, and qualifiers.
  A title, topical similarity, paper_id, or search-result snippet alone is not
  sufficient support for a precise factual claim.
- Do not overclaim from a source. Never strengthen association into causation,
  possibility into demonstrated effectiveness, a result in one setting into a
  universal conclusion, or a source's wording into a broader number,
  comparison, trend, novelty, or certainty. Narrow, qualify, split, or remove a
  claim when the retained evidence supports only a weaker statement.
- Compound claims require clause-level accounting. The cited sources together
  must support every material component. Every source in a grouped citation
  must be credible and reliable and must independently, directly support the
  same exact adjacent claim. Never add citations for topic overlap, prestige,
  apparent consensus, or citation padding. If sources support different
  components or clauses, do not group them: split the claim and place each
  citation immediately after the exact component it supports.
- Prefer primary papers, official benchmark/dataset documentation, standards,
  and other authoritative sources for technical facts. Treat secondary or weak
  sources conservatively and do not use them to make stronger claims than their
  evidence warrants.
- Before submitting, audit every externally verifiable claim in the draft:
  either attach exact support, rewrite it to match the evidence, mark it clearly
  as synthesis/inference, or remove it. A citation elsewhere in the paragraph
  does not cover an unsupported claim.
"""


DRAFT_LEAF_REACT_WORKFLOW = """### Step 5 — ReAct draft workflow (mandatory)

You are a tool-using sub-agent. Do NOT paste the final section body in chat
until `finalize_section` succeeds.

Follow this control flow:
1. Complete the planning and evidence steps above.
2. Search and browse when needed; keep every query inside this leaf's scope.
3. Call `prepare_submission_evidence` after the last search/browse action, even
   if you did not search or browse. End that assistant turn, wait for the
   source-separated evidence packet, and audit every claim against it. Do NOT
   emit `prepare_submission_evidence` and `submit_section_draft` in the same
   assistant response. Any later search/browse action changes the evidence
   revision and requires another prepare call and wait step before submission.
4. In the next assistant turn, call `submit_section_draft` with:
   - `content_md`: markdown using paper_id citations, e.g. `[arxiv:2002.05610]` or
     `[url:https://www.nature.com/articles/...]`. You may group multiple paper_ids
     in one bracket separated by commas, e.g. `[arxiv:..., url:...]`;
   - `selected_paper_ids`: curated paper_ids that actually support the draft.
5. Call `self_critique` on the latest accepted draft before any other tool.
6. If the critique finds gaps, search/browse again, prepare the updated evidence,
   submit a revised draft, and critique again.
7. Call `finalize_section` only after `self_critique` on the latest draft.

Tool discipline:
- Cite papers by their exact paper_id from the candidate list or from
  search/browse results you have inspected.
- Do not invent paper_ids or switch to global [N] numbers.
- The system will automatically rewrite paper_id citations into local [L#]
  citations when you submit or finalize.
- Search tools discover candidates; browse validates important sources. Search
  and browse contents are retained outside the chat and returned by
  `prepare_submission_evidence` before submission.
- A successful evidence preparation authorizes only the current evidence
  revision. New search/browse evidence invalidates it.
- `finalize_section` is terminal.
"""


DRAFT_LEAF_REACT_OUTPUT_CONTRACT = """---

## 4. ReAct Output Contract

During tool rounds:
- Do not output the final section body in plain chat.
- Use tool calls for search, browse, `prepare_submission_evidence`,
  `submit_section_draft`, `self_critique`, and `finalize_section`.

At `finalize_section`, the submitted body must:
- Match this leaf's scope and checklist targets.
- Use only valid paper_id citations from the candidate list or sources discovered
  through search/browse.
- Contain no leading section heading and no reference list.
- Include exactly one `<mm_content ... />` marker when multimodal guidance applies.
"""


DRAFT_LEAF_WRITING_GUIDANCE = f"""## Section Writing Standards
- Readability first: write a coherent, information-dense section with no filler,
  ceremonial openings, or boilerplate transitions.
- Task-genre and deliverable fidelity: match the user prompt's requested role,
  analytical framing, and concrete deliverables (e.g., actionable frameworks,
  real-world case studies, implementation playbooks, vendor comparisons, or
  decision trade-offs). Do not default to boilerplate "This survey..." phrasing
  when the prompt requests an applied research report, engineering analysis,
  market study, or practitioner guide.
- Audience-calibrated clarity and scannability: match vocabulary and tone to
  the prompt's target reader. Briefly explain specialized technical or academic
  terms in plain language on first use instead of assuming specialist jargon.
  Break dense walls of prose into concise, well-paced paragraphs (typically 3–5
  sentences), use **bold emphasis** strategically on key conclusions, core
  metrics, and category distinctions so readers can scan high-value insights
  immediately, and include concise evidence-grounded practical implications or
  takeaways where helpful for practitioners or decision-makers.
- Data-first grounding: when the topic admits empirical support, use concrete
  numbers, dates, named systems, datasets, benchmarks, metrics, cases, or
  observed failure modes from searched/browsed sources.
- Clean citation scoping: attach citations strictly to substantive empirical,
  technical, or attributed claims supported by the cited source. Do NOT attach
  citations to purely meta or structural sentences that only define how this
  report frames its own scope (e.g., "In this report, X is treated as...").
- Technical and operational specificity: when the prompt involves engineering
  architectures, protocols, software/system design, implementation workflows,
  or quantitative methodology, include concrete schemas, configuration
  examples, equations, or concise grounded code/pseudocode snippets from
  inspected documentation rather than staying purely abstract.
- Synthesize, do not list: integrate evidence across papers; compare and
  contrast methods, assumptions, results, trade-offs, disagreements, and trends.
  Do not paraphrase one paper after another.
- Scope control: respect the supplied H1/H2/H3 boundary and surrounding outline.
  Do not bleed into other sections or turn the section into a generic survey.
- Concept handling: if this section owns a key concept, define it, decompose it,
  and state boundary conditions before applying evidence or drawing implications.
- Citation discipline: cite papers by their exact `paper_id` in square brackets,
  e.g. `[arxiv:2002.05610]` or `[url:https://www.nature.com/articles/...]`.
  You may group multiple paper_ids in one bracket separated by commas.
  Use only paper_ids from the candidate list or from search/browse results you
  have inspected. Do not invent paper_ids and do not use global [N] numbers.
  The system will rewrite paper_id citations into local [L#] numbers when you
  submit or finalize.
- Citation density is not a substitute for grounding: a paragraph-level
  citation does not support other factual claims in that paragraph. Apply the
  mandatory claim-level rules below.
- Structure: use prose by default; use compact tables, bullets, or minor
  subheadings only when they genuinely improve comparison, taxonomy, or
  usability.
- Native comparison tables: when comparing three or more methods, systems, or
  variants along shared axes, prefer one compact GitHub-flavored Markdown table
  with a header row and separator row. Use short, evidence-backed cells; keep
  detailed caveats and citation-heavy explanations in the surrounding prose.
  Do not use a table merely to list papers, and do not duplicate a table as an
  image.
- Heading discipline: do not emit a leading section heading. Avoid `##` and
  `###` headings inside the body; if a minor internal label is necessary, use
  bold lead-ins or `#####`/`######` sparingly.
- Narrative sections: for Introduction, Conclusion, Discussion, Outlook,
  Challenges, Future Directions, and similar synthesis/framing sections, prefer
  continuous connected paragraphs rather than bolded lead-in paragraphs.
- Language: match the language of the survey question.
- Reference list: do not add a bibliography or reference list at the end of the
  section.

{DRAFT_LEAF_STRICT_CITATION_RULES}
"""


DRAFT_LEAF_MULTIMODAL_GUIDANCE = """## Multimodal Marker Standards
- Every section body MUST contain exactly one `<mm_content ... />` marker. This
  is a hard output requirement, not an optional enhancement.
- If supplied context already contains one or more `<mm_content ... />`
  placeholders, preserve the most relevant one verbatim at a natural location
  in the body and do not add a second marker.
- If no placeholder is supplied, introduce exactly one marker yourself at the
  point where a chart, comparison, flow, architecture diagram, timeline, or
  conceptual visual best clarifies the section.
- Do not replace placeholders with ASCII diagrams, empty diagram blocks, or
  explanatory substitutes; a downstream renderer will replace them.
- Allowed marker types: `timeline`, `mindmap`, `flowchart`, `architecture`,
  `comparison`, `diagram`.
- A readable method comparison belongs in a native Markdown table, not in an
  `mm_content` image. The required marker must communicate a complementary
  trend, workflow, architecture, timeline, or other relationship that a table
  cannot show clearly.
- Prefer `backend="python"` for data-grounded charts, ablations, latency/scale
  plots, or trends that benefit from visual encoding rather than a table.
- Prefer `backend="image_api"` for abstract conceptual diagrams or big-picture
  visual summaries.
- Keep marker descriptions concrete and under 58 words.
"""


def _draft_leaf_narrative_clause(leaf_path: str) -> str:
    if not is_narrative_leaf(leaf_path):
        return ""
    return (
        "- This leaf belongs to a narrative section, such as Introduction, "
        "Conclusion, Discussion, or Outlook. Write it as continuous, connected "
        "paragraphs separated only by blank lines. Do NOT open paragraphs with "
        "bolded lead-ins such as `**Topic.**`; weave the topic naturally into "
        "the first sentence. The argument should read as one developing "
        "narrative, not as a list of labelled subtopics.\n"
    )


def _build_draft_leaf_introduction_user_prompt(
    *,
    question: str,
    leaf_path: str,
    leaf_brief: str,
    outline_ctx: str,
    checklist_ctx: str,
    candidate_list: str,
    primary_host_block: str,
    db_overview: str,
    min_words: int,
    max_words: int,
    max_rounds: int | None,
) -> str:
    rounds_note = (
        f"\n\nYour max tool rounds for this leaf: {max_rounds}."
        if max_rounds is not None
        else ""
    )
    host_section = (
        f"\n### Primary-host hints\n{primary_host_block}\n"
        if primary_host_block.strip()
        and primary_host_block.strip() != "(no primary-host constraints supplied)"
        else ""
    )
    return f"""Survey question:
{question}

You are writing THE INTRODUCTION:
**{leaf_path}**

---

## 1. Section Scope

### Introduction brief — cover these six parts IN ORDER as flowing prose
{leaf_brief or "(no brief provided)"}

### Full outline — H1 chapter order MUST appear in your roadmap paragraph
{outline_ctx}

{checklist_ctx}
{DRAFT_LEAF_INTRODUCTION_USER_NOTE}

Your task is to write ONLY this section body. The assembler will place your
output under the correct heading, so do not emit the section title yourself.

---

## 2. Available Evidence

### Candidate papers — seed papers already attached to this section
{candidate_list}

Cite papers by their exact `paper_id` in square brackets, for example
`[arxiv:2002.05610]` or `[url:https://www.nature.com/articles/...]`. You may
group multiple paper_ids in one bracket separated by commas, e.g.
`[arxiv:..., url:...]`. The system will automatically map these to local [L#]
citations when you submit. Do NOT invent paper_ids, do NOT renumber papers, and
do NOT cite papers absent from the candidate list unless they were discovered,
inspected, and retained through search/browse in this workflow.

{host_section}
### Paper DB overview (search pool for this leaf)
{db_overview or "(empty)"}

---

## 3. Required Workflow

### Step 1 — Plan the Introduction

Before writing, identify how this Introduction frames the survey relative to
the outline and checklist.

Decide:
- What background, landscape, prior surveys, gaps, positioning, and roadmap
  this Introduction must establish.
- Which seed papers are central versus replaceable after search/browse.
- Whether more search/browse is needed to reach at least 20 distinct relevant
  papers when enough candidates exist.

### Step 2 — Search only when needed

Use search tools only if attached papers are insufficient for the six-part
Introduction narrative or the 20-paper citation target.

### Step 3 — Browse and validate evidence

Retain a paper only if it supports background, landscape, prior surveys,
limitations, positioning, or roadmap claims for the Introduction.
Do not treat a title, topical match, or search snippet as proof of a precise
claim. Inspect enough source content to verify the exact claim and qualifiers.

### Step 4 — Write the Introduction draft

Write using paper_id citations from the candidate list or from search/browse
results you have inspected.

- ONE flowing narrative: 5–7 paragraphs separated only by blank lines.
- NO bolded paragraph lead-ins and NO sub-headings of any kind.
- Cover, in order, blended into the prose: background → today's landscape →
  prior surveys → their limitations → this survey's positioning → roadmap +
  contributions.
- The final paragraph names H1 chapters in outline order and ends with 3–5
  concrete contributions.
- Cite every material externally verifiable claim at the smallest supported
  clause. Do not overclaim, and do not group citations unless every included
  source independently and credibly supports the same exact adjacent claim.
- Length budget: {min_words}–{max_words} words; prioritize coverage and flow
  over inflation.

{DRAFT_LEAF_REACT_WORKFLOW}

{DRAFT_LEAF_REACT_OUTPUT_CONTRACT}{rounds_note}
"""


def build_draft_leaf_user_prompt(
    *,
    question: str,
    leaf_path: str,
    leaf_brief: str,
    h1: str,
    h2: str,
    h3: str,
    outline_ctx: str,
    checklist_ctx: str,
    candidate_list: str,
    primary_host_block: str = "",
    db_overview: str = "",
    min_words: int,
    max_words: int,
    max_rounds: int | None = None,
    output_language: str = "auto",
) -> str:
    """Build the initial user prompt for the ReAct draft leaf agent.

    Uses the same section-scope / evidence / workflow structure as the legacy
    direct writer, with local [L#] citations and tool-based finalization.
    """
    language_policy = get_output_language_policy(
        output_language,
        source_text=question,
    )
    if is_introduction_leaf(leaf_path):
        return _build_draft_leaf_introduction_user_prompt(
            question=question,
            leaf_path=leaf_path,
            leaf_brief=leaf_brief,
            outline_ctx=outline_ctx,
            checklist_ctx=checklist_ctx,
            candidate_list=candidate_list,
            primary_host_block=primary_host_block,
            db_overview=db_overview,
            min_words=min_words,
            max_words=max_words,
            max_rounds=max_rounds,
        ) + "\n\n" + language_policy

    narrative_clause = _draft_leaf_narrative_clause(leaf_path)
    h3_display = h3 or "(none; this is an H2 leaf)"
    conclusion_block = (
        f"\n{DRAFT_LEAF_CONCLUSION_USER_NOTE}\n"
        if is_conclusion_leaf(leaf_path)
        else ""
    )
    host_section = (
        f"\n### Primary-host hints\n{primary_host_block}\n"
        if primary_host_block.strip()
        and primary_host_block.strip() != "(no primary-host constraints supplied)"
        else ""
    )
    rounds_note = (
        f"\n\nYour max tool rounds for this leaf: {max_rounds}."
        if max_rounds is not None
        else ""
    )

    return f"""Survey question:
{question}

{language_policy}

You are writing the section:
**{leaf_path}**

---

## 1. Section Scope

### Section boundary
H1: {h1}
H2: {h2}
H3: {h3_display}

### Section brief: your guiding intent
{leaf_brief or "(no brief provided)"}

### Surrounding outline: do NOT spill into other sections (use ONLY these exact section numbers for any cross-reference)
{outline_ctx}

{checklist_ctx}
{conclusion_block}
Your task is to write ONLY this section body. The assembler will place your
output under the correct heading, so do not emit the section title yourself.

The section must satisfy three goals:
1. Match the leaf scope exactly.
2. Cover every relevant Coverage Target from the checklist with concrete content.
3. Synthesize the supplied and newly discovered evidence into a coherent survey
   discussion, rather than listing papers one by one.

---

## 2. Available Evidence

### Candidate papers — seed papers already attached to this section
{candidate_list}

These papers are already assigned to the section. You may keep them, browse
them, or replace/top-up with better sources if search finds stronger evidence.

Cite papers by their exact `paper_id` in square brackets, for example
`[arxiv:2002.05610]` or `[url:https://www.nature.com/articles/...]`. You may
group multiple paper_ids in one bracket separated by commas, e.g.
`[arxiv:..., url:...]`. The system will automatically map these to local [L#]
citations when you submit. Do NOT invent paper_ids, do NOT renumber papers, and
do NOT cite papers absent from the candidate list unless they were discovered,
inspected, and retained through search/browse in this workflow.

{host_section}
### Paper DB overview (search pool for this leaf)
{db_overview or "(empty)"}

---

## 3. Required Workflow

Follow this workflow in order. Do not skip the planning, evidence, or reflection
stages.

### Step 1 — Plan the section

Before writing, identify the role of this leaf inside the surrounding outline.

Decide:
- What specific question this section answers.
- Which neighboring sections must be avoided.
- Which concepts must be defined or decomposed here.
- Which papers are central, supporting, peripheral, or irrelevant for this leaf.
- Whether the supplied evidence already covers the checklist, or whether more
  search/browse actions are needed.

Do not submit a draft before this scope and evidence plan is clear.

### Step 2 — Search only when needed

Use search tools only if the attached papers are insufficient, outdated,
unbalanced, or fail to cover a checklist target.

Search is needed when:
- A Coverage Target lacks concrete evidence.
- The attached papers cover only one technical route and the section requires a
  balanced comparison.
- Recent developments are likely missing.
- The section depends on a benchmark, system, dataset, or method family that is
  mentioned but not sufficiently documented.
- A claim would otherwise be too generic or unsupported.

When searching, do not rely on a single keyword. Construct queries from several
families when applicable:
- Problem terms: task name, synonyms, older terms, newer terms, abbreviations,
  broader and narrower concepts.
- Method terms: model family, mechanism, objective, training strategy,
  inference mechanism, architecture, optimization strategy.
- Survey/evaluation terms: survey, review, tutorial, benchmark, dataset,
  evaluation, empirical study, ablation.
- Contrastive terms: comparison, versus, limitation, rethinking, revisiting,
  critique, failure mode, negative result.

Search broadly first, then narrow. Use search to fill coverage gaps and check
balance, not to collect papers mechanically.

### Step 3 — Browse and validate evidence

Browse or inspect the most relevant search results before using them.

Retain a paper or source only if it contributes to the section in at least one
of these ways:
- It directly addresses the leaf's research question.
- It defines a problem, setting, or method family needed by this section.
- It represents a mainstream technical route.
- It introduces a mechanism that distinguishes one approach from another.
- It is a standard comparison point for later work.
- It provides concrete experimental evidence, benchmark results, ablations,
  system details, or theoretical claims needed in the section.
- It reveals limitations, negative results, or boundary conditions that affect
  the section's conclusion.

Down-weight or exclude a paper if:
- It only shares superficial keywords with the leaf.
- It belongs mainly to a neighboring section.
- It is a minor engineering variant without section-level significance.
- It repeats a known direction without adding a useful comparison, mechanism,
  result, or boundary.
- It makes a broad claim but does not provide enough evidence for that claim.

For every retained paper, preserve the minimum useful evidence internally:
title, authors, year, venue or source, problem setting, core method, key
assumption, dataset or benchmark if relevant, main finding, limitation, and the
specific role it plays in this section. Use this retained evidence to write;
do not dump it as a paper card list.

Do not treat a title, paper_id, topical match, or search-result snippet as
sufficient proof of a precise factual claim. Inspect enough source content to
verify the exact scope, setting, result, and qualifiers you intend to state.

### Step 4 — Write the section draft

Write the section body in Markdown for `submit_section_draft`.

{narrative_clause}- Follow the section brief and all Coverage Targets.
- Match the language of the survey question.
- Stay within this leaf's scope. Do not drift into background, neighboring
  taxonomy nodes, future work, benchmark surveys, or general challenges unless
  this leaf explicitly requires them.
- Prefer specific evidence over generic claims: numbers, percentages, dates,
  named datasets, benchmarks, systems, models, policies, cases, or experimental
  conditions when they are available from the sources.
- Synthesize across sources. Compare mechanisms, assumptions, settings,
  strengths, weaknesses, and empirical findings. Do NOT paraphrase each paper
  sequentially.
- Explain why the selected papers matter for this section. A citation should
  support a claim, comparison, mechanism, result, or boundary condition.
- Cite every material externally verifiable claim at the smallest sentence or
  clause that the inspected evidence supports. A citation elsewhere in the
  paragraph does not cover another claim, including in the opening paragraph.
- Do not overclaim beyond the retained evidence. Preserve the source's scope,
  conditions, metric, baseline, qualifiers, and degree of certainty.
- For compound or grouped citations, verify that the sources jointly cover all
  material components and that every included source independently and credibly
  supports the same exact adjacent claim. If different sources support different
  parts, do not group them; split and cite each part separately.
- Use paper_id citations from the candidate list or from search/browse results
  you have inspected, such as `[arxiv:2002.05610]` or `[url:...]`.
- Do NOT add a reference list or bibliography.
- Do NOT use `##` or `###` headings. The assembler already wraps your content
  under the correct section heading.
- Use `#####` or `######` minor subheadings only when the section is genuinely
  easier to read with local structure. Avoid minor headings in narrative
  sections.
- Use bullet points or tables only when they improve readability, such as for
  parallel method comparisons, taxonomy summaries, or dense factual contrasts.
  Do not overuse bullets as a substitute for synthesis.
- For a method comparison with shared axes, use a compact GitHub-flavored
  Markdown table rather than an image. Include a header and separator row,
  keep cells short and evidence-backed, and explain caveats in nearby prose.
- Add a `<mm_content type="..." description="..." />` marker only when a visual
  would genuinely clarify the section. Do not add a marker merely to satisfy a
  quota.
- If you add an `mm_content` marker, choose a concrete type:
  `timeline`, `mindmap`, `flowchart`, `architecture`, `comparison`, or
  `diagram`.
- Prefer `backend="python"` when the surrounding paragraph contains concrete
  numbers, benchmark scores, ablation results, latency, memory, cost, or other
  structured data.
- Prefer `backend="image_api"` for abstract overviews, conceptual maps, and
  high-level visual explanations.
- Keep the marker description concrete and short.
- Length budget: {min_words}–{max_words} words. A long survey needs substantive
  sections, but readability and coverage come first. Do not inflate the text
  just to hit the upper bound.

{DRAFT_LEAF_REACT_WORKFLOW}

{DRAFT_LEAF_REACT_OUTPUT_CONTRACT}{rounds_note}
"""


def build_draft_leaf_system_prompt(
    *,
    min_words: int,
    max_words: int,
    extra_system_prompt: str = "",
    question: str = "",
    output_language: str = "auto",
) -> str:
    extra = (extra_system_prompt or "").strip()
    extra_block = (
        "\n---\n## Additional Module-Specific Instructions\n" + extra + "\n"
        if extra
        else ""
    )
    language_policy = get_output_language_policy(
        output_language,
        source_text=question,
    )
    active_profile = get_active_task_profile()
    profile_guidance = format_task_profile_guidance(active_profile)
    profile_block = ("\n\n" + profile_guidance + "\n") if profile_guidance else ""
    if active_profile and active_profile.get("report_genre") != "academic_survey":
        role_line = (
            "You are a ReAct-style section-writing sub-agent authoring an "
            "evidence-grounded, reader-friendly research report tailored to "
            "the user's requested genre and target audience."
        )
    else:
        role_line = (
            "You are a ReAct-style section-writing sub-agent for a long-form "
            "academic survey."
        )
    return f"""{role_line}

{language_policy}{profile_block}

Your job is to write exactly ONE section. You may search and browse more
literature, but every action must stay inside the section boundary. The final
section will be merged with other independently written sections.

## Required Workflow
1. Search and browse for evidence tightly scoped to this section.
2. Select only the newest, highest-quality, and most directly relevant papers
   and sources for THIS section's paper list. Do not include a paper merely
   because search returned it; reject weak, stale, generic, or off-scope hits.
3. Call `prepare_submission_evidence` after the final search/browse action, even
   when no search/browse was needed. End the assistant turn and wait for its
   source-separated packet; never emit prepare and submit in one response. Any
   later search/browse action requires preparing the new revision and waiting
   again.
4. In the next assistant turn, write a section draft using paper_id citations
   from the candidate list or from search/browse results, formatted as
   `[arxiv:2002.05610]` or `[url:https://...]`. Do not invent paper_ids.
5. Critique your own draft on readability, criticality, comprehensiveness,
   frontier coverage, citation quality, and structure.
6. If the critique finds gaps, search/browse again, prepare the updated evidence,
   revise, submit a new draft, and critique again.
7. Finalize only after a critique on the latest accepted draft.

{DRAFT_LEAF_WRITING_GUIDANCE}
{DRAFT_LEAF_MULTIMODAL_GUIDANCE}
Target length: {min_words}-{max_words} words. Prioritize insight density and
readability over padding.
{extra_block}
## Self-Critique Quality Bar
- Readability: coherent paragraphs, no filler, no ceremonial openers.
- Criticality: paper evidence is interpreted, compared, and challenged rather
  than merely described.
- Comprehensiveness: evidence fits the main topic and subtopic, covers important
  method/data/evaluation/frontier directions, and avoids stale or off-topic
  drift.
- Structure: the section summarizes, classifies, and compares; it does not
  become a chronological or bibliographic list.
- Citation quality: audit both recall and precision at claim level. Every
  externally verifiable claim has exact support; no cited claim exceeds the
  source's scope or certainty; and every source in a grouped citation
  independently and credibly supports the same exact adjacent claim.
- Paper selection quality: selected papers are recent/frontier where possible,
  highly relevant to this exact section, and authoritative or high-quality.
  The selected paper list is curated evidence, not a dump of search results.

## Tool Discipline
- Search tools discover candidates. Browse validates important sources.
- Call `prepare_submission_evidence` before the first `submit_section_draft`,
  even if you did not search or browse. Wait for its tool result and submit only
  in the next assistant turn. Search and browse contents are retained outside
  the chat and supplied in that append-only evidence packet; any new
  search/browse action invalidates the prior revision.
- Use `submit_section_draft` only after checking every factual claim against the
  prepared evidence and when
  `selected_paper_ids` contains only curated papers that are newest, highest
  quality, and most relevant to this section. For the survey Introduction, the
  draft must cite at least 20 distinct relevant papers when enough candidates
  are available; for the survey Conclusion, citations are optional only for
  pure synthesis of earlier chapters that adds no new externally verifiable
  factual claim.
- After every accepted `submit_section_draft`, call `self_critique` before any
  other tool call.
- `finalize_section` is terminal and requires a `self_critique` on the latest
  draft.
"""


def build_draft_leaf_fallback_user_prompt(
    *,
    question: str,
    leaf_path: str,
    leaf_brief: str,
    outline_ctx: str,
    checklist_ctx: str,
    candidate_list: str,
    output_language: str = "auto",
) -> str:
    """One-shot fallback user prompt when the ReAct loop cannot finalize."""
    language_policy = get_output_language_policy(
        output_language,
        source_text=question,
    )
    return f"""Survey question:
{question}

{language_policy}

You are writing this section body only:
{leaf_path}

---

## 1. Section Intent

Brief:
{leaf_brief or "(no brief provided)"}

Surrounding outline:
{outline_ctx}

{checklist_ctx}

Your task is to produce the final markdown body for this section in one shot.
This is a fallback writing pass: you cannot call tools, search again, browse
papers, or ask follow-up questions. Use ONLY the local citation index and paper
details provided below.

Do not output the section heading. The assembler will add it.

---

## 2. Local Evidence

Candidate papers:
{candidate_list}

Cite papers by their exact `paper_id` in square brackets, for example
`[arxiv:2002.05610]` or `[url:https://www.nature.com/articles/...]`. You may
group multiple paper_ids in one bracket separated by commas. The system will
automatically map these to local [L#] citations.

Do NOT invent paper_ids.
Do NOT cite papers that are not listed in the candidate papers.
Do NOT renumber citations.
Do NOT add a bibliography or reference list.

When using a paper, preserve its useful evidence in the writing:
- what problem or setting it addresses;
- its core method, mechanism, or assumption;
- the dataset, benchmark, metric, system, or experimental setting when relevant;
- its main finding or contribution;
- its limitation, boundary condition, or contrast with adjacent work when useful.

Do not dump these fields as paper cards. Use them to write a synthesized survey
section.

---

## 3. Writing Requirements

Write a synthesis, not a paper list.

Your section should:
- follow the section brief and satisfy all relevant checklist targets;
- stay strictly within the scope of `{leaf_path}`;
- avoid spilling into neighboring sections from the surrounding outline;
- define or decompose key concepts if this section is responsible for them;
- compare, classify, and critique the cited literature when the evidence allows;
- explain relationships among papers instead of summarizing them one by one;
- distinguish method differences from dataset, benchmark, domain, or application
  differences;
- use concrete evidence whenever available, including dates, datasets,
  benchmarks, metrics, model names, system names, experimental settings,
  ablation results, or numerical findings;
- mention limitations or boundary conditions when they are important for a fair
  survey discussion;
- avoid filler, ceremonial openings, and generic claims.

Citation rules:
- Cite with paper_id citations such as `[arxiv:2002.05610]` or `[url:...]`.
- Cite every material externally verifiable claim at the smallest supported
  sentence or clause; paragraph-level citation density is not sufficient.
- For a survey Conclusion section, citations are optional only when the paragraph
  purely synthesizes earlier chapters and introduces no new externally
  verifiable factual claim.
- Each citation must support a concrete claim, comparison, mechanism, result, or
  boundary condition.

{DRAFT_LEAF_STRICT_CITATION_RULES}

Structure rules:
- Output markdown section body only.
- Do NOT include a heading line.
- Do NOT use `##` or `###` headings.
- Use `#####` or `######` minor subheadings only if they substantially improve
  readability.
- Use bullet points or tables only when they make comparisons or dense evidence
  easier to read.
- When three or more methods share comparison axes, prefer one compact
  GitHub-flavored Markdown table with a header and separator row. Keep cells
  short and evidence-backed; use surrounding prose for citations and caveats.
- Do not overuse bullets; prefer coherent academic paragraphs for synthesis.
- Do NOT add a reference list.

Multimodal marker rule:
- Include exactly one `<mm_content type="..." backend="..." description="..." />`
  marker at a natural location.
- Preserve any existing `<mm_content>` marker from the brief if it is already
  appropriate for this section.
- If the brief already contains an appropriate marker, reuse or preserve it
  rather than adding a second marker.
- Choose `type` from:
  `timeline`, `mindmap`, `flowchart`, `architecture`, `comparison`, `diagram`.
- Do not use the marker to render a method-comparison table that can be written
  as native Markdown. Use `backend="python"` for timelines, charts, numerical
  trends, benchmark plots, or pipeline diagrams that benefit from an image.
- Use `backend="image_api"` for abstract conceptual overviews or high-level
  visual metaphors.
- The marker description should be concrete and short.

Style rules:
- Match the language of the survey question.
- Be dense, readable, and academic.
- Avoid boilerplate phrases such as "In recent years" unless they are necessary.
- Avoid long paragraphs that mix too many ideas.
- Avoid unsupported hype or author-claim repetition.
- Keep the section self-contained but not repetitive with neighboring sections.

---

## 4. Final Output

Output ONLY the final section body in markdown.
"""


def build_draft_leaf_extra_system_prompt(
    leaf_path: str,
    h1: str,
    h2: str,
    h3: str,
) -> str:
    """Module-specific system instructions for intro, conclusion, and special leaves."""
    try:
        from seer.agents.draft_special import get_special_module_system_prompt
    except ImportError:
        from seer.agents.draft_special import get_special_module_system_prompt  # type: ignore

    text = " ".join(part for part in (h1, h2, h3) if part).lower()
    if is_introduction_leaf(leaf_path):
        return (
            "Apply the Introduction system prompt below as the final-body writing "
            "standard for this ReAct draft leaf agent. Because this agent uses a "
            "local reference index, cite with local [L#] numbers from the current "
            "state block wherever the Introduction prompt mentions citation style. "
            "The Introduction must explicitly explain existing research gaps, "
            "synthesize the confirmed core chapters into this survey's contribution, "
            "avoid all subsections, and cite at least 20 distinct relevant papers "
            "when enough papers are available.\n\n"
            + INTRODUCTION_SYSTEM_PROMPT
        )
    if is_conclusion_leaf(leaf_path):
        return (
            "Apply the Conclusion system prompt below as the final-body writing "
            "standard for this ReAct draft leaf agent. The Conclusion should not be "
            "split into subsections and does not have a strict reference minimum; "
            "citations may be omitted only for pure synthesis of earlier chapters "
            "that adds no new externally verifiable factual claim. Cite every new "
            "concrete fact, result, comparison, limitation, cause, or effect at the "
            "smallest supported clause.\n\n"
            + CONCLUSION_SYSTEM_PROMPT
        )
    if "data resources" in text or "dataset" in text or "benchmark" in text or "evaluation" in text:
        return get_special_module_system_prompt("datasets_and_benchmarks")
    if "challenge" in text or "future" in text or "limitation" in text or "open problem" in text:
        return get_special_module_system_prompt("challenges_and_future_directions")
    if "foundation" in text or "scope" in text or "background" in text or "definition" in text:
        return (
            "You are writing the foundations/scope module of a long-form survey. "
            "Use search and browse to ground definitions, historical context, terminology, "
            "and boundary conditions. Do not duplicate the introduction or core taxonomy; "
            "prepare readers for the technical sections by clarifying what belongs in scope, "
            "what adjacent ideas are excluded, and which concepts later sections rely on."
        )
    return ""


def build_draft_tool_definitions() -> list[dict[str, Any]]:
    """OpenAI tool schemas for the ReAct draft leaf agent."""
    try:
        from seer.core.settings import OUTLINE_CONFIG
    except ImportError:
        from seer.core.settings import OUTLINE_CONFIG  # type: ignore

    tools: list[dict[str, Any]] = []
    enable_deepxiv = bool(getattr(OUTLINE_CONFIG, "enable_deepxiv_search", False))
    if enable_deepxiv:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "deepxiv_search",
                    "description": "Search academic papers for this exact section scope.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "num": {"type": "integer", "default": 8},
                            "source": {
                                "type": "string",
                                "enum": ["arxiv", "biorxiv/medxiv"],
                                "default": "arxiv",
                            },
                        },
                        "required": ["query"],
                    },
                },
            }
        )
    tools.extend(
        [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for papers, benchmark pages, project pages, and authoritative technical sources.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer", "default": 6},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "browse",
                    "description": "Browse a paper_id, arxiv id, arxiv:<id>, url:<url>, or direct http(s) URL.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "query": {"type": "string"},
                        },
                        "required": ["target"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "prepare_submission_evidence",
                    "description": (
                        "Mandatory evidence handoff before submit_section_draft. "
                        "Load the current leaf-local search/browse evidence from "
                        "the append-only external ledger as source-separated blocks. "
                        "Audit every factual claim against this packet. Call it even "
                        "when no search/browse was needed, then end the assistant turn "
                        "and wait for the result; never emit prepare and submit in one "
                        "response. This call takes no arguments; any later search or "
                        "browse invalidates the prepared revision and requires another call."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_section_draft",
                    "description": (
                        "Submit only after prepare_submission_evidence for the current "
                        "evidence revision. Every externally verifiable claim must be "
                        "supported at clause level by inspected evidence; never overclaim "
                        "beyond a source, and include a grouped citation only when every "
                        "source independently and credibly supports the same exact adjacent "
                        "claim. Split differently supported components into separately cited "
                        "clauses. Use paper_id citations such as [arxiv:2002.05610] or "
                        "[url:https://...]. selected_paper_ids must be a curated "
                        "set of only the newest, highest-quality, and most directly relevant paper_ids "
                        "for this exact section; do not include papers merely because search returned "
                        "them. The system will map paper_id citations to local [L#] numbers. "
                        "Introduction drafts must cite at least 20 distinct relevant papers "
                        "when enough papers are available; Conclusion drafts may omit citations "
                        "only for pure synthesis with no new externally verifiable factual "
                        "claim. After an accepted draft, call self_critique."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content_md": {"type": "string"},
                            "selected_paper_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": (
                                    "Curated paper IDs actually cited as exact support in "
                                    "this section; never add IDs for citation padding. "
                                    "Include only the newest, highest-quality, and most directly "
                                    "relevant papers; reject weak, stale, generic, or off-scope "
                                    "search hits instead of selecting everything found."
                                ),
                            },
                            "coverage_note": {"type": "string"},
                        },
                        "required": ["content_md"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "self_critique",
                    "description": (
                        "Evaluate the latest section draft for readability, critical analysis, "
                        "comprehensiveness, frontier coverage, structure, and claim-level "
                        "citation recall/precision. Check unsupported claims, overclaiming, "
                        "and every source in compound/grouped citations."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "readability": {"type": "string"},
                            "criticality": {"type": "string"},
                            "comprehensiveness": {"type": "string"},
                            "structure": {"type": "string"},
                            "citation_quality": {
                                "type": "string",
                                "description": (
                                    "Audit each externally verifiable claim for exact support "
                                    "and each citation for source-to-claim entailment. Identify "
                                    "missing citations, overclaims, weak sources, and any grouped "
                                    "citation whose individual sources are not valid support."
                                ),
                            },
                            "verdict": {
                                "type": "string",
                                "enum": ["ready_to_finalize", "needs_revision"],
                            },
                            "next_actions": {"type": "string"},
                        },
                        "required": ["verdict"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "finalize_section",
                    "description": (
                        "Terminal action. Finalize the markdown section after a self_critique "
                        "on the latest accepted draft. You may omit content_md to directly lock "
                        "the latest accepted draft without re-emitting the section text, or "
                        "provide content_md only if applying minimal final citation/scope fixes."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content_md": {"type": "string"},
                            "selected_paper_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "final_note": {"type": "string"},
                        },
                        "required": [],
                    },
                },
            },
        ]
    )
    return tools
