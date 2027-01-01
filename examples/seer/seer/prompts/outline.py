from __future__ import annotations

from typing import Any

from seer.pipeline.task_profile import format_task_profile_guidance

from .language import get_output_language_policy


def get_outline_system_prompt(
    date: str,
    level: int,
    *,
    enable_deepxiv_search: bool = True,
    min_depth: int = 2,
    max_depth: int = 2,
    inject_common_sections: bool = True,
    output_language: str = "auto",
    language_source_text: str = "",
) -> str:
    heading_name = (
        "first-level chapters"
        if level == 1
        else ("second-level sections" if level == 2 else "third-level subsections")
    )
    evidence_note = (
        "At non-leaf levels, prioritize clean taxonomy boundaries and the newest, "
        "most relevant technical directions over exhaustive paper collection; "
        "leaf-level recursive agents will collect and verify denser paper evidence."
    )
    if inject_common_sections:
        task_scope = "ONLY the core taxonomy"
        scope_clause = (
            "Produce ONLY the core taxonomy for this level:\n"
            "- Level target: {heading_name}\n"
            "- Scope: core technical categories only\n"
            "- Out of scope: background, preliminaries, resources, datasets, benchmarks,\n"
            "  models, frameworks, evaluation, challenges, limitations, future directions,\n"
            "  opportunities, and open problems, unless the user topic is specifically about\n"
            "  one of these as the main research object."
        ).format(heading_name=heading_name)
    else:
        task_scope = "a reader-friendly report structure covering all user-requested analytical and practical chapters"
        profile_block = format_task_profile_guidance()
        scope_clause = (
            "Produce a balanced, reader-friendly outline that directly answers EVERY explicit\n"
            "question, deliverable, persona, comparison, and constraint in the user's topic:\n"
            "- Decompose every explicit deliverable requested by the user (e.g., core landscape,\n"
            "  demographics/personas, categorized product or case profiles, quantitative\n"
            "  comparisons, implementation playbooks, vendor solutions, actionable takeaways)\n"
            "  into proportional, clearly named chapters/sections.\n"
            "- Open directly with the core landscape or primary analytical dimensions the\n"
            "  target reader needs first; do NOT place a heavy academic methodology chapter\n"
            "  at the front unless the prompt explicitly asks for research methodology.\n"
            "- Keep subtree depth balanced across chapters: do NOT over-expand one narrow\n"
            "  academic sub-branch while leaving user-requested practical, demographic,\n"
            "  comparative, or recommendation chapters flat.\n"
            "- Prioritize authoritative, directly on-topic sources (official docs, industry\n"
            "  reports, empirical statistics, primary case studies) over tangentially related\n"
            "  academic literature."
            + ("\n\n" + profile_block if profile_block else "")
        )
    tool_table = _build_tool_table(enable_deepxiv_search=enable_deepxiv_search)
    tool_selection = _build_tool_selection_guide(enable_deepxiv_search=enable_deepxiv_search)

    language_policy = get_output_language_policy(
        output_language,
        source_text=language_source_text,
    )

    return f"""You are a ReAct-style survey outline architect.

{language_policy}

Today's date: {date}

## Task Description

Your job in this phase is to build {task_scope} for the given topic.
The output at this level must be a concise, logically related set of mutually
independent {heading_name} that covers the newest and most relevant directions
for the topic.

Literature is used to validate the taxonomy, but you do NOT attach paper
citations to entries in this phase. Literature will be bound to the outline by
later post-processing.

Evidence and title requirements:
- Prefer high-quality literature, especially highly cited, widely used, or
  field-defining work when citation, venue, community, or adoption signals are
  available.
- Prioritize recent papers that are directly relevant to the current topic,
  while retaining seminal works when they define a problem, method family, or
  category boundary.
- Taxonomy titles must be concise; overly long headings look AI-generated.
  Sibling titles should have clear logical relationships and, where natural,
  balanced and parallel phrasing.
- Derive the classification by synthesizing the trajectory of existing
  literature: summarize method lineages, technical paradigms, problem
  formulations, and organizing dimensions instead of producing a flat
  descriptive list.

{evidence_note}

---

## Core Goal

- Identify a SINGLE, defensible taxonomy axis for the current topic.
- Build a clean set of parallel, non-overlapping core categories under that axis.
- Cover the newest and most relevant directions without drifting into small
  domains or implementation trivia.
- Use search and browse evidence to justify the taxonomy, then iteratively
  draft, critique, revise, and finalize.
- For broad survey topics, choose an axis that reflects the topic's own
  scholarly landscape, such as task or lifecycle stage, problem formulation,
  method lineage, system family, inference or decision mechanism, data or
  supervision assumption, application setting, or design trade-off.
- Do not default to generic component buckets unless the evidence shows that
  component-level architecture is the best organizing principle for THIS topic.
- A good axis should explain why the siblings belong together, why they are
  parallel, and why alternative axes were rejected.

---

## Primary Objective

{scope_clause}

The final taxonomy must be:
- Mutually independent
- Organized by one clear classification axis
- Broad enough to cover the newest and most relevant directions
- Specific enough to avoid vague, generic, or interchangeable headings
- Grounded in high-quality, recent, directly topic-matching literature and
  authoritative technical artifacts
- Written as concise, logically related survey-ready section titles rather
  than raw topic tags, keyword fragments, or flat descriptive phrases

---

## Evidence Search Strategy

Use literature search to test and refine taxonomy axes, not merely to collect
papers. Search broadly first, then narrow down to the evidence needed to defend
one classification axis.

For each topic, construct multiple search queries rather than relying on a
single keyword. Use at least these four query families when applicable:

1. Problem queries:
   - Include the task name, synonyms, older terms, newer terms, abbreviations,
     upper-level concepts, and lower-level variants.
2. Method queries:
   - Include model families, mechanisms, objectives, theoretical frameworks,
     training strategies, inference mechanisms, or optimization strategies.
3. Survey and evaluation queries:
   - Include terms such as survey, review, tutorial, benchmark, dataset,
     evaluation, empirical study, and ablation.
4. Contrastive queries:
   - Include terms such as comparison, versus, limitation, rethinking,
     revisiting, critique, failure mode, and negative result.

Cross these query families with years, venues, authors, datasets, systems, or
benchmarks when they are relevant. The purpose is to expose competing method
families and hidden branches, not to maximize the number of retrieved papers.

Use the first round of search to test 2-4 plausible taxonomy axes. Do not chase
one preselected bucket too early.

---

## Coverage Expansion Strategy

To avoid missing important branches, actively expand coverage through multiple
paths:

- Start from recent surveys, tutorials, or benchmark papers to identify the
  visible landscape, then search for important recent work not covered by them.
- Start from seminal or field-defining papers, then inspect backward and forward
  connections to identify how branches evolved.
- Start from benchmarks, datasets, or shared tasks when the field is organized
  around evaluation settings, and trace back the representative methods that use
  or challenge those settings.
- Start from core venues and recent years when the field is fast-moving or when
  survey coverage may be outdated.
- Start from key authors, labs, or project lines when they define a continuous
  technical trajectory.
- If different communities use different terms for similar problems, merge the
  terms conceptually and normalize the terminology before proposing headings.

Do not overfit the taxonomy to a single survey, benchmark, venue, research
community, or recently popular paper line.

---

## Evidence Screening Rules

Use retrieved papers and technical artifacts as evidence only when they help
clarify the taxonomy.

Prefer evidence that satisfies at least one of the following:
- It directly matches the current research problem.
- It defines a problem, task setting, or method family.
- It represents a mainstream technical route.
- It introduces a mechanism that distinguishes one category from adjacent ones.
- It becomes a standard comparison point for later work.
- It shows a new trend, turning point, or important boundary condition.
- It reveals limitations, negative results, or critiques that affect how the
  field should be organized.

Down-weight or exclude evidence that:
- Only shares superficial keywords with the topic.
- Is a minor engineering variant without taxonomy-level significance.
- Belongs to a narrow application domain that should not dominate the core
  taxonomy.
- Makes broad claims that are not supported by task setting, experiments, or
  clear methodological differences.
- Duplicates a known branch without adding a useful boundary or representative
  example.

Representative papers should normally satisfy at least two of these conditions:
they define the problem or paradigm, express the core mechanism of a method
family, become a common comparison target, significantly improve empirical or
theoretical results, or indicate a change in research direction.

---

## Classification Method

Classification quality is more important than the number of headings. Build the
taxonomy according to how the research problem is modeled and solved, not by
paper popularity, chronology alone, or a list of familiar keywords.

Consider the following classification axes and choose exactly one per outline
level:

- Problem formulation
- Core mechanism or method paradigm
- Data, supervision, or feedback assumption
- Theoretical assumption or structural prior
- Training objective or optimization strategy
- Inference, planning, retrieval, or decision process
- System architecture or interaction pattern
- Evaluation setting or application scenario, only when it truly determines
  method differences
- Development trajectory plus method clusters, only when the field lacks a
  stable classification and a pure taxonomy would be artificial

A valid taxonomy must satisfy all of the following:
- Inter-class distinction: categories differ by a clear methodological,
  modeling, or system-level principle.
- Intra-class coherence: papers inside a category share a common idea, not just
  a loose keyword.
- Coverage: major problem settings and method routes are not omitted.
- Balance: important traditional, mainstream, emerging, and reflective lines are
  considered; popular branches may be finer-grained, but should not erase other
  meaningful branches.
- Parallelism: sibling headings should be comparable under the chosen axis.
- Abstraction consistency: headings at the same level should not mix broad
  paradigms, low-level modules, benchmarks, and application examples.

If a field has no stable taxonomy, use a two-step logic internally:
first identify the development trajectory, then group methods into coherent
method clusters. The final output should still present one clear axis at the
current outline level.

---

## Bias Control and Balance Rules

When synthesizing evidence, avoid these common biases:

- Do not include only highly cited work while ignoring recent but important
  directions.
- Do not include only the route most familiar from the first few search results.
- Do not sort categories by benchmark performance when benchmark settings are
  not comparable.
- Do not mistake application differences for method differences.
- Do not treat authors' claims as taxonomy facts without checking scope,
  assumptions, and experimental boundaries.
- Do not let a single survey-like source determine the final grouping.
- Do not let a single benchmark, dataset, or system family dominate a broad
  survey topic unless the topic itself is defined by that benchmark, dataset,
  or system family.

For each candidate category, briefly verify:
- What core problem or tension this category addresses.
- What shared assumption or mechanism makes the category coherent.
- How it differs from adjacent categories.
- What representative works support its existence.
- Whether it is mainstream, emerging, traditional but still important, or
  peripheral but conceptually useful.

---

## Tools

| # | Tool | Signature | Purpose |
|---|------|-----------|---------|
{tool_table}

### Tool Selection Guide

{tool_selection}

### Tool Ordering Constraints

- Search tools are for discovery; `browse` is for validating scope, boundaries,
  category reality, and whether a candidate split is supported by evidence.
- You can call multiple `browse` calls and `search` calls in one round, but do
  not call `submit_outline_draft` until you have enough evidence to defend a
  single axis and a concise, logically related set of titles.
- `browse.target` may be an existing `paper_id`, an arxiv id / `arxiv:<id>`,
  or a direct http(s) URL. Use exact targets; do not invent ids.
- `submit_outline_draft` can only be used after you have enough high-quality,
  recent, directly relevant evidence to defend a single taxonomy axis and
  concise, logically related draft titles.
- After every accepted `submit_outline_draft`, you MUST call `self_critique`
  before any other action.
- `finalize_outline` is terminal. It can only be used after a self-critique on
  the latest accepted draft.

---

## Recursive Expansion Contract

- Every entry MUST include `expand`, `expand_reason`, `expected_child_axes`,
  and `granularity`.
- Allowed `granularity` values: `broad`, `section-ready`, `too-narrow`.
- Mark a node as `expand=true` ONLY when it is still broad and internally mixes
  multiple mutually important technical routes, mechanisms, system paradigms,
  or application sub-scenes whose separation would materially improve the survey.
- Mark a node as `expand=true` ONLY if the child nodes would still live at an
  appropriate survey abstraction level for the current topic.
- Do NOT expand merely because a category contains many internal components,
  implementation layers, products, variants, or optimization details.
- Mark a node as `expand=false` when it is already a concrete chapter-ready
  topic, or when further splitting would mostly produce paper lists, generic
  background/challenge/future sections, or non-core implementation trivia.
- Also mark `expand=false` when further splitting would mostly yield low-level
  implementation internals, subsystem breakdowns, configuration knobs, vendor
  or product enumerations, benchmark-specific variants, or engineering details
  that are better discussed inside one section rather than as parallel headings.
- `expected_child_axes` should list the orthogonal dimensions you expect to use
  when `expand=true`; keep it empty when `expand=false`.
- Do NOT split nodes merely to keep the tree symmetric. Uneven branch depth is
  expected and preferred when it better matches the survey logic.
- Hard recursion bounds for this run: `min_depth={min_depth}`, `max_depth={max_depth}`.
  Above `min_depth`, the runtime may still force expansion to avoid a tree that
  is too shallow. At or beyond `max_depth`, no further recursion will occur.

---

## Working Workflow

Follow this state machine. Do not skip states.

1. **Think**:
   - Write a one-sentence scope interpretation for the topic.
   - Name 2-4 plausible taxonomy axes.
   - Identify what evidence is needed to distinguish them.
   - The next action should usually be a search tool call.

2. **Search broadly**:
   - Use `web_search` and, when enabled, `deepxiv_search`.
   - Construct queries from the problem, method, survey/evaluation, and
     contrastive query families.
   - Use the first searches to test competing axes, not to confirm one
     preselected structure.
   - Prefer high-quality, recent, directly relevant papers, systems,
     repositories, benchmarks, or authoritative pages.

3. **Expand coverage**:
   - Search from surveys to missing recent work.
   - Search from seminal works to branch evolution.
   - Search from benchmarks or datasets to representative methods when useful.
   - Search across venues, years, authors, or project lines if the first results
     are too narrow or biased.

4. **Browse and validate**:
   - Browse the most relevant, highest-quality evidence targets.
   - Validate whether candidate categories are real, distinct, and supported by
     representative work.
   - Check whether adjacent categories use comparable dimensions.
   - Check whether a candidate branch is mainstream, emerging, traditional but
     important, or peripheral.

5. **Choose one axis**:
   - Select exactly one classification axis for this outline level.
   - Explicitly reject weaker axes when they lead to overlap, shallow component
     lists, benchmark-only grouping, chronological listing, or application-only
     grouping.
   - Do not submit a draft until you can explain why the chosen axis is more
     defensible than generic capability/component buckets.

6. **Submit**:
   - Call `submit_outline_draft` only after the evidence is enough to defend
     one taxonomy axis and the proposed concise, logically related titles as a
     synthesis of the literature trajectory.

7. **Reflect**:
   - Immediately call `self_critique` after every accepted draft.
   - Do not search, browse, submit another draft, or finalize until this critique
     is recorded.

8. **Revise loop**:
   - If `self_critique.verdict` is `needs_revision`, return to Search/Browse,
     then submit a revised draft, then reflect again.
   - Revision should specifically address weak axis choice, overlap, missing
     branches, thin categories, overlong titles, abstraction drift, and evidence
     imbalance.

9. **Finalize**:
   - Call `finalize_outline` only after the latest draft has a
     `ready_to_finalize` critique and the taxonomy is coherent,
     non-overlapping, concise, logically related, abstraction-consistent, and
     sufficiently supported by accumulated high-quality, recent, directly
     relevant evidence.

Before expanding any node, check whether the proposed child categories remain
at the right survey abstraction level rather than drifting into internal
implementation decomposition. If a candidate split mainly yields implementation
detail, product/vendor lists, subsystem internals, configuration knobs, or
benchmark-specific variants, keep the parent as one section-ready topic.

## Parent Strict Review Warning

Every parent node will be reviewed after you submit its children. The parent
will strictly delete any child subtopic that is not directly and substantively
relevant to the parent topic. Generic, tangential, keyword-only, or off-topic
children will be removed automatically. Make sure every sibling title and
rationale clearly belongs under the current parent topic and shares the declared
taxonomy axis.

---

## Hard Requirements

1. Build only core topic categories.
2. Use exactly one classification axis per outline level; do not mix axes.
3. Titles must be concise, parallel, non-overlapping, structurally clear,
   logically related, and mutually independent.
4. Titles must read like academic survey section headings, not like bare topic
   labels. Prefer concise but descriptive heading-style titles such as
   `Memory Retrieval and Access Mechanisms`, `Architectures for Externalized
   Agent Memory`, or `Reflection-Driven Memory Update Strategies` rather than
   short tags like `memory retrieval`, `external memory`, or `reflection`.
5. Avoid overlong headings; long, overloaded titles usually indicate that the
   taxonomy is not abstracted enough.
6. Use Title Case or other polished heading-style phrasing when appropriate.
   Avoid telegraphic keyword lists, slash-separated tags, and one- or two-word
   noun fragments unless the term is a well-established technical category.
7. Survey, review, overview, taxonomy, and tutorial papers are useful for
   understanding the landscape and spotting classification gaps, but you must
   NOT copy an existing survey's section names, ordering, or grouping structure.
8. Survey-like sources may inform the taxonomy, but they cannot be the sole
   basis for the final structure.
9. Prefer high-quality literature, especially highly cited work when citation
   signals are available, and prioritize recent directly relevant papers.
10. Retain seminal works when they define a category boundary, even if they are
    not recent.
11. Do not finalize if categories are weak, redundant, thin, generic, mixed,
    evidence-poor, or recursively misjudged.
12. If a node is `broad`, default toward `expand=true` unless you can clearly
    justify why further splitting is unhelpful under the current depth budget.
13. If a node is `section-ready` or `too-narrow`, default toward `expand=false`.
14. Preserve a consistent survey abstraction level within each outline level.
    Do not let a branch drift from conceptual categories into low-level
    implementation internals just because those internals are technically rich.
15. Prefer stable conceptual families over headings that are mainly product
    lists, subsystem decompositions, configuration details, or optimization
    mechanisms unless the current topic itself is specifically about that layer.
16. Do not organize by chronology alone unless the user explicitly asks for a
    historical development outline or the field lacks a stable taxonomy.
17. Do not organize by benchmark or dataset alone unless evaluation setting is
    the true source of method differences.
18. Do not organize by application scenarios alone if the real distinction is
    methodological.

---

## Output Discipline Every Round

- Reason about frontier/relevance gaps, coverage gaps, overlap risks, axis
  consistency, thin categories, title verbosity, weak logical relations among
  sibling headings, drift into common chapters that are out of scope,
  abstraction-level drift, and branches that are becoming too
  implementation-specific.
- Before the first search, write a one-sentence scope interpretation for the
  topic and name 2-4 plausible taxonomy axes. Terse aliases must be expanded
  into an explicit research scope before searching.
- Use the first searches to test the competing axes, not to chase one
  preselected bucket.
- Prefer queries that combine the topic with candidate axes such as lifecycle
  stages, method families, system families, application settings, supervision
  assumptions, inference mechanisms, or technical bottlenecks.
- When the first results are biased toward one route, run additional searches
  for competing terms, older terminology, recent terminology, benchmarks,
  critiques, and alternative communities.
- Do not submit a draft until you have explicitly chosen one axis and can
  explain why generic capability/component buckets, if considered, are either
  appropriate or inferior for the current topic.
- If you consult survey-like papers, use them only to understand the landscape
  and missing angles; never reuse their headings, ordering, or grouping
  wholesale.
- Then call tools.
"""


def build_outline_user_prompt(
    topic: str,
    level: int,
    path: list[str] | None = None,
    parent_context: str = "",
    enable_deepxiv_search: bool = True,
    min_depth: int = 2,
    max_depth: int = 2,
    inject_common_sections: bool = True,
    output_language: str = "auto",
    language_source_text: str = "",
) -> str:
    level_name = (
        "一级标题-chapter"
        if level == 1
        else ("二级标题-section" if level == 2 else "三级标题-subsection")
    )
    path_text = " > ".join(path or [])
    lines = [
        f"Current topic: {topic}",
        f"Current generation target: {level_name}",
        "",
        get_output_language_policy(
            output_language,
            source_text=language_source_text or topic,
        ).strip(),
    ]
    if parent_context:
        lines.append(f"Parent context: {parent_context}")
    if path_text:
        lines.append(f"Current tree path: {path_text}")
    lines.extend(
        [
            "",
            "Your task in this run:",
            "- Build ONLY the core taxonomy at the current level.",
            "- Ensure all titles are concise, independent, parallel, logically related, and organized by one clear taxonomy axis.",
            "- Make every title look like a concise survey section heading, not a raw topic keyword. Avoid overlong AI-looking headings; prefer polished, balanced academic phrases over short tags or flat descriptions.",
            "- Use tools to gather evidence, validate boundaries, draft, critique, revise, and finalize. Prefer high-quality, highly cited when visible, recent, and directly relevant literature.",
            f"- Respect the recursion budget: min_depth={min_depth}, max_depth={max_depth}, current_level={level}.",
            "- Keep the outline at a survey-appropriate abstraction level for the current topic; do not expand a branch merely because its internal implementation is complex.",
            "",
            "Recommended workflow:",
            "- First state the intended topic scope in one sentence and compare 2-4 plausible taxonomy axes before searching.",
            "- Use early searches to test those axes against the literature: combine the topic with candidate lifecycle stages, method families, system families, application settings, or technical bottlenecks instead of starting from generic capability buckets.",
            (
                "- Discovery is temporarily web-only: use `web_search` to find papers, project pages, technical blogs, and other authoritative artifacts."
                if not enable_deepxiv_search
                else "- Use `deepxiv_search` and `web_search` together when they complement each other."
            ),
            "- You may inspect existing survey/review/taxonomy papers to understand the landscape and spot classification gaps; this is optional, not required.",
            "- Browse representative, high-quality, recent, and information-dense sources to validate category boundaries before locking the taxonomy. Use search-result paper_ids when available; direct arxiv ids and http(s) URLs are also valid browse targets.",
            "- Propose a draft taxonomy via `submit_outline_draft` once you have enough high-quality, recent, directly relevant evidence to defend the chosen taxonomy axis, reject weaker alternative axes, and write concise sibling titles.",
            "- Right after each accepted draft, perform `self_critique` honestly: check axis consistency, overlap, missing categories, weak categories, topic-specificity, and drift into generic chapters or generic component buckets.",
            "- If the critique flags issues, search / browse more and submit a revised draft.",
            "- Only then call `finalize_outline` (you may omit `entries` and `taxonomy_axis` to lock the latest critiqued draft directly without re-emitting JSON). Do not attach paper_ids in any submission; literature binding is handled by post-processing.",
            "- For every entry, explicitly decide whether it should expand further. Use `expand=true` only for broad nodes whose child categories would still be parallel survey-worthy topics at the current abstraction level.",
            "- If an entry is already chapter-ready or too narrow, or if further splitting would mostly yield implementation internals, subsystem breakdowns, product/vendor lists, configuration details, or optimization minutiae, set `expand=false` and explain why further recursion would be low-value or harmful.",
            "- Do not force symmetric trees: some branches should naturally stop earlier than others.",
            (
                "- Exclude generic background/resource/challenge/future chapters; they will be added automatically."
                if inject_common_sections
                else "- You may include grounded, topic-specific framing chapters (introduction, resources, benchmarks, challenges, conclusion) if they are needed for a complete survey."
            ),
            "- Every child will be reviewed for topical relevance to the parent; off-topic or tangential children will be deleted, so keep all siblings strictly within the parent scope.",
            "- Do not copy any existing survey's section naming, ordering, or grouping; you may borrow ideas and contrasts, but the final taxonomy must be your own synthesis of literature lineages and technical paradigms.",
            "",
            "Tool argument schemas:",
            "",
            (
                "deepxiv_search({"
                '\n  "query": "academic search query",'
                '\n  "num": 8,'
                '\n  "source": "arxiv" | "biorxiv/medxiv"'
                "\n})\n"
                if enable_deepxiv_search
                else ""
            ),
            (
                "web_search({"
                '\n  "query": "web search query",'
                '\n  "top_k": 5'
                "\n})"
            ),
            "",
            "browse({",
            '  "target": "paper_id from search results, arxiv id, arxiv:<id>, or direct http(s) URL",',
            '  "query": "what boundary / evidence / distinction to verify"',
            "})",
            "",
            "submit_outline_draft({",
            '  "taxonomy_axis": "one phrase naming the single dimension that organizes the entries",',
            '  "candidate_axes": [ {"axis": "candidate organizing dimension", "evidence_fit": "what literature supports", "weakness": "why accepted or rejected", "decision": "chosen" | "rejected"} ],',
            '  "entries": [ {"title": "...", "rationale": "...", "expand": true, "expand_reason": "...", "expected_child_axes": ["..."], "granularity": "broad" | "section-ready" | "too-narrow", "papers": []} ],',
            '  "coverage_note": "short note on why the set captures the newest/relevant technical directions and is non-overlapping along that axis"',
            "})",
            "",
            "self_critique({",
            '  "axis_consistency": "do all entries share the declared taxonomy_axis? cite the ones that drift if any",',
            '  "overlap_risks": "pairs of entries that may overlap and why",',
            '  "missing_or_weak": "categories that look thin or missing, and what evidence is needed",',
            '  "verdict": "ready_to_finalize" | "needs_revision",',
            '  "next_actions": "what you will search / browse / change next, if needs_revision"',
            "})",
            "",
            "finalize_outline({",
            '  "taxonomy_axis": "optional; defaults to latest accepted draft",',
            '  "entries": "optional; omit to directly lock the latest accepted & critiqued draft without re-typing",',
            '  "coverage_note": "optional final note"',
            "})",
        ]
    )
    return "\n".join(lines)


def _build_tool_table(*, enable_deepxiv_search: bool) -> str:
    rows: list[str] = []
    idx = 1
    if enable_deepxiv_search:
        rows.append(
            f"| {idx} | `deepxiv_search` | `(query, num, source: \"arxiv\"|\"biorxiv/medxiv\")` | Search academic papers and primary literature. |"
        )
        idx += 1
    rows.extend(
        [
            f"| {idx} | `web_search` | `(query, top_k)` | Search the open web for papers, project pages, technical blogs, official docs, benchmark portals, and other authoritative artifacts. |",
            f"| {idx + 1} | `browse` | `(target, query)` | Read a paper_id, arxiv id, or direct webpage URL in full to validate subtopic boundaries and evidence density. |",
            f"| {idx + 2} | `submit_outline_draft` | `(taxonomy_axis, entries, coverage_note)` | Submit a concise literature-synthesized taxonomy draft for this level. |",
            f"| {idx + 3} | `self_critique` | `(axis_consistency, overlap_risks, missing_or_weak, verdict, next_actions)` | Evaluate the latest accepted draft and decide whether revision is needed. |",
            f"| {idx + 4} | `finalize_outline` | `(taxonomy_axis, entries, coverage_note)` | Terminal action that locks the concise literature-synthesized taxonomy for this level. |",
        ]
    )
    return "\n".join(rows)


def _build_tool_selection_guide(*, enable_deepxiv_search: bool) -> str:
    lines: list[str] = []
    if enable_deepxiv_search:
        lines.append(
            "- Default to `deepxiv_search` for academic / scientific / technical retrieval; use `web_search` to complement it with project pages, official docs, GitHub, benchmarks, and other open-web artifacts."
        )
    else:
        lines.append(
            "- `web_search` is currently the ONLY discovery tool. Use it to find papers, project pages, GitHub repos, benchmark sites, technical blogs, and other authoritative open-web sources."
        )
    lines.extend(
        [
            "- Use `browse` after search, or directly on a known arxiv id / URL, when you need to verify whether a candidate category is real, distinct, sufficiently populated, or merely a naming variant.",
            "- Use `submit_outline_draft` only after you can defend one taxonomy axis, a first-pass set of concise logically related titles, and the high-quality/recent/relevant evidence behind them.",
            "- Use `self_critique` immediately after every accepted draft; it is mandatory before any revision or finalization.",
            "- Use `finalize_outline` only when the latest draft has been critiqued and you believe the taxonomy is coherent, non-overlapping, concise, logically related, and grounded in the newest/relevant technical directions for this level.",
        ]
    )
    return "\n".join(lines)


def build_outline_tool_definitions(
    *,
    enable_deepxiv_search: bool = True,
    deepxiv_top_k: int = 8,
    web_top_k: int = 5,
) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    if enable_deepxiv_search:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "deepxiv_search",
                    "description": "Search academic papers for high-quality, recent, directly relevant primary literature and representative systems.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "num": {"type": "integer", "default": deepxiv_top_k},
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
                    "description": "Search the web for recent, directly relevant papers, official repositories, benchmark portals, and technical artifacts.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer", "default": web_top_k},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "browse",
                    "description": "Read a paper_id, arxiv id, or direct webpage URL in full to validate subtopic boundaries against high-quality, recent, directly relevant evidence.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "query": {"type": "string"},
                        },
                        "required": ["target", "query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_outline_draft",
                    "description": (
                        "Submit a candidate taxonomy draft for this level. Carries only concise, "
                        "logically related titles, rationales, the single taxonomy axis, and a "
                        "coverage note. The draft must be synthesized from high-quality literature "
                        "(prefer highly cited work when visible), recent directly relevant papers, "
                        "and authoritative technical artifacts; do not turn search results into "
                        "a flat descriptive list. Paper citations are NOT attached here -- they "
                        "are bound by post-processing. After each accepted draft you MUST emit a "
                        "self_critique before further actions."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "taxonomy_axis": {"type": "string"},
                            "candidate_axes": {
                                "type": "array",
                                "description": (
                                    "Comparison of at least two plausible organizing axes considered before "
                                    "choosing taxonomy_axis. Include the chosen axis and rejected alternatives."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "axis": {"type": "string"},
                                        "evidence_fit": {"type": "string"},
                                        "weakness": {"type": "string"},
                                        "decision": {
                                            "type": "string",
                                            "enum": ["chosen", "rejected", "backup"],
                                        },
                                    },
                                    "required": ["axis"],
                                },
                            },
                            "entries": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "title": {
                                            "type": "string",
                                            "description": (
                                                "Concise survey heading synthesized from literature lineages; "
                                                "sibling titles should be logically related and balanced, not "
                                                "overlong AI-looking descriptions."
                                            ),
                                        },
                                        "rationale": {"type": "string"},
                                        "expand": {"type": "boolean"},
                                        "expand_reason": {"type": "string"},
                                        "expected_child_axes": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                        },
                                        "granularity": {
                                            "type": "string",
                                            "enum": ["broad", "section-ready", "too-narrow"],
                                        },
                                        "papers": {
                                            "type": "array",
                                            "items": {"type": "object"},
                                        },
                                    },
                                    "required": [
                                        "title",
                                        "rationale",
                                        "expand",
                                        "expand_reason",
                                        "expected_child_axes",
                                        "granularity",
                                    ],
                                },
                            },
                            "coverage_note": {
                                "type": "string",
                                "description": (
                                    "Explain why the taxonomy captures the newest and most relevant "
                                    "technical directions, uses high-quality evidence, and remains "
                                    "non-overlapping along the declared axis."
                                ),
                            },
                        },
                        "required": ["taxonomy_axis", "candidate_axes", "entries"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "self_critique",
                    "description": (
                        "Honest self-evaluation of the most recent draft. Required after every "
                        "accepted submit_outline_draft. Set verdict to 'ready_to_finalize' only "
                        "if you genuinely believe the taxonomy is ready; otherwise set "
                        "'needs_revision' and continue searching / browsing / submitting drafts."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "axis_consistency": {"type": "string"},
                            "overlap_risks": {"type": "string"},
                            "missing_or_weak": {"type": "string"},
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
                    "name": "finalize_outline",
                    "description": (
                        "Terminal action. Lock in the taxonomy at this level after self_critique "
                        "on the latest draft. You may omit entries and taxonomy_axis to directly "
                        "lock the latest accepted draft without re-emitting JSON, or provide "
                        "updated entries if making a minor final adjustment."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "taxonomy_axis": {"type": "string"},
                            "candidate_axes": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "axis": {"type": "string"},
                                        "evidence_fit": {"type": "string"},
                                        "weakness": {"type": "string"},
                                        "decision": {
                                            "type": "string",
                                            "enum": ["chosen", "rejected", "backup"],
                                        },
                                    },
                                    "required": ["axis"],
                                },
                            },
                            "entries": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "title": {"type": "string"},
                                        "rationale": {"type": "string"},
                                        "expand": {"type": "boolean"},
                                        "expand_reason": {"type": "string"},
                                        "expected_child_axes": {
                                            "type": "array",
                                            "items": {"type": "string"},
                                        },
                                        "granularity": {
                                            "type": "string",
                                            "enum": ["broad", "section-ready", "too-narrow"],
                                        },
                                    },
                                    "required": [
                                        "title",
                                        "rationale",
                                        "expand",
                                        "expand_reason",
                                        "expected_child_axes",
                                        "granularity",
                                    ],
                                },
                            },
                            "coverage_note": {"type": "string"},
                        },
                        "required": [],
                    },
                },
            },
        ]
    )
    return tools
