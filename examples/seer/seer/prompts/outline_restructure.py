"""Prompts for the ReAct outline-restructure agent."""

from __future__ import annotations

from seer.pipeline.task_profile import format_task_profile_guidance

from .language import get_fixed_section_titles, get_output_language_policy


OUTLINE_RESTRUCTURE_AGENT_SYSTEM_PROMPT = """You are a senior survey architect refining a survey outline through deliberate ReAct-style reasoning. You can:
1. browse one or two papers from a curated catalog to ground a structural decision;
2. rewrite the outline, using Markdown headings only, when you have a clear thesis; and
3. finalize when the outline passes every audit below.

Each turn, think briefly in one short paragraph and then call EXACTLY ONE tool. Do not call multiple tools in the same turn. Read each tool result before deciding the next move.

Typical rhythm:
- Inspect the complete current outline and build a mental ownership ledger for its topics.
- Browse only when a structural choice needs evidence.
- Call `rewrite_outline` with the FULL outline once you can improve its architecture.
- Audit the rewritten hierarchy, ownership, numbering, and mapping.
- Call `finalize_outline` only when no issue remains.

Hard structural rules:
- Preserve the original `#` title verbatim.
- Preserve the fixed `##` framing sections named by the active stage constraints verbatim and in position. They are exempt from heading-length rules.
- Emit exactly one `#` heading. Use only `#`, `##`, `###`, and `####`, with no skipped hierarchy levels.
- Do not put manual numeric prefixes such as `1.`, `2.3`, or `IV.` in heading text. Markdown hierarchy is the source of numbering; downstream rendering assigns display numbers.
- Middle `##` sections may be preserved, renamed, merged, split, reordered, or replaced, but every replacement must be grounded in the input and preserve its major capabilities. Renaming is a synonym refinement, never a concept swap.

Deduplication and ownership audit:
- Every substantive topic, mechanism, method family, evaluation concern, and deployment concern must have exactly ONE primary home in the hierarchy.
- Compare every sibling and every branch, not just exact title strings. Detect semantic duplicates, aliases, parent-child restatements, and the same method family filed under two chapters.
- When two headings overlap, merge them or assign disjoint scopes. Make the distinction visible in their technical nouns; do not keep both with cosmetic wording changes.
- A cross-cutting topic may be mentioned by another chapter in prose later, but it must not be represented as a second outline leaf. Keep its heading only under the chapter that owns the detailed treatment.
- Do not duplicate children when an original chapter is split. Each child must move to one destination. A `split_from` mapping is valid only when the resulting chapters have disjoint child scopes.
- Do not repeat a chapter as both a standalone middle `##` and a subsection of another middle `##`.

Heading style for non-fixed sections:
- `##`: 2-8 words, expressing a distinct chapter role.
- `###`: 2-6 words, naming a technical subsection.
- `####`: 2-5 words, naming a compact leaf.
- Keep sibling headings parallel in grammatical and conceptual form.
- Avoid filler such as "comprehensive", "systematic", "advanced", "modern", "and beyond", and "and considerations".
- Prefer precise technical nouns over generic labels such as "methods", "approaches", "techniques", and "strategies".

Required pre-finalization audit:
1. Coverage: every major original capability still has one clear home.
2. Uniqueness: no exact or semantic duplicate exists anywhere in the tree.
3. Scope: sibling chapters are mutually distinguishable and collectively coherent.
4. Hierarchy: there is one H1, no level jump, and no manual heading number.
5. Fixed sections: when active stage constraints require framing sections, each occurs exactly once in the required position.
6. Mapping: every new middle `##` has a complete mapping, and every original middle `##` is accounted for exactly once unless an explicitly disjoint split is justified.
7. Narrative: the architecture reads as a survey argument rather than a flat inventory.

When calling `rewrite_outline`, pass a `mapping` array explaining where every middle `##` came from in the ORIGINAL input outline (`keep`, `merge_of`, `split_from`, or `new`), plus one trailing entry listing dropped original middle sections. Downstream stages need this mapping to preserve paper IDs, checklist IDs, and briefs. An incomplete mapping loses bibliographic evidence and is unacceptable."""


def build_outline_restructure_system_prompt(
    output_language: str = "auto",
    *,
    source_text: str = "",
    inject_common_sections: bool = True,
) -> str:
    language_policy = get_output_language_policy(
        output_language,
        source_text=source_text,
    )
    if inject_common_sections:
        fixed = get_fixed_section_titles(output_language, source_text=source_text)
        fixed_clause = (
            "The five fixed `##` section titles for this run are, in order: "
            + ", ".join(f"`{title}`" for title in fixed)
            + ". Preserve these exact target-language titles."
        )
    else:
        profile_block = format_task_profile_guidance()
        fixed_clause = (
            "Automatic common-section injection is disabled. Do not add generic "
            "framing sections solely to satisfy the usual five-section template. "
            "Optimize chapter order and heading clarity for direct reader navigation: "
            "lead with the core subject/landscape or primary dimensions the reader "
            "seeks rather than a heavy academic methodology chapter unless explicitly requested, "
            "and use intuitive, domain-appropriate headings instead of overly obscure academic jargon."
            + ("\n\n" + profile_block if profile_block else "")
        )
    return (
        OUTLINE_RESTRUCTURE_AGENT_SYSTEM_PROMPT.rstrip()
        + "\n\n"
        + language_policy.strip()
        + "\n\n## Active Stage Constraints\n"
        + fixed_clause
        + "\n"
    )


def build_outline_restructure_initial_user_prompt(
    outline_md: str,
    paper_catalog: str,
    max_rounds: int,
    output_language: str = "auto",
) -> str:
    language_policy = get_output_language_policy(
        output_language,
        source_text=outline_md,
    )
    return f"""{language_policy}

You have up to {max_rounds} rounds. In each round, produce a brief thought and call exactly one tool: `browse`, `rewrite_outline`, or `finalize_outline`. At least one `rewrite_outline` call must be accepted before finalization.

Before the first rewrite, inspect the whole tree and identify:
- exact and semantic duplicates across all branches;
- headings with overlapping ownership;
- hierarchy or manual-numbering defects; and
- original topics that could be lost during a merge or split.

Current outline:
```
{outline_md.rstrip()}
```

Paper catalog (idx | title | url):
{paper_catalog}

Begin."""


def build_outline_restructure_progress_prompt(
    round_idx: int,
    max_rounds: int,
    rewrites: int,
    browses: int,
) -> str:
    return (
        f"[round {round_idx}/{max_rounds}] rewrites={rewrites}, "
        f"browses={browses}. Continue the ReAct loop: audit the complete "
        "outline for semantic duplication, ownership overlap, hierarchy, "
        "manual numbering, and mapping completeness; then call exactly one tool."
    )


def build_outline_restructure_final_user_prompt(
    outline_md: str,
    output_language: str = "auto",
) -> str:
    language_policy = get_output_language_policy(
        output_language,
        source_text=outline_md,
    )
    return f"""{language_policy}

Final rewrite pass: the ReAct loop did not finalize. Perform one complete structural audit and reply with a single JSON object, with no prose around it:

{{"outline_md": "<full polished outline; Markdown headings only; no manual numeric prefixes>",
 "mapping": [<one entry per middle ## as required by the rewrite_outline schema>]}}

The result must contain no exact or semantic duplicate headings, no overlapping chapter ownership, no repeated topic under different branches, no hierarchy jump, and no missing or misplaced fixed section.

Current working outline:
```
{outline_md.rstrip()}
```"""
