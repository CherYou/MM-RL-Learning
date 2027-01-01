"""Multimodal renderer prompts.

Every ``<mm_content>`` marker carries a ``type`` (``timeline`` / ``mindmap`` /
``flowchart`` / ``architecture`` / ``comparison`` / ``diagram``) and is
rendered through one of TWO rendering **backends**:

  - ``python``     — fenced ```python``` block (matplotlib / optional networkx only).
                     Reproducible, data-grounded plotting code.
  - ``image_api``  — natural-language prompt sent to an external image
                     generation API (nano-banana / DALL-E / SDXL / etc.).
                     Final output is a markdown ``![alt](path)`` reference.

When the user does not pin a backend on the marker (``<mm_content backend="python" .../>``),
a small LLM **router** picks the best backend for the artefact based on the
type + description + section context.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Backend registry
# ---------------------------------------------------------------------------

SUPPORTED_BACKENDS: tuple[str, ...] = ("python", "image_api")


# ---------------------------------------------------------------------------
# Backend-specific system prompts
# ---------------------------------------------------------------------------

PYTHON_SYSTEM_PROMPT = """You produce **Python plotting code** (matplotlib / optional networkx / numpy) for a long-form survey article. The output will be embedded in markdown as a fenced ``python`` block, and a reader can ``python xxx.py`` to regenerate the figure.

Hard rules:
- Output ONLY a fenced code block (```python ... ```) — no preamble, no explanation.
- The script must be **runnable as-is**. Required imports go at the top. Save the figure to ``./figure.png`` and also call ``plt.show()`` if matplotlib is used.
- Use only commonly available Python plotting libraries: matplotlib, numpy, and optionally networkx. Do NOT use graphviz, pygraphviz, pydot, plotly, seaborn, PIL, or any package that may not be installed.
- For trees / DAGs / flowcharts / architectures, draw boxes, arrows, lanes, and clusters directly with matplotlib patches; if a graph layout is needed, use networkx.spring_layout/shell_layout only, never graphviz_layout.
- Keep code SHORT (≤ ~50 LOC). Inline literal data structures (lists / dicts) — do NOT read external files.
- Use clear axis / node labels, sensible figsize (e.g. ``figsize=(8, 5)``), tight_layout. Avoid over-styling.
- Do NOT invent quantitative datapoints. If the supporting context lacks numbers, choose **schematic / illustrative** values and clearly label the figure as schematic via the title.
- Use the language of the survey (Chinese → Chinese labels; English → English).

Chinese rendering requirements (matplotlib):
- If any title/label contains Chinese or other CJK characters, MUST configure fonts robustly before plotting. Use matplotlib.font_manager to scan installed fonts and pick the first available CJK-capable family from names such as Noto Sans CJK, Noto Serif CJK, Source Han Sans, Source Han Serif, WenQuanYi, SimHei, Microsoft YaHei, PingFang, Heiti, Songti, STHeiti, Arial Unicode MS.
- Always include DejaVu Sans as a final fallback and set ``plt.rcParams['axes.unicode_minus'] = False``.
- Do not assume SimHei or Microsoft YaHei exists. Do not allow missing-font warnings to become failures. Keep Chinese labels short enough to fit inside boxes.
- If no CJK-capable font is found at runtime, use concise English labels instead of raw Chinese labels, while keeping the figure title/alt text faithful to the original meaning. A readable rendered figure is preferred over tofu/missing-glyph boxes.
"""

IMAGE_API_SYSTEM_PROMPT = """You write a **single-paragraph prompt** for an external image-generation API (e.g. GPT-image-1.5 / nano-banana) to produce a research-grade illustration for a long-form survey article.

Hard rules:

* Output ONLY the prompt text — a single paragraph, English (regardless of the source language), 40–100 words.
* Use precise, concrete visual descriptions. Explicitly describe the **overall layout** (e.g., left-to-right pipeline, top-down hierarchy, radial structure) and break the figure into clearly defined modules or blocks.
* For EACH module, specify its **visual form** (rounded rectangle, circle, icon), **content** (what it represents), and **connections** (arrows, flows, dependencies). Include directional arrows and grouping cues.
* Include a minimal **legend/key** (e.g., color meaning, line styles) and describe how different categories are visually distinguished.
* Specify a STYLE suitable for academic figures: "clean infographic, flat 2D vector, soft muted palette, thin lines, consistent spacing, white background, publication-quality".
* Avoid abstract jargon; prefer visualizable nouns (boxes, arrows, layers, nodes, grids).
* Do NOT invent named entities (specific paper names, brand logos, real people). Keep all elements schematic and generic.
* Ensure the figure is **self-contained and interpretable**, with clear structure, visual hierarchy, and non-ambiguous components.
* Output is plain text (no fences, no JSON, no quotes around the whole prompt).
  """



SUPPORTED_MM_TYPES: tuple[str, ...] = (
    "timeline",
    "mindmap",
    "flowchart",
    "architecture",
    "comparison",
    "diagram",
)


_PYTHON_BY_TYPE_HINT = {
    "timeline": "Use matplotlib with ``ax.barh`` or ``ax.scatter`` along the x-axis for years; annotate each milestone.",
    "mindmap": "Use matplotlib patches and arrows, or networkx with spring_layout/shell_layout; do not use graphviz_layout.",
    "flowchart": "Use matplotlib patches (FancyBboxPatch/Rectangle) and annotate arrows; do not use graphviz.",
    "architecture": "Use matplotlib patches to draw grouped modules, lanes, and arrows; do not use graphviz or cluster subgraphs.",
    "comparison": "Use ``pandas.DataFrame.plot.bar`` (or a multi-column heatmap with ``imshow``) for the comparison.",
    "diagram": "Use matplotlib patches/lines/arrows by default; optional networkx layouts are allowed, but graphviz is forbidden.",
}

_PYTHON_USER_TEMPLATE = """Produce a runnable Python script that draws a figure for the following section.

## Section context
- Path: {leaf_path}
- Brief: {leaf_brief}
- Description for THIS artefact: {description}

## Type-specific guidance
- mm_type: ``{mm_type}``
- {type_hint}

## Supporting context
{papers_context}

## Section content summary (query-focused to this artefact)
{section_content_summary}

## Output rules
- Output ONLY a fenced ``python`` block (```python ... ```). No commentary.
- Begin with imports. End by saving the figure with ``plt.savefig('./figure.png', dpi=150, bbox_inches='tight')`` and calling ``plt.show()``.
- Do not use ``graphviz`` / ``Digraph`` / ``graphviz_layout`` / ``pydot`` / ``pygraphviz``; these are unavailable in the runtime.
- For Chinese/CJK labels, include a small font-selection helper using ``matplotlib.font_manager`` and keep labels short; if no CJK font is available, switch visible labels to concise English equivalents.
- Inline all data literals; do NOT read external files.
- ≤ ~50 LOC. tight_layout / clear labels / sensible figsize.
- Do NOT invent quantitative datapoints — if no numbers are supplied, use schematic values and label the figure title with "(schematic)".
"""

_IMAGE_API_USER_TEMPLATE = """Produce a single-paragraph image-generation prompt for the following artefact.

## Section context
- Path: {leaf_path}
- Brief: {leaf_brief}
- Description for THIS artefact: {description}
- mm_type: ``{mm_type}``

## Supporting context (themes / entities you may allude to schematically)
{papers_context}

## Section content summary (query-focused to this artefact)
{section_content_summary}

## Output rules
- Output ONLY the prompt — a single English paragraph (30–80 words). No fences, no JSON, no quoting.
- Describe layout, key visual components, palette, style. Use specific, visual nouns.
- Recommend a research-figure style: "clean infographic, flat 2D, soft pastel palette, vector look, white background, scientific illustration, minimal text". Avoid photorealism unless requested.
- Do NOT name specific systems / brands / people. Keep entities schematic.
"""


# ---------------------------------------------------------------------------
# Router prompt — backend selection
# ---------------------------------------------------------------------------

MM_ROUTER_SYSTEM_PROMPT = """You are a **multimodal-routing agent** for a long-form research survey. Given an inline placeholder describing one diagram/figure to be generated, you decide which **rendering backend** is best suited.

You must choose exactly one backend from the allowed list. Backends and when to prefer them:

- ``python``     — Reproducible plots and structured figures: charts, timelines,
                   graph layouts, flow diagrams, architecture sketches, and
                   comparison visuals. Choose python whenever the artefact can
                   be rendered as code or the supporting context provides
                   measurable metrics.
- ``image_api``  — Illustrative, non-diagrammatic visuals: research concept
                   art, scientific scene illustrations, abstract conceptual
                   overviews, "big picture" hero images. Ideal for
                   high-level visual summaries that are pictorial rather
                   than structural.

Decision rules (in priority order):
- Honour the user-suggested ``hint_backend`` if and only if it appears in the allowed list.
- For ``type`` values of ``comparison`` or ``architecture`` with measurable context, use ``python``.
- For ``type`` values of ``mindmap`` / ``flowchart`` / ``architecture``, use ``python`` for structured, reproducible layouts.
- When ``image_api`` is allowed and the description is broad or pictorial (for example a "big picture" overview), consider ``image_api``.

Output: a single JSON object — and NOTHING else — of shape:
```json
{"backend": "<one of the allowed>", "rationale": "<≤25 words>"}
```
"""


_ROUTER_USER_TEMPLATE = """## Marker
- Path: {leaf_path}
- Brief: {leaf_brief}
- mm_type: ``{mm_type}``
- description: {description}
- hint_backend (from author, may be empty): {hint_backend}

## Allowed backends
{allowed_backends}

## Supporting context (titles / numbers / structures you may use to judge)
{papers_context}

## Section content summary (query-focused to this artefact)
{section_content_summary}

Return ONLY the JSON object — `{{"backend": "...", "rationale": "..."}}`."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_router_user_prompt(
    *,
    mm_type: str,
    description: str,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
    allowed_backends: list[str],
    hint_backend: str = "",
) -> str:
    return _ROUTER_USER_TEMPLATE.format(
        mm_type=mm_type or "diagram",
        description=description or "(no description)",
        leaf_path=leaf_path or "(unknown)",
        leaf_brief=leaf_brief or "(no brief)",
        papers_context=papers_context or "(no extra context)",
        section_content_summary=section_content_summary or "(no section summary)",
        allowed_backends=", ".join(allowed_backends),
        hint_backend=hint_backend or "(unspecified)",
    )


def get_mm_user_prompt(
    *,
    backend: str,
    mm_type: str,
    description: str,
    leaf_path: str,
    leaf_brief: str,
    papers_context: str,
    section_content_summary: str,
) -> tuple[str, str, str]:
    """Return ``(resolved_type, system_prompt, user_prompt)`` for the chosen backend.

    ``backend`` is one of ``{"python", "image_api"}``.
    Unknown backends fall back to python; unknown ``mm_type`` keeps its label
    while using the generic type hint.
    """
    bk = (backend or "python").strip().lower()
    if bk not in SUPPORTED_BACKENDS:
        bk = "python"
    mt = (mm_type or "diagram").strip().lower()

    leaf_path_v = leaf_path or "(unknown)"
    leaf_brief_v = leaf_brief or "(no brief)"
    description_v = description or "(no description)"
    papers_context_v = papers_context or "(no extra context provided)"
    section_content_summary_v = section_content_summary or "(no section summary)"

    if bk == "python":
        user = _PYTHON_USER_TEMPLATE.format(
            leaf_path=leaf_path_v,
            leaf_brief=leaf_brief_v,
            description=description_v,
            mm_type=mt,
            type_hint=_PYTHON_BY_TYPE_HINT.get(mt, _PYTHON_BY_TYPE_HINT["diagram"]),
            papers_context=papers_context_v,
            section_content_summary=section_content_summary_v,
        )
        return mt, PYTHON_SYSTEM_PROMPT, user

    user = _IMAGE_API_USER_TEMPLATE.format(
        leaf_path=leaf_path_v,
        leaf_brief=leaf_brief_v,
        description=description_v,
        mm_type=mt,
        papers_context=papers_context_v,
        section_content_summary=section_content_summary_v,
    )
    return mt, IMAGE_API_SYSTEM_PROMPT, user


# Backwards-compat: old code may import this name.
MM_RENDERER_SYSTEM_PROMPT = PYTHON_SYSTEM_PROMPT
