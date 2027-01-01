"""Prompts for multimodal figure review / regeneration."""

from __future__ import annotations


MM_FIGURE_REVIEW_SYSTEM_PROMPT = """You are a strict reviewer for scientific figures used in long-form academic surveys.

You will receive:
- one generated image;
- one text block describing the actual information that the figure was supposed to represent.

You must score the figure conservatively and critically. Output ONLY a JSON object.
"""


_MM_FIGURE_REVIEW_USER_TEMPLATE = """You are evaluating a scientific figure used in a long-form academic survey. The figure is intended to represent the following information:
{info}

You must act as a strict academic reviewer and evaluate the image across the following dimensions. Scoring should be conservative and critical.

Language requirement:
- If the provided information is in English, your reasons MUST be written in English.
- If the provided information is in Chinese, your reasons MUST be written in Chinese.
- The JSON structure and keys must always remain in English.

Scoring criteria (each dimension: 0-10):

1. Instruction Following
- Does the figure fully cover the key elements specified in the given information?
- Are there missing, incorrect, or ambiguous representations?
- Does the figure introduce irrelevant or hallucinated content?
- Are structural relationships correctly represented?

2. Information Clarity & Completeness
- Is the information concretely and clearly presented rather than abstract or vague?
- Are components clearly separated?
- Is there necessary legend, labeling, or visual distinction?
- Is the figure self-explanatory?

3. Visual Quality
- Is the image sharp and free of blur or compression artifacts?
- Are visual elements clean and well-formed?
- Is the color usage appropriate?
- Does it resemble a scientific figure rather than a casual illustration?

4. Layout & Organization
- Does the figure have a clear overall structure?
- Is space used effectively?
- Are components aligned and logically arranged?
- Does it follow common academic diagram conventions?

5. Scholarly Style
- Does the figure match academic publication standards?
- Does it avoid decorative, cartoonish, or overly stylized elements?
- Is it suitable for venues like ACL / ICML?

Output requirements (STRICT):
You must output ONLY a JSON object:

{{
  "instruction_following": {{"score": 8, "reason": "..."}},
  "clarity_completeness": {{"score": 7, "reason": "..."}},
  "visual_quality": {{"score": 9, "reason": "..."}},
  "layout": {{"score": 8, "reason": "..."}},
  "scholarly_style": {{"score": 9, "reason": "..."}},
  "total_score": 41
}}

Do NOT output any additional text.
"""


def get_mm_figure_review_user_prompt(info: str) -> str:
    return _MM_FIGURE_REVIEW_USER_TEMPLATE.format(
        info=info or "(no generation info provided)"
    )
