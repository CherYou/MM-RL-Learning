"""Prompt used to summarize browsed papers or web pages for a query."""

from __future__ import annotations


VISIT_SUMMARY_PROMPT = """You are a research paper summary assistant.
Your task is to accurately and truthfully summarize the parts of the paper that are most relevant to the user's query.

User Query:
{query}

Paper Content:
{paper_content}

Output your response in the following JSON format:
```json
{{
    "summary": "The summary of the paper content most relevant to the user's query"
}}
```
"""
