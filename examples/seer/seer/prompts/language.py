"""Shared output-language policies for every survey generation stage."""

from __future__ import annotations

import re


AUTO = "auto"
ENGLISH = "en"
CHINESE = "zh"
SUPPORTED_LANGUAGES = (AUTO, ENGLISH, CHINESE)

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def resolve_output_language(language: str = AUTO, source_text: str = "") -> str:
    """Resolve ``auto`` from the original user-facing text."""
    normalized = (language or AUTO).strip().lower().replace("_", "-")
    aliases = {
        "auto": AUTO,
        "en": ENGLISH,
        "english": ENGLISH,
        "en-us": ENGLISH,
        "en-gb": ENGLISH,
        "zh": CHINESE,
        "zh-cn": CHINESE,
        "chinese": CHINESE,
        "中文": CHINESE,
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unsupported output language {language!r}; expected auto, zh, or en"
        )
    resolved = aliases[normalized]
    if resolved != AUTO:
        return resolved
    return CHINESE if _CJK_RE.search(source_text or "") else ENGLISH


def get_output_language_policy(
    language: str = AUTO,
    *,
    source_text: str = "",
) -> str:
    """Return the language component composed into stage-specific prompts."""
    resolved = resolve_output_language(language, source_text)
    if resolved == CHINESE:
        return """## 输出语言策略（硬性要求）

目标输出语言为简体中文。

- 所有面向读者的标题、章节标题、正文、表头、列表标签、图注和总结必须使用简体中文。
- 搜索词、工具调用、检索过程和来源原文可以使用英文，但不得因此把最终输出切换为英文。
- 模型名、数据集名、机构名、产品名、论文原始标题、标准缩写、代码、公式、URL 和没有自然中文译名的专有术语可以保留英文。
- 一般概念不得用完整英文句子或段落解释。专业术语首次出现时，优先采用“中文译名（English term）”，后续使用中文译名或公认缩写。
- 除上述专有名称、论文原始标题和公认缩写外，不得保留普通英文单词或短语；形容词、副词、连接词和一般动作词必须翻译成中文。
- Markdown 标题不得是纯英文标题，除非标题本身只是不可翻译的专有名称。
- 在提交最终结果前，检查并改写意外生成的英文标题、英文表头、完整英文句子和英文段落。
"""
    return """## Output Language Policy (mandatory)

The target output language is English.

- Write every reader-facing title, heading, paragraph, table header, list label, caption, and summary in English.
- Search queries, tool calls, and source material may use other languages, but they must not change the final output language.
- Preserve official non-English proper names when translation would reduce precision; add a concise English gloss when useful.
- Before finalizing, rewrite any accidental non-English heading, sentence, or paragraph unless it is a quoted title or proper name.
"""


def get_fixed_section_titles(
    language: str = AUTO,
    *,
    source_text: str = "",
) -> tuple[str, ...]:
    resolved = resolve_output_language(language, source_text)
    if resolved == CHINESE:
        return (
            "引言",
            "背景与基础",
            "基准与评估",
            "挑战与未来方向",
            "结论",
        )
    return (
        "Introduction",
        "Backgrounds and Foundation",
        "Benchmarks and Evaluation",
        "Challenges and Future Directions",
        "Conclusion",
    )
