from seer.utils.evidence_select import select_query_passages


def _doc() -> str:
    filler = "\n\n".join(
        f"Paragraph {i} discusses unrelated background on graph databases and storage engines." * 3
        for i in range(60)
    )
    target = (
        "## 4.2 Results\n\nOn GSM8K the continuous-thought model reaches 34.1% accuracy "
        "while using 9x fewer reasoning tokens than explicit chain-of-thought."
    )
    return "# Title\n\nAbstract: a paper about reasoning.\n\n" + filler + "\n\n" + target + "\n\n" + filler


def test_query_passage_selected_and_deterministic():
    text = _doc()
    out = select_query_passages(text, "GSM8K accuracy reasoning tokens", max_chars=3000)
    assert "34.1%" in out
    assert out.startswith("[Opening]\n# Title")
    assert len(out) <= 3000
    assert out == select_query_passages(text, "GSM8K accuracy reasoning tokens", max_chars=3000)


def test_short_text_and_no_match_fall_back():
    assert select_query_passages("short text", "anything") == "short text"
    out = select_query_passages(_doc(), "zzzz qqqq", max_chars=2000)
    assert "leading excerpt" in out


def test_focus_prefix_and_references_dropped():
    text = "[Focus query] foo\n\n" + _doc() + "\n\nReferences\n\n[1] GSM8K accuracy reasoning tokens paper."
    out = select_query_passages(text, "GSM8K accuracy reasoning tokens", max_chars=3000)
    assert "[Focus query]" not in out
    assert "[1] GSM8K" not in out
