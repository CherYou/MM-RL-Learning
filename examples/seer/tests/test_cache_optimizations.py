"""Offline tests for the cost/caching changes (no network, no API keys)."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from types import SimpleNamespace

import pytest

os.environ.setdefault("SURVEY_CACHE_DIR", tempfile.mkdtemp(prefix="seer-cache-test-"))

from seer.utils import cache as cache_mod  # noqa: E402
from seer.utils import llm as llm_mod  # noqa: E402
from seer.pipeline import citations as cit  # noqa: E402
from seer.retrieval.paper_db import Paper  # noqa: E402
from seer.agents import draft_leaf  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("SURVEY_CACHE_DIR", str(tmp_path / "cache"))
    cache_mod.clear_memory_cache()
    yield
    cache_mod.clear_memory_cache()


def test_disk_cache_roundtrip_and_disable(monkeypatch):
    key = cache_mod.stable_key("a", 1)
    assert cache_mod.cache_get("ns", key) is None
    cache_mod.cache_set("ns", key, {"x": 1})
    cache_mod.clear_memory_cache()
    assert cache_mod.cache_get("ns", key) == {"x": 1}
    monkeypatch.setenv("SURVEY_CACHE_ENABLED", "0")
    assert cache_mod.cache_get("ns", key) is None


def test_sentence_identity_matches_across_local_and_global_numbering():
    local = cit.cited_sentence_identity(
        "Model X improves accuracy by 5% [L1][L2].", {1: "pa", 2: "pb"}, local=True
    )
    global_ = cit.cited_sentence_identity(
        "Model X improves accuracy by 5% [7, 3].", {3: "pb", 7: "pa"}, local=False
    )
    changed = cit.cited_sentence_identity(
        "Model X improves accuracy by 6% [7, 3].", {3: "pb", 7: "pa"}, local=False
    )
    assert local and local == global_
    assert changed != global_
    assert cit.cited_sentence_identity("x [9]", {}, local=False) == ""


def test_midstream_system_messages_do_not_change_prefix():
    base = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "task"},
    ]
    r1 = {"messages": base + [{"role": "system", "content": "state round 1"}]}
    r2 = {
        "messages": base
        + [{"role": "assistant", "content": "a"}, {"role": "system", "content": "state round 2"}]
    }
    llm_mod._normalize_qwen_system_messages(r1)
    llm_mod._normalize_qwen_system_messages(r2)
    assert r1["messages"][0] == {"role": "system", "content": "SYS"}
    assert r1["messages"][:2] == r2["messages"][:2]
    assert r1["messages"][-1]["role"] == "user"
    assert sum(m["role"] == "system" for m in r2["messages"]) == 1


def _assistant_call(call_id: str, name: str) -> dict:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}],
    }


def test_draft_history_compaction_is_blockwise_and_non_mutating():
    messages: list = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    for i in range(9):
        messages.append(_assistant_call(f"c{i}", "browse"))
        messages.append({"role": "tool", "tool_call_id": f"c{i}", "content": "x" * 5000})
    snapshot = json.dumps(messages)
    out = draft_leaf._compact_draft_history_messages(messages)
    assert json.dumps(messages) == snapshot  # original untouched
    compacted = [m for m in out if m.get("role") == "tool" and len(m["content"]) < 5000]
    # 9 tool msgs, keep 4 recent -> 5 old -> floor to block of 4 -> 4 compacted
    assert len(compacted) == 4
    # Adding one more tool message must not change the already-sent prefix.
    messages.append(_assistant_call("c9", "browse"))
    messages.append({"role": "tool", "tool_call_id": "c9", "content": "y" * 5000})
    out2 = draft_leaf._compact_draft_history_messages(messages)
    assert out2[: len(out)] == out


def test_draft_history_never_compacts_submission_tools():
    messages: list = [{"role": "system", "content": "S"}]
    for i in range(10):
        messages.append(_assistant_call(f"p{i}", "prepare_submission_evidence"))
        messages.append({"role": "tool", "tool_call_id": f"p{i}", "content": "z" * 5000})
    out = draft_leaf._compact_draft_history_messages(messages)
    assert all(len(m["content"]) == 5000 for m in out if m.get("role") == "tool")


class _FakeCompletions:
    def __init__(self):
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        prompt = kwargs["messages"][-1]["content"]
        payload = json.loads(prompt.split("\n\n", 1)[1].split("\n\nRequired JSON schema", 1)[0])
        groups = [
            {
                "group_id": g["group_id"],
                "atomic_claims": [
                    {
                        "claim": g["sentence"],
                        "source_decisions": [
                            {"citation_number": n, "verdict": "supported", "reason": "ok", "evidence_quote": ""}
                            for n in g["citation_numbers"]
                        ],
                    }
                ],
            }
            for g in payload
        ]
        message = SimpleNamespace(content=json.dumps({"groups": groups}), tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
            model="fake",
        )


def test_citation_judge_reuses_cached_judgments():
    completions = _FakeCompletions()
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions), base_url="")
    paper = Paper(paper_id="pa", title="Paper A", abstract="Model X improves accuracy by 5 percent.")
    groups = [
        cit.CitationGroup("g001", 0, 10, "Model X improves accuracy [L1].", (1,)),
        cit.CitationGroup("g002", 11, 20, "Model X is fast [L1].", (1,)),
    ]
    first, err = asyncio.run(
        cit.judge_citation_groups(client=client, model="m", groups=groups, number_to_paper={1: paper})
    )
    assert not err and set(first) == {"g001", "g002"}
    calls_after_first = completions.calls
    # Same sentences under shifted group ids (a revised draft) -> cache hits.
    shifted = [
        cit.CitationGroup("g005", 0, 10, "Model X improves accuracy [L1].", (1,)),
        cit.CitationGroup("g006", 11, 20, "Model X is fast [L1].", (1,)),
    ]
    second, err = asyncio.run(
        cit.judge_citation_groups(client=client, model="m", groups=shifted, number_to_paper={1: paper})
    )
    assert not err and set(second) == {"g005", "g006"}
    assert second["g005"]["group_id"] == "g005"
    assert completions.calls == calls_after_first


def test_connection_breaker_trips_after_threshold(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_CONN_BREAKER_THRESHOLD", 2)
    monkeypatch.setattr(llm_mod, "LLM_CONN_BREAKER_PAUSE_SECONDS", 7.0)
    llm_mod._CONN_STATE.update({"consecutive": 0, "trips": 0, "pause_until": 0.0})
    err = Exception("Connection error.")
    llm_mod._note_request_failure(err)
    assert llm_mod._breaker_wait_seconds() == 0
    llm_mod._note_request_failure(err)
    assert 0 < llm_mod._breaker_wait_seconds() <= 7.0
    llm_mod._note_request_success()
    llm_mod._CONN_STATE["pause_until"] = 0.0
