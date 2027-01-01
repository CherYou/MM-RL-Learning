"""Offline tests for streaming / timeout / retry / continuation in seer.utils.llm.

No network and no API keys: every client below is a fake.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from seer.utils import llm as llm_mod


# ── fakes ──────────────────────────────────────────────────────────────
def _chunk(content=None, finish=None, usage=None, reasoning=None, tool=None):
    delta = {"role": "assistant"}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool is not None:
        delta["tool_calls"] = [tool]
    payload = {
        "id": "c1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        payload["usage"] = usage
    return ChatCompletionChunk.model_validate(payload)


def _usage(p, c):
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}


def _text_chunks(text, finish="stop", usage=(100, 10), parts=4):
    step = max(1, len(text) // parts)
    out = [_chunk(text[i : i + step]) for i in range(0, len(text), step)]
    out.append(_chunk(finish=finish))
    out.append(
        ChatCompletionChunk.model_validate(
            {"id": "c1", "object": "chat.completion.chunk", "created": 1,
             "model": "m", "choices": [], "usage": _usage(*usage)}
        )
    )
    return out


def _completion(text, finish="stop"):
    return ChatCompletion.model_validate(
        {"id": "x", "object": "chat.completion", "created": 1, "model": "m",
         "choices": [{"index": 0, "finish_reason": finish,
                      "message": {"role": "assistant", "content": text}}],
         "usage": _usage(10, 5)}
    )


class _AsyncStream:
    def __init__(self, items, delays=None):
        self.items = list(items)
        self.delays = delays or {}
        self.closed = False

    def __aiter__(self):
        self._i = 0
        return self

    async def __anext__(self):
        if self._i >= len(self.items):
            raise StopAsyncIteration
        i = self._i
        self._i += 1
        if i in self.delays:
            await asyncio.sleep(self.delays[i])
        item = self.items[i]
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self):
        self.closed = True


class _SyncStream:
    def __init__(self, items):
        self.items = list(items)
        self.closed = False

    def __iter__(self):
        for item in self.items:
            if isinstance(item, BaseException):
                raise item
            yield item

    def close(self):
        self.closed = True


class _FakeClient:
    """script: list of callables(kwargs) -> stream / completion / raises."""

    def __init__(self, script, sync=False):
        self.script = list(script)
        self.calls = []
        self.base_url = f"http://fake-{id(self)}/v1"
        owner = self

        if sync:
            def create(**kw):
                owner.calls.append(kw)
                return owner.script.pop(0)(kw)
        else:
            async def create(**kw):
                owner.calls.append(kw)
                return owner.script.pop(0)(kw)

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=create))


def _raise(exc):
    def f(_kw):
        raise exc
    return f


class _Status(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status_code = status


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_STREAM_MODE", "auto")
    monkeypatch.setattr(llm_mod, "LLM_STREAM_RETRY_SECONDS", 0.0)
    monkeypatch.setattr(llm_mod, "LLM_RETRY_BASE_SECONDS", 0.0)
    monkeypatch.setattr(llm_mod, "LLM_CONN_RETRY_MIN_SECONDS", 0.0)
    monkeypatch.setattr(llm_mod, "LLM_STREAM_SALVAGE_MIN_CHARS", 10)
    monkeypatch.setattr(llm_mod, "LLM_LENGTH_CONTINUE_MAX", 2)
    monkeypatch.setattr(llm_mod, "record_task_token_usage", lambda *a, **k: None)
    llm_mod._CONN_STATE.update({"consecutive": 0, "trips": 0, "pause_until": 0.0})
    llm_mod._NO_STREAM_BASE_URLS.clear()
    yield
    llm_mod._CONN_STATE.update({"consecutive": 0, "trips": 0, "pause_until": 0.0})


def _run(coro):
    return asyncio.run(coro)


BASE = dict(model="gpt-x", messages=[{"role": "system", "content": "S"},
                                     {"role": "user", "content": "U"}], max_tokens=4096)


# ── tests ──────────────────────────────────────────────────────────────
def test_stream_is_reassembled_with_layered_timeout():
    text = "A long survey paragraph " * 20
    client = _FakeClient([lambda kw: _AsyncStream(_text_chunks(text))])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == text
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.prompt_tokens == 100
    kw = client.calls[0]
    assert kw["stream"] is True and kw["stream_options"] == {"include_usage": True}
    t = kw["timeout"]
    assert isinstance(t, httpx.Timeout)
    assert t.connect == llm_mod.LLM_CONNECT_TIMEOUT
    assert t.read == llm_mod.LLM_STREAM_FIRST_TOKEN_TIMEOUT


def test_caller_timeout_is_respected():
    client = _FakeClient([lambda kw: _AsyncStream(_text_chunks("ok"))])
    _run(llm_mod.chat_completions_create(client, timeout=42, **BASE))
    assert client.calls[0]["timeout"] == 42


def test_idle_stall_is_retried_without_tripping_breaker(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_STREAM_IDLE_TIMEOUT", 0.05)
    monkeypatch.setattr(llm_mod, "LLM_CONN_BREAKER_THRESHOLD", 1)
    stalled = _AsyncStream([_chunk("x")] * 2 + [_chunk("never")], delays={2: 5})
    client = _FakeClient([lambda kw: stalled,
                          lambda kw: _AsyncStream(_text_chunks("fresh answer"))])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "fresh answer"
    assert stalled.closed
    assert llm_mod._breaker_wait_seconds() == 0  # stall did not pause everybody


def test_first_token_timeout_is_separate_from_idle(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_STREAM_IDLE_TIMEOUT", 0.01)
    monkeypatch.setattr(llm_mod, "LLM_STREAM_FIRST_TOKEN_TIMEOUT", 1.0)
    slow_start = _AsyncStream(_text_chunks("thinking done"), delays={0: 0.1})
    client = _FakeClient([lambda kw: slow_start])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "thinking done"
    assert len(client.calls) == 1


def test_broken_stream_is_resumed_from_partial_text():
    first = "Section 1. Retrieval-augmented generation combines"
    broken = _AsyncStream([_chunk(first), httpx.RemoteProtocolError("peer closed")])
    client = _FakeClient([lambda kw: broken,
                          lambda kw: _AsyncStream(_text_chunks(" a retriever with a generator."))])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == first + " a retriever with a generator."
    second = client.calls[1]["messages"]
    # prompt-cache prefix is untouched; continuation only appends
    assert second[:2] == BASE["messages"]
    assert second[2] == {"role": "assistant", "content": first}
    assert second[3]["role"] == "user"


def test_broken_tool_stream_restarts_from_scratch():
    tool = {"index": 0, "id": "t1", "type": "function",
            "function": {"name": "search", "arguments": "{\"q\": \"rag"}}
    broken = _AsyncStream([_chunk(tool=tool), httpx.ReadError("reset")])
    client = _FakeClient([lambda kw: broken,
                          lambda kw: _AsyncStream(_text_chunks("done"))])
    req = dict(BASE, tools=[{"type": "function", "function": {"name": "search", "parameters": {}}}])
    _run(llm_mod.chat_completions_create(client, **req))
    assert client.calls[1]["messages"] == BASE["messages"]


def test_finish_length_is_continued_and_stitched():
    client = _FakeClient([
        lambda kw: _AsyncStream(_text_chunks("The first half of the text ends here", finish="length", usage=(100, 50))),
        lambda kw: _AsyncStream(_text_chunks("the text ends here, and the second half follows.", usage=(160, 20))),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    content = resp.choices[0].message.content
    assert content == "The first half of the text ends here, and the second half follows."
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage.prompt_tokens == 260 and resp.usage.completion_tokens == 70


def test_continuation_limit_returns_length(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_LENGTH_CONTINUE_MAX", 1)
    client = _FakeClient([
        lambda kw: _AsyncStream(_text_chunks("part one ", finish="length")),
        lambda kw: _AsyncStream(_text_chunks("part two ", finish="length")),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].finish_reason == "length"
    assert resp.choices[0].message.content == "part one part two "
    assert len(client.calls) == 2


def test_short_or_json_requests_are_not_continued():
    for extra in ({"max_tokens": 64}, {"response_format": {"type": "json_object"}}):
        client = _FakeClient([lambda kw: _AsyncStream(_text_chunks("{\"a\": ", finish="length"))])
        resp = _run(llm_mod.chat_completions_create(client, **dict(BASE, **extra)))
        assert resp.choices[0].finish_reason == "length"
        assert len(client.calls) == 1


def test_continuation_rejected_returns_partial_instead_of_crash():
    client = _FakeClient([
        lambda kw: _AsyncStream(_text_chunks("almost the whole section", finish="length")),
        _raise(_Status(400, "context length exceeded")),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "almost the whole section"
    assert resp.choices[0].finish_reason == "length"


def test_stream_unsupported_falls_back_to_non_stream():
    client = _FakeClient([
        _raise(_Status(400, "stream is not supported for this model")),
        lambda kw: _completion("plain answer"),
        lambda kw: _completion("second call"),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "plain answer"
    assert "stream" not in client.calls[1]
    assert client.calls[1]["timeout"].read == llm_mod.LLM_REQUEST_TIMEOUT
    _run(llm_mod.chat_completions_create(client, **BASE))
    assert "stream" not in client.calls[2]  # remembered per gateway


def test_never_mode_and_gateway_ignoring_stream(monkeypatch):
    client = _FakeClient([lambda kw: _completion("full")])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))  # stream ignored
    assert resp.choices[0].message.content == "full"
    monkeypatch.setattr(llm_mod, "LLM_STREAM_MODE", "never")
    client = _FakeClient([lambda kw: _completion("full")])
    _run(llm_mod.chat_completions_create(client, **BASE))
    assert "stream" not in client.calls[0]


def test_connection_errors_retry_then_raise(monkeypatch):
    monkeypatch.setattr(llm_mod, "MAX_CHAT_RETRIES", 3)
    monkeypatch.setattr(llm_mod, "LLM_CONN_BREAKER_THRESHOLD", 99)
    client = _FakeClient([_raise(httpx.ConnectError("Connection error"))] * 3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        _run(llm_mod.chat_completions_create(client, **BASE))
    client = _FakeClient([_raise(httpx.ConnectError("Connection error")),
                          lambda kw: _AsyncStream(_text_chunks("ok"))])
    assert _run(llm_mod.chat_completions_create(client, **BASE)).choices[0].message.content == "ok"


def test_non_retryable_status_raises_immediately():
    client = _FakeClient([_raise(_Status(401, "bad key"))])
    with pytest.raises(_Status):
        _run(llm_mod.chat_completions_create(client, **BASE))
    assert len(client.calls) == 1


def test_salvaged_text_returned_when_all_retries_fail(monkeypatch):
    monkeypatch.setattr(llm_mod, "MAX_CHAT_RETRIES", 2)
    client = _FakeClient([
        lambda kw: _AsyncStream([_chunk("a long partial section text"), httpx.ReadError("x")]),
        _raise(httpx.ConnectError("Connection error")),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "a long partial section text"
    assert resp.choices[0].finish_reason == "length"


def test_sync_path_stream_break_and_continuation():
    client = _FakeClient([
        lambda kw: _SyncStream([_chunk("sync partial text"), httpx.ReadTimeout("t")]),
        lambda kw: _SyncStream(_text_chunks(" goes on", finish="length")),
        lambda kw: _SyncStream(_text_chunks(" and ends.")),
    ], sync=True)
    resp = llm_mod.chat_completions_create_sync(client, **BASE)
    assert resp.choices[0].message.content == "sync partial text goes on and ends."
    assert resp.choices[0].finish_reason == "stop"


def test_stitch_drops_restarted_fence_and_overlap():
    partial = "```json\n{\"items\": [1, 2,"
    assert llm_mod._stitch_continuation(partial, "```json\n 3]}\n```") == partial + " 3]}\n```"
    assert llm_mod._stitch_continuation("abc", "def") == "abcdef"


def test_legacy_force_stream_env(monkeypatch):
    monkeypatch.delenv("LLM_STREAM_MODE", raising=False)
    monkeypatch.setenv("LLM_FORCE_STREAM", "0")
    assert llm_mod._resolve_stream_mode() == "never"
    monkeypatch.setenv("LLM_FORCE_STREAM", "1")
    assert llm_mod._resolve_stream_mode() == "auto"
    monkeypatch.setenv("LLM_STREAM_MODE", "always")
    assert llm_mod._resolve_stream_mode() == "always"


def test_qwen_truncated_tool_json_repair_still_works():
    req = dict(model="qwen3-32b", messages=BASE["messages"], max_tokens=16384,
               tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
    client = _FakeClient([
        lambda kw: _AsyncStream(_text_chunks("[", finish="length")),
        lambda kw: _AsyncStream(_text_chunks("ok")),
    ])
    resp = _run(llm_mod.chat_completions_create(client, **req))
    assert resp.choices[0].message.content == "ok"
    assert client.calls[1]["max_tokens"] == llm_mod.QWEN_TOOL_REPAIR_MAX_TOKENS
    assert client.calls[1]["temperature"] == 0.0
    assert client.calls[1]["messages"] == client.calls[0]["messages"]


def test_non_qwen_enable_thinking_false_translated():
    kw = {
        "model": "glm-5.3-flash",
        "messages": BASE["messages"],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    llm_mod._strip_qwen_only_extra_body(kw)
    assert kw["extra_body"] == {"enable_thinking": False}

    kw_ds = {
        "model": "deepseek-v4.1-flash",
        "messages": BASE["messages"],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
    }
    llm_mod._strip_qwen_only_extra_body(kw_ds)
    assert kw_ds["extra_body"] == {"enable_thinking": False}


def test_reasoning_only_first_chunk_keeps_first_token_timeout(monkeypatch):
    monkeypatch.setattr(llm_mod, "LLM_STREAM_IDLE_TIMEOUT", 0.02)
    monkeypatch.setattr(llm_mod, "LLM_STREAM_FIRST_TOKEN_TIMEOUT", 1.0)
    # Chunk 0 is an empty/reasoning-only chunk; chunk 1 arrives after > idle_timeout
    # but within first_token_timeout. Must NOT time out prematurely!
    slow_reasoning = _AsyncStream(
        [_chunk(reasoning="thinking..."), _chunk("final answer"), _chunk(finish="stop")],
        delays={1: 0.08},
    )
    client = _FakeClient([lambda kw: slow_reasoning])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].message.content == "final answer"
    assert len(client.calls) == 1


def test_tiny_or_strict_json_length_truncation_not_stitched():
    # 2-char truncation after reasoning exhaustion must return length directly
    client = _FakeClient([lambda kw: _AsyncStream(_text_chunks('{"', finish="length"))])
    resp = _run(llm_mod.chat_completions_create(client, **BASE))
    assert resp.choices[0].finish_reason == "length"
    assert len(client.calls) == 1

    # Strict-JSON judge truncation must return length directly so caller increases max_tokens
    json_req = dict(
        model="glm-5.3-flash",
        messages=[
            {"role": "system", "content": "Return strict JSON only."},
            {"role": "user", "content": "Audit claims"},
        ],
        max_tokens=4096,
    )
    client2 = _FakeClient([
        lambda kw: _AsyncStream(_text_chunks('{"groups":[{"group_id":"g001","claim":"long truncated', finish="length"))
    ])
    resp2 = _run(llm_mod.chat_completions_create(client2, **json_req))
    assert resp2.choices[0].finish_reason == "length"
    assert len(client2.calls) == 1


def test_tree_budget_ledger_and_dynamic_word_budget():
    from seer.agents.outline_react import _TreeBudgetLedger
    from seer.agents.draft_leaf import _effective_leaf_word_bounds
    from seer.schemas.outline import Outline, OutlineLeaf

    ledger = _TreeBudgetLedger(max_total_leaves=12, max_planning_calls=3, reserved_leaves=5, planning_calls=1)
    assert ledger.try_reserve(3) is True
    assert ledger.reserved_leaves == 8 and ledger.planning_calls == 2
    assert ledger.try_reserve(5) is False  # 8 + 5 > 12
    assert ledger.try_reserve(3) is True   # 8 + 3 <= 12, calls=3
    assert ledger.try_reserve(1) is False  # calls + 1 > 3
    ledger.reconcile(3, 2)
    assert ledger.reserved_leaves == 10
    ledger.release(2)
    assert ledger.reserved_leaves == 8

    # Dynamic Eq. 5 leaf word budget shrinks when tree has many leaves
    class _DummyOutline:
        def __init__(self, n):
            self._n = n
        def leaves(self):
            return [OutlineLeaf(h1="A", h2=f"B{i}") for i in range(self._n)]

    lo_small, hi_small = _effective_leaf_word_bounds(_DummyOutline(16))
    lo_mid, hi_mid = _effective_leaf_word_bounds(_DummyOutline(30))
    lo_big, hi_big = _effective_leaf_word_bounds(_DummyOutline(90))
    assert hi_small >= hi_mid > hi_big
    assert lo_big >= 350 and hi_small <= 1400
