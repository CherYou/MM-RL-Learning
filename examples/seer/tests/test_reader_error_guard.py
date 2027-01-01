"""Readers must not pass an API error envelope off as page text.

reader.example.invalid/visit_pages_v1 proxies to an upstream reader and, when the
upstream rejects the request, returns the rejection inside ``results[url]``.
That payload is non-empty, so before this guard ``browse_web`` accepted it as a
successful read, never tried the fallback engine, and handed the error JSON to
the drafting agent as evidence.
"""

from __future__ import annotations

import json

import pytest

from seer.tools import websearch as ws

INSUFFICIENT_BALANCE = json.dumps(
    {
        "data": None,
        "code": 402,
        "name": "InsufficientBalanceError",
        "status": 40203,
        "message": "Account balance not enough to run this query, please recharge.",
    }
)


@pytest.mark.parametrize(
    "payload",
    [
        INSUFFICIENT_BALANCE,
        '{"code": 401, "message": "Unauthorized"}',
        '{"status": 50001, "name": "InternalServerError"}',
        '{"error": "rate limited"}',
        '{"data": null, "code": 429}',
    ],
)
def test_error_envelopes_are_detected(payload: str) -> None:
    assert ws._is_api_error_payload(payload)


@pytest.mark.parametrize(
    "body",
    [
        "",
        "   ",
        "# Attention Is All You Need\n\nWe propose the Transformer, a model based on attention.",
        "[View PDF](https://arxiv.org/pdf/2509.19370) Abstract: As publication numbers grow ...",
        '{"data": {"content": "the real page text"}, "code": 200}',
        '{"title": "A page that merely happens to be JSON", "body": "no error fields here"}',
    ],
)
def test_real_page_text_is_not_mistaken_for_an_error(body: str) -> None:
    assert not ws._is_api_error_payload(body)


def test_visit_pages_treats_an_error_envelope_as_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://arxiv.org/abs/2411.05046"

    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict:
            return {"results": {url: INSUFFICIENT_BALANCE}}

    monkeypatch.setattr(ws, "_visit_pages_token", lambda: "token")
    monkeypatch.setattr(ws.requests, "post", lambda *a, **k: _Response())

    assert ws._read_url_with_visit_pages(url) == ""


def test_visit_pages_still_returns_genuine_page_text(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "https://arxiv.org/abs/2411.05046"
    page = "Abstract: we study survey generation with recursive outlines." * 4

    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict:
            return {"results": {url: page}}

    monkeypatch.setattr(ws, "_visit_pages_token", lambda: "token")
    monkeypatch.setattr(ws.requests, "post", lambda *a, **k: _Response())

    assert ws._read_url_with_visit_pages(url) == page


def test_jina_reader_does_not_serialize_an_error_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict:
            return json.loads(INSUFFICIENT_BALANCE)

    monkeypatch.setattr(ws.requests, "get", lambda *a, **k: _Response())

    assert ws._read_url_with_jina("https://arxiv.org/abs/2411.05046") == ""


def test_jina_reader_returns_content_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Response:
        status_code = 200

        @staticmethod
        def raise_for_status() -> None:
            return None

        @staticmethod
        def json() -> dict:
            return {"code": 200, "data": {"content": "the real page text"}}

    monkeypatch.setattr(ws.requests, "get", lambda *a, **k: _Response())

    assert ws._read_url_with_jina("https://arxiv.org/abs/2411.05046") == "the real page text"


def test_deepxiv_verifies_certificates_against_certifi() -> None:
    """urllib defaults to the system CA store, which is empty in the runtime
    image; every https call failed with CERTIFICATE_VERIFY_FAILED."""
    import ssl

    from seer.tools import deepxiv

    context = deepxiv._SSL_CONTEXT
    assert isinstance(context, ssl.SSLContext)
    assert context.verify_mode == ssl.CERT_REQUIRED
    assert context.get_ca_certs(), "no CA certificates loaded"
