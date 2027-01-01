"""Tests for the cross-project multi-tier Jina Reader & Search cache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import pytest

from seer.tools import websearch as ws
from seer.utils.jina_cache import (
    JinaCache,
    canonicalize_url,
    dv_legacy_sha1_key,
    is_valid_jina_content,
    seer_legacy_web_key,
)
from seer.utils.jina_cache_server import build_handler


def test_url_canonicalization_preserves_distinct_pages_and_merges_tracking():
    u1 = "https://www.nature.com/articles/s41586-024-07998-6?utm_source=twitter&fbclid=abc#Fig1"
    u2 = "https://WWW.NATURE.COM:443/articles/s41586-024-07998-6/"
    assert canonicalize_url(u1) == canonicalize_url(u2)
    assert canonicalize_url("doi:10.1038/s41586-024-07998-6") == "https://doi.org/10.1038/s41586-024-07998-6"
    assert canonicalize_url("10.1126/science.adq1234") == "https://doi.org/10.1126/science.adq1234"
    # Semantic query params and /abs vs /pdf must remain distinct
    assert canonicalize_url("https://example.org/paper?id=101") != canonicalize_url("https://example.org/paper?id=102")
    assert canonicalize_url("https://arxiv.org/abs/2411.15114") != canonicalize_url("https://arxiv.org/pdf/2411.15114.pdf")
    assert canonicalize_url("https://export.arxiv.org/pdf/2411.15114.pdf") == "https://arxiv.org/pdf/2411.15114"


@pytest.mark.parametrize(
    "bad_payload",
    [
        "",
        "short stub",
        '{"data": null, "code": 402, "name": "InsufficientBalanceError", "status": 40203}',
        '{"code": 429, "message": "Too Many Requests"}',
        "# Just a moment...\n\nPerforming security verification to check if you are a human.",
        "Access Denied\nPlease complete the CAPTCHA to continue.",
        "scrape failed: Jina AI Reader Failed: 503",
        "(打不开 https://x.org：这个站点有反爬验证)",
    ],
)
def test_anti_poisoning_rejects_errors_and_challenges(bad_payload: str):
    assert not is_valid_jina_content(bad_payload)


def test_blob_deduplication_compression_and_legacy_alias_hit(tmp_path: Path):
    cache = JinaCache(local_dir=tmp_path / "local", drive_dir=None, local_max_mb=64)
    article = ("# Quantum Error Correction below Threshold\n\n" + ("Surface code logical error rates drop exponentially. " * 120))

    raw_url = "https://www.nature.com/articles/s41586-024-07998-6"
    legacy_seer = seer_legacy_web_key(raw_url)
    legacy_dv = dv_legacy_sha1_key(raw_url)

    # Import via legacy hash only (simulating pre-existing .seer_cache / jina_cache file)
    assert cache.put_raw_hash_entry(legacy_seer, article)
    assert cache.put_raw_hash_entry(legacy_dv, article)
    cache.clear_memory()

    # Lookup by URL with tracking params hits legacy hash AND self-heals canonical alias
    hit = cache.get_reader(raw_url + "?utm_medium=email#sec2")
    assert hit is not None
    assert hit["content"] == article

    st = cache.stats()
    assert st["unique_blobs"] == 1  # deduplicated to a single compressed blob
    assert st["compression_ratio"] < 0.35


def test_singleflight_deduplicates_concurrent_fetches(tmp_path: Path):
    cache = JinaCache(local_dir=tmp_path / "local", drive_dir=None)
    calls = 0
    lock = threading.Lock()
    body = "Detailed empirical results on multi-agent scientific verification. " * 30

    def slow_fetcher(u: str) -> dict[str, str]:
        nonlocal calls
        with lock:
            calls += 1
        time.sleep(0.08)
        return {"url": u, "title": "Paper Title", "content": body}

    urls = [
        "https://openreview.net/forum?id=AbCdEf1234",
        "https://openreview.net/forum?id=AbCdEf1234&utm_source=x#top",
    ] * 4

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda u: cache.fetch_or_cache_reader(u, slow_fetcher), urls))

    assert calls == 1
    assert all(r is not None and r["content"] == body and r["title"] == "Paper Title" for r in results)


def test_drive_delta_sync_master_bootstrap_and_lru_eviction(tmp_path: Path):
    drive_dir = tmp_path / "gdrive_shared"
    node_a = JinaCache(local_dir=tmp_path / "node_a", drive_dir=drive_dir, local_max_mb=64)
    node_a.drive_flush_every = 2

    for i in range(4):
        content = f"# Article {i}\n\n" + (f"Unique paragraph {i} with experimental numbers {i * 17}. " * 80)
        assert node_a.put_reader(f"https://publisher.org/article/{i}", content, title=f"Title {i}")

    node_a.flush_drive_deltas()
    deltas = list((drive_dir / "deltas").glob("delta_*.jsonl.gz"))
    assert len(deltas) >= 2

    # Node B (e.g. a fresh Colab VM) pulls deltas automatically on startup
    node_b = JinaCache(local_dir=tmp_path / "node_b", drive_dir=drive_dir, local_max_mb=64)
    for i in range(4):
        rec = node_b.get_reader(f"https://publisher.org/article/{i}")
        assert rec is not None and rec["title"] == f"Title {i}"

    # Export master snapshot and verify cold-boot Node C restores instantly from master_cache.sqlite.gz
    gz_path = node_b.export_master_to_drive()
    assert gz_path.is_file()
    node_c = JinaCache(local_dir=tmp_path / "node_c", drive_dir=drive_dir, local_max_mb=64)
    assert node_c.get_reader_text("https://publisher.org/article/3") is not None

    # Test strict local disk LRU pruning
    for i in range(4, 30):
        blob_txt = f"# Heavy Document {i}\n" + (" ".join(f"tok_{i}_{j}" for j in range(4000)))
        node_c.put_reader(f"https://publisher.org/heavy/{i}", blob_txt)
    node_c.flush_drive_deltas()
    pruned = node_c.prune_local_lru(max_mb=0.08)
    assert pruned["evicted_blobs"] > 0
    assert node_c.stats()["compressed_blob_mb"] <= 0.08


def test_remote_http_cache_and_proxy_server(tmp_path: Path):
    server_cache = JinaCache(local_dir=tmp_path / "srv_local", drive_dir=tmp_path / "srv_drive")
    seeded_body = "Authoritative benchmark specification and ablation tables. " * 25
    server_cache.put_reader("https://bench.org/spec", seeded_body, title="Bench Spec")

    handler = build_handler(server_cache, auth_token="secret-tok")
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        client_cache = JinaCache(
            local_dir=tmp_path / "cli_local",
            drive_dir=None,
            remote_url=f"http://127.0.0.1:{port}",
            remote_token="secret-tok",
            local_max_mb=16,
        )
        # Miss locally -> hits remote server -> populates local L1
        hit = client_cache.get_reader("https://bench.org/spec?utm_source=colab")
        assert hit is not None
        assert hit["title"] == "Bench Spec"
        assert hit["content"] == seeded_body

        # Client writes new entry -> replicated to remote server
        new_body = "Newly fetched journal article from client runner. " * 25
        assert client_cache.put_reader("https://journal.org/new1", new_body, title="New 1")
        server_cache.clear_memory()
        srv_hit = server_cache.get_reader("https://journal.org/new1")
        assert srv_hit is not None and srv_hit["content"] == new_body
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_seer_browse_web_and_jina_search_reuse_shared_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JINA_CACHE_DIR", str(tmp_path / "seer_jcache"))
    monkeypatch.setenv("SURVEY_CACHE_ENABLED", "1")
    monkeypatch.setattr(ws, "WEB_VISIT_ENGINE", "jina")
    monkeypatch.setattr(ws, "VISIT_SUMMARY_ENABLED", False)

    http_calls = {"reader": 0, "search": 0}
    page_body = "Comprehensive evaluation of retrieval-augmented survey generation systems. " * 20

    class _FakeResp:
        status_code = 200

        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    def fake_get(url: str, *args, **kwargs):
        if "r.jinaai.cn" in url:
            http_calls["reader"] += 1
            return _FakeResp({"code": 200, "data": {"url": "https://acm.org/p1", "title": "P1", "content": page_body}})
        http_calls["search"] += 1
        return _FakeResp({"data": [{"title": "Res 1", "url": "https://acm.org/p1", "description": "desc", "content": "snip"}]})

    monkeypatch.setattr(ws.requests, "get", fake_get)

    out1 = ws.browse_web("https://acm.org/p1?utm_source=s1", "method details")
    out2 = ws.browse_web("https://acm.org/p1#results", "ablation results")
    assert http_calls["reader"] == 1  # second call with different query & URL fragment is a cache hit!
    assert "[Focus query] method details" in out1
    assert "[Focus query] ablation results" in out2

    s1 = ws._jina_search("retrieval augmented survey", 3)
    s2 = ws._jina_search("  Retrieval   Augmented Survey ", 3)
    assert http_calls["search"] == 1
    assert s1 == s2 and len(s1) == 1


def test_search_quota_isolation_never_evicts_reader_pages(tmp_path: Path):
    # Total budget = 0.20 MB (~204 KB); search sub-cap (25%) = ~51 KB; reader protected >= 153 KB
    cache = JinaCache(local_dir=tmp_path / "iso_cache", drive_dir=None, local_max_mb=1)
    for i in range(6):
        reader_body = f"# Reader Page {i}\n" + (" ".join(f"r_{i}_{j}" for j in range(1500)))
        assert cache.put_reader(f"https://journal.org/paper/{i}", reader_body)

    # Flood `search` namespace with > 0.30 MB of heavy search blobs, then prune at max_mb=0.25
    for q_idx in range(18):
        heavy_results = [
            {
                "id": f"web_{k}",
                "title": f"Result {q_idx}-{k}",
                "url": f"https://web.org/{q_idx}/{k}",
                "tldr": " ".join(f"search_tok_{q_idx}_{k}_{m}" for m in range(1800)),
            }
            for k in range(3)
        ]
        assert cache.put_search(f"heavy query number {q_idx}", 3, heavy_results)

    pruned = cache.prune_local_lru(max_mb=0.25)
    assert pruned["evicted_blobs"] > 0

    # Every single `reader` page must survive untouched despite the `search` flood!
    for i in range(6):
        assert cache.get_reader_text(f"https://journal.org/paper/{i}") is not None

    st = cache.stats()
    assert st["namespaces"]["search"]["comp_mb"] <= round(0.25 * 0.25 + 0.01, 2)

