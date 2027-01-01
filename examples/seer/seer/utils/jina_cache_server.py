"""Lightweight Colab / Google-Drive-backed HTTP Cache & Proxy Server for Jina Reader.

Deployable on Google Colab (e.g. alongside vLLM or on a free CPU runtime mounted to Drive)
or any Linux/Windows server so local runners can keep near-zero local storage (e.g. 16 MB L1)
while sharing 100% of Jina Reader & Jina Search responses across machines in real time.

Usage (on Colab / Server):
    python -m seer.utils.jina_cache_server \\
        --host 0.0.0.0 --port 8787 \\
        --local-dir /mnt/local-scratch/seer_jina_cache \\
        --drive-dir /content/drive/MyDrive/SEER_Shared_Cache/jina_reader \\
        --token "$JINA_CACHE_REMOTE_TOKEN"

Client configuration (.env):
    JINA_CACHE_REMOTE_URL=http://<server-host>:8787
    JINA_CACHE_REMOTE_TOKEN=<token>
    JINA_CACHE_REMOTE_PROXY_FETCH=1   # optional: let server call r.jinaai.cn on miss
    JINA_CACHE_LOCAL_MAX_MB=32        # keep local disk tiny
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import time
from typing import Any
import urllib.error
import urllib.request

try:
    from seer.utils.jina_cache import JinaCache, is_valid_jina_content
except ImportError:
    from jina_cache import JinaCache, is_valid_jina_content  # type: ignore[no-redef]


def _upstream_jina_read(url: str, api_key: str, reader_base: str, timeout: int = 90) -> dict[str, Any]:
    target = f"{reader_base.rstrip('/')}/{url}"
    headers = {
        "Accept": "application/json",
        "Connection": "close",
        "X-With-Generated-Alt": "true",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = ""
    for attempt in range(3):
        req = urllib.request.Request(target, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", "replace")
                payload = json.loads(raw)
                data = payload.get("data") if isinstance(payload, dict) else None
                if not isinstance(data, dict):
                    return {"url": url, "content": "", "error": "invalid jina envelope"}
                content = str(data.get("content") or "")
                if not is_valid_jina_content(content):
                    return {"url": url, "content": "", "error": "invalid or blocked content"}
                return {
                    "url": str(data.get("url") or url),
                    "final_url": str(data.get("url") or url),
                    "title": str(data.get("title") or ""),
                    "description": str(data.get("description") or ""),
                    "content": content,
                    "publish_time": str(data.get("publishedTime") or "unknown"),
                    "engine": "jina",
                }
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}"
            if exc.code in {408, 429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(1.5 * (2**attempt))
                continue
            break
        except Exception as exc:
            last_err = str(exc)
            if attempt < 2:
                time.sleep(1.5 * (2**attempt))
                continue
    return {"url": url, "content": "", "error": last_err or "upstream fetch failed"}


def build_handler(
    cache: JinaCache,
    *,
    auth_token: str = "",
    jina_api_key: str = "",
    jina_reader_url: str = "https://r.jinaai.cn/",
):
    class CacheHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            if os.getenv("JINA_CACHE_SERVER_QUIET") != "1":
                super().log_message(fmt, *args)

        def _check_auth(self) -> bool:
            if not auth_token:
                return True
            hdr = (self.headers.get("Authorization") or "").strip()
            return hdr == f"Bearer {auth_token}"

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                return None
            if length <= 0 or length > 32 * 1024 * 1024:
                return None
            try:
                return json.loads(self.rfile.read(length).decode("utf-8", "replace"))
            except Exception:
                return None

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "service": "jina-shared-cache"})
                return
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            if self.path == "/v1/stats":
                self._send_json(200, cache.stats())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            body = self._read_json()
            if not isinstance(body, dict):
                self._send_json(400, {"error": "invalid json body"})
                return

            if self.path == "/v1/get":
                ns = str(body.get("ns") or "reader")
                url = str(body.get("url") or "")
                keys = tuple(str(k) for k in (body.get("keys") or []) if k)
                if ns == "reader":
                    rec = cache.get_reader(url, extra_keys=keys)
                    self._send_json(200, {"hit": rec is not None, "record": rec})
                elif ns == "search":
                    rec_s, _, _ = cache._sqlite_get("search", list(keys))
                    self._send_json(200, {"hit": rec_s is not None, "record": rec_s})
                else:
                    self._send_json(400, {"error": f"unsupported namespace {ns}"})
                return

            if self.path == "/v1/put":
                ns = str(body.get("ns") or "reader")
                url = str(body.get("url") or "")
                keys = tuple(str(k) for k in (body.get("keys") or []) if k)
                record = body.get("record")
                if not isinstance(record, dict):
                    self._send_json(400, {"error": "missing record"})
                    return
                if ns == "reader":
                    ok = cache.put_reader(
                        url,
                        str(record.get("content") or ""),
                        title=str(record.get("title") or ""),
                        description=str(record.get("description") or ""),
                        publish_time=str(record.get("publish_time") or "unknown"),
                        final_url=str(record.get("final_url") or ""),
                        engine=str(record.get("engine") or "jina"),
                        extra_keys=keys,
                    )
                    self._send_json(200, {"ok": ok})
                elif ns == "search" and keys:
                    cache._sqlite_put("search", list(keys), url, record)
                    self._send_json(200, {"ok": True})
                else:
                    self._send_json(400, {"error": "invalid put request"})
                return

            if self.path == "/v1/read":
                url = str(body.get("url") or "").strip()
                if not url:
                    self._send_json(400, {"error": "missing url"})
                    return
                key_to_use = jina_api_key or os.getenv("JINA_READER_API_KEY") or os.getenv("JINA_API_KEY", "")
                rec = cache.fetch_or_cache_reader(
                    url,
                    lambda u: _upstream_jina_read(u, key_to_use, jina_reader_url),
                )
                self._send_json(200, {"ok": rec is not None, "record": rec})
                return

            if self.path == "/v1/flush":
                delta = cache.flush_drive_deltas()
                self._send_json(200, {"ok": True, "delta": str(delta) if delta else None})
                return

            self._send_json(404, {"error": "not found"})

    return CacheHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="Colab/Drive-backed Jina Reader Shared Cache Server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--local-dir", default=None)
    ap.add_argument("--drive-dir", default=None)
    ap.add_argument("--max-mb", type=int, default=1024)
    ap.add_argument("--token", default=os.getenv("JINA_CACHE_REMOTE_TOKEN", ""))
    ap.add_argument("--jina-key", default=os.getenv("JINA_API_KEY", ""))
    ap.add_argument("--jina-reader-url", default=os.getenv("JINA_READER_URL", "https://r.jinaai.cn/"))
    args = ap.parse_args()

    cache = JinaCache(
        local_dir=Path(args.local_dir) if args.local_dir else None,
        drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        remote_url="",  # server itself is authoritative
        local_max_mb=args.max_mb,
    )
    handler_cls = build_handler(
        cache,
        auth_token=args.token,
        jina_api_key=args.jina_key,
        jina_reader_url=args.jina_reader_url,
    )
    srv = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(f"[JinaCacheServer] Listening on http://{args.host}:{args.port}", flush=True)
    print(f"[JinaCacheServer] Stats: {json.dumps(cache.stats(), ensure_ascii=False)}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        cache.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
