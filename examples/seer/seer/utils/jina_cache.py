"""Unified Multi-Tier Jina Reader & Search Cache (L0 RAM + L1 Compressed SQLite + L2 Colab/Drive/Server).

Designed for shared zero-duplication reuse across:
  1. SEER main survey generation pipeline (``browse_web``, ``_read_url_with_jina``, ``_jina_search``)
  2. DeepResearch Bench FACT citation verification (``WebScrapingJinaTool``, ``scrape.py``)
  3. external_verification_pipeline / external_verification_pipeline (``blind_tools/jina_read.py`` & Colab RL ``live.py``)

Key properties:
  - Speed ("保证速率"):
      * L0 in-process thread-safe LRU (< 0.01 ms)
      * L1 local SSD / Colab NVMe SQLite WAL (< 0.3 ms, zero Google Drive FUSE small-file penalty)
      * Per-URL Singleflight deduplication so concurrent workers never fetch the same URL twice
  - Quality ("保证效果"):
      * Full lossless Jina envelope (url, title, description, content, publish_time)
      * Strict anti-poisoning filter rejects 401/402/429/5xx JSON error envelopes, empty stubs,
        and Cloudflare/CAPTCHA challenge pages before caching AND on read
      * Safe URL canonicalization (strips fragments & tracking params; preserves content params & /abs vs /pdf)
      * Backward-compatible multi-key lookup matches legacy SEER ``stable_key("web_raw", url)``
        and external_verification_pipeline ``sha1(url)`` entries seamlessly
  - Storage ("节约本地存储" & "放在 colab/drive 服务器上"):
      * Content-addressed ``blobs`` table compressed with ``zlib`` (~3.5x smaller; aliases share 1 blob)
      * Automatic LRU disk budget enforcement (``JINA_CACHE_LOCAL_MAX_MB``, default 64 MB local / 512 MB Colab)
        with ``PRAGMA auto_vacuum = INCREMENTAL`` so local disk file size stays strictly bounded
      * Conflict-free Google Drive ``master_cache.sqlite.gz`` + ``deltas/*.jsonl.gz`` sync
      * Optional remote HTTP cache/proxy server (``JINA_CACHE_REMOTE_URL``) deployable on Colab / server
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import sqlite3
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request
import zlib

_TRACKING_PARAMS = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "utm_id",
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "spm",
        "ref_src",
        "ref_url",
        "_hsenc",
        "_hsmi",
    }
)

_API_ERROR_RE = re.compile(
    r'"(?:code|status)"\s*:\s*(?:[45]\d{2}|[45]\d{4})\b|'
    r'"name"\s*:\s*"[A-Za-z]*(?:Error|Exception)"|'
    r'"error"\s*:\s*(?!null\b|""\s*[,}])|'
    r"InsufficientBalanceError|account balance not enough",
    flags=re.I,
)

_CHALLENGE_HEAD_RE = re.compile(
    r"security check required|performing security verification|prevent automated abuse|"
    r"checking (?:your |the )?(?:browser|connection)|verify (?:that )?you(?: are|'re) (?:a )?human|"
    r"verif(?:y|ies) you are not a bot|testing whether you are a human visitor|"
    r"complete the security check|enable javascript and cookies to continue|"
    r"please verify you are a human|unusual traffic from your computer network|"
    r"please (?:solve|complete) the captcha|sorry, you have been blocked|"
    r"(?:^|\n)\s*#*\s*(?:access denied|just a moment\.{0,3}|403 forbidden|robot check|captcha verification)\b|"
    r"cloudflare ray id|请完成安全验证|人机验证后继续访问",
    flags=re.I,
)

_FAILURE_PREFIXES = (
    "scrape failed:",
    "(打不开 ",
    "(page unavailable)",
    "(reader temporarily unavailable)",
    "(页面为空或无法读取)",
)

_ARXIV_BARE_RE = re.compile(
    r"^(?:arXiv:|arxiv:)?(?P<id>\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?P<ver>v\d+)?$"
)


def _env_bool(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def canonicalize_url(raw_url: str) -> str:
    """Normalize a URL safely without conflating distinct pages."""
    s = str(raw_url or "").strip().strip("<>").strip('"').strip("'")
    if not s:
        return ""
    if s.lower().startswith("doi:"):
        s = "https://doi.org/" + s[4:].strip()
    elif re.fullmatch(r"10\.\d{4,9}/\S+", s):
        s = "https://doi.org/" + s
    else:
        m_arx = _ARXIV_BARE_RE.match(s)
        if m_arx:
            s = f"https://arxiv.org/pdf/{m_arx.group('id')}"
        elif not s.startswith(("http://", "https://")):
            s = "https://" + s

    try:
        parts = urllib.parse.urlsplit(s)
    except ValueError:
        return s

    scheme = (parts.scheme or "https").lower()
    hostname = (parts.hostname or "").lower().strip(".")
    if not hostname:
        return s
    if hostname == "export.arxiv.org":
        hostname = "arxiv.org"
    if hostname == "dx.doi.org":
        hostname = "doi.org"

    port = parts.port
    if (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        port = None
    netloc = f"{hostname}:{port}" if port else hostname

    path = parts.path or "/"
    if hostname == "arxiv.org" and path.startswith("/pdf/") and path.endswith(".pdf"):
        path = path[:-4]
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")

    if parts.query:
        q_pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        filtered = [
            (k, v)
            for (k, v) in q_pairs
            if k.lower() not in _TRACKING_PARAMS and not k.lower().startswith("utm_")
        ]
        filtered.sort(key=lambda kv: (kv[0], kv[1]))
        query = urllib.parse.urlencode(filtered, doseq=True)
    else:
        query = ""

    # Fragment is intentionally dropped (client-side anchor only).
    return urllib.parse.urlunsplit((scheme, netloc, path, query, ""))


def _dv_legacy_normalise(raw_url: str) -> str:
    """Match blind_tools/jina_read.py normalise() for legacy SHA1 cache hits."""
    u = str(raw_url or "").strip().strip("<>").strip('"')
    if u.startswith("doi:"):
        u = "https://doi.org/" + u[4:]
    elif re.fullmatch(r"10\.\d{4,9}/\S+", u):
        u = "https://doi.org/" + u
    elif not u.startswith(("http://", "https://")):
        u = "https://" + u
    return u


def _seer_stable_key(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def seer_legacy_web_key(raw_url: str) -> str:
    return "seer_web:" + _seer_stable_key("web_raw", (raw_url or "").strip())


def seer_legacy_arxiv_key(arxiv_id: str) -> str:
    return "seer_arxiv:" + _seer_stable_key("arxiv_raw", (arxiv_id or "").strip().lower())


def dv_legacy_sha1_key(raw_url: str) -> str:
    norm = _dv_legacy_normalise(raw_url)
    return "dv_sha1:" + hashlib.sha1(norm.encode("utf-8")).hexdigest()


def primary_reader_key(raw_url: str) -> tuple[str, str]:
    canon = canonicalize_url(raw_url)
    if not canon:
        return "", ""
    h = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    return f"canon:{h}", canon


def candidate_reader_keys(raw_url: str) -> list[str]:
    """Return ordered lookup keys: primary canonical key + legacy alias keys."""
    raw = (raw_url or "").strip()
    if not raw:
        return []
    p_key, canon = primary_reader_key(raw)
    keys: list[str] = []
    for k in (
        p_key,
        seer_legacy_web_key(raw),
        seer_legacy_web_key(canon) if canon else "",
        dv_legacy_sha1_key(raw),
        dv_legacy_sha1_key(canon) if canon else "",
    ):
        if k and k not in keys:
            keys.append(k)
    return keys


def is_valid_jina_content(text: str, *, min_chars: int = 40) -> bool:
    """Strict anti-poisoning validator: reject error JSONs, challenges, and empty stubs."""
    if not isinstance(text, str):
        return False
    s = text.strip()
    if len(s) < max(1, min_chars):
        return False
    low_prefix = s[:80].lower()
    if any(low_prefix.startswith(p) for p in _FAILURE_PREFIXES):
        return False
    if s.startswith(("{", "[")) and len(s) <= 6000:
        if _API_ERROR_RE.search(s):
            return False
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                for field in ("code", "status"):
                    val = parsed.get(field)
                    if isinstance(val, (int, float)) and not (200 <= int(val) < 300):
                        return False
                if parsed.get("error") or parsed.get("data", "") is None:
                    return False
        except Exception:
            pass
    head = " ".join(s[:1800].split())
    if _CHALLENGE_HEAD_RE.search(head):
        return False
    return True


def default_local_cache_dir() -> Path:
    """Resolve fast local SSD / Colab NVMe directory shared across projects."""
    explicit = (os.getenv("JINA_CACHE_DIR") or "").strip()
    if explicit:
        return Path(explicit).expanduser()

    # Keep automated pytest runs isolated from the production shared cache.
    if os.getenv("PYTEST_CURRENT_TEST"):
        survey_cache = (os.getenv("SURVEY_CACHE_DIR") or "").strip()
        if survey_cache:
            return Path(survey_cache).expanduser() / "jina_shared"
        return Path(tempfile.gettempdir()) / f"jina_cache_pytest_{os.getpid()}"

    # Colab high-speed local NVMe scratch (/mnt/local-scratch or /content)
    if Path("/mnt/local-scratch").is_dir():
        return Path("/mnt/local-scratch/seer_jina_cache")
    if Path("/content").is_dir():
        return Path("/content/.cache/seer_jina_cache")

    # Optional shared local workspace cache configured via environment variable
    shared_root = (os.getenv("SEER_SHARED_CACHE_DIR") or "").strip()
    if shared_root:
        return Path(shared_root).expanduser() / "jina_reader"

    return Path.home() / ".cache" / "seer_workspace_jina_reader"


def default_drive_cache_dir() -> Path | None:
    """Resolve Google Drive sync directory (auto-detected when Drive is mounted in Colab)."""
    explicit = (os.getenv("JINA_CACHE_DRIVE_DIR") or "").strip()
    if explicit:
        if explicit.lower() in {"0", "none", "off", "false"}:
            return None
        return Path(explicit).expanduser()
    if os.getenv("PYTEST_CURRENT_TEST"):
        return None
    colab_drive = Path("/content/drive/MyDrive")
    if colab_drive.is_dir():
        return colab_drive / "SEER_Shared_Cache" / "jina_reader"
    return None


class JinaCache:
    """Multi-tier compressed Jina Reader & Search cache."""

    def __init__(
        self,
        local_dir: Path | str | None = None,
        drive_dir: Path | str | None = None,
        remote_url: str | None = None,
        remote_token: str | None = None,
        local_max_mb: int | None = None,
        mem_max_entries: int | None = None,
        zlib_level: int = 6,
    ) -> None:
        self.local_dir = Path(local_dir) if local_dir is not None else default_local_cache_dir()
        if drive_dir is not None:
            self.drive_dir: Path | None = Path(drive_dir) if str(drive_dir).strip() else None
        else:
            self.drive_dir = default_drive_cache_dir()

        self.remote_url = (
            remote_url if remote_url is not None else os.getenv("JINA_CACHE_REMOTE_URL", "")
        ).strip().rstrip("/")
        self.remote_token = (
            remote_token if remote_token is not None else os.getenv("JINA_CACHE_REMOTE_TOKEN", "")
        ).strip()

        default_mb = 512 if Path("/mnt/local-scratch").is_dir() or Path("/content").is_dir() else 128
        self.local_max_mb = (
            local_max_mb if local_max_mb is not None else _env_int("JINA_CACHE_LOCAL_MAX_MB", default_mb)
        )
        raw_ratio = (os.getenv("JINA_CACHE_SEARCH_MAX_RATIO") or "0.25").strip()
        try:
            self.search_max_ratio = min(0.8, max(0.05, float(raw_ratio)))
        except ValueError:
            self.search_max_ratio = 0.25
        self.mem_max_entries = (
            mem_max_entries
            if mem_max_entries is not None
            else _env_int("JINA_CACHE_MEM_ENTRIES", 512)
        )
        self.drive_flush_every = max(1, _env_int("JINA_CACHE_DRIVE_FLUSH_EVERY", 20))
        self.zlib_level = max(1, min(9, int(zlib_level)))

        self.db_path = self.local_dir / "jina_cache.sqlite"
        self._mem_lock = threading.Lock()
        self._mem: OrderedDict[tuple[str, str], Any] = OrderedDict()
        self._tls = threading.local()
        self._init_lock = threading.Lock()
        self._initialized = False

        # Singleflight map: (ns, key) -> (Event, result_holder_dict)
        self._flight_lock = threading.Lock()
        self._flights: dict[tuple[str, str], tuple[threading.Event, dict[str, Any]]] = {}

        # Buffered Drive delta records
        self._delta_lock = threading.Lock()
        self._pending_deltas: list[dict[str, Any]] = []
        self._writes_since_prune = 0

    def enabled(self) -> bool:
        if not _env_bool("JINA_CACHE_ENABLED", True):
            return False
        if not _env_bool("SURVEY_CACHE_ENABLED", True) and os.getenv("JINA_CACHE_ENABLED") is None:
            return False
        return True

    def _conn(self) -> sqlite3.Connection:
        self._ensure_initialized()
        conn: sqlite3.Connection | None = getattr(self._tls, "conn", None)
        conn_path: Path | None = getattr(self._tls, "conn_path", None)
        if conn is not None and conn_path == self.db_path:
            return conn
        self.local_dir.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 8000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA mmap_size = 67108864;")
        self._tls.conn = conn
        self._tls.conn_path = self.db_path
        return conn

    def _ensure_initialized(self) -> None:
        if self._initialized and self.db_path.is_file():
            return
        with self._init_lock:
            if self._initialized and self.db_path.is_file():
                return
            self.local_dir.mkdir(parents=True, exist_ok=True)
            is_new = not self.db_path.is_file()

            # Bootstrap from Drive master snapshot if local DB does not exist yet
            if is_new and self.drive_dir is not None:
                self._bootstrap_master_from_drive()
                is_new = not self.db_path.is_file()

            conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
            try:
                if is_new:
                    conn.execute("PRAGMA auto_vacuum = INCREMENTAL;")
                conn.execute("PRAGMA journal_mode = WAL;")
                conn.execute("PRAGMA synchronous = NORMAL;")
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS blobs (
                        blob_sha256 TEXT PRIMARY KEY,
                        payload_z   BLOB NOT NULL,
                        raw_bytes   INTEGER NOT NULL,
                        comp_bytes  INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS entries (
                        ns            TEXT NOT NULL,
                        cache_key     TEXT NOT NULL,
                        canonical_url TEXT NOT NULL DEFAULT '',
                        blob_sha256   TEXT NOT NULL,
                        meta_json     TEXT NOT NULL DEFAULT '{}',
                        created_at    REAL NOT NULL,
                        last_hit_at   REAL NOT NULL,
                        hit_count     INTEGER NOT NULL DEFAULT 0,
                        synced_drive  INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (ns, cache_key)
                    );
                    CREATE INDEX IF NOT EXISTS idx_entries_lru
                        ON entries(synced_drive, last_hit_at);
                    CREATE INDEX IF NOT EXISTS idx_entries_blob
                        ON entries(blob_sha256);
                    CREATE TABLE IF NOT EXISTS imported_deltas (
                        delta_name  TEXT PRIMARY KEY,
                        imported_at REAL NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS stats_meta (
                        k TEXT PRIMARY KEY,
                        v INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
            finally:
                conn.close()

            self._initialized = True
            if self.drive_dir is not None:
                try:
                    self.pull_drive_deltas()
                except Exception:
                    pass

    def _bootstrap_master_from_drive(self) -> None:
        if self.drive_dir is None or not self.drive_dir.is_dir():
            return
        gz_master = self.drive_dir / "master_cache.sqlite.gz"
        raw_master = self.drive_dir / "master_cache.sqlite"
        try:
            if gz_master.is_file() and gz_master.stat().st_size > 0:
                fd, tmp_name = tempfile.mkstemp(prefix=".boot-", suffix=".sqlite", dir=str(self.local_dir))
                os.close(fd)
                with gzip.open(gz_master, "rb") as src, open(tmp_name, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                os.replace(tmp_name, self.db_path)
            elif raw_master.is_file() and raw_master.stat().st_size > 0:
                fd, tmp_name = tempfile.mkstemp(prefix=".boot-", suffix=".sqlite", dir=str(self.local_dir))
                os.close(fd)
                shutil.copy2(raw_master, tmp_name)
                os.replace(tmp_name, self.db_path)
        except Exception:
            try:
                if "tmp_name" in locals() and os.path.exists(tmp_name):
                    os.unlink(tmp_name)
            except OSError:
                pass

    def _bump_stat(self, key: str, delta: int = 1) -> None:
        try:
            conn = self._conn()
            conn.execute(
                "INSERT INTO stats_meta(k, v) VALUES (?, ?) "
                "ON CONFLICT(k) DO UPDATE SET v = v + excluded.v;",
                (key, int(delta)),
            )
        except Exception:
            pass

    def _mem_get(self, ns: str, keys: list[str]) -> Any | None:
        if self.mem_max_entries <= 0:
            return None
        with self._mem_lock:
            for k in keys:
                mk = (ns, k)
                if mk in self._mem:
                    self._mem.move_to_end(mk)
                    return self._mem[mk]
        return None

    def _mem_put(self, ns: str, keys: list[str], value: Any) -> None:
        if self.mem_max_entries <= 0:
            return
        with self._mem_lock:
            for k in keys:
                if not k:
                    continue
                mk = (ns, k)
                self._mem[mk] = value
                self._mem.move_to_end(mk)
                while len(self._mem) > self.mem_max_entries:
                    self._mem.popitem(last=False)

    def clear_memory(self) -> None:
        with self._mem_lock:
            self._mem.clear()

    def close(self) -> None:
        self.flush_drive_deltas()
        conn: sqlite3.Connection | None = getattr(self._tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            self._tls.conn = None

    # ── Core Compressed KV Operations ────────────────────────────────────

    def _sqlite_get(self, ns: str, keys: list[str]) -> tuple[dict[str, Any] | None, str, str]:
        if not keys:
            return None, "", ""
        conn = self._conn()
        placeholders = ",".join("?" for _ in keys)
        sql = (
            f"SELECT e.cache_key, e.blob_sha256, b.payload_z, b.raw_bytes "
            f"FROM entries e JOIN blobs b ON e.blob_sha256 = b.blob_sha256 "
            f"WHERE e.ns = ? AND e.cache_key IN ({placeholders})"
        )
        rows = conn.execute(sql, [ns, *keys]).fetchall()
        if not rows:
            return None, "", ""
        by_key = {r[0]: r for r in rows}
        chosen = next((by_key[k] for k in keys if k in by_key), rows[0])
        hit_key, blob_sha, payload_z, raw_bytes = chosen
        try:
            raw = zlib.decompress(payload_z)
            record = json.loads(raw.decode("utf-8"))
        except Exception:
            return None, "", ""

        now = time.time()
        try:
            conn.execute(
                "UPDATE entries SET last_hit_at = ?, hit_count = hit_count + 1 "
                "WHERE ns = ? AND cache_key = ?;",
                (now, ns, hit_key),
            )
            # Self-heal alias: if matched via legacy key, bind primary canonical key to same blob
            primary = keys[0]
            if primary and primary != hit_key and primary.startswith("canon:"):
                canon_url = str(record.get("url") or "")
                conn.execute(
                    "INSERT OR IGNORE INTO entries "
                    "(ns, cache_key, canonical_url, blob_sha256, meta_json, created_at, last_hit_at, hit_count, synced_drive) "
                    "VALUES (?, ?, ?, ?, '{}', ?, ?, 1, 0);",
                    (ns, primary, canon_url, blob_sha, now, now),
                )
        except Exception:
            pass
        self._bump_stat("sqlite_hits", 1)
        self._bump_stat("saved_bytes", int(raw_bytes or 0))
        return record, hit_key, blob_sha

    def _sqlite_put(
        self,
        ns: str,
        keys: list[str],
        canonical_url: str,
        record: dict[str, Any],
        *,
        synced_drive: bool = False,
        queue_delta: bool = True,
    ) -> str:
        valid_keys = [k for k in dict.fromkeys(keys) if k]
        if not valid_keys:
            return ""
        raw = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        blob_sha = hashlib.sha256(raw).hexdigest()
        comp = zlib.compress(raw, self.zlib_level)
        now = time.time()
        synced_int = 1 if synced_drive else 0

        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE;")
        try:
            conn.execute(
                "INSERT OR IGNORE INTO blobs(blob_sha256, payload_z, raw_bytes, comp_bytes) "
                "VALUES (?, ?, ?, ?);",
                (blob_sha, sqlite3.Binary(comp), len(raw), len(comp)),
            )
            for k in valid_keys:
                conn.execute(
                    """
                    INSERT INTO entries(ns, cache_key, canonical_url, blob_sha256, meta_json,
                                        created_at, last_hit_at, hit_count, synced_drive)
                    VALUES (?, ?, ?, ?, '{}', ?, ?, 0, ?)
                    ON CONFLICT(ns, cache_key) DO UPDATE SET
                        canonical_url = CASE WHEN excluded.canonical_url != '' THEN excluded.canonical_url ELSE entries.canonical_url END,
                        blob_sha256   = excluded.blob_sha256,
                        last_hit_at   = excluded.last_hit_at,
                        synced_drive  = MAX(entries.synced_drive, excluded.synced_drive);
                    """,
                    (ns, k, canonical_url, blob_sha, now, now, synced_int),
                )
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise

        if queue_delta and self.drive_dir is not None and not synced_drive:
            self._enqueue_drive_delta(
                {
                    "ns": ns,
                    "keys": valid_keys,
                    "canonical_url": canonical_url,
                    "record": record,
                    "ts": now,
                }
            )

        self._writes_since_prune += 1
        if self._writes_since_prune >= 25:
            self._writes_since_prune = 0
            try:
                self.prune_local_lru()
            except Exception:
                pass
        return blob_sha

    # ── Remote HTTP Cache Tier (Colab / Drive Server) ────────────────────

    def _remote_request(self, path: str, payload: dict[str, Any], timeout: float = 8.0) -> dict[str, Any] | None:
        if not self.remote_url:
            return None
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.remote_token:
            headers["Authorization"] = f"Bearer {self.remote_token}"
        req = urllib.request.Request(f"{self.remote_url}{path}", data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                return json.loads(resp.read().decode("utf-8", "replace"))
        except Exception:
            return None

    # ── Public Reader Cache API ──────────────────────────────────────────

    def get_reader(self, url: str, *, extra_keys: tuple[str, ...] = ()) -> dict[str, Any] | None:
        if not self.enabled() or _env_bool("JINA_CACHE_REFRESH", False):
            return None
        keys = candidate_reader_keys(url)
        for ek in extra_keys:
            if ek and ek not in keys:
                keys.append(ek)
        if not keys:
            return None

        # L0: In-process RAM
        mem_hit = self._mem_get("reader", keys)
        if isinstance(mem_hit, dict) and is_valid_jina_content(str(mem_hit.get("content") or "")):
            self._bump_stat("mem_hits", 1)
            return dict(mem_hit)

        # L1: Local compressed SQLite
        try:
            rec, _, _ = self._sqlite_get("reader", keys)
        except Exception:
            rec = None
        if isinstance(rec, dict) and is_valid_jina_content(str(rec.get("content") or "")):
            self._mem_put("reader", keys, rec)
            return dict(rec)

        # L2: Remote Colab/Drive Cache Server
        if self.remote_url:
            remote_resp = self._remote_request("/v1/get", {"ns": "reader", "url": url, "keys": keys})
            if isinstance(remote_resp, dict) and remote_resp.get("hit"):
                r_rec = remote_resp.get("record")
                if isinstance(r_rec, dict) and is_valid_jina_content(str(r_rec.get("content") or "")):
                    self._bump_stat("remote_hits", 1)
                    _, canon = primary_reader_key(url)
                    try:
                        self._sqlite_put("reader", keys, canon, r_rec, synced_drive=True, queue_delta=False)
                    except Exception:
                        pass
                    self._mem_put("reader", keys, r_rec)
                    return dict(r_rec)

        return None

    def get_reader_text(self, url: str, *, extra_keys: tuple[str, ...] = ()) -> str | None:
        rec = self.get_reader(url, extra_keys=extra_keys)
        if rec is None:
            return None
        return str(rec.get("content") or "")

    def put_reader(
        self,
        url: str,
        content: str,
        *,
        title: str = "",
        description: str = "",
        publish_time: str = "unknown",
        final_url: str = "",
        engine: str = "jina",
        extra_keys: tuple[str, ...] = (),
        min_chars: int = 40,
        synced_drive: bool = False,
    ) -> bool:
        if not self.enabled():
            return False
        if not is_valid_jina_content(content, min_chars=min_chars):
            self._bump_stat("poison_rejected", 1)
            return False

        keys = candidate_reader_keys(url)
        for ek in extra_keys:
            if ek and ek not in keys:
                keys.append(ek)
        if not keys:
            return False
        _, canon = primary_reader_key(url)
        record = {
            "url": canon or url,
            "final_url": final_url or canon or url,
            "title": str(title or ""),
            "description": str(description or ""),
            "content": content,
            "publish_time": str(publish_time or "unknown"),
            "engine": str(engine or "jina"),
        }
        self._mem_put("reader", keys, record)
        try:
            self._sqlite_put("reader", keys, canon, record, synced_drive=synced_drive)
        except Exception:
            return False

        if self.remote_url and not synced_drive:
            self._remote_request(
                "/v1/put",
                {"ns": "reader", "url": canon or url, "keys": keys, "record": record},
                timeout=5.0,
            )
        return True

    def fetch_or_cache_reader(
        self,
        url: str,
        fetcher: Callable[[str], dict[str, Any] | str | None],
        *,
        engine: str = "jina",
        min_chars: int = 40,
    ) -> dict[str, Any] | None:
        """Cache-first reader lookup with per-URL Singleflight deduplication."""
        cached = self.get_reader(url)
        if cached is not None:
            return cached

        p_key, canon = primary_reader_key(url)
        flight_id = ("reader", p_key or url)

        is_leader = False
        with self._flight_lock:
            if flight_id in self._flights:
                ev, holder = self._flights[flight_id]
            else:
                ev = threading.Event()
                holder = {"result": None}
                self._flights[flight_id] = (ev, holder)
                is_leader = True

        if not is_leader:
            ev.wait(timeout=180.0)
            res = holder.get("result")
            return dict(res) if isinstance(res, dict) else None

        try:
            # Double-check cache after acquiring singleflight leadership
            cached = self.get_reader(url)
            if cached is not None:
                holder["result"] = cached
                return cached

            # Optional server-side proxy fetch on Colab/Drive remote cache server
            if self.remote_url and _env_bool("JINA_CACHE_REMOTE_PROXY_FETCH", False):
                r_resp = self._remote_request("/v1/read", {"url": canon or url}, timeout=125.0)
                if isinstance(r_resp, dict) and r_resp.get("ok") and isinstance(r_resp.get("record"), dict):
                    r_rec = r_resp["record"]
                    if is_valid_jina_content(str(r_rec.get("content") or ""), min_chars=min_chars):
                        self.put_reader(
                            url,
                            str(r_rec["content"]),
                            title=str(r_rec.get("title") or ""),
                            description=str(r_rec.get("description") or ""),
                            publish_time=str(r_rec.get("publish_time") or "unknown"),
                            final_url=str(r_rec.get("final_url") or ""),
                            engine=str(r_rec.get("engine") or engine),
                            min_chars=min_chars,
                            synced_drive=True,
                        )
                        holder["result"] = r_rec
                        return dict(r_rec)

            self._bump_stat("misses", 1)
            fetched = fetcher(url)
            if fetched is None:
                return None
            if isinstance(fetched, str):
                rec = {
                    "url": canon or url,
                    "final_url": canon or url,
                    "title": "",
                    "description": "",
                    "content": fetched,
                    "publish_time": "unknown",
                    "engine": engine,
                }
            elif isinstance(fetched, dict):
                if fetched.get("error"):
                    return None
                rec = {
                    "url": canon or url,
                    "final_url": str(fetched.get("url") or fetched.get("final_url") or canon or url),
                    "title": str(fetched.get("title") or ""),
                    "description": str(fetched.get("description") or ""),
                    "content": str(fetched.get("content") or ""),
                    "publish_time": str(fetched.get("publish_time") or fetched.get("publishedTime") or "unknown"),
                    "engine": str(fetched.get("engine") or engine),
                }
            else:
                return None

            if not is_valid_jina_content(rec["content"], min_chars=min_chars):
                self._bump_stat("poison_rejected", 1)
                return None

            self.put_reader(
                url,
                rec["content"],
                title=rec["title"],
                description=rec["description"],
                publish_time=rec["publish_time"],
                final_url=rec["final_url"],
                engine=rec["engine"],
                min_chars=min_chars,
            )
            holder["result"] = rec
            return dict(rec)
        finally:
            with self._flight_lock:
                self._flights.pop(flight_id, None)
            ev.set()

    # ── Public Jina Search Cache API (s.jinaai.cn) ───────────────────────

    @staticmethod
    def _search_key(query: str, top_k: int) -> str:
        norm_q = " ".join(str(query or "").strip().lower().split())
        raw = json.dumps(["jina_search_v1", norm_q, int(top_k)], ensure_ascii=False)
        return "jsearch:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get_search(self, query: str, top_k: int) -> list[dict[str, Any]] | None:
        if not self.enabled() or not _env_bool("JINA_SEARCH_CACHE_ENABLED", True):
            return None
        if _env_bool("JINA_CACHE_REFRESH", False):
            return None
        skey = self._search_key(query, top_k)
        mem_hit = self._mem_get("search", [skey])
        if isinstance(mem_hit, list) and mem_hit:
            self._bump_stat("mem_hits", 1)
            return list(mem_hit)
        try:
            rec, _, _ = self._sqlite_get("search", [skey])
        except Exception:
            rec = None
        if isinstance(rec, dict) and isinstance(rec.get("results"), list) and rec["results"]:
            results = rec["results"]
            self._mem_put("search", [skey], results)
            return list(results)
        if self.remote_url:
            remote_resp = self._remote_request("/v1/get", {"ns": "search", "url": query, "keys": [skey]})
            if isinstance(remote_resp, dict) and remote_resp.get("hit"):
                r_rec = remote_resp.get("record")
                if isinstance(r_rec, dict) and isinstance(r_rec.get("results"), list) and r_rec["results"]:
                    self._bump_stat("remote_hits", 1)
                    try:
                        self._sqlite_put("search", [skey], query, r_rec, synced_drive=True, queue_delta=False)
                    except Exception:
                        pass
                    self._mem_put("search", [skey], r_rec["results"])
                    return list(r_rec["results"])
        return None

    def put_search(self, query: str, top_k: int, results: list[dict[str, Any]]) -> bool:
        if not self.enabled() or not _env_bool("JINA_SEARCH_CACHE_ENABLED", True):
            return False
        if not isinstance(results, list) or not results:
            return False
        skey = self._search_key(query, top_k)
        rec = {"query": query, "top_k": int(top_k), "results": results}
        self._mem_put("search", [skey], results)
        try:
            self._sqlite_put("search", [skey], query, rec)
        except Exception:
            return False
        if self.remote_url:
            self._remote_request("/v1/put", {"ns": "search", "url": query, "keys": [skey], "record": rec}, timeout=5.0)
        return True

    # ── Legacy Hash Import API (preserves 100% of existing cached pages) ──

    def put_raw_hash_entry(
        self,
        legacy_key: str,
        content: str,
        *,
        ns: str = "reader",
        canonical_url: str = "",
        engine: str = "legacy",
        synced_drive: bool = False,
    ) -> bool:
        if not legacy_key or not is_valid_jina_content(content, min_chars=40):
            return False
        keys = [legacy_key]
        if canonical_url:
            for k in candidate_reader_keys(canonical_url):
                if k not in keys:
                    keys.append(k)
        record = {
            "url": canonical_url,
            "final_url": canonical_url,
            "title": "",
            "description": "",
            "content": content,
            "publish_time": "unknown",
            "engine": engine,
        }
        self._sqlite_put(ns, keys, canonical_url, record, synced_drive=synced_drive, queue_delta=False)
        return True

    # ── Local Disk Budget LRU Eviction ("节约本地存储") ───────────────────

    def _evict_namespace_blobs(
        self,
        conn: sqlite3.Connection,
        ns_filter: str | None,
        need_to_free: int,
        *,
        exclude_ns: str | None = None,
    ) -> tuple[int, int, int]:
        if need_to_free <= 0:
            return 0, 0, 0
        where_clauses = []
        params: list[Any] = []
        if ns_filter is not None:
            where_clauses.append("e.ns = ?")
            params.append(ns_filter)
        if exclude_ns is not None:
            where_clauses.append("e.ns != ?")
            params.append(exclude_ns)
        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        rows = conn.execute(
            f"""
            SELECT e.blob_sha256, MAX(e.last_hit_at) AS last_hit, MIN(e.synced_drive) AS all_synced, b.comp_bytes
            FROM entries e JOIN blobs b ON e.blob_sha256 = b.blob_sha256
            {where_sql}
            GROUP BY e.blob_sha256
            ORDER BY all_synced DESC, last_hit ASC;
            """,
            params,
        ).fetchall()

        blobs_to_drop: list[str] = []
        freed = 0
        for blob_sha, _, _, comp_bytes in rows:
            blobs_to_drop.append(blob_sha)
            freed += int(comp_bytes or 0)
            if freed >= need_to_free:
                break
        if not blobs_to_drop:
            return 0, 0, 0

        evicted_entries = 0
        evicted_blobs = 0
        conn.execute("BEGIN IMMEDIATE;")
        try:
            for chunk_start in range(0, len(blobs_to_drop), 200):
                batch = blobs_to_drop[chunk_start : chunk_start + 200]
                ph = ",".join("?" for _ in batch)
                if ns_filter is not None:
                    cur1 = conn.execute(
                        f"DELETE FROM entries WHERE ns = ? AND blob_sha256 IN ({ph});",
                        [ns_filter, *batch],
                    )
                elif exclude_ns is not None:
                    cur1 = conn.execute(
                        f"DELETE FROM entries WHERE ns != ? AND blob_sha256 IN ({ph});",
                        [exclude_ns, *batch],
                    )
                else:
                    cur1 = conn.execute(f"DELETE FROM entries WHERE blob_sha256 IN ({ph});", batch)
                cur2 = conn.execute(
                    f"DELETE FROM blobs WHERE blob_sha256 IN ({ph}) "
                    f"AND NOT EXISTS (SELECT 1 FROM entries e WHERE e.blob_sha256 = blobs.blob_sha256);",
                    batch,
                )
                evicted_entries += max(0, cur1.rowcount)
                evicted_blobs += max(0, cur2.rowcount)
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        return evicted_entries, evicted_blobs, freed

    def prune_local_lru(self, max_mb: float | None = None, *, full_vacuum: bool = False) -> dict[str, int]:
        """Enforce isolated search/reader LRU quotas so heavy search payloads never evict reader pages."""
        limit_mb = float(self.local_max_mb if max_mb is None else max_mb)
        if limit_mb <= 0:
            return {"evicted_entries": 0, "evicted_blobs": 0, "freed_bytes": 0}

        if self.drive_dir is not None:
            self.flush_drive_deltas()

        limit_bytes = int(limit_mb * 1024 * 1024)
        search_limit_bytes = int(limit_bytes * self.search_max_ratio)
        conn = self._conn()

        evicted_entries = 0
        evicted_blobs = 0
        freed_bytes = 0

        # 1. Enforce strict sub-cap on `search` namespace first (default max 25% of total budget)
        search_comp = int(
            conn.execute(
                "SELECT COALESCE(SUM(b.comp_bytes), 0) FROM blobs b "
                "WHERE EXISTS (SELECT 1 FROM entries e WHERE e.blob_sha256 = b.blob_sha256 AND e.ns = 'search');"
            ).fetchone()[0]
            or 0
        )
        if search_comp > search_limit_bytes:
            search_target = int(search_limit_bytes * 0.85)
            ee, eb, fb = self._evict_namespace_blobs(
                conn, "search", max(0, search_comp - search_target)
            )
            evicted_entries += ee
            evicted_blobs += eb
            freed_bytes += fb

        # 2. Enforce overall cap on remaining (reader) namespaces only if total still exceeds limit_bytes
        total_comp = int(conn.execute("SELECT COALESCE(SUM(comp_bytes), 0) FROM blobs;").fetchone()[0] or 0)
        if total_comp > limit_bytes:
            target_total = int(limit_bytes * 0.90)
            ee2, eb2, fb2 = self._evict_namespace_blobs(
                conn, None, max(0, total_comp - target_total), exclude_ns="search"
            )
            evicted_entries += ee2
            evicted_blobs += eb2
            freed_bytes += fb2

        if evicted_blobs > 0 or full_vacuum:
            try:
                conn.execute("PRAGMA incremental_vacuum;")
                # TRUNCATE shrinks -wal to 0 bytes whenever no other live process holds a WAL lock
                busy, _, _ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
                if full_vacuum and int(busy or 0) == 0:
                    conn.execute("VACUUM;")
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
            except Exception:
                pass
        return {
            "evicted_entries": evicted_entries,
            "evicted_blobs": evicted_blobs,
            "freed_bytes": freed_bytes,
        }

    # ── Google Drive Batched Delta Sync ("放在 colab/drive 服务器上") ──────

    def _enqueue_drive_delta(self, item: dict[str, Any]) -> None:
        should_flush = False
        with self._delta_lock:
            self._pending_deltas.append(item)
            if len(self._pending_deltas) >= self.drive_flush_every:
                should_flush = True
        if should_flush:
            self.flush_drive_deltas()

    def flush_drive_deltas(self) -> Path | None:
        """Write buffered cache misses as a single compressed delta file to Google Drive."""
        if self.drive_dir is None:
            return None
        with self._delta_lock:
            if not self._pending_deltas:
                return None
            batch = self._pending_deltas[:]
            self._pending_deltas.clear()

        try:
            deltas_dir = self.drive_dir / "deltas"
            deltas_dir.mkdir(parents=True, exist_ok=True)
            host = re.sub(r"[^A-Za-z0-9_-]", "", socket.gethostname())[:16] or "node"
            ts = time.strftime("%Y%m%d_%H%M%S")
            fname = f"delta_{ts}_{host}_{os.getpid()}_{int(time.time() * 1000) % 10000:04d}.jsonl.gz"
            target = deltas_dir / fname
            tmp = deltas_dir / f".tmp_{fname}"

            with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as gz:
                for row in batch:
                    gz.write(json.dumps(row, ensure_ascii=False) + "\n")
            os.replace(tmp, target)

            conn = self._conn()
            conn.execute(
                "INSERT OR IGNORE INTO imported_deltas(delta_name, imported_at) VALUES (?, ?);",
                (fname, time.time()),
            )
            for row in batch:
                ns = str(row.get("ns") or "reader")
                for k in row.get("keys") or []:
                    conn.execute(
                        "UPDATE entries SET synced_drive = 1 WHERE ns = ? AND cache_key = ?;",
                        (ns, k),
                    )
            return target
        except Exception:
            # Re-queue on transient Drive error so entries are not lost
            with self._delta_lock:
                self._pending_deltas[0:0] = batch
            return None

    def pull_drive_deltas(self) -> int:
        """Import any new compressed delta files written by other Colab/local nodes."""
        if self.drive_dir is None:
            return 0
        deltas_dir = self.drive_dir / "deltas"
        if not deltas_dir.is_dir():
            return 0

        conn = self._conn()
        already = {r[0] for r in conn.execute("SELECT delta_name FROM imported_deltas;").fetchall()}
        imported_records = 0
        for p in sorted(deltas_dir.glob("delta_*.jsonl.gz")):
            if p.name in already:
                continue
            try:
                with gzip.open(p, "rt", encoding="utf-8") as gz:
                    for line in gz:
                        s = line.strip()
                        if not s:
                            continue
                        item = json.loads(s)
                        ns = str(item.get("ns") or "reader")
                        keys = list(item.get("keys") or [])
                        canon = str(item.get("canonical_url") or "")
                        record = item.get("record")
                        if isinstance(record, dict) and keys:
                            self._sqlite_put(
                                ns, keys, canon, record, synced_drive=True, queue_delta=False
                            )
                            imported_records += 1
                conn.execute(
                    "INSERT OR IGNORE INTO imported_deltas(delta_name, imported_at) VALUES (?, ?);",
                    (p.name, time.time()),
                )
            except Exception:
                continue
        return imported_records

    def export_master_to_drive(self, target_dir: Path | None = None) -> Path:
        """Export a VACUUMed, gzipped master SQLite snapshot to Google Drive / server."""
        dest_dir = Path(target_dir) if target_dir is not None else self.drive_dir
        if dest_dir is None:
            raise ValueError("No drive_dir configured for export_master_to_drive")
        self.flush_drive_deltas()
        self.pull_drive_deltas()
        dest_dir.mkdir(parents=True, exist_ok=True)

        conn = self._conn()
        conn.execute("UPDATE entries SET synced_drive = 1;")
        conn.execute("PRAGMA wal_checkpoint(FULL);")

        fd, snap_tmp = tempfile.mkstemp(prefix=".snap-", suffix=".sqlite", dir=str(self.local_dir))
        os.close(fd)
        os.unlink(snap_tmp)
        try:
            escaped = snap_tmp.replace("'", "''")
            conn.execute(f"VACUUM INTO '{escaped}';")
            out_gz = dest_dir / "master_cache.sqlite.gz"
            tmp_gz = dest_dir / ".tmp_master_cache.sqlite.gz"
            with open(snap_tmp, "rb") as src, gzip.open(tmp_gz, "wb", compresslevel=6) as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            os.replace(tmp_gz, out_gz)
            manifest = self.stats()
            manifest["exported_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            manifest["master_gz_bytes"] = out_gz.stat().st_size
            (dest_dir / "manifest.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return out_gz
        finally:
            if os.path.exists(snap_tmp):
                try:
                    os.unlink(snap_tmp)
                except OSError:
                    pass

    def stats(self) -> dict[str, Any]:
        conn = self._conn()
        blob_cnt, raw_sum, comp_sum = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(raw_bytes), 0), COALESCE(SUM(comp_bytes), 0) FROM blobs;"
        ).fetchone()
        entry_rows = conn.execute(
            "SELECT ns, COUNT(*), COALESCE(SUM(hit_count), 0) FROM entries GROUP BY ns;"
        ).fetchall()
        counters = {k: int(v) for k, v in conn.execute("SELECT k, v FROM stats_meta;").fetchall()}
        db_disk_bytes = sum(
            p.stat().st_size
            for p in (
                self.db_path,
                Path(str(self.db_path) + "-wal"),
                Path(str(self.db_path) + "-shm"),
            )
            if p.is_file()
        )
        raw_sum = int(raw_sum or 0)
        comp_sum = int(comp_sum or 0)
        ns_bytes = {
            ns: {"raw_mb": round(int(rb or 0) / 1048576, 2), "comp_mb": round(int(cb or 0) / 1048576, 2)}
            for ns, rb, cb in conn.execute(
                """
                SELECT sub.ns, SUM(b.raw_bytes), SUM(b.comp_bytes)
                FROM (SELECT DISTINCT ns, blob_sha256 FROM entries) sub
                JOIN blobs b ON sub.blob_sha256 = b.blob_sha256
                GROUP BY sub.ns;
                """
            ).fetchall()
        }
        return {
            "db_path": str(self.db_path),
            "drive_dir": str(self.drive_dir) if self.drive_dir else None,
            "remote_url": self.remote_url or None,
            "local_max_mb": self.local_max_mb,
            "search_max_mb": round(self.local_max_mb * self.search_max_ratio, 2),
            "unique_blobs": int(blob_cnt or 0),
            "raw_payload_mb": round(raw_sum / 1048576, 2),
            "compressed_blob_mb": round(comp_sum / 1048576, 2),
            "sqlite_disk_mb": round(db_disk_bytes / 1048576, 2),
            "compression_ratio": round(comp_sum / raw_sum, 4) if raw_sum > 0 else 1.0,
            "namespaces": {
                ns: {
                    "entries": int(cnt),
                    "hits": int(hits),
                    **ns_bytes.get(ns, {"raw_mb": 0.0, "comp_mb": 0.0}),
                }
                for ns, cnt, hits in entry_rows
            },
            "counters": counters,
        }


_DEFAULT_LOCK = threading.Lock()
_DEFAULT_CACHE: JinaCache | None = None


def get_jina_cache() -> JinaCache:
    """Return the process-wide shared JinaCache singleton (rebuilds if env path changed)."""
    global _DEFAULT_CACHE
    target_local = default_local_cache_dir()
    with _DEFAULT_LOCK:
        if _DEFAULT_CACHE is None or _DEFAULT_CACHE.local_dir != target_local:
            if _DEFAULT_CACHE is not None:
                try:
                    _DEFAULT_CACHE.flush_drive_deltas()
                except Exception:
                    pass
            _DEFAULT_CACHE = JinaCache(local_dir=target_local)
        return _DEFAULT_CACHE


def _atexit_flush() -> None:
    if _DEFAULT_CACHE is not None:
        try:
            _DEFAULT_CACHE.flush_drive_deltas()
        except Exception:
            pass


atexit.register(_atexit_flush)
