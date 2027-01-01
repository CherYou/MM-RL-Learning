"""Small content-addressed disk cache shared by SEER stages.

Used to avoid paying twice for work whose inputs did not change:

- ``browse_raw``      raw paper / webpage text keyed by target (query-free)
- ``browse_summary``  optional query-focused visit summaries keyed by (target, query, model)
- ``citation_judge``  per-claim-group citation judgments keyed by
                      (model, prompt version, sentence, cited sources)

The cache is best-effort: any I/O error degrades to a miss, never to a crash.
Writes are atomic (tmp file + ``os.replace``) so concurrent runs that share the
same cache directory cannot observe half-written entries.

Environment:
    SURVEY_CACHE_ENABLED   default 1; set 0 to disable every namespace.
    SURVEY_CACHE_DIR       default ``<repo>/outputs/.seer_cache``.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_MEMORY: dict[tuple[str, str], Any] = {}
_MEMORY_MAX_ENTRIES = 4096


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def cache_enabled(namespace: str = "") -> bool:
    if not _flag("SURVEY_CACHE_ENABLED", True):
        return False
    if namespace:
        env_name = "SURVEY_CACHE_" + namespace.upper() + "_ENABLED"
        return _flag(env_name, True)
    return True


def cache_root() -> Path:
    configured = (os.getenv("SURVEY_CACHE_DIR") or "").strip()
    if configured:
        return Path(configured).expanduser()
    return Path(__file__).resolve().parents[2] / "outputs" / ".seer_cache"


def stable_key(*parts: Any) -> str:
    """Return a sha256 hex key for JSON-serialisable parts (order-sensitive)."""
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _path(namespace: str, key: str) -> Path:
    return cache_root() / namespace / key[:2] / f"{key}.json"


def cache_get(namespace: str, key: str) -> Any | None:
    if not cache_enabled(namespace):
        return None
    with _LOCK:
        if (namespace, key) in _MEMORY:
            return _MEMORY[(namespace, key)]
    path = _path(namespace, key)
    try:
        if not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or "value" not in payload:
        return None
    value = payload["value"]
    _remember(namespace, key, value)
    return value


def cache_set(namespace: str, key: str, value: Any) -> None:
    if not cache_enabled(namespace):
        return
    _remember(namespace, key, value)
    path = _path(namespace, key)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp-", suffix=".json", dir=str(path.parent)
        )
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump({"value": value}, handle, ensure_ascii=False)
        os.replace(tmp_name, path)
    except (OSError, TypeError, ValueError):
        try:
            if "tmp_name" in locals() and os.path.exists(tmp_name):
                os.unlink(tmp_name)
        except OSError:
            pass


def _remember(namespace: str, key: str, value: Any) -> None:
    with _LOCK:
        if len(_MEMORY) >= _MEMORY_MAX_ENTRIES:
            _MEMORY.pop(next(iter(_MEMORY)))
        _MEMORY[(namespace, key)] = value


def clear_memory_cache() -> None:
    """Testing helper: drop the in-process layer (disk entries remain)."""
    with _LOCK:
        _MEMORY.clear()
