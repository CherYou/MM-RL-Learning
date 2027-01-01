"""Hybrid retriever for the in-memory Paper database.

- BM25 via rank_bm25 (lightweight, no pyserini dependency).
- Optional dense retrieval via DashScope TextEmbedding.

If no embedding API key is configured, falls back to BM25-only.
Simplified hybrid BM25 + dense retriever over an in-memory Paper list.
"""

from __future__ import annotations

import math
import re
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import uuid
from dataclasses import dataclass
from typing import Any, Optional

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None  # type: ignore

try:
    import dashscope
    from dashscope import TextEmbedding
except ImportError:  # pragma: no cover
    dashscope = None  # type: ignore
    TextEmbedding = None  # type: ignore

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None  # type: ignore


_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.UNICODE)
_CJK_RUN_RE = re.compile(r"^[\u4e00-\u9fff]+$")
_EMBEDDING_REQUESTS = threading.BoundedSemaphore(4)


class _EmbeddingResponseError(RuntimeError):
    """Provider diagnostics that contain neither input text nor credentials."""


def _tokenize(text: str) -> list[str]:
    """Tokenize mixed Latin/alphanumeric and CJK text for BM25.

    Standard ``\\w+`` treats an entire unspaced Chinese clause as one token,
    destroying BM25 recall on Chinese queries. Split CJK runs into overlapping
    character bigrams plus unigrams so both phrase and term matches work.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if _CJK_RUN_RE.match(raw):
            n = len(raw)
            if n == 1:
                tokens.append(raw)
            else:
                for i in range(n - 1):
                    tokens.append(raw[i : i + 2])
                if n <= 12:
                    tokens.extend(raw)
        else:
            tokens.append(raw)
    return tokens


@dataclass
class Hit:
    paper_id: str
    score: float
    rank: int
    source: str  # "bm25" | "dense"


class BM25Retriever:
    """Rebuild-on-demand BM25 index over a list of documents.

    Uses ``rank_bm25.BM25Okapi`` when available; otherwise falls back to a
    tiny TF-style keyword scorer so the pipeline degrades gracefully on
    environments without ``rank_bm25`` installed. Install via
    ``pip install rank_bm25`` for proper ranking.
    """

    def __init__(self) -> None:
        self._ids: list[str] = []
        self._tokens: list[list[str]] = []
        self._index: Any = None
        self._dirty: bool = True
        self._fallback: bool = BM25Okapi is None
        if self._fallback:
            print(
                "[BM25Retriever] rank_bm25 not installed — using keyword-TF fallback. "
                "Install rank_bm25 for proper BM25 ranking."
            )

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, paper_id: str, text: str) -> None:
        self._ids.append(paper_id)
        self._tokens.append(_tokenize(text))
        self._dirty = True

    def replace(self, ids: list[str], texts: list[str]) -> None:
        """Replace the entire corpus (used after a load_jsonl)."""
        self._ids = list(ids)
        self._tokens = [_tokenize(t) for t in texts]
        self._dirty = True

    def remove(self, ids_to_remove: set[str]) -> int:
        """Drop entries by paper_id. Lazily rebuilds on next search.

        Returns the number actually removed. No-op for unknown ids.
        """
        if not ids_to_remove:
            return 0
        keep_idx = [i for i, pid in enumerate(self._ids) if pid not in ids_to_remove]
        removed = len(self._ids) - len(keep_idx)
        if removed == 0:
            return 0
        self._ids = [self._ids[i] for i in keep_idx]
        self._tokens = [self._tokens[i] for i in keep_idx]
        self._dirty = True
        return removed

    def _build(self) -> None:
        if not self._tokens or self._fallback:
            self._index = None
        else:
            self._index = BM25Okapi(self._tokens)
        self._dirty = False

    def _fallback_scores(self, query_tokens: list[str]) -> list[float]:
        """Simple TF * IDF-lite score: per-doc sum of (tf_in_doc * log(N/df))."""
        N = len(self._tokens)
        if not self._tokens or not query_tokens:
            return [0.0] * N
        scores = [0.0] * N
        for tok in set(query_tokens):
            df = sum(1 for doc in self._tokens if tok in doc)
            if df == 0:
                continue
            idf = math.log(1.0 + (N - df + 0.5) / (df + 0.5))
            for i, doc in enumerate(self._tokens):
                tf = doc.count(tok)
                if tf:
                    scores[i] += tf * idf
        return scores

    def search(self, query: str, top_k: int) -> list[Hit]:
        if self._dirty:
            self._build()
        tq = _tokenize(query)
        if not tq or not self._tokens:
            return []
        if self._index is not None:
            scores = [float(x) for x in self._index.get_scores(tq)]
        else:
            scores = self._fallback_scores(tq)
        order = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[
            : max(1, top_k)
        ]
        hits: list[Hit] = []
        for rank, idx in enumerate(order):
            sc = float(scores[idx])
            if sc <= 0:
                continue
            hits.append(Hit(paper_id=self._ids[idx], score=sc, rank=rank, source="bm25"))
        return hits


class DenseRetriever:
    """Dense retriever backed by OpenAI-compatible /v1/embeddings or DashScope TextEmbedding."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-v4",
        batch_size: int = 10,
        dimension: int = 1024,
        base_url: str = "",
    ) -> None:
        if np is None:
            raise RuntimeError("`numpy` is required for DenseRetriever.")
        self.api_key = (api_key or "").strip()
        if not self.api_key:
            raise RuntimeError("Embedding API key is required for DenseRetriever.")
        self.base_url = (base_url or "").strip().rstrip("/")
        if self.base_url:
            if requests is None:
                raise RuntimeError("`requests` is required for OpenAI-compatible DenseRetriever.")
            self.provider_name = "OpenAI-compatible"
            self.model = (model or "text-embedding-3-small").strip() or "text-embedding-3-small"
            self.batch_size = max(1, min(int(batch_size or 24), 32))
        else:
            if dashscope is None or TextEmbedding is None:
                raise RuntimeError("`dashscope` is required for DashScope DenseRetriever.")
            dashscope.api_key = self.api_key
            self.provider_name = "Aliyun DashScope"
            self.model = (model or "text-embedding-v4").strip() or "text-embedding-v4"
            self.batch_size = max(1, min(int(batch_size or 10), 10))
        self.dimension = max(1, int(dimension or 1024))
        self._ids: list[str] = []
        self._embs: Optional[np.ndarray] = None  # shape (N, D), L2-normalised
        self._disabled: bool = False

    def __len__(self) -> int:
        return len(self._ids)

    @staticmethod
    def _l2norm(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return x / norms

    @staticmethod
    def _extract_embeddings(resp: Any) -> Optional[np.ndarray]:
        output = getattr(resp, "output", None)
        if output is None:
            return None
        embeddings = None
        if isinstance(output, dict):
            embeddings = output.get("embeddings")
        else:
            embeddings = getattr(output, "embeddings", None)
        if not isinstance(embeddings, list) or not embeddings:
            return None
        rows: list[list[float]] = []
        for item in embeddings:
            if not isinstance(item, dict):
                continue
            emb = item.get("embedding")
            if isinstance(emb, list) and emb:
                rows.append([float(x) for x in emb])
        if not rows:
            return None
        arr = np.array(rows, dtype=np.float32)
        if arr.ndim != 2:
            return None
        return arr

    @staticmethod
    def _utf8_chunks(text: str, max_bytes: int = 8192) -> list[str]:
        """Keep every source character while fitting a conservative API input."""
        raw = text.encode("utf-8")
        chunks = []
        start = 0
        while start < len(raw):
            end = min(start + max_bytes, len(raw))
            while end < len(raw) and raw[end] & 0xC0 == 0x80:
                end -= 1
            if end <= start:
                raise ValueError("Embedding chunk limit is smaller than one character")
            chunks.append(raw[start:end].decode("utf-8"))
            start = end
        return chunks

    def _request_openai_embeddings(self, batch: list[str], encode_type: str) -> np.ndarray:
        url = (
            self.base_url
            if self.base_url.endswith("/embeddings")
            else f"{self.base_url}/embeddings"
        )
        sanitized = [text if (text and text.strip()) else " " for text in batch]
        body: dict[str, Any] = {"model": self.model, "input": sanitized}
        if os.getenv("SURVEY_EMBEDDING_SEND_DIMENSIONS", "0").strip().lower() in (
            "1",
            "true",
            "yes",
        ):
            body["dimensions"] = self.dimension
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Connection": "close",
        }
        timeout = max(15, int(os.getenv("SURVEY_EMBEDDING_TIMEOUT", "60") or "60"))
        last_err = "unknown"
        data_items: list[dict[str, Any]] | None = None
        for attempt in range(4):
            try:
                with _EMBEDDING_REQUESTS:
                    with requests.Session() as sess:
                        resp = sess.post(url, headers=headers, json=body, timeout=timeout)
            except Exception as exc:
                last_err = type(exc).__name__
                if attempt == 3:
                    raise _EmbeddingResponseError(
                        f"OpenAI-compatible embedding transport error={last_err}"
                    ) from None
                time.sleep(2 ** attempt)
                continue

            status = int(resp.status_code)
            if status == 200:
                try:
                    payload = resp.json()
                    raw_data = payload.get("data") if isinstance(payload, dict) else None
                except Exception:
                    raw_data = None
                if isinstance(raw_data, list) and len(raw_data) == len(batch):
                    data_items = raw_data
                    break
                last_err = "malformed_json_payload"
                if attempt == 3:
                    raise _EmbeddingResponseError(
                        f"Invalid OpenAI-compatible embedding payload ({encode_type})"
                    )
                time.sleep(2 ** attempt)
                continue

            message = ""
            code = "unknown"
            try:
                err_obj = resp.json()
                err = err_obj.get("error") if isinstance(err_obj, dict) else None
                if isinstance(err, dict):
                    message = str(err.get("message") or "").lower()
                    code = re.sub(r"[^a-zA-Z0-9_.-]", "", str(err.get("code") or err.get("type") or "unknown"))[:80]
                else:
                    message = str(resp.text or "")[:300].lower()
            except Exception:
                message = str(resp.text or "")[:300].lower()

            if status == 400 and any(
                tok in message
                for tok in (
                    "maximum context length",
                    "too long",
                    "token",
                    "range of input length",
                    "input length",
                )
            ):
                if len(batch) > 1:
                    middle = len(batch) // 2
                    return np.vstack(
                        [
                            self._request_openai_embeddings(batch[:middle], encode_type),
                            self._request_openai_embeddings(batch[middle:], encode_type),
                        ]
                    )
                chunks = self._utf8_chunks(batch[0], max_bytes=8192)
                if len(chunks) > 1:
                    parts = np.vstack(
                        [
                            self._request_openai_embeddings(
                                chunks[i : i + self.batch_size], encode_type
                            )
                            for i in range(0, len(chunks), self.batch_size)
                        ]
                    )
                    weights = [len(chunk.encode("utf-8")) for chunk in chunks]
                    pooled = np.average(parts, axis=0, weights=weights).astype(np.float32)[None, :]
                    if not np.isfinite(pooled).all() or np.linalg.norm(pooled) <= 0:
                        raise _EmbeddingResponseError("Invalid mean-pooled OpenAI embedding")
                    return pooled

            if status in {401, 402, 403} or (
                status in {400, 429}
                and any(
                    tok in (code.lower() + " " + message)
                    for tok in (
                        "arrearage",
                        "invalid_api_key",
                        "invalid api key",
                        "insufficient_quota",
                        "insufficient_user_quota",
                        "insufficient_balance",
                        "accessdenied",
                    )
                )
            ):
                self._disabled = True
                raise _EmbeddingResponseError(
                    f"OpenAI-compatible permanent error status={status} code={code}"
                )

            last_err = f"status={status} code={code}"
            if status not in {408, 429, 500, 502, 503, 504} or attempt == 3:
                raise _EmbeddingResponseError(f"OpenAI-compatible {last_err}")
            time.sleep(2 ** attempt)

        if data_items is None:
            raise _EmbeddingResponseError(f"OpenAI-compatible failed: {last_err}")

        ordered = sorted(
            (item for item in data_items if isinstance(item, dict)),
            key=lambda item: int(item.get("index", 0)),
        )
        rows = [
            [float(x) for x in item.get("embedding", [])]
            for item in ordered
            if isinstance(item.get("embedding"), list) and item.get("embedding")
        ]
        if len(rows) != len(batch):
            raise _EmbeddingResponseError(
                f"OpenAI-compatible returned {len(rows)}/{len(batch)} vectors"
            )
        embs = np.array(rows, dtype=np.float32)
        if embs.ndim != 2 or embs.shape[0] != len(batch) or not np.isfinite(embs).all() or np.any(np.linalg.norm(embs, axis=1) <= 0):
            raise _EmbeddingResponseError(
                f"Invalid OpenAI-compatible {encode_type} shape={embs.shape}"
            )
        if embs.shape[1] != self.dimension:
            # Auto-align dimension if provider returned the model's native width before corpus vectors exist.
            if self._embs is None:
                self.dimension = int(embs.shape[1])
            else:
                raise _EmbeddingResponseError(
                    f"OpenAI-compatible {encode_type} dim={embs.shape[1]} != expected {self.dimension}"
                )
        return embs

    def _request_embeddings(self, batch: list[str], encode_type: str) -> np.ndarray:
        if self.base_url:
            return self._request_openai_embeddings(batch, encode_type)
        payload = batch[0] if encode_type == "query" and len(batch) == 1 else batch
        for attempt in range(4):
            with _EMBEDDING_REQUESTS:
                resp = TextEmbedding.call(model=self.model, input=payload, dimension=self.dimension, api_key=self.api_key)
            status = int(getattr(resp, "status_code", 200))
            if status == 200:
                break
            code = re.sub(r"[^a-zA-Z0-9_.-]", "", str(getattr(resp, "code", "unknown")))[:80]
            message = str(getattr(resp, "message", "")).lower()
            if status == 400 and code == "InvalidParameter" and "range of input length" in message:
                if len(batch) > 1:
                    middle = len(batch) // 2
                    return np.vstack([self._request_embeddings(batch[:middle], encode_type),
                                      self._request_embeddings(batch[middle:], encode_type)])
                chunks = self._utf8_chunks(batch[0])
                if len(chunks) > 1:
                    parts = np.vstack([self._request_embeddings(chunks[i:i + self.batch_size], encode_type)
                                       for i in range(0, len(chunks), self.batch_size)])
                    weights = [len(chunk.encode("utf-8")) for chunk in chunks]
                    pooled = np.average(parts, axis=0, weights=weights).astype(np.float32)[None, :]
                    if not np.isfinite(pooled).all() or np.linalg.norm(pooled) <= 0:
                        raise _EmbeddingResponseError("Invalid mean-pooled DashScope embedding")
                    cache = os.getenv("SURVEY_EMBEDDING_CACHE_DIR", "").strip()
                    if cache:
                        directory = Path(cache)
                        directory.mkdir(parents=True, exist_ok=True)
                        event = {"input_sha256": hashlib.sha256(batch[0].encode()).hexdigest(), "model": self.model,
                                 "dimension": self.dimension, "encode_type": encode_type, "utf8_bytes": sum(weights),
                                 "chunks": len(chunks), "policy": "provider_length_error_utf8_8192_weighted_mean"}
                        descriptor = os.open(directory / "length_fallback_events.jsonl", os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
                        with os.fdopen(descriptor, "a") as stream:
                            stream.write(json.dumps(event) + "\n")
                    return pooled
            if status in {401, 403} or (status == 400 and code in {"Arrearage", "InvalidApiKey", "AccessDenied"}):
                self._disabled = True
                raise _EmbeddingResponseError(f"DashScope permanent error status={status} code={code}")
            if status not in {408, 429, 500, 502, 503, 504} or attempt == 3:
                raise _EmbeddingResponseError(f"DashScope status={status} code={code}")
            time.sleep(2 ** attempt)
        embs = self._extract_embeddings(resp)
        if embs is None or embs.shape != (len(batch), self.dimension) or not np.isfinite(embs).all() or np.any(np.linalg.norm(embs, axis=1) <= 0):
            shape = None if embs is None else embs.shape
            raise _EmbeddingResponseError(f"Invalid DashScope {encode_type} shape={shape}; expected=({len(batch)}, {self.dimension})")
        return embs

    def _encode(self, texts: list[str], encode_type: str) -> Optional[np.ndarray]:
        if not texts or self._disabled:
            return None
        try:
            cache_dir = os.getenv("SURVEY_EMBEDDING_CACHE_DIR", "").strip()
            vectors: list[Any] = [None] * len(texts)
            missing = []
            for index, text in enumerate(texts):
                path = None
                if cache_dir:
                    identity = {"api": self.base_url or getattr(dashscope, "base_http_api_url", ""), "model": self.model,
                                "dimension": self.dimension, "encode_type": encode_type, "text": text}
                    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                    path = Path(cache_dir) / (key + ".npy")
                    if path.exists():
                        try:
                            vector = np.load(path, allow_pickle=False)
                            if vector.shape == (self.dimension,) and np.isfinite(vector).all() and np.linalg.norm(vector) > 0:
                                vectors[index] = vector
                                continue
                        except (OSError, ValueError):
                            pass
                missing.append((index, text, path))

            def encode_batch(start):
                items = missing[start : start + self.batch_size]
                batch = [text for _, text, _ in items]
                embs = self._request_embeddings(batch, encode_type)
                for (index, _, path), vector in zip(items, embs):
                    vectors[index] = vector
                    if path is not None:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
                        with temp.open("wb") as stream:
                            np.save(stream, vector, allow_pickle=False)
                        temp.replace(path)

            workers = max(1, min(4, int(os.getenv("SURVEY_EMBEDDING_CONCURRENCY", "1"))))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(encode_batch, range(0, len(missing), self.batch_size)))
            return self._l2norm(np.vstack(vectors))
        except Exception as e:
            # Scientific runs may require dense retrieval rather than silently
            # accepting a changed retrieval condition after an API failure.
            if os.getenv("SURVEY_EMBEDDING_REQUIRED", "0").lower() in ("1", "true", "yes"):
                detail = str(e) if isinstance(e, _EmbeddingResponseError) else type(e).__name__
                raise RuntimeError(f"Required {self.provider_name} embedding failed: {detail}") from None
            print(f"[DenseRetriever] {self.provider_name} encode error ({encode_type}): {type(e).__name__}: {e}")
            return None

    def add_batch(self, ids: list[str], texts: list[str]) -> None:
        if self._disabled:
            return
        embs = self._encode(texts, encode_type="corpus")
        if embs is None:
            if self._disabled:
                print("[DenseRetriever] Disabled for remainder of run after permanent embedding API error; falling back to BM25.")
            else:
                print("[DenseRetriever] Failed to encode batch; entries skipped.")
            return
        if self._embs is None:
            self._embs = embs
        else:
            self._embs = np.vstack([self._embs, embs])
        self._ids.extend(ids)

    def replace(self, ids: list[str], texts: list[str]) -> None:
        embs = self._encode(texts, encode_type="corpus") if texts else None
        self._embs = embs
        self._ids = list(ids) if embs is not None else []

    def remove(self, ids_to_remove: set[str]) -> int:
        """Drop entries by paper_id via in-place numpy slicing — no /encode call.

        Returns the number actually removed.
        """
        if not ids_to_remove or self._embs is None or not self._ids:
            return 0
        keep_mask = np.array(
            [pid not in ids_to_remove for pid in self._ids], dtype=bool
        )
        removed = int(len(self._ids) - keep_mask.sum())
        if removed == 0:
            return 0
        self._ids = [pid for pid, keep in zip(self._ids, keep_mask) if keep]
        self._embs = self._embs[keep_mask]
        if len(self._ids) == 0:
            self._embs = None
        return removed

    def search(self, query: str, top_k: int) -> list[Hit]:
        if self._embs is None or len(self._ids) == 0:
            return []
        q = self._encode([query], encode_type="query")
        if q is None:
            return []
        scores = (self._embs @ q[0]).astype(np.float32)
        order = np.argsort(scores)[::-1][: max(1, top_k)]
        return [
            Hit(paper_id=self._ids[int(i)], score=float(scores[int(i)]), rank=r, source="dense")
            for r, i in enumerate(order)
        ]


def merge_hits(bm25_hits: list[Hit], dense_hits: list[Hit], top_k: int) -> list[Hit]:
    """De-duplicate by paper_id; preserve BM25-first ordering, then dense fillers."""
    seen: set[str] = set()
    merged: list[Hit] = []
    for h in bm25_hits + dense_hits:
        if h.paper_id in seen:
            continue
        seen.add(h.paper_id)
        merged.append(h)
        if len(merged) >= top_k:
            break
    return merged
