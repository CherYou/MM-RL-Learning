"""In-memory Paper database with hybrid retrieval and jsonl persistence.

The DB is the single source of truth for papers collected during Phase 1
and Phase 2 sub-searches. Phase 2's outline agent queries it via
``PaperDB.search()``; the planning agent reads ``PaperDB.overview()``
to decide whether to keep searching.
"""

from __future__ import annotations

from seer.core import env as env_loader  # noqa: F401  (loads survey-local env first)
import json
import re
import shutil
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from seer.core.config import CONFIG
from seer.retrieval.retriever import BM25Retriever, DenseRetriever, Hit, merge_hits


# ---------------------------------------------------------------------------
# Paper dataclass
# ---------------------------------------------------------------------------

@dataclass
class Paper:
    paper_id: str                        # canonical id "arxiv:..." | "url:..." | "title:..."
    title: str = ""
    tldr: str = ""
    abstract: str = ""
    authors: str = ""                    # comma-joined string
    year: str = ""
    url: str = ""
    arxiv_id: str = ""
    source: str = ""                     # "arxiv" | "biorxiv" | "medrxiv" | "web"
    full_text: str = ""                  # populated only when browsed

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        return cls(**{k: d.get(k, "") for k in cls.__dataclass_fields__})  # type: ignore[arg-type]


_NON_WORD = re.compile(r"[^a-z0-9]+")


def make_paper_id(arxiv_id: str = "", url: str = "", title: str = "") -> str:
    """Canonicalise a paper identity. Mirrors the convention used by searchagent."""
    aid = (arxiv_id or "").strip()
    if aid:
        return f"arxiv:{aid}"
    u = (url or "").strip()
    if u:
        return f"url:{u}"
    t = (title or "").strip().lower()
    if t:
        slug = _NON_WORD.sub("_", t).strip("_")[:80]
        return f"title:{slug}"
    return ""


def paper_index_text(p: Paper) -> str:
    """Concatenated text used for indexing/retrieval (title + tldr + abstract)."""
    parts = [p.title, p.tldr, p.abstract]
    return " ".join(part for part in parts if part)


# ---------------------------------------------------------------------------
# PaperDB
# ---------------------------------------------------------------------------

class PaperDB:
    def __init__(
        self,
        jsonl_path: Optional[Path] = None,
        *,
        enable_dense: bool | None = None,
    ) -> None:
        self._papers: dict[str, Paper] = {}
        self._bm25: Optional[BM25Retriever] = None
        self._dense: Optional[DenseRetriever] = None
        self._jsonl_path: Optional[Path] = jsonl_path
        self._lock = threading.RLock()

        # BM25 always available (uses TF fallback when rank_bm25 isn't installed)
        self._bm25 = BM25Retriever()

        use_dense = (
            bool(CONFIG.embedding_api_key)
            if enable_dense is None
            else bool(enable_dense)
        )
        if use_dense and CONFIG.embedding_api_key:
            try:
                self._dense = DenseRetriever(
                    api_key=CONFIG.embedding_api_key,
                    model=CONFIG.embedding_model,
                    batch_size=CONFIG.embedding_batch_size,
                    dimension=CONFIG.embedding_dimension,
                    base_url=CONFIG.embedding_base_url,
                )
                print(
                    f"[PaperDB] Dense retrieval enabled via {self._dense.provider_name} "
                    f"model={self._dense.model} dim={self._dense.dimension}"
                )
            except Exception as e:
                print(f"[PaperDB] Dense init failed, BM25-only: {e}")
                self._dense = None
        elif enable_dense is False:
            print("[PaperDB] Dense indexing disabled for this artifact-loading step.")
        else:
            print("[PaperDB] No SURVEY_EMBEDDING_API_KEY configured; BM25-only retrieval.")

    # -------------------- basic operations --------------------------------

    def __len__(self) -> int:
        with self._lock:
            return len(self._papers)

    def __bool__(self) -> bool:
        # Always truthy. Without this, `db or PaperDB()` style guards would
        # silently swap an empty (but jsonl-attached) DB for a new one,
        # losing the persistence target.
        return True

    def __contains__(self, paper_id: str) -> bool:
        with self._lock:
            return paper_id in self._papers

    def get(self, paper_id: str) -> Optional[Paper]:
        with self._lock:
            return self._papers.get(paper_id)

    def all(self) -> list[Paper]:
        with self._lock:
            return list(self._papers.values())

    def add(self, paper: Paper) -> bool:
        """Insert a paper. Returns True iff newly added (not a duplicate)."""
        with self._lock:
            return self._add_unlocked(paper, append_jsonl=True)

    def update_full_text(self, paper_id: str, content: str) -> bool:
        """Checkpoint newly browsed evidence without rebuilding title indexes."""
        with self._lock:
            paper = self._papers.get(paper_id)
            if paper is None or not content or paper.full_text == content:
                return False
            paper.full_text = content
            self._append_jsonl_unlocked(paper)
            return True

    def _add_unlocked(self, paper: Paper, *, append_jsonl: bool) -> bool:
        if not paper.paper_id or paper.paper_id in self._papers:
            return False
        text = paper_index_text(paper)
        if self._dense is not None:
            # Encode each paper individually on add — small N expected.
            self._dense.add_batch([paper.paper_id], [text])
        self._papers[paper.paper_id] = paper
        if self._bm25 is not None:
            self._bm25.add(paper.paper_id, text)
        if append_jsonl:
            self._append_jsonl_unlocked(paper)
        return True

    def remove_many(self, paper_ids: Iterable[str]) -> int:
        """Remove papers by id. Returns count actually removed.

        Atomicity: any filesystem step happens BEFORE mutating in-memory
        state, so a mid-write failure leaves both memory and disk consistent
        with the pre-call state. Order:

          1. Compute ``new_papers`` dict locally (no mutation).
          2. If a jsonl is attached, copy it to ``papers.phase1.jsonl`` once
             (first filter only — preserves the original Phase-1 snapshot
             across multiple filter runs).
          3. Atomic write: tmp file → ``tmp.replace(papers.jsonl)``.
          4. Only after the file rename succeeds: swap ``self._papers`` and
             call retriever ``.remove()``.
        """
        target = {pid for pid in paper_ids if pid in self._papers}
        if not target:
            return 0
        new_papers: dict[str, Paper] = {
            pid: p for pid, p in self._papers.items() if pid not in target
        }
        if self._jsonl_path is not None:
            backup = self._jsonl_path.parent / "papers.phase1.jsonl"
            try:
                if not backup.exists() and self._jsonl_path.exists():
                    shutil.copy2(self._jsonl_path, backup)
            except Exception as e:
                print(f"[PaperDB] phase1 backup failed (continuing): {e}")
            tmp = self._jsonl_path.with_suffix(
                self._jsonl_path.suffix + ".filter.tmp"
            )
            tmp.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("w", encoding="utf-8") as f:
                for p in new_papers.values():
                    f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            tmp.replace(self._jsonl_path)
        self._papers = new_papers
        if self._bm25 is not None:
            self._bm25.remove(target)
        if self._dense is not None:
            self._dense.remove(target)
        return len(target)

    def bulk_add(self, papers: Iterable[Paper]) -> list[Paper]:
        """Add many papers; returns the list of newly inserted ones (deduped)."""
        with self._lock:
            added: list[Paper] = []
            new_ids: list[str] = []
            new_texts: list[str] = []
            seen: set[str] = set()
            for p in papers:
                if not p.paper_id or p.paper_id in self._papers or p.paper_id in seen:
                    continue
                seen.add(p.paper_id)
                new_ids.append(p.paper_id)
                new_texts.append(paper_index_text(p))
                added.append(p)
            if not added:
                return []
            if self._dense is not None:
                self._dense.add_batch(new_ids, new_texts)
            self._papers.update((paper.paper_id, paper) for paper in added)
            if self._bm25 is not None:
                for pid, txt in zip(new_ids, new_texts):
                    self._bm25.add(pid, txt)
            for p in added:
                self._append_jsonl_unlocked(p)
            return added

    # -------------------- views for the planner ---------------------------

    def overview(self, max_n: int = 400) -> str:
        """Compact view fed to LLM agents: ``[id] title — tldr``.

        Truncated to ``max_n`` papers. When the DB is larger than
        ``max_n``, we keep both the **first** ``max_n // 2`` (older,
        foundational) and the **last** ``max_n // 2`` (most recent
        additions) so the LLM sees both kinds of coverage.
        """
        with self._lock:
            items = list(self._papers.values())
        n = len(items)
        if n == 0:
            return "[Paper DB: empty]"
        lines = [f"[Paper DB: {n} papers]"]

        def _line(p: "Paper") -> str:
            tldr = (p.tldr or (p.abstract or "")[:160]).replace("\n", " ").strip()
            year = f" ({p.year})" if p.year else ""
            browsed = " [browsed]" if p.full_text else ""
            return f"  - [{p.paper_id}] {p.title}{year}{browsed} — {tldr[:200]}"

        if n <= max_n:
            lines.extend(_line(p) for p in items)
            return "\n".join(lines)

        head = max_n // 2
        tail = max_n - head
        for p in items[:head]:
            lines.append(_line(p))
        lines.append(f"  … ({n - head - tail} more older entries truncated) …")
        for p in items[-tail:]:
            lines.append(_line(p))
        return "\n".join(lines)

    def overview_json(self, max_n: int = 200) -> list[dict]:
        """Same view as ``overview`` but as structured JSON-friendly records."""
        out: list[dict] = []
        with self._lock:
            items = list(self._papers.values())
        for i, p in enumerate(items):
            if i >= max_n:
                break
            out.append({
                "paper_id": p.paper_id,
                "title": p.title,
                "year": p.year,
                "tldr": p.tldr,
            })
        return out

    # -------------------- retrieval ---------------------------------------

    def search(self, query: str, top_k: int) -> list[Paper]:
        """Hybrid search returning Paper objects, ranked.

        Uses BM25 + dense (if enabled) merged; de-duplicated by paper_id.
        """
        with self._lock:
            if not self._papers:
                return []
            per_retriever_k = max(top_k, 5)
            bm25_hits: list[Hit] = (
                self._bm25.search(query, per_retriever_k) if self._bm25 is not None else []
            )
            dense_hits: list[Hit] = (
                self._dense.search(query, per_retriever_k) if self._dense is not None else []
            )
            merged = merge_hits(bm25_hits, dense_hits, top_k)
            return [self._papers[h.paper_id] for h in merged if h.paper_id in self._papers]

    # -------------------- persistence -------------------------------------

    def attach_jsonl(self, path: Path) -> None:
        """Set the append-target file. Existing content (if any) is loaded first."""
        with self._lock:
            self._jsonl_path = path
            if path.exists():
                self.load_jsonl(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

    def _append_jsonl(self, p: Paper) -> None:
        with self._lock:
            self._append_jsonl_unlocked(p)

    def _append_jsonl_unlocked(self, p: Paper) -> None:
        if self._jsonl_path is None:
            return
        try:
            with self._jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[PaperDB] jsonl append failed: {e}")

    def load_jsonl(self, path: Path) -> None:
        """Load papers from a jsonl file (replaces current state)."""
        with self._lock:
            if not path.exists():
                return
            loaded: dict[str, Paper] = {}
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        p = Paper.from_dict(obj)
                        if p.paper_id:
                            loaded[p.paper_id] = p
                    except Exception:
                        continue
            self._papers = loaded
            ids = list(loaded.keys())
            texts = [paper_index_text(loaded[i]) for i in ids]
            if self._bm25 is not None:
                self._bm25.replace(ids, texts)
            if self._dense is not None:
                self._dense.replace(ids, texts)

    def dump_jsonl(self, path: Path) -> None:
        """Atomic full dump to ``path`` (overwrites)."""
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for p in self._papers.values():
                    f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            tmp.replace(path)
