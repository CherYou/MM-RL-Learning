#!/usr/bin/env python3
"""Run matched-backbone (`glm-5.3-flash`) official external survey baselines across all
15 DeepSurvey Bench topics on the shared frozen `papers.jsonl` corpora, then score
them with the independent third-family judge (`kimi-k3.1-pro`).

Baselines supported:
  - autosurvey  : Official AutoSurvey (`vendor/AutoSurvey`: outlineWriter + subsectionWriter)
  - surveygen   : Official SurveyGen (`SurveyGen/Code` two-stage JSON outline + subsection prompts)
  - surveyforge : Official SurveyForge (`baselines/SurveyForge/code`: heuristic outlineWriter + writer)

All LLM calls use streaming (`stream=True`) to avoid the 60s compute-node egress proxy cutoff,
and every finished topic writes `<out_root>/<baseline>/generated/<Topic>.md` + `token_usage.json`.
Resumable at the per-topic level.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from openai import OpenAI
from rank_bm25 import BM25Okapi

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_ROOT_DEFAULT = REPO_ROOT / 'outputs' / 'seed_papers'
HUMAN_SURVEY_DIR = REPO_ROOT / 'external' / 'survey_eval' / 'SurveyBench' / 'data' / 'HumanSurvey'

DEEPSURVEY_15_TOPICS: tuple[tuple[int, str, str], ...] = (
    (1, "Life Sciences", "Microbial Enzymes in Pollutant Bioremediation"),
    (2, "Life Sciences", "Lactic Acid Bacteria and Bacteriocins"),
    (3, "Nutrition", "Dietary Sugars and Body Weight in Randomised Controlled Trials"),
    (4, "Chemistry", "Flavonoids and Phenolic Compounds from Medicinal Plants"),
    (5, "Psychology", "Neuroimaging Studies of Internet and Gaming Addiction"),
    (6, "Psychology", "Technology-Delivered Interventions for Youth Depression and Anxiety"),
    (7, "Machine Learning", "Multimodal Machine Learning Taxonomy"),
    (8, "Machine Learning", "Deep Learning Applications in Computer Vision"),
    (9, "Machine Learning", "3D Gaussian Splatting"),
    (10, "LLMs", "Hallucination in LLMs"),
    (11, "LLMs", "Instruction Tuning for LLMs"),
    (12, "LLMs", "Acceleration for LLMs"),
    (13, "LLMs", "LLMs-based Agents"),
    (14, "Interdisciplinary", "LLMs in Medicine"),
    (15, "Interdisciplinary", "Challenges of LLMs in Education"),
)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _discover_seed_papers(seed_root: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not seed_root.is_dir():
        return mapping
    for tf in seed_root.rglob("outline_tree.json"):
        if "eval" in tf.parts or "archive" in str(tf).lower():
            continue
        pj = tf.parent / "papers.jsonl"
        if not pj.is_file():
            continue
        try:
            topic = str(json.loads(tf.read_text(encoding="utf-8")).get("topic") or "").strip().lower()
        except Exception:
            continue
        if topic:
            mapping[topic] = pj
    return mapping


def _load_papers_jsonl(path: Path) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        title = str(obj.get("title") or "").strip()
        if not title:
            continue
        key = re.sub(r"\W+", "", title.lower())
        if key in seen:
            continue
        seen.add(key)
        abstract = str(obj.get("abstract") or obj.get("tldr") or obj.get("summary") or "").strip()
        if not abstract:
            abstract = str(obj.get("full_text") or obj.get("content") or "")[:1200].strip()
        year = str(obj.get("year") or obj.get("published") or "2024")[:4]
        if not year.isdigit():
            year = "2024"
        pid = str(obj.get("arxiv_id") or obj.get("paper_id") or f"2401.{idx:05d}").strip()
        records.append(
            {
                "id": pid,
                "title": title,
                "abs": abstract[:2000],
                "abstract": abstract[:2000],
                "date": f"{year}-01-01",
                "year": year,
                "url": str(obj.get("url") or obj.get("pdf_url") or ""),
            }
        )
    return records


class StreamingAPIModel:
    """Drop-in replacement for AutoSurvey / SurveyForge APIModel using streaming OpenAI-Compatible Gateway calls."""

    def __init__(
        self,
        model: str,
        api_key: str,
        api_url: str,
        *,
        max_workers: int = 4,
        disable_thinking: bool = False,
    ) -> None:
        import httpx

        self.model = model
        self.api_key = api_key
        self.api_url = api_url
        self.max_workers = max(1, max_workers)
        self.disable_thinking = disable_thinking
        timeout = httpx.Timeout(connect=20.0, read=240.0, write=60.0, pool=20.0)
        is_local = any(h in api_url.lower() for h in ("127.0.0.1", "localhost"))
        http_client = httpx.Client(timeout=timeout, trust_env=not is_local)
        self._client = OpenAI(api_key=api_key, base_url=api_url, timeout=timeout, max_retries=0, http_client=http_client)
        self._lock = threading.Lock()
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def chat(self, text: str, temperature: float = 0.3, max_tokens: int = 8192) -> str:
        low = self.model.lower()
        eff_max_tokens = max(int(max_tokens), 12288) if ("qwen" in low and not self.disable_thinking) else int(max_tokens)
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": str(text)}],
            "temperature": min(max(float(temperature), 0.0), 1.0),
            "max_tokens": eff_max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.disable_thinking:
            if "qwen" in low:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            elif any(k in low for k in ("glm", "deepseek", "mimo")):
                kwargs["extra_body"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(1, 9):
            call_kwargs = dict(kwargs)
            # If a thinking call returned empty content twice (thinking exhausted max_tokens), retry without thinking
            if attempt >= 3 and "qwen" in low and not self.disable_thinking and isinstance(last_err, RuntimeError) and "Empty" in str(last_err):
                call_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            try:
                stream = self._client.chat.completions.create(**call_kwargs)
                parts: list[str] = []
                p_tok = c_tok = t_tok = 0
                if hasattr(stream, "choices"):
                    parts.append(stream.choices[0].message.content or "")
                    u = getattr(stream, "usage", None)
                    if u:
                        p_tok = int(getattr(u, "prompt_tokens", 0) or 0)
                        c_tok = int(getattr(u, "completion_tokens", 0) or 0)
                        t_tok = int(getattr(u, "total_tokens", 0) or (p_tok + c_tok))
                else:
                    for ch in stream:
                        u = getattr(ch, "usage", None)
                        if u:
                            p_tok = int(getattr(u, "prompt_tokens", 0) or 0)
                            c_tok = int(getattr(u, "completion_tokens", 0) or 0)
                            t_tok = int(getattr(u, "total_tokens", 0) or (p_tok + c_tok))
                        for cc in getattr(ch, "choices", None) or []:
                            d = getattr(cc, "delta", None)
                            if d is not None and getattr(d, "content", None):
                                parts.append(d.content)
                content = re.sub(r"<think>.*?</think>", "", "".join(parts), flags=re.DOTALL).strip()
                if not content:
                    raise RuntimeError("Empty streaming reply")
                with self._lock:
                    self.stats["requests"] += 1
                    self.stats["prompt_tokens"] += p_tok
                    self.stats["completion_tokens"] += c_tok
                    self.stats["total_tokens"] += t_tok or (p_tok + c_tok)
                return content
            except Exception as exc:
                last_err = exc
                status = getattr(exc, "status_code", None)
                if status in (400, 401, 402, 403, 404, 422):
                    raise
                wait = min(45.0, 3.0 * attempt) + random.uniform(0.0, 1.5)
                print(
                    f"[BaselineLLM] retry {attempt}/8 ({type(exc).__name__}: {str(exc)[:140]}); sleep {wait:.1f}s",
                    flush=True,
                )
                time.sleep(wait)
        raise RuntimeError(f"Baseline LLM failed after retries: {last_err}")

    def batch_chat(self, text_batch: list[str], temperature: float = 0.3) -> list[str]:
        if not text_batch:
            return []
        results: list[str] = [""] * len(text_batch)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(self.chat, txt, temperature): i for i, txt in enumerate(text_batch)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
        return results


class FrozenPaperDB:
    """In-memory BM25 adapter exposing AutoSurvey + SurveyForge database interfaces."""

    def __init__(self, records: list[dict[str, str]]) -> None:
        self.records = list(records)
        self.by_id = {r["id"]: r for r in self.records}
        self.by_title = {r["title"].lower().strip(): r for r in self.records}
        self.id_to_index = {r["id"]: i for i, r in enumerate(self.records)}
        corpus_toks = [_tokenize(r["title"] + " " + r["abs"]) for r in self.records]
        title_toks = [_tokenize(r["title"]) for r in self.records]
        self._bm25 = BM25Okapi(corpus_toks) if corpus_toks else None
        self._title_bm25 = BM25Okapi(title_toks) if title_toks else None

    def get_ids_from_query(self, query: str, num: int = 30, shuffle: bool = False) -> list[str]:
        if not self.records:
            return []
        k = min(max(1, int(num)), len(self.records))
        qtoks = _tokenize(query)
        if not qtoks or self._bm25 is None:
            ids = [r["id"] for r in self.records[:k]]
        else:
            scores = self._bm25.get_scores(qtoks)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
            ids = [self.records[i]["id"] for i in ranked]
        if shuffle:
            rng = random.Random(42)
            rng.shuffle(ids)
        return ids

    def get_ids_from_topic(self, topic: str, num: int = 30, shuffle: bool = False) -> list[str]:
        return self.get_ids_from_query(topic, num=num, shuffle=shuffle)

    def get_paper_info_from_ids(self, ids: list[str]) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for pid in ids:
            if pid in seen or pid not in self.by_id:
                continue
            seen.add(pid)
            out.append(dict(self.by_id[pid]))
        return out

    def _match_citation_to_id(self, citation: str) -> str:
        """Map an arbitrary citation string (title, partial title, or bracket text) to a valid paper ID."""
        if not self.records:
            return ""
        c_raw = (citation or "").strip()
        if c_raw in self.by_id:
            return c_raw
        c_low = c_raw.lower()
        if c_low in self.by_title:
            return self.by_title[c_low]["id"]
        # Strip trailing ellipsis / punctuation and try prefix/substring title match
        c_clean = re.sub(r"\.{2,}$", "", c_low).strip()
        if len(c_clean) >= 12:
            for t_low, rec in self.by_title.items():
                if t_low.startswith(c_clean) or c_clean in t_low:
                    return rec["id"]
        qtoks = _tokenize(c_raw)
        if qtoks and self._title_bm25 is not None:
            scores = self._title_bm25.get_scores(qtoks)
            best_i = max(range(len(scores)), key=lambda i: scores[i])
            if scores[best_i] > 0:
                return self.records[best_i]["id"]
        if qtoks and self._bm25 is not None:
            scores = self._bm25.get_scores(qtoks)
            best_i = max(range(len(scores)), key=lambda i: scores[i])
            if scores[best_i] > 0:
                return self.records[best_i]["id"]
        return self.records[0]["id"]

    def get_titles_from_citations(self, citations: list[str]) -> list[str]:
        # Despite its name in upstream AutoSurvey (`writer.py:replace_citations_with_numbers`),
        # this method MUST return valid paper IDs (looked up via `get_paper_info_from_ids`).
        return [self._match_citation_to_id(c) for c in citations]

    # SurveyForge `rag_outline` / `rag_suboutline` / `rag_subsection` / `rag_title4citation` compatibility
    def retrieve_id(self, query: Any, top_k: int = 50, max_out: int | None = None, **kwargs: Any) -> list[str]:
        q_str = " ".join(str(x) for x in query) if isinstance(query, (list, tuple)) else str(query)
        k = int(top_k)
        if max_out is not None:
            k = min(k, int(max_out))
        return self.get_ids_from_query(q_str, num=max(1, k), shuffle=False)

    def retrieve_id4citation(self, citations: list[str], top_k: int = 1, **kwargs: Any) -> list[str]:
        return [self._match_citation_to_id(c) for c in citations]


def _build_surveyforge_heuristic_db(exclude_topic: str, tmp_dir: Path) -> tuple[FrozenPaperDB, Path]:
    """Build non-leaking SurveyForge outline-heuristic database from HumanSurvey headings."""
    outline_dir_first = tmp_dir / "Final_outline_First"
    outline_dir_full = tmp_dir / "Final_outline"
    outline_dir_first.mkdir(parents=True, exist_ok=True)
    outline_dir_full.mkdir(parents=True, exist_ok=True)
    excl_toks = set(_tokenize(exclude_topic))
    recs: list[dict[str, str]] = []
    if HUMAN_SURVEY_DIR.is_dir():
        for idx, md_path in enumerate(sorted(HUMAN_SURVEY_DIR.glob("*.md")), 1):
            stem = md_path.stem
            stem_toks = set(_tokenize(stem))
            # Prevent benchmark leakage: exclude any human survey overlapping heavily with target topic
            if excl_toks and len(excl_toks & stem_toks) / max(1, min(len(excl_toks), len(stem_toks))) >= 0.6:
                continue
            text = md_path.read_text(encoding="utf-8", errors="ignore")
            headings = [l.strip() for l in text.splitlines() if re.match(r"^#{1,3}\s+\S", l.strip())]
            if len(headings) < 4:
                continue
            top_headings = [h for h in headings if re.match(r"^#{1,2}\s+\S", h)] or headings[:15]
            sid = f"2401.{idx:05d}"
            (outline_dir_first / f"{sid}.md").write_text("\n".join(top_headings[:25]) + "\n", encoding="utf-8")
            (outline_dir_full / f"{sid}.md").write_text("\n".join(headings[:60]) + "\n", encoding="utf-8")
            recs.append(
                {
                    "id": sid,
                    "title": stem,
                    "abs": " | ".join(headings[:18])[:1500],
                    "abstract": " | ".join(headings[:18])[:1500],
                    "date": "2024-06-01",
                }
            )
    return FrozenPaperDB(recs), tmp_dir


class _DummySubmoduleFinder:
    _PREFIXES = (
        "torch",
        "transformers",
        "sentence_transformers",
        "faiss",
        "tinydb",
        "anthropic",
        "h5py",
        "langchain",
        "jsonlines",
    )

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        import importlib.machinery

        if any(fullname == p or fullname.startswith(p + ".") or fullname.startswith(p + "_") for p in self._PREFIXES):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec: Any) -> Any:
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__dict__["__getattr__"] = lambda name: (lambda *a, **k: None)
        return m

    def exec_module(self, module: Any) -> None:
        return None


def _install_heavy_stubs() -> None:
    if not any(isinstance(f, _DummySubmoduleFinder) for f in sys.meta_path):
        sys.meta_path.append(_DummySubmoduleFinder())


def _load_src_agents(src_root: str, *, patch_sf_filter: bool = False) -> tuple[Any, Any]:
    """Import (outlineWriter, subsectionWriter) cleanly on the main thread (no concurrent sys.modules mutation)."""
    _install_heavy_stubs()
    for k in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        sys.modules.pop(k, None)
    # Remove any other baseline src root from sys.path before prepending target
    sys.path[:] = [p for p in sys.path if "AutoSurvey" not in p and "SurveyForge" not in p]
    sys.path.insert(0, src_root)

    fake_db_mod = types.ModuleType("src.database")
    fake_db_mod.database = FrozenPaperDB  # type: ignore
    fake_db_mod.database_survey = FrozenPaperDB  # type: ignore
    sys.modules["src.database"] = fake_db_mod

    fake_model_mod = types.ModuleType("src.model")
    fake_model_mod.APIModel = StreamingAPIModel  # type: ignore
    fake_model_mod.LocalModel = StreamingAPIModel  # type: ignore
    sys.modules["src.model"] = fake_model_mod

    if patch_sf_filter:
        import src.utils as sf_utils  # type: ignore
        sf_utils.get_index_filter = lambda id_to_index, subset: {}

    from src.agents.outline_writer import outlineWriter  # type: ignore
    from src.agents.writer import subsectionWriter  # type: ignore
    return outlineWriter, subsectionWriter


def _run_autosurvey_topic(
    *,
    topic: str,
    db: FrozenPaperDB,
    model: str,
    api_key: str,
    api_url: str,
    out_md: Path,
    meta_json: Path,
    classes: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    assert classes is not None
    outlineWriter, subsectionWriter = classes
    api = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=False)
    last_err: Exception | None = None
    survey_md = ""
    for attempt in range(1, 6):
        try:
            ow = outlineWriter(model=model, api_key=api_key, api_url=api_url, database=db)
            ow.api_model = api
            outline = ow.draft_outline(topic, reference_num=min(150, len(db.records)), chunk_size=24000, section_num=6)

            sw = subsectionWriter(model=model, api_key=api_key, api_url=api_url, database=db)
            sw.api_model = api
            res = sw.write(topic, outline, rag_num=30, subsection_len=700, refining=True, reflection=True)
            survey_md = res[4] if isinstance(res, tuple) and len(res) >= 5 else (res[1] if isinstance(res, tuple) else str(res))
            if len(str(survey_md).split()) >= 1500:
                break
            raise RuntimeError(f"AutoSurvey output too short ({len(str(survey_md).split())} words)")
        except Exception as exc:
            last_err = exc
            if attempt >= 5:
                raise
            print(f"[AutoSurvey] retry attempt {attempt+1}/5 for {topic} after {type(exc).__name__}: {exc}", flush=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(str(survey_md), encoding="utf-8")
    meta = {"baseline": "autosurvey", "topic": topic, "model": model, "words": len(str(survey_md).split()), "usage": api.stats}
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _clean_json_str(s: str) -> str:
    s = re.sub(r"^```(?:json)?\s*", "", s.strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s.strip())
    return s.strip()


def _parse_json_relaxed(raw: str) -> dict[str, Any]:
    cleaned = _clean_json_str(raw)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("Invalid JSON response")


def _run_surveygen_topic(
    *,
    topic: str,
    db: FrozenPaperDB,
    model: str,
    api_key: str,
    api_url: str,
    out_md: Path,
    meta_json: Path,
    classes: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Official SurveyGen two-stage generation using exact SurveyGen/Code prompts."""
    api = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=True)
    top_ids = db.get_ids_from_query(topic, num=min(80, len(db.records)), shuffle=False)
    selected = db.get_paper_info_from_ids(top_ids)

    ref_list_outline = "\n".join(
        f"- Title: {p['title']}\n  Abstract: {p['abs'][:500]}" for p in selected[:60] if p["abs"]
    )
    outline_prompt = f"""You are an academic expert in the field of "{topic}" with deep expertise in survey writing. Your task is to generate a well-structured outline for a survey on this topic.

The following highly relevant papers, including their titles and abstracts, are provided for reference:
{ref_list_outline}

Please follow the instructions below:
Step 1: Based on the given topic, identify 5 to 7 major thematic sections that define the overall scope and objectives of the survey. For each section, provide an academically styled title, along with a brief description summarizing its focus and relevance.
Step 2: For the major thematic sections, list 3 to 4 subsections representing more specific research areas, concepts, or points to be covered.
Step 3: Your output should be in JSON format and must include the survey title, a structured outline with section titles, descriptions, and subsections.

The output example should follow the format below:
{{
  "title": "TITLE OF THE SURVEY",
  "outline": [
    {{
      "section_title": "SECTION TITLE",
      "description": "A brief description summarizing the focus and scope of this section.",
      "subsections": {{
        "subsection title 1": "content focus",
        "subsection title 2": "content focus"
      }}
    }}
  ]
}}

Now, based on the given topic {topic}, please generate the outline. Return ONLY valid JSON."""

    outline_obj: dict[str, Any] | None = None
    for _ in range(4):
        raw = api.chat(outline_prompt, temperature=0.0, max_tokens=6144)
        try:
            cand = _parse_json_relaxed(raw)
            if isinstance(cand.get("outline"), list) and cand["outline"]:
                outline_obj = cand
                break
        except Exception:
            continue
    if outline_obj is None:
        raise RuntimeError(f"SurveyGen outline generation failed for {topic}")

    # Stringify outline matching official SurveyGen/Code/survey_generation.py
    title_str = str(outline_obj.get("title") or topic).strip()
    o_lines = [f"Survey Title: {title_str}", "Sections:"]
    tasks: list[tuple[int, int, str, str, str]] = []
    for s_idx, sec in enumerate(outline_obj.get("outline", []), 1):
        st = str(sec.get("section_title") or f"Section {s_idx}").strip()
        sd = str(sec.get("description") or "").strip()
        o_lines.append(f"- {st}: {sd}")
        subs = sec.get("subsections") or {}
        if isinstance(subs, dict) and subs:
            for sub_idx, (sub_t, sub_d) in enumerate(subs.items(), 1):
                o_lines.append(f"    • {sub_t}: {str(sub_d).strip()}")
                tasks.append((s_idx, sub_idx, st, str(sub_t).strip(), str(sub_d).strip()))
        else:
            tasks.append((s_idx, 1, st, st, sd))
    outline_text = "\n".join(o_lines)

    # Numbered global reference list for subsection drafting
    global_refs: list[dict[str, Any]] = []
    title_to_gno: dict[str, int] = {}

    def _draft_one(task: tuple[int, int, str, str, str]) -> tuple[tuple[int, int, str, str, str], str, list[dict[str, Any]]]:
        s_idx, sub_idx, sec_t, sub_t, sub_d = task
        sub_ids = db.get_ids_from_query(f"{topic} {sec_t} {sub_t} {sub_d}", num=min(25, len(db.records)))
        sub_papers = db.get_paper_info_from_ids(sub_ids)
        refs_prompt = "\n".join(
            f"- ref [{i}]: Title: {p['title']}\n  Abstract: {p['abs'][:600]}"
            for i, p in enumerate(sub_papers, 1)
        )
        prompt = f"""You are an academic expert in the field of "{topic}" with deep expertise in survey writing. Your task is to write a subsection of a survey, based on the following information:

The overall structure of the survey is as follows:
{outline_text}

You are now asked to write the following subsection:
- Subsection: {sub_t} ({sub_d})

The following highly relevant papers, including their titles and abstracts, are provided for reference:
{refs_prompt}

Instructions for generating subsection content:
1. Carefully analyze the provided references and identify those highly relevant to the subsection topic as the basis for your generation.
2. Ensure the content directly addresses the specific topic of the subsection, and the generated content should be 500 to 900 words.
3. Ensure that all claims are fully supported by relevant academic literature. Cite each reference using in-text citations in the format [1], [2], etc. matching the ref numbers above.
4. Maintain alignment with the parent section and overall survey topic, ensuring thematic and conceptual consistency.
5. Use a formal academic tone, with logically structured arguments and scholarly language.
6. Output strictly a JSON object with fields "content" (markdown prose) and "references" (list of {{"refNo": int, "title": str}}). Return ONLY valid JSON."""
        for _ in range(3):
            raw = api.chat(prompt, temperature=0.2, max_tokens=6144)
            try:
                obj = _parse_json_relaxed(raw)
                body = str(obj.get("content") or "").strip()
                if len(body.split()) >= 120:
                    return task, body, sub_papers
            except Exception:
                continue
        # Plain text fallback if JSON formatting fails
        body = api.chat(prompt + "\n\nWrite the subsection prose directly in Markdown (no JSON wrapper).", temperature=0.2, max_tokens=4096)
        return task, body, sub_papers

    drafted: list[tuple[tuple[int, int, str, str, str], str, list[dict[str, Any]]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for res in pool.map(_draft_one, tasks):
            drafted.append(res)

    # Assemble Markdown with globally normalized citations [1..N]
    md_parts = [f"# {title_str}\n"]
    cur_sec = None
    for (s_idx, sub_idx, sec_t, sub_t, _), body, sub_papers in drafted:
        if sec_t != cur_sec:
            md_parts.append(f"\n## {s_idx}. {sec_t}\n")
            cur_sec = sec_t
        if sub_t != sec_t:
            md_parts.append(f"\n### {s_idx}.{sub_idx} {sub_t}\n")
        # Map local [k] or ref [k] to global ref numbers
        local_map: dict[int, int] = {}
        for i, p in enumerate(sub_papers, 1):
            tkey = p["title"].lower().strip()
            if tkey not in title_to_gno:
                title_to_gno[tkey] = len(global_refs) + 1
                global_refs.append(p)
            local_map[i] = title_to_gno[tkey]

        def _remap(m: re.Match[str]) -> str:
            nums = [int(x) for x in re.findall(r"\d+", m.group(1))]
            mapped = [str(local_map[n]) for n in nums if n in local_map]
            return "[" + ", ".join(dict.fromkeys(mapped)) + "]" if mapped else ""

        norm_body = re.sub(r"(?:ref\s*)?\[(\d+(?:\s*,\s*\d+)*)\]", _remap, body, flags=re.IGNORECASE)
        md_parts.append(norm_body.strip() + "\n")

    md_parts.append("\n## References\n")
    for idx, p in enumerate(global_refs, 1):
        url_part = f" ({p['url']})" if p.get("url") else ""
        md_parts.append(f"[{idx}] {p['title']}. {p.get('year', '')}{url_part}")

    survey_md = "\n".join(md_parts) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(survey_md, encoding="utf-8")
    meta = {"baseline": "surveygen", "topic": topic, "model": model, "words": len(survey_md.split()), "usage": api.stats}
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _run_surveyforge_topic(
    *,
    topic: str,
    db: FrozenPaperDB,
    model: str,
    api_key: str,
    api_url: str,
    out_md: Path,
    meta_json: Path,
    classes: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Official SurveyForge (`baselines/SurveyForge/code`) with FrozenPaperDB + non-leaking heuristic outlines."""
    assert classes is not None
    outlineWriter, subsectionWriter = classes
    with tempfile.TemporaryDirectory(prefix="sf_heur_") as tmp_s:
        tmp_dir = Path(tmp_s)
        survey_db, heur_root = _build_surveyforge_heuristic_db(topic, tmp_dir)
        sf_args = types.SimpleNamespace(
            debug=False,
            saving_path=str(tmp_dir),
            survey_outline_path=str(heur_root),
            model=model,
            ckpt="",
        )
        db_bundle = {
            "rag_outline": db,
            "rag_suboutline": db,
            "rag_subsection": db,
            "rag_title4citation": db,
            "paper": db,
            "survey": survey_db,
        }
        api = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=False)

        survey_md = ""
        for attempt in range(1, 6):
            try:
                ow = outlineWriter(args=sf_args, model=model, ckpt="", api_key=api_key, api_url=api_url, database=db_bundle)
                ow.api_model = api
                outline = ow.draft_outline(topic, reference_num=min(150, len(db.records)), chunk_size=24000, section_num=6)

                sw = subsectionWriter(args=sf_args, model=model, ckpt="", api_key=api_key, api_url=api_url, database=db_bundle)
                sw.api_model = api
                res = sw.write(topic, outline, rag_num=30, rag_max_out=50, subsection_len=700, refining=True, reflection=True)
                survey_md = res[4] if isinstance(res, tuple) and len(res) >= 5 else (res[1] if isinstance(res, tuple) else str(res))
                if len(str(survey_md).split()) >= 1500:
                    break
                raise RuntimeError(f"SurveyForge output too short ({len(str(survey_md).split())} words)")
            except Exception as exc:
                if attempt >= 5:
                    raise
                print(f"[SurveyForge] retry attempt {attempt+1}/5 for {topic} after {type(exc).__name__}: {exc}", flush=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(str(survey_md), encoding="utf-8")
        meta = {"baseline": "surveyforge", "topic": topic, "model": model, "words": len(str(survey_md).split()), "usage": api.stats}
        meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return meta


def _render_sx_prompt(rel_path: str, **kwargs: Any) -> str:
    p = REPO_ROOT / "external/baselines/SurveyX/resources/LLM/prompts" / rel_path
    tmpl = p.read_text(encoding="utf-8", errors="ignore")
    try:
        return tmpl.format(**kwargs)
    except Exception:
        out = tmpl.replace("{{", "{").replace("}}", "}")
        for k, v in kwargs.items():
            out = out.replace("{" + k + "}", str(v))
        return out


def _parse_json_any(raw: str) -> Any:
    cleaned = _clean_json_str(raw)
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    # Relax trailing commas before ] or }
    relaxed = re.sub(r",\s*([}\]])", r"\1", cleaned)
    try:
        return json.loads(relaxed)
    except Exception:
        pass
    for pat in (r"\[.*\]", r"\{.*\}"):
        m = re.search(pat, relaxed, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    raise ValueError("Invalid JSON response")


def _latex_body_to_markdown(text: str, bib_to_global: dict[str, int]) -> str:
    s = re.sub(r"^```(?:latex|tex|markdown)?\s*", "", (text or "").strip(), flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s.strip())
    # Drop duplicate section/subsection headers at the start of subsection bodies
    s = re.sub(r"^\s*\\(?:sub)*section\*?\{[^}]*\}\s*", "", s)
    s = re.sub(r"\\subsubsection\*?\{([^}]*)\}", r"\n#### \1\n", s)
    s = re.sub(r"\\subsection\*?\{([^}]*)\}", r"\n### \1\n", s)
    s = re.sub(r"\\section\*?\{([^}]*)\}", r"\n## \1\n", s)
    s = re.sub(r"\\textbf\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\textit\{([^}]*)\}", r"*\1*", s)
    s = re.sub(r"\\emph\{([^}]*)\}", r"*\1*", s)
    s = re.sub(r"\\label\{[^}]*\}", "", s)

    def _map_cite(m: re.Match[str]) -> str:
        raw_keys = [k.strip() for k in re.split(r"[,;]", m.group(1)) if k.strip()]
        nums: list[str] = []
        for k in raw_keys:
            if k in bib_to_global:
                nums.append(str(bib_to_global[k]))
            else:
                k_low = k.lower()
                for bk, gno in bib_to_global.items():
                    if bk.lower() == k_low:
                        nums.append(str(gno))
                        break
        return "[" + ", ".join(dict.fromkeys(nums)) + "]" if nums else ""

    s = re.sub(r"\\cite[a-z]*\{([^}]*)\}", _map_cite, s)
    # Also catch plain [ref_001] style citations if model used brackets
    s = re.sub(r"\[(ref_\d+(?:\s*[,;]\s*ref_\d+)*)\]", _map_cite, s)
    return s.strip()


def _merge_usage(*apis: StreamingAPIModel) -> dict[str, int]:
    out = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    for a in apis:
        for k in out:
            out[k] += int(a.stats.get(k, 0))
    return out


def _run_surveyx_topic(
    *,
    topic: str,
    db: FrozenPaperDB,
    model: str,
    api_key: str,
    api_url: str,
    out_md: Path,
    meta_json: Path,
    classes: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Official SurveyX pipeline (`baselines/SurveyX/resources/LLM/prompts`):
    AttributeTree -> Primary Outline -> Mount -> Secondary Outline -> Deduplicate/Reorganize ->
    Mount AttributeTree -> Iterative Content Generation -> Section Rewriter -> Abstract.
    """
    api_fast = StreamingAPIModel(model, api_key, api_url, max_workers=6, disable_thinking=True)
    api_write = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=False)

    top_ids = db.get_ids_from_query(topic, num=min(40, len(db.records)), shuffle=False)
    pool_papers = db.get_paper_info_from_ids(top_ids)
    for idx, p in enumerate(pool_papers, 1):
        p["bib_name"] = f"ref_{idx:03d}"

    # 1. AttributeTree extraction (SurveyX preprocessor/attri_tree_for_method.md)
    def _extract_attri(p: dict[str, str]) -> dict[str, Any]:
        paper_blob = f"Title: {p['title']}\nYear: {p.get('year', '')}\nAbstract: {p['abs'][:1400]}"
        prompt = _render_sx_prompt("preprocessor/attri_tree_for_method.md", paper=paper_blob)
        try:
            raw = api_fast.chat(prompt, temperature=0.1, max_tokens=1536)
            parsed = _parse_json_any(raw)
            attri = parsed if isinstance(parsed, dict) else {"summary": str(parsed)[:800]}
        except Exception:
            attri = {"title": p["title"], "abstract": p["abs"][:600]}
        return {**p, "attri": attri}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        enriched_papers = list(pool.map(_extract_attri, pool_papers))
    print(f"[SurveyX] {topic[:36]}: extracted {len(enriched_papers)} AttributeTrees", flush=True)

    # 2. Primary Outline (SurveyX outline_generator/write_primary_outline.md)
    paper_list_json = json.dumps(
        [f"Title: {p['title']}; Abstract: {p['abs'][:400]}." for p in enriched_papers[:50]],
        ensure_ascii=False,
        indent=2,
    )
    prim_prompt = _render_sx_prompt(
        "outline_generator/write_primary_outline.md",
        keyword=topic,
        topic=topic,
        paper_list=paper_list_json,
    )
    primary_dic: dict[str, Any] | None = None
    for _ in range(4):
        try:
            cand = _parse_json_any(api_fast.chat(prim_prompt, temperature=0.2, max_tokens=4096))
            if isinstance(cand, dict) and isinstance(cand.get("sections"), list) and len(cand["sections"]) >= 3:
                primary_dic = cand
                break
        except Exception:
            continue
    if primary_dic is None:
        raise RuntimeError(f"SurveyX primary outline failed for {topic}")

    survey_title = str(primary_dic.get("title") or topic).strip()
    prim_sections = primary_dic["sections"]
    print(f"[SurveyX] {topic[:36]}: primary outline ({len(prim_sections)} sections)", flush=True)
    plain_outline_str = "\n".join(
        f"{i}. {s.get('section title') or s.get('title')}: {s.get('description', '')}"
        for i, s in enumerate(prim_sections, 1)
    )

    # 3. Mount papers on primary outline (outline_generator/mout_paper_on_plain_outline.md)
    def _mount_primary(p: dict[str, Any]) -> list[dict[str, Any]]:
        prompt = _render_sx_prompt(
            "outline_generator/mout_paper_on_plain_outline.md",
            outlines=plain_outline_str,
            paper=json.dumps({"bib_name": p["bib_name"], "title": p["title"], "attri": p["attri"]}, ensure_ascii=False)[:2200],
        )
        try:
            res = _parse_json_any(api_fast.chat(prompt, temperature=0.1, max_tokens=1024))
            if isinstance(res, list):
                return [x for x in res if isinstance(x, dict) and "section number" in x]
        except Exception:
            pass
        return []

    clue_record: dict[str, list[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for mounts in pool.map(_mount_primary, enriched_papers):
            for m in mounts:
                snum = str(m.get("section number", "")).strip()
                info = str(m.get("information") or m.get("key information") or "").strip()
                if snum and info:
                    clue_record.setdefault(snum, []).append(info[:400])

    # 4. Secondary Outline + Deduplicate + Reorganize
    def _gen_secondary(idx_sec: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        i, sec = idx_sec
        st = str(sec.get("section title") or sec.get("title") or f"Section {i}").strip()
        sd = str(sec.get("description") or "").strip()
        if "conclusion" in st.lower():
            return {"section title": st, "description": sd, "subsections": []}
        clues = "\n".join(clue_record.get(str(i), [])[:25]) or paper_list_json[:3000]
        prompt = _render_sx_prompt(
            "outline_generator/write_secondary_outline.md",
            keyword=topic,
            topic=topic,
            primary_outlines=plain_outline_str,
            outline_title=st,
            outline_desc=sd,
            paper=clues,
        )
        for _ in range(3):
            try:
                obj = _parse_json_any(api_fast.chat(prompt, temperature=0.2, max_tokens=3072))
                if isinstance(obj, dict) and isinstance(obj.get("subsections"), list):
                    return obj
            except Exception:
                continue
        return {"section title": st, "description": sd, "subsections": []}

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        sec_outlines = list(pool.map(_gen_secondary, list(enumerate(prim_sections, 1))))

    sub_titles_flat = "\n".join(
        f"- {sub.get('subsection title') or sub.get('title', '')}"
        for sec in sec_outlines
        for sub in (sec.get("subsections") or [])
        if isinstance(sub, dict)
    )
    final_sections = sec_outlines
    if sub_titles_flat.strip():
        try:
            dedup = api_fast.chat(
                _render_sx_prompt("outline_generator/deduplicate_subsection.md", secondary_outlines=sub_titles_flat),
                temperature=0.1,
                max_tokens=3072,
            )
            reorg_raw = api_fast.chat(
                _render_sx_prompt(
                    "outline_generator/reorganize_outline.md",
                    primary_outlines=plain_outline_str,
                    secondary_outlines=dedup,
                ),
                temperature=0.1,
                max_tokens=4096,
            )
            reorg_obj = _parse_json_any(reorg_raw)
            if isinstance(reorg_obj, dict) and isinstance(reorg_obj.get("sections"), list) and len(reorg_obj["sections"]) >= 3:
                final_sections = reorg_obj["sections"]
                survey_title = str(reorg_obj.get("title") or survey_title).strip()
        except Exception:
            pass

    # Build numbered full outline text & flat drafting tasks
    full_outline_lines = [f"Title: {survey_title}"]
    tasks: list[tuple[str, int, int, str, str, str]] = []
    for s_idx, sec in enumerate(final_sections, 1):
        st = str(sec.get("section title") or sec.get("title") or f"Section {s_idx}").strip()
        sd = str(sec.get("description") or "").strip()
        full_outline_lines.append(f"{s_idx}. {st}: {sd}")
        subs = [sub for sub in (sec.get("subsections") or []) if isinstance(sub, dict)][:4]
        if subs:
            for sub_idx, sub in enumerate(subs, 1):
                sub_t = str(sub.get("subsection title") or sub.get("title") or f"Subsection {s_idx}.{sub_idx}").strip()
                sub_d = str(sub.get("description") or "").strip()
                sec_num = f"{s_idx}.{sub_idx}"
                full_outline_lines.append(f"  {sec_num} {sub_t}: {sub_d}")
                tasks.append((sec_num, s_idx, sub_idx, st, sub_t, sub_d))
        else:
            tasks.append((str(s_idx), s_idx, 0, st, st, sd))
    full_outline_str = "\n".join(full_outline_lines)
    print(f"[SurveyX] {topic[:36]}: final outline ({len(tasks)} subsections); mounting trees", flush=True)

    # 5. Mount AttributeTrees onto final outline (content_generator/mount_tree_on_outlines.md)
    def _mount_tree(p: dict[str, Any]) -> list[tuple[str, dict[str, Any], str]]:
        prompt = _render_sx_prompt(
            "content_generator/mount_tree_on_outlines.md",
            outlines=full_outline_str,
            paper=json.dumps({"bib_name": p["bib_name"], "title": p["title"], "attri": p["attri"]}, ensure_ascii=False)[:2200],
        )
        out_m: list[tuple[str, dict[str, Any], str]] = []
        try:
            res = _parse_json_any(api_fast.chat(prompt, temperature=0.1, max_tokens=1024))
            if isinstance(res, list):
                for item in res:
                    if isinstance(item, dict) and "section number" in item:
                        snum = str(item["section number"]).strip()
                        kinfo = str(item.get("key information") or item.get("information") or p["abs"][:400]).strip()
                        out_m.append((snum, p, kinfo))
        except Exception:
            pass
        return out_m

    sec_to_papers: dict[str, list[tuple[dict[str, Any], str]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for triples in pool.map(_mount_tree, enriched_papers):
            for snum, p, kinfo in triples:
                sec_to_papers.setdefault(snum, []).append((p, kinfo))

    # Build global bib_name -> ref number map across all papers we might cite
    global_refs: list[dict[str, Any]] = []
    title_to_gno: dict[str, int] = {}
    bib_to_global: dict[str, int] = {}
    ref_lock = threading.Lock()

    def _register_paper(p: dict[str, Any], bib_name: str | None = None) -> tuple[str, int]:
        with ref_lock:
            tkey = p["title"].lower().strip()
            if tkey not in title_to_gno:
                title_to_gno[tkey] = len(global_refs) + 1
                global_refs.append(p)
            gno = title_to_gno[tkey]
            bn = bib_name or p.get("bib_name") or f"ref_{gno:03d}"
            bib_to_global[bn] = gno
            return bn, gno

    for p in enriched_papers:
        _register_paper(p, p["bib_name"])

    # 6. Content Generation + Section Rewriter (fulfill_content.md + rewrite_section_with_compressed_context.md)
    def _write_and_refine(task: tuple[str, int, int, str, str, str]) -> tuple[tuple[str, int, int, str, str, str], str]:
        sec_num, s_idx, sub_idx, sec_t, sub_t, sub_d = task
        mounted = list(sec_to_papers.get(sec_num, []))
        seen_titles = {p["title"].lower().strip() for p, _ in mounted}
        # Backfill with BM25 if fewer than 10 mounted papers
        if len(mounted) < 10 and "conclusion" not in sub_t.lower():
            extra_ids = db.get_ids_from_query(f"{topic} {sec_t} {sub_t} {sub_d}", num=15)
            for ep in db.get_paper_info_from_ids(extra_ids):
                tk = ep["title"].lower().strip()
                if tk in seen_titles:
                    continue
                seen_titles.add(tk)
                bn, _ = _register_paper(ep)
                mounted.append(({**ep, "bib_name": bn}, ep["abs"][:500]))
                if len(mounted) >= 14:
                    break

        papers_block = "\n".join(
            f"- bib_name: {p['bib_name']} | Title: {p['title']} ({p.get('year', '')})\n  Key info: {kinfo[:550]}"
            for p, kinfo in mounted[:18]
        )
        draft_prompt = _render_sx_prompt(
            "content_generator/fulfill_content.md",
            topic=topic,
            outlines=full_outline_str,
            content="(Writing this section now; maintain coherence with the overall survey outline.)",
            papers=papers_block or "(Synthesize across the survey sections.)",
            section_title=f"{sec_num} {sub_t}",
            section_desc=sub_d or sec_t,
        )
        raw_draft = api_write.chat(draft_prompt, temperature=0.3, max_tokens=6144)
        # SurveyX Post-Refine (section_rewriter/rewrite_section_with_compressed_context.md)
        try:
            refine_prompt = _render_sx_prompt(
                "section_rewriter/rewrite_section_with_compressed_context.md",
                context=f"Survey topic: {topic}. Section {sec_num} ({sub_t}) within {sec_t}. Preserve all \\cite{{...}} keys verbatim.",
                content=raw_draft,
            )
            refined = api_write.chat(refine_prompt, temperature=0.2, max_tokens=6144)
            if len(refined.split()) >= max(150, int(0.6 * len(raw_draft.split()))):
                raw_draft = refined
        except Exception:
            pass
        return task, raw_draft

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        written = list(pool.map(_write_and_refine, tasks))
    print(f"[SurveyX] {topic[:36]}: drafted & refined {len(written)} subsections", flush=True)

    # Assemble Markdown body
    body_parts: list[str] = []
    cur_sec_idx = None
    for (sec_num, s_idx, sub_idx, sec_t, sub_t, _), raw_sec in written:
        if s_idx != cur_sec_idx:
            body_parts.append(f"\n## {s_idx}. {sec_t}\n")
            cur_sec_idx = s_idx
        if sub_idx > 0:
            body_parts.append(f"\n### {s_idx}.{sub_idx} {sub_t}\n")
        body_parts.append(_latex_body_to_markdown(raw_sec, bib_to_global) + "\n")

    mainbody_md = "\n".join(body_parts)
    # 7. Abstract (content_generator/write_abstract.md)
    abstract_text = ""
    try:
        abs_raw = api_fast.chat(
            _render_sx_prompt("content_generator/write_abstract.md", topic=topic, mainbody_raw=mainbody_md[:16000]),
            temperature=0.2,
            max_tokens=1024,
        )
        m = re.search(r"<abstract>(.*?)</abstract>", abs_raw, flags=re.DOTALL | re.IGNORECASE)
        abstract_text = (m.group(1) if m else abs_raw).strip()
    except Exception:
        pass

    md_parts = [f"# {survey_title}\n"]
    if abstract_text:
        md_parts.append(f"## Abstract\n\n{abstract_text}\n")
    md_parts.append(mainbody_md)
    md_parts.append("\n## References\n")
    for idx, p in enumerate(global_refs, 1):
        url_part = f" ({p['url']})" if p.get("url") else ""
        md_parts.append(f"[{idx}] {p['title']}. {p.get('year', '')}{url_part}")

    survey_md = "\n".join(md_parts) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(survey_md, encoding="utf-8")
    usage = _merge_usage(api_fast, api_write)
    meta = {"baseline": "surveyx", "topic": topic, "model": model, "words": len(survey_md.split()), "usage": usage}
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _parse_lira_outline(outline_text: str) -> list[dict[str, Any]]:
    """Parse LiRA `# Section` / `## Subsection` outline into ordered writing units."""
    # Strip leading ## THOUGHTS block if emitted by FIX_OUTLINE_PROMPT
    cleaned = re.sub(r"(?is)^.*?##\s*THOUGHTS\b.*?(?=\n#\s+)", "", outline_text).strip()
    sections: list[dict[str, Any]] = []
    cur_h1: dict[str, Any] | None = None
    cur_node: dict[str, Any] | None = None
    for raw_ln in cleaned.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.lower() in ("<format>", "</format>"):
            continue
        m1 = re.match(r"^#\s+(.+)$", ln)
        m2 = re.match(r"^##\s+(.+)$", ln)
        if m1 and not ln.startswith("##"):
            title = m1.group(1).strip().strip("#").strip()
            if title.lower() == "thoughts":
                cur_node = None
                continue
            cur_h1 = {"title": title, "desc": "", "subsections": []}
            sections.append(cur_h1)
            cur_node = cur_h1
        elif m2 and not ln.startswith("###"):
            title = m2.group(1).strip().strip("#").strip()
            if title.lower() == "thoughts":
                cur_node = None
                continue
            if cur_h1 is None:
                cur_h1 = {"title": title, "desc": "", "subsections": []}
                sections.append(cur_h1)
                cur_node = cur_h1
            else:
                sub = {"title": title, "desc": ""}
                cur_h1["subsections"].append(sub)
                cur_node = sub
        elif cur_node is not None:
            cur_node["desc"] = (cur_node["desc"] + " " + ln).strip()
    return sections


def _run_lira_topic(
    *,
    topic: str,
    db: FrozenPaperDB,
    model: str,
    api_key: str,
    api_url: str,
    out_md: Path,
    meta_json: Path,
    classes: tuple[Any, Any] | None = None,
) -> dict[str, Any]:
    """Official LiRA multi-agent workflow (`baselines/LiRA/src/prompts`):
    Researcher -> Outline Writer + Reviewer Reflection -> Content Writer + Reviewer Reflection -> Editor.
    """
    lira_root = str(REPO_ROOT / "external/baselines/LiRA")
    if lira_root not in sys.path:
        sys.path.insert(0, lira_root)
    from src.prompts.research import ABSTRACT_ANALYSIS_PROMPT, RESEARCHER_PROMPT  # type: ignore
    from src.prompts.write import (  # type: ignore
        DRAFT_OUTLINE_PROMPT,
        FIX_CONTENT_PROMPT,
        FIX_OUTLINE_PROMPT,
        MERGE_OUTLINES_PROMPT,
        WRITE_CONCLUSION_PROMPT,
        WRITE_CONTENT_PROMPT,
        WRITE_TITLE_ABSTRACT_PROMPT,
        WRITER_PROMPT,
    )
    from src.prompts.review import REVIEW_ABSTRACT, REVIEW_DRAFT, REVIEW_OUTLINE, REVIEW_PROMPT  # type: ignore
    from src.prompts.edit import EDITOR_PROMPT, PAPER_EDIT_PROMPT  # type: ignore

    api_fast = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=True)
    api_write = StreamingAPIModel(model, api_key, api_url, max_workers=4, disable_thinking=False)

    top_ids = db.get_ids_from_query(topic, num=min(50, len(db.records)), shuffle=False)
    pool_papers = db.get_paper_info_from_ids(top_ids)

    # 1. Researcher Agent: analyze each abstract
    res_sys = RESEARCHER_PROMPT.format(REVIEW_TOPIC=topic)

    def _analyze_paper(p: dict[str, str]) -> tuple[dict[str, str], str]:
        prompt = res_sys + "\n\n" + ABSTRACT_ANALYSIS_PROMPT.format(
            PAPER_CONTENT=f"Title: {p['title']}\nAbstract: {p['abs'][:1400]}"
        )
        try:
            analysis = api_fast.chat(prompt, temperature=0.1, max_tokens=1024)
        except Exception:
            analysis = f"## MAIN FINDINGS\n1. {p['abs'][:500]}"
        return p, analysis

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        analyzed = list(pool.map(_analyze_paper, pool_papers))
    analysis_by_id = {p["id"]: f"### Title: {p['title']}\n{an[:1000]}" for p, an in analyzed}

    # 2. Outline Writer + Reviewer Reflection
    writer_sys = WRITER_PROMPT
    reviewer_sys = REVIEW_PROMPT + "\n" + REVIEW_ABSTRACT
    half = max(1, len(analyzed) // 2)
    chunks = [analyzed[:half], analyzed[half:]] if len(analyzed) > 25 else [analyzed]
    draft_outlines: list[str] = []
    for ch in chunks:
        blob = "\n\n".join(f"Paper: {p['title']}\n{an[:650]}" for p, an in ch)
        p_out = writer_sys + "\n\n" + DRAFT_OUTLINE_PROMPT.format(
            REVIEW_TOPIC=topic, NUM_SECTIONS=6, NUM_SUBSECTIONS=3, PAPER_ANALYSES=blob
        )
        draft_outlines.append(api_write.chat(p_out, temperature=0.3, max_tokens=4096))

    merged_outline = api_write.chat(
        writer_sys + "\n\n" + MERGE_OUTLINES_PROMPT.format(
            REVIEW_TOPIC=topic,
            NUM_SECTIONS=6,
            NUM_SUBSECTIONS=3,
            OUTLINES="\n\n===\n\n".join(draft_outlines),
        ),
        temperature=0.3,
        max_tokens=4096,
    )
    outline_review = api_fast.chat(
        reviewer_sys + "\n\n" + REVIEW_OUTLINE.format(REVIEW_TOPIC=topic, CONTENT=merged_outline),
        temperature=0.1,
        max_tokens=2048,
    )
    if re.search(r"##\s*SUFFICIENT\s*\n\s*no\b", outline_review, flags=re.IGNORECASE):
        fixed = api_write.chat(
            writer_sys
            + "\n\nPrevious outline:\n"
            + merged_outline
            + "\n\nReviewer feedback:\n"
            + outline_review
            + "\n\n"
            + FIX_OUTLINE_PROMPT.format(
                REVIEW_TOPIC=topic,
                NUM_SECTIONS=6,
                NUM_SUBSECTIONS=3,
                OUTLINES="\n\n===\n\n".join(draft_outlines)[:8000],
            ),
            temperature=0.3,
            max_tokens=4096,
        )
        if len(_parse_lira_outline(fixed)) >= 3:
            merged_outline = fixed

    parsed_secs = _parse_lira_outline(merged_outline)
    if len(parsed_secs) < 2:
        raise RuntimeError(f"LiRA outline parsing failed for {topic}")

    # Flatten into writing units (excluding Conclusion, which LiRA writes via WRITE_CONCLUSION_PROMPT)
    units: list[tuple[int, int, str, str, str]] = []
    for s_idx, sec in enumerate(parsed_secs, 1):
        st = sec["title"]
        if "conclusion" in st.lower():
            continue
        subs = sec.get("subsections") or []
        if subs:
            for sub_idx, sub in enumerate(subs, 1):
                units.append((s_idx, sub_idx, st, sub["title"], sub["desc"]))
        else:
            units.append((s_idx, 0, st, st, sec["desc"]))

    # 3. Content Writer per unit
    def _gather_analyses(sec_t: str, sub_t: str, desc: str) -> str:
        cited_raw = re.findall(r"\[([^\]]+)\]", desc)
        ids: list[str] = []
        for grp in cited_raw:
            for piece in re.split(r"[|;]", grp):
                piece = piece.strip()
                if len(piece) >= 6:
                    ids.append(db._match_citation_to_id(piece))
        ids.extend(db.get_ids_from_query(f"{topic} {sec_t} {sub_t} {desc}", num=16))
        uniq = list(dict.fromkeys(ids))[:16]
        blocks = []
        for pid in uniq:
            if pid in analysis_by_id:
                blocks.append(analysis_by_id[pid])
            elif pid in db.by_id:
                p = db.by_id[pid]
                blocks.append(f"### Title: {p['title']}\nAbstract: {p['abs'][:650]}")
        return "\n\n".join(blocks)

    def _draft_unit(u: tuple[int, int, str, str, str]) -> tuple[tuple[int, int, str, str, str], str, str]:
        s_idx, sub_idx, sec_t, sub_t, desc = u
        pa = _gather_analyses(sec_t, sub_t, desc)
        prompt = writer_sys + "\n\n" + WRITE_CONTENT_PROMPT.format(
            SECTION_TITLE=sub_t,
            SECTION_DESCRIPTION=desc or sec_t,
            HEADER_HIGH_LEVEL=sec_t if sub_idx > 0 else topic,
            PAPER_ANALYSES=pa,
            SECTION_LEN=600,
        )
        txt = api_write.chat(prompt, temperature=0.3, max_tokens=4096)
        txt = re.sub(r"^\s*#+\s+[^\n]+\n*", "", txt.strip()).strip()
        return u, txt, pa

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        drafted_units = list(pool.map(_draft_unit, units))

    # Reviewer critique on draft + 1 revision pass on flagged sections
    assembled_preview = "\n\n".join(
        f"## {sub_t}\n{txt[:1400]}" for (_, _, _, sub_t, _), txt, _ in drafted_units
    )[:24000]
    draft_review = api_fast.chat(
        reviewer_sys + "\n\n" + REVIEW_DRAFT.format(REVIEW_TOPIC=topic, CONTENT=assembled_preview),
        temperature=0.1,
        max_tokens=2048,
    )
    if re.search(r"##\s*SUFFICIENT\s*\n\s*no\b", draft_review, flags=re.IGNORECASE):
        def _revise_unit(item: tuple[tuple[int, int, str, str, str], str, str]) -> tuple[tuple[int, int, str, str, str], str]:
            u, txt, pa = item
            s_idx, sub_idx, sec_t, sub_t, desc = u
            prompt = (
                writer_sys
                + "\n\nPrevious draft:\n"
                + txt
                + "\n\nReviewer feedback:\n"
                + draft_review
                + "\n\n"
                + FIX_CONTENT_PROMPT.format(
                    SECTION_TITLE=sub_t,
                    SECTION_DESCRIPTION=desc or sec_t,
                    HEADER_HIGH_LEVEL=sec_t if sub_idx > 0 else topic,
                    PAPER_ANALYSES=pa,
                    SECTION_LEN=600,
                )
            )
            try:
                rev = api_write.chat(prompt, temperature=0.25, max_tokens=4096)
                rev = re.sub(r"(?is)^.*?##\s*THOUGHTS\b.*?(?=\n#\s+)", "", rev).strip()
                rev = re.sub(r"^\s*#+\s+[^\n]+\n*", "", rev).strip()
                if len(rev.split()) >= max(150, int(0.6 * len(txt.split()))):
                    return u, rev
            except Exception:
                pass
            return u, txt

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            revised_units = list(pool.map(_revise_unit, drafted_units))
    else:
        revised_units = [(u, txt) for u, txt, _ in drafted_units]

    # 4. Editor Agent polish per major H1 section + Conclusion + Title/Abstract
    by_h1: list[tuple[int, str, list[tuple[int, str, str]]]] = []
    h1_map: dict[int, tuple[int, str, list[tuple[int, str, str]]]] = {}
    for (s_idx, sub_idx, sec_t, sub_t, _), txt in revised_units:
        if s_idx not in h1_map:
            entry = (s_idx, sec_t, [])
            h1_map[s_idx] = entry
            by_h1.append(entry)
        h1_map[s_idx][2].append((sub_idx, sub_t, txt))

    def _edit_h1(entry: tuple[int, str, list[tuple[int, str, str]]]) -> str:
        s_idx, sec_t, subs = entry
        sec_md = [f"## {s_idx}. {sec_t}\n"]
        for sub_idx, sub_t, txt in subs:
            if sub_idx > 0:
                sec_md.append(f"\n### {s_idx}.{sub_idx} {sub_t}\n")
            sec_md.append(txt + "\n")
        raw_h1 = "\n".join(sec_md)
        try:
            ed = api_write.chat(
                EDITOR_PROMPT
                + "\n\nEdit ONLY the single survey section below (do NOT invent a paper title or Abstract; keep the `##` section heading and `###` subsection headings).\n\n"
                + PAPER_EDIT_PROMPT.format(DRAFT_PAPER=raw_h1),
                temperature=0.2,
                max_tokens=6144,
            )
            # Strip any accidental `# Abstract` / `# Title` preamble before the section heading
            ed = re.sub(r"(?is)^.*?^\s*#+\s*(?:\d+\.?\s+)?" + re.escape(sec_t[:24]), f"## {s_idx}. {sec_t[:24]}", ed.replace("===", "").strip(), count=1, flags=re.M)
            # Remove any leftover stray `# Abstract` blocks
            ed = re.sub(r"(?ims)^\s*#\s*Abstract\s*\n.*?(?=^\s*#{1,3}\s+|\Z)", "", ed).strip()
            # Normalize single-# headings inside a section to ## / ###
            norm_lines = []
            for ln in ed.splitlines():
                if re.match(r"^#\s+\d+\.\d+", ln):
                    norm_lines.append("### " + ln[2:].strip())
                elif re.match(r"^##\s+\d+\.\d+", ln):
                    norm_lines.append("### " + ln[3:].strip())
                elif re.match(r"^#\s+", ln):
                    norm_lines.append("## " + ln[2:].strip())
                else:
                    norm_lines.append(ln)
            ed = "\n".join(norm_lines).strip()
            if len(ed.split()) >= max(200, int(0.65 * len(raw_h1.split()))):
                if not re.match(r"^##\s+", ed):
                    ed = f"## {s_idx}. {sec_t}\n\n" + ed
                return ed
        except Exception:
            pass
        return raw_h1

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        edited_sections = list(pool.map(_edit_h1, by_h1))

    full_body_titles = "\n\n".join(edited_sections)
    concl = api_write.chat(
        writer_sys + "\n\n" + WRITE_CONCLUSION_PROMPT.format(REVIEW_CONTENT=full_body_titles[:22000]),
        temperature=0.25,
        max_tokens=2048,
    )
    concl = re.sub(r"^\s*#+\s*Conclusion\s*\n*", "", concl.strip(), flags=re.IGNORECASE).strip()

    ta_raw = api_fast.chat(
        writer_sys + "\n\n" + WRITE_TITLE_ABSTRACT_PROMPT.format(REVIEW_CONTENT=full_body_titles[:18000]),
        temperature=0.2,
        max_tokens=1024,
    )
    m_t = re.search(r"#\s*Title\s*\n+([^\n#]+)", ta_raw, flags=re.IGNORECASE)
    m_a = re.search(r"#\s*Abstract\s*\n+(.+)$", ta_raw, flags=re.DOTALL | re.IGNORECASE)
    survey_title = m_t.group(1).strip() if m_t else topic
    abstract_text = m_a.group(1).strip() if m_a else ""

    # Resolve [TITLE_1 | TITLE_2] -> [1, 2] + ## References (matching LiRA adjust_review)
    global_refs: list[dict[str, Any]] = []
    id_to_gno: dict[str, int] = {}

    def _replace_title_cites(m: re.Match[str]) -> str:
        inner = m.group(1).strip()
        if not inner or len(inner) < 4:
            return m.group(0)
        # Skip markdown link syntax like [text](url) or numeric already
        pieces = [x.strip() for x in re.split(r"[|;]", inner) if x.strip()]
        nums: list[str] = []
        for piece in pieces:
            pid = db._match_citation_to_id(piece)
            if not pid or pid not in db.by_id:
                continue
            if pid not in id_to_gno:
                id_to_gno[pid] = len(global_refs) + 1
                global_refs.append(db.by_id[pid])
            nums.append(str(id_to_gno[pid]))
        return "[" + ", ".join(dict.fromkeys(nums)) + "]" if nums else ""

    norm_body = re.sub(r"\[([^\[\]]{4,320})\](?!\()", _replace_title_cites, full_body_titles)
    md_parts = [f"# {survey_title}\n"]
    if abstract_text:
        md_parts.append(f"## Abstract\n\n{abstract_text}\n")
    md_parts.append(norm_body)
    md_parts.append(f"\n## {len(edited_sections) + 1}. Conclusion\n\n{concl}\n")
    md_parts.append("\n## References\n")
    for idx, p in enumerate(global_refs, 1):
        url_part = f" ({p['url']})" if p.get("url") else ""
        md_parts.append(f"[{idx}] {p['title']}. {p.get('year', '')}{url_part}")

    survey_md = "\n".join(md_parts) + "\n"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(survey_md, encoding="utf-8")
    usage = _merge_usage(api_fast, api_write)
    meta = {"baseline": "lira", "topic": topic, "model": model, "words": len(survey_md.split()), "usage": usage}
    meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baselines", default="autosurvey,surveygen,surveyforge,surveyx,lira")
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--gen-api-url", default="", help="Override generation OpenAI-compatible base_url (e.g. http://127.0.0.1:8001/v1)")
    ap.add_argument("--gen-api-key", default="", help="Override generation API key (e.g. EMPTY for local sglang/vllm)")
    ap.add_argument("--judge-model", default="kimi-k3.1-pro")
    ap.add_argument("--topic-ids", default="", help="Comma-separated 1..15 subset (default: all 15)")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--seed-papers-root", default=str(SEED_ROOT_DEFAULT))
    ap.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    ap.add_argument(
        "--output-root",
        default=str(REPO_ROOT / "outputs/baselines_glm53_15topics_20261217"),
    )
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    env_vals = dotenv_values(args.env_file) if os.path.isfile(args.env_file) else {}
    judge_api_key = os.getenv("WRITER_API_KEY") or env_vals.get("WRITER_API_KEY") or ""
    judge_api_url = os.getenv("WRITER_BASE_URL") or env_vals.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1"
    api_url = args.gen_api_url.strip() or judge_api_url
    api_key = args.gen_api_key.strip() or ("EMPTY" if args.gen_api_url.strip() else judge_api_key)
    if not api_key:
        raise SystemExit("Missing API key")

    seed_map = _discover_seed_papers(Path(args.seed_papers_root))
    selected_ids = (
        {int(x.strip()) for x in args.topic_ids.split(",") if x.strip()}
        if args.topic_ids.strip()
        else {idx for idx, _, _ in DEEPSURVEY_15_TOPICS}
    )
    baselines = [b.strip().lower() for b in args.baselines.split(",") if b.strip()]
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    runners = {
        "autosurvey": _run_autosurvey_topic,
        "surveygen": _run_surveygen_topic,
        "surveyforge": _run_surveyforge_topic,
        "surveyx": _run_surveyx_topic,
        "lira": _run_lira_topic,
    }

    for bname in baselines:
        if bname not in runners:
            print(f"[SKIP unknown baseline] {bname}", flush=True)
            continue
        b_dir = out_root / f"{bname}_{args.model.replace('.', '_')}"
        gen_dir = b_dir / "generated"
        meta_dir = b_dir / "meta"
        gen_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n================ BASELINE: {bname} ({args.model}) ================", flush=True)
        arm_classes: tuple[Any, Any] | None = None
        if bname == "autosurvey":
            arm_classes = _load_src_agents(
                str(REPO_ROOT / "external/baselines/AutoSurvey"),
                patch_sf_filter=False,
            )
        elif bname == "surveyforge":
            arm_classes = _load_src_agents(
                str(REPO_ROOT / "external/baselines/SurveyForge/code"),
                patch_sf_filter=True,
            )

        def _one_topic(item: tuple[int, str, str]) -> dict[str, Any]:
            t_idx, domain, topic = item
            out_md = gen_dir / f"{topic}.md"
            meta_json = meta_dir / f"{t_idx:02d}_{re.sub(r'[^a-z0-9]+', '_', topic.lower()).strip('_')[:48]}.json"
            if out_md.is_file() and out_md.stat().st_size > 2000:
                print(f"[REUSE] {bname} | #{t_idx:02d} {topic}", flush=True)
                return {"topic_idx": t_idx, "topic": topic, "status": "reused"}
            seed_path = seed_map.get(topic.lower())
            if not seed_path or not seed_path.is_file():
                return {"topic_idx": t_idx, "topic": topic, "status": "missing_seed_papers"}
            records = _load_papers_jsonl(seed_path)
            db = FrozenPaperDB(records)
            t0 = time.time()
            print(f"[START] {bname} | #{t_idx:02d} ({domain}) {topic} (pool={len(records)})", flush=True)
            try:
                meta = runners[bname](
                    topic=topic,
                    db=db,
                    model=args.model,
                    api_key=api_key,
                    api_url=api_url,
                    out_md=out_md,
                    meta_json=meta_json,
                    classes=arm_classes,
                )
                elapsed = round(time.time() - t0, 1)
                print(
                    f"[DONE ok] {bname} | #{t_idx:02d} {topic} ({elapsed}s, words={meta['words']}, tok={meta['usage']['total_tokens']})",
                    flush=True,
                )
                return {"topic_idx": t_idx, "topic": topic, "status": "ok", "elapsed": elapsed, **meta}
            except Exception as exc:
                elapsed = round(time.time() - t0, 1)
                print(f"[DONE err] {bname} | #{t_idx:02d} {topic} ({elapsed}s): {type(exc).__name__}: {exc}", flush=True)
                return {"topic_idx": t_idx, "topic": topic, "status": f"error: {type(exc).__name__}: {exc}", "elapsed": elapsed}

        todo = [x for x in DEEPSURVEY_15_TOPICS if x[0] in selected_ids]
        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            for r in pool.map(_one_topic, todo):
                results.append(r)
        (b_dir / "generation_summary.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Immediately score this baseline with Kimi-k3.1-Pro DeepSurvey Rubric!
        if not args.skip_eval and any(gen_dir.glob("*.md")):
            eval_out = b_dir / "eval_kimi" / "deepsurvey"
            eval_out.mkdir(parents=True, exist_ok=True)
            print(f"[EVAL START] {bname} -> {args.judge_model}", flush=True)
            eval_code = f"""
import os, sys
sys.path.insert(0, '${SEER_REPO_ROOT}/experiments/review_audit_20261214')
sys.path.insert(0, str(REPO_ROOT / 'external' / 'survey_eval'))
import deepsurvey_rubric_eval as ds_eval
from run_baseline_kimi_eval import _streaming_call_api
ds_eval.call_api = _streaming_call_api
sys.argv = [
    'deepsurvey_rubric_eval.py',
    '--survey-dir', {str(gen_dir)!r},
    '--output-dir', {str(eval_out)!r},
    '--model', {args.judge_model!r},
    '--api-key', os.environ['WRITER_API_KEY'],
    '--api-url', os.environ['WRITER_BASE_URL'],
    '--concurrency', '3',
]
ds_eval.main()
"""
            sub_env = dict(os.environ)
            sub_env["WRITER_API_KEY"] = judge_api_key
            sub_env["WRITER_BASE_URL"] = judge_api_url
            proc = subprocess.run([sys.executable, "-c", eval_code], env=sub_env, check=False)
            print(f"[EVAL DONE] {bname} rc={proc.returncode}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
