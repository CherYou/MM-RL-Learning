#!/usr/bin/env python3
"""Incremental RACE (gemini-2.5-pro) + FACT (gemini-2.5-flash + Jina) evaluator & watcher
for the 20-task (10 zh + 10 en) SEER DeepResearch Bench rerun.

Runs against an isolated copy of the official DeepResearch-Bench evaluator under
`<output_root>/drb_eval_gemini25` (without modifying historical benchmark directories),
reads credentials from `<output_root>/.eval_judge.env` + `SEER/.env`, caches RACE and
per-task FACT results incrementally, and continuously writes `LIVE_EVAL_SUMMARY.json`
and `LIVE_EVAL_SUMMARY.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
ORIG_DRB_DIR = REPO_ROOT / 'external' / 'deep_research_bench'
DEFAULT_OUT_ROOT = REPO_ROOT / "outputs" / "deepresearch_bench_10zh_10en_20261221"

SET_A_IDS = {10, 19, 20, 23, 49, 56, 71, 76, 88, 97}
SET_A9_IDS = {10, 20, 23, 49, 56, 71, 76, 88, 97}
SET_B_IDS = {7, 8, 13, 29, 39, 62, 72, 89, 93, 95}
ALL_20_IDS = SET_A_IDS | SET_B_IDS

ARMS = (
    ("seer_glm_5_3_flash", "SEER (GLM-5.3-Flash)"),
    ("seer_deepseek_v4_1_flash", "SEER (DeepSeek-V4.1-Flash)"),
)


def _load_env_file(path: Path) -> dict[str, str]:
    kv: dict[str, str] = {}
    if not path.is_file():
        return kv
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        kv[k.strip()] = v.strip().strip('"').strip("'")
    return kv


def _prepare_eval_workdir(eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "prompt"):
        dst = eval_dir / sub
        if not dst.exists():
            dst.symlink_to(ORIG_DRB_DIR / sub)
    race_dst = eval_dir / "deepresearch_bench_race.py"
    if not race_dst.is_file():
        shutil.copy2(ORIG_DRB_DIR / "deepresearch_bench_race.py", race_dst)
    utils_dst = eval_dir / "utils"
    if not utils_dst.is_dir():
        shutil.copytree(ORIG_DRB_DIR / "utils", utils_dst)

    # Patch isolated utils/api.py:
    # 1. Decode SSE lines strictly from raw UTF-8 bytes (decode_unicode=False -> .decode('utf-8'))
    #    to avoid requests defaulting text/event-stream to ISO-8859-1 and splitting UTF-8 Chinese
    #    bytes containing 0x85 (U+0085 NEL, e.g. 全/内/关/共) mid-chunk!
    # 2. Explicitly pass maxOutputTokens=65536 / max_tokens=65536 and cap thinkingBudget so TTFB
    #    stays safely under the 60s reverse-proxy / egress-proxy idle timeout.
    # 3. Use fresh requests.Session() per retry (8 attempts) for both Gemini and Jina calls.
    api_py = utils_dst / "api.py"
    api_code = '''import json
import os
import random
import time as _time
from typing import Optional, Dict, Any
import requests
import logging

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

API_KEY = os.environ.get("GEMINI_API_KEY", "") or os.environ.get("OPENAI_API_KEY", "")
GEMINI_BASE_URL = (os.environ.get("GEMINI_BASE_URL", "https://judge-gateway.example/v1")).rstrip("/")
if GEMINI_BASE_URL.endswith("/v1"):
    GEMINI_BASE_URL = GEMINI_BASE_URL[:-3]
OPENAI_BASE_URL = (os.environ.get("OPENAI_BASE_URL", "") or f"{GEMINI_BASE_URL}/v1").rstrip("/")
if not OPENAI_BASE_URL.endswith("/v1"):
    OPENAI_BASE_URL = OPENAI_BASE_URL + "/v1"
READ_API_KEY = os.environ.get("JINA_API_KEY", "")
FACT_Model = os.environ.get("FACT_MODEL", "gemini-2.5-flash")
Model = os.environ.get("RACE_MODEL", "gemini-2.5-pro")
DEFAULT_RACE_THINKING_BUDGET = int(os.environ.get("RACE_THINKING_BUDGET", "2560"))
DEFAULT_MAX_OUTPUT_TOKENS = int(os.environ.get("EVAL_MAX_OUTPUT_TOKENS", "65536"))


class AIClient:
    def __init__(self, api_key=None, model=None, thinking_budget=None):
        self.api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("OPENAI_API_KEY", "")
            or API_KEY
        )
        if not self.api_key:
            raise ValueError("API key is required (GEMINI_API_KEY / OPENAI_API_KEY)")
        gbase = (os.environ.get("GEMINI_BASE_URL", "") or GEMINI_BASE_URL).rstrip("/")
        if gbase.endswith("/v1"):
            gbase = gbase[:-3]
        self.gemini_base_url = gbase
        obase = (os.environ.get("OPENAI_BASE_URL", "") or f"{gbase}/v1").rstrip("/")
        if not obase.endswith("/v1"):
            obase = obase + "/v1"
        self.base_url = obase
        self.model = model or Model
        if thinking_budget is None:
            self.thinking_budget = 0 if "flash" in (self.model or "").lower() else DEFAULT_RACE_THINKING_BUDGET
        else:
            # Cap pro thinking budget so TTFB stays safely below 60s gateway timeout
            tb = int(thinking_budget)
            if "flash" in (self.model or "").lower():
                self.thinking_budget = min(tb, 1024)
            else:
                self.thinking_budget = min(tb, DEFAULT_RACE_THINKING_BUDGET) if tb > 0 else 0

    def _call_v1beta_sse(
        self,
        user_prompt: str,
        system_prompt: str,
        model_to_use: str,
        thinking_budget: int,
    ) -> str:
        url = f"{self.gemini_base_url}/v1beta/models/{model_to_use}:streamGenerateContent?alt=sse"
        body: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "maxOutputTokens": DEFAULT_MAX_OUTPUT_TOKENS,
                "thinkingConfig": {"thinkingBudget": max(0, int(thinking_budget))},
            },
        }
        if system_prompt:
            body["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        with requests.Session() as sess:
            resp = sess.post(url, headers=headers, json=body, stream=True, timeout=(25, 360))
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:350]}")
            parts = []
            for raw_b in resp.iter_lines(decode_unicode=False):
                if not raw_b:
                    continue
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                for cand in obj.get("candidates") or []:
                    for part in (cand.get("content") or {}).get("parts") or []:
                        if not part.get("thought") and part.get("text"):
                            parts.append(part["text"])
            text = "".join(parts)
            if not text.strip():
                raise RuntimeError("Empty v1beta streamed content")
            return text

    def _call_openai_sse(
        self,
        user_prompt: str,
        system_prompt: str,
        model_to_use: str,
        use_low_effort: bool = True,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload: Dict[str, Any] = {
            "model": model_to_use,
            "messages": messages,
            "max_tokens": DEFAULT_MAX_OUTPUT_TOKENS,
            "stream": True,
        }
        if use_low_effort and "pro" in model_to_use.lower():
            payload["reasoning_effort"] = "low"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        with requests.Session() as sess:
            resp = sess.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                stream=True,
                timeout=(25, 360),
            )
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:350]}")
            parts = []
            for raw_b in resp.iter_lines(decode_unicode=False):
                if not raw_b:
                    continue
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except Exception:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                txt = delta.get("content")
                if txt:
                    parts.append(txt)
            text = "".join(parts)
            if not text.strip():
                raise RuntimeError("Empty OpenAI streamed content")
            return text

    def generate(self, user_prompt: str, system_prompt: str = "", model: Optional[str] = None) -> str:
        model_to_use = model or self.model
        is_flash = "flash" in (model_to_use or "").lower()
        base_budget = 0 if is_flash else self.thinking_budget
        last_err = None
        for attempt in range(8):
            try:
                # Alternate native v1beta SSE (with explicit thinkingBudget + maxOutputTokens)
                # and OpenAI-compat SSE (UTF-8 decoded + max_tokens=65536). On later retries,
                # lower thinkingBudget to stay safely under 60s gateway TTFB timeout.
                if attempt % 2 == 0:
                    tb = base_budget if attempt < 4 else min(base_budget, 1024)
                    return self._call_v1beta_sse(user_prompt, system_prompt, model_to_use, tb)
                else:
                    return self._call_openai_sse(user_prompt, system_prompt, model_to_use, use_low_effort=(attempt >= 3))
            except Exception as e:
                last_err = str(e)
                wait_s = min(30.0, 3.0 * (attempt + 1) + random.uniform(0.5, 2.5))
                _time.sleep(wait_s)
        raise Exception(f"Failed to generate content: {last_err}")


class WebScrapingJinaTool:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("JINA_API_KEY", "") or READ_API_KEY
        if not self.api_key:
            raise ValueError("JINA_API_KEY is required")

    def _fetch_uncached(self, url: str) -> Dict[str, Any]:
        last_err = None
        jina_url = f"https://r.jinaai.cn/{url}"
        headers = {
            "Accept": "application/json",
            "Authorization": self.api_key,
            "X-Timeout": "60000",
            "X-With-Generated-Alt": "true",
        }
        for attempt in range(3):
            try:
                with requests.Session() as sess:
                    response = sess.get(jina_url, headers=headers, timeout=(20, 75))
                if response.status_code in (429, 500, 502, 503, 504):
                    last_err = f"Jina AI Reader Failed for {url}: {response.status_code}"
                    _time.sleep(2.5 * (attempt + 1))
                    continue
                if response.status_code != 200:
                    raise Exception(f"Jina AI Reader Failed for {url}: {response.status_code}")
                response_dict = response.json()
                data = response_dict.get("data") or {}
                return {
                    "url": data.get("url", url),
                    "title": data.get("title", ""),
                    "description": data.get("description", ""),
                    "content": data.get("content", ""),
                    "publish_time": data.get("publishedTime", "unknown"),
                }
            except Exception as e:
                last_err = str(e)
                if attempt < 2:
                    _time.sleep(2.0 * (attempt + 1))
        logger.error(str(last_err))
        return {"url": url, "content": "", "error": str(last_err)}

    def __call__(self, url: str) -> Dict[str, Any]:
        try:
            import sys as _sys
            from pathlib import Path as _Path
            for _cand in (
                os.environ.get("SEER_REPO_ROOT", ""),
                str(_Path(__file__).resolve().parents[2]),
            ):
                if _cand and _cand not in _sys.path and (_Path(_cand) / "seer" / "utils" / "jina_cache.py").is_file():
                    _sys.path.insert(0, _cand)
            from seer.utils.jina_cache import get_jina_cache
            jcache = get_jina_cache()
            if jcache.enabled():
                raw_holder: Dict[str, Any] = {}
                def _do_fetch(u: str) -> Dict[str, Any]:
                    r = self._fetch_uncached(u)
                    raw_holder["last"] = r
                    return r
                rec = jcache.fetch_or_cache_reader(url, _do_fetch)
                if rec and rec.get("content"):
                    return {
                        "url": rec.get("final_url") or rec.get("url") or url,
                        "title": rec.get("title", ""),
                        "description": rec.get("description", ""),
                        "content": rec.get("content", ""),
                        "publish_time": rec.get("publish_time", "unknown"),
                    }
                if "last" in raw_holder:
                    return raw_holder["last"]
        except Exception:
            pass
        return self._fetch_uncached(url)


_jina_tool: Optional[WebScrapingJinaTool] = None


def scrape_url(url: str) -> Dict[str, Any]:
    global _jina_tool
    if _jina_tool is None:
        _jina_tool = WebScrapingJinaTool()
    return _jina_tool(url)


def call_model(user_prompt: str) -> str:
    client = AIClient(model=FACT_Model, thinking_budget=0)
    return client.generate(user_prompt)
'''
    api_py.write_text(api_code, encoding="utf-8")

    # Harden isolated utils/json_extractor.py against code-block fences inside analysis,
    # trailing commas, unescaped control chars, strings containing braces, and prose
    # containing dimension names in regex fallback.
    je_py = utils_dst / "json_extractor.py"
    je_code = '''import json
import re


def _try_parse_json(candidate: str):
    if not candidate:
        return None
    s = candidate.strip()
    for variant in (s, re.sub(r",\\s*([}\\]])", r"\\1", s)):
        try:
            obj = json.loads(variant, strict=False)
            if isinstance(obj, (dict, list)):
                return json.dumps(obj, ensure_ascii=False)
        except Exception:
            pass
    return None


def _extract_balanced_object(text: str):
    start = text.find("{")
    if start == -1:
        return None
    level = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            level += 1
        elif ch == "}":
            level -= 1
            if level == 0:
                return text[start : i + 1]
    return None


def extract_json_from_markdown(text):
    """Robustly extract JSON from LLM output that may include markdown fences or minor syntax quirks."""
    if not isinstance(text, str) or not text.strip():
        return None

    stripped = text.strip()
    # Method 0: Direct JSON
    if stripped.startswith("{") and stripped.endswith("}"):
        parsed = _try_parse_json(stripped)
        if parsed is not None:
            return parsed

    # Method 1: Fenced ```json ... ``` (prefer outermost closing fence in case prose contains ```)
    if "```json" in text:
        start = text.find("```json") + 7
        for end in (text.rfind("```"), text.find("```", start)):
            if end > start:
                parsed = _try_parse_json(text[start:end])
                if parsed is not None:
                    return parsed

    # Method 2: Any fenced ``` ... ```
    for m in re.finditer(r"```(?:json)?\\s*([\\s\\S]*?)\\s*```", text):
        parsed = _try_parse_json(m.group(1))
        if parsed is not None:
            return parsed

    # Method 3: String-aware balanced outermost curly braces
    bal = _extract_balanced_object(text)
    if bal:
        parsed = _try_parse_json(bal)
        if parsed is not None:
            return parsed

    # Method 4: First '{' to last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        parsed = _try_parse_json(text[start : end + 1])
        if parsed is not None:
            return parsed

    # Method 5: Key-anchored structured fallback for RACE scoring JSON
    dimensions = ["comprehensiveness", "insight", "instruction_following", "readability"]
    if any(d in text for d in dimensions) and ("article_1_score" in text or "target_score" in text):
        try:
            positions = []
            for dim in dimensions:
                m = re.search(rf"""["']{dim}["']\\s*:\\s*\\[""", text)
                if m:
                    positions.append((m.start(), dim))
            positions.sort()
            result = {}
            for idx, (pos, dim) in enumerate(positions):
                end_pos = positions[idx + 1][0] if idx + 1 < len(positions) else len(text)
                dim_content = text[pos:end_pos]
                crit_matches = list(re.finditer(r'"criterion"\\s*:\\s*"((?:[^"\\\\]|\\\\.)*)"', dim_content))
                s1_matches = list(re.finditer(r'"article_1_score"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)', dim_content))
                s2_matches = list(re.finditer(r'"article_2_score"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)', dim_content))
                entries = []
                if crit_matches and s1_matches and s2_matches:
                    for i in range(min(len(crit_matches), len(s1_matches), len(s2_matches))):
                        c_txt = crit_matches[i].group(1).replace('\\\\"', '"')
                        entries.append({
                            "criterion": c_txt,
                            "article_1_score": float(s1_matches[i].group(1)),
                            "article_2_score": float(s2_matches[i].group(1)),
                        })
                else:
                    ts_matches = list(re.finditer(r'"target_score"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)', dim_content))
                    for i in range(min(len(crit_matches), len(ts_matches))):
                        c_txt = crit_matches[i].group(1).replace('\\\\"', '"')
                        entries.append({
                            "criterion": c_txt,
                            "target_score": float(ts_matches[i].group(1)),
                        })
                if entries:
                    result[dim] = entries
            if result:
                return json.dumps(result, ensure_ascii=False)
        except Exception:
            pass

    return None
'''
    je_py.write_text(je_code, encoding="utf-8")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except Exception:
            continue
    return rows


def _build_eval_env(out_root: Path, egress_proxy: str) -> dict[str, str]:
    env = dict(os.environ)
    seer_kv = _load_env_file(REPO_ROOT / ".env")
    judge_kv = _load_env_file(out_root / ".eval_judge.env")

    gemini_key = judge_kv.get("GEMINI_API_KEY") or judge_kv.get("OPENAI_API_KEY") or ""
    gemini_base = judge_kv.get("GEMINI_BASE_URL") or "https://judge-gateway.example/v1"
    jina_key = judge_kv.get("JINA_API_KEY") or seer_kv.get("JINA_API_KEY") or ""

    env["GEMINI_API_KEY"] = gemini_key
    env["GEMINI_BASE_URL"] = gemini_base
    env["OPENAI_API_KEY"] = gemini_key
    env["OPENAI_BASE_URL"] = judge_kv.get("OPENAI_BASE_URL") or "https://judge-gateway.example/v1"
    env["JINA_API_KEY"] = jina_key
    env["SEER_REPO_ROOT"] = str(REPO_ROOT)
    for k_cache in ("JINA_CACHE_DIR", "JINA_CACHE_DRIVE_DIR", "JINA_CACHE_REMOTE_URL", "JINA_CACHE_REMOTE_TOKEN", "JINA_CACHE_LOCAL_MAX_MB"):
        if seer_kv.get(k_cache) and not env.get(k_cache):
            env[k_cache] = seer_kv[k_cache]
    env["RACE_MODEL"] = "gemini-2.5-pro"
    env["FACT_MODEL"] = "gemini-2.5-flash"
    env["DEEPRESEARCH_CLEAN_MODE"] = "local"
    env["PYTHONUNBUFFERED"] = "1"
    if egress_proxy:
        env["HTTP_PROXY"] = egress_proxy
        env["HTTPS_PROXY"] = egress_proxy
        env["NO_PROXY"] = "127.0.0.1,localhost"
        env["no_proxy"] = "127.0.0.1,localhost"
        for ca in ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt"):
            if Path(ca).is_file():
                env["SSL_CERT_FILE"] = ca
                env["REQUESTS_CA_BUNDLE"] = ca
                break
    return env


def _run_race_incremental(
    *,
    eval_dir: Path,
    out_root: Path,
    tag: str,
    query_map: dict[int, dict[str, Any]],
    env: dict[str, str],
    max_workers: int,
) -> list[dict[str, Any]]:
    raw_dir = out_root / "data" / "test_data" / "raw_data"
    cleaned_dir = out_root / "data" / "test_data" / "cleaned_data"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    raw_file = raw_dir / f"{tag}.jsonl"
    raw_rows = _load_jsonl(raw_file)
    ready_ids = sorted({int(r["id"]) for r in raw_rows if "id" in r and r.get("article")})

    race_dir = out_root / "results" / "race_gemini25" / tag
    race_dir.mkdir(parents=True, exist_ok=True)
    race_jsonl = race_dir / "raw_results.jsonl"

    # Keep only valid non-error results so failed items retry automatically
    existing_valid = [r for r in _load_jsonl(race_jsonl) if "error" not in r and "overall_score" in r]
    scored_ids = {int(r["id"]) for r in existing_valid}
    missing_ids = [i for i in ready_ids if i not in scored_ids]

    if missing_ids:
        # Clean out error entries before invoking deepresearch_bench_race.py
        if race_jsonl.is_file():
            race_jsonl.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in existing_valid)
                + ("\n" if existing_valid else ""),
                encoding="utf-8",
            )
        subset_q = race_dir / "_query_ready.jsonl"
        subset_q.write_text(
            "\n".join(json.dumps(query_map[i], ensure_ascii=False) for i in ready_ids if i in query_map) + "\n",
            encoding="utf-8",
        )
        print(f"[RACE] {tag}: scoring {len(missing_ids)} new tasks ({missing_ids}); already={len(scored_ids)}", flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(eval_dir / "deepresearch_bench_race.py"),
            tag,
            "--raw_data_dir",
            str(raw_dir),
            "--cleaned_data_dir",
            str(cleaned_dir),
            "--max_workers",
            str(max_workers),
            "--query_file",
            str(subset_q),
            "--output_dir",
            str(race_dir),
        ]
        rc = subprocess.run(cmd, cwd=str(eval_dir), env=env, check=False).returncode
        print(f"[RACE] {tag}: finished rc={rc}", flush=True)

    return [r for r in _load_jsonl(race_jsonl) if "error" not in r and "overall_score" in r]


def _compute_fact_stats(validated_rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_task: dict[int, dict[str, Any]] = {}
    tot_cit = 0
    tot_val = 0
    n_tasks = 0
    for d in validated_rows:
        qid = int(d.get("id", -1))
        if not d.get("citations"):
            per_task[qid] = {"total_citations": 0, "valid_citations": 0, "accuracy": 0.0}
            n_tasks += 1
            continue
        t_cit = 0
        t_val = 0
        for c in (d.get("citations_deduped") or {}).values():
            if c.get("validate_error") is not None:
                continue
            for item in c.get("validate_res") or []:
                if item.get("result") != "unknown":
                    t_cit += 1
                    if item.get("result") == "supported":
                        t_val += 1
        tot_cit += t_cit
        tot_val += t_val
        n_tasks += 1
        per_task[qid] = {
            "total_citations": t_cit,
            "valid_citations": t_val,
            "accuracy": round((t_val / t_cit * 100) if t_cit else 0.0, 2),
        }
    denom = n_tasks or 1
    return {
        "n_tasks": n_tasks,
        "citations_per_task": round(tot_cit / denom, 2),
        "effective_citations": round(tot_val / denom, 2),
        "citation_accuracy": round((tot_val / tot_cit * 100) if tot_cit else 0.0, 2),
        "per_task": per_task,
    }


def _run_fact_incremental(
    *,
    eval_dir: Path,
    out_root: Path,
    tag: str,
    query_map: dict[int, dict[str, Any]],
    env: dict[str, str],
    fact_workers: int,
) -> dict[str, Any]:
    raw_file = out_root / "data" / "test_data" / "raw_data" / f"{tag}.jsonl"
    raw_by_id = {int(r["id"]): r for r in _load_jsonl(raw_file) if "id" in r and r.get("article")}

    fact_root = out_root / "results" / "fact_gemini25" / tag
    by_task_dir = fact_root / "by_task"
    by_task_dir.mkdir(parents=True, exist_ok=True)

    for qid in sorted(raw_by_id):
        # Reload latest raw record right before each task so mid-loop swaps never use stale in-memory articles
        fresh_map = {int(r["id"]): r for r in _load_jsonl(raw_file) if "id" in r and r.get("article")}
        latest_rec = fresh_map.get(qid)
        if not latest_rec or qid not in query_map:
            continue
        tdir = by_task_dir / f"q_{qid:03d}"
        one_raw = tdir / "raw.jsonl"
        val_path = tdir / "validated.jsonl"
        stat_path = tdir / "fact_result.txt"
        stale = False
        if one_raw.is_file():
            try:
                prev_rows = _load_jsonl(one_raw)
                if not prev_rows or prev_rows[0].get("article") != latest_rec.get("article"):
                    stale = True
            except Exception:
                stale = True
        if stale and tdir.exists():
            shutil.rmtree(tdir, ignore_errors=True)
        tdir.mkdir(parents=True, exist_ok=True)
        if (not stale) and val_path.is_file() and stat_path.is_file() and val_path.stat().st_size > 10:
            continue

        print(f"[FACT] {tag} q_{qid:03d}: running extract -> dedup -> scrape -> validate -> stat", flush=True)
        one_q = tdir / "query.jsonl"
        one_raw.write_text(json.dumps(latest_rec, ensure_ascii=False) + "\n", encoding="utf-8")
        one_q.write_text(json.dumps(query_map[qid], ensure_ascii=False) + "\n", encoding="utf-8")

        ext_path = tdir / "extracted.jsonl"
        ded_path = tdir / "deduplicated.jsonl"
        scr_path = tdir / "scraped.jsonl"

        steps = [
            (
                ext_path,
                [
                    sys.executable, "-u", "-m", "utils.extract_structured",
                    "--raw_data_path", str(one_raw),
                    "--output_path", str(ext_path),
                    "--force",
                ],
            ),
            (
                ded_path,
                [
                    sys.executable, "-u", "-m", "utils.deduplicate_exact",
                    "--raw_data_path", str(ext_path),
                    "--output_path", str(ded_path),
                ],
            ),
            (
                scr_path,
                [
                    sys.executable, "-u", "-m", "utils.scrape",
                    "--raw_data_path", str(ded_path),
                    "--output_path", str(scr_path),
                    "--n_total_process", str(fact_workers),
                ],
            ),
            (
                val_path,
                [
                    sys.executable, "-u", "-m", "utils.validate",
                    "--raw_data_path", str(scr_path),
                    "--output_path", str(val_path),
                    "--query_data_path", str(one_q),
                    "--n_total_process", str(fact_workers),
                ],
            ),
            (
                stat_path,
                [
                    sys.executable, "-u", "-m", "utils.stat",
                    "--input_path", str(val_path),
                    "--output_path", str(stat_path),
                ],
            ),
        ]
        ok = True
        for out_p, cmd in steps:
            # Always regenerate extract_structured/deduplicate_exact if incomplete (takes <0.1s)
            is_fast_step = cmd[3] in ("utils.extract_structured", "utils.deduplicate_exact")
            if (not is_fast_step) and out_p.is_file() and out_p.stat().st_size > 10:
                continue
            rc = subprocess.run(cmd, cwd=str(eval_dir), env=env, check=False).returncode
            if rc != 0 or not out_p.is_file() or out_p.stat().st_size == 0:
                print(f"[FACT WARN] {tag} q_{qid:03d}: step {cmd[3]} failed rc={rc}", flush=True)
                ok = False
                break
        if ok:
            print(f"[FACT OK] {tag} q_{qid:03d}: {stat_path.read_text().strip().replace(chr(10), ' | ')}", flush=True)
            # Incrementally refresh fact_summary.json after each completed task so live dashboard updates immediately
            all_val_inc: list[dict[str, Any]] = []
            for td in sorted(by_task_dir.glob("q_*")):
                vp = td / "validated.jsonl"
                if vp.is_file() and (td / "fact_result.txt").is_file():
                    all_val_inc.extend(_load_jsonl(vp))
            if all_val_inc:
                (fact_root / "fact_summary.json").write_text(
                    json.dumps(_compute_fact_stats(all_val_inc), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    # Merge all completed validated.jsonl files
    all_val: list[dict[str, Any]] = []
    for tdir in sorted(by_task_dir.glob("q_*")):
        vp = tdir / "validated.jsonl"
        if vp.is_file() and (tdir / "fact_result.txt").is_file():
            all_val.extend(_load_jsonl(vp))
    merged_val = fact_root / "validated.jsonl"
    if all_val:
        merged_val.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_val) + "\n",
            encoding="utf-8",
        )
    stats = _compute_fact_stats(all_val)
    (fact_root / "fact_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def _agg_race(rows: list[dict[str, Any]], subset: set[int] | None = None) -> dict[str, Any] | None:
    sel = [r for r in rows if subset is None or int(r["id"]) in subset]
    if not sel:
        return None
    n = len(sel)
    return {
        "n": n,
        "ids": sorted(int(r["id"]) for r in sel),
        "overall": round(sum(float(r["overall_score"]) for r in sel) / n * 100, 2),
        "comp": round(sum(float(r["comprehensiveness"]) for r in sel) / n * 100, 2),
        "insight": round(sum(float(r["insight"]) for r in sel) / n * 100, 2),
        "inst": round(sum(float(r["instruction_following"]) for r in sel) / n * 100, 2),
        "read": round(sum(float(r["readability"]) for r in sel) / n * 100, 2),
    }


def _agg_fact(fact_stats: dict[str, Any], subset: set[int] | None = None) -> dict[str, Any] | None:
    pt = fact_stats.get("per_task") or {}
    sel = [v for k, v in pt.items() if subset is None or int(k) in subset]
    if not sel:
        return None
    n = len(sel)
    tot_c = sum(v["total_citations"] for v in sel)
    tot_v = sum(v["valid_citations"] for v in sel)
    return {
        "n": n,
        "citation_accuracy": round((tot_v / tot_c * 100) if tot_c else 0.0, 2),
        "effective_citations": round(tot_v / n, 2),
        "citations_per_task": round(tot_c / n, 2),
    }


def _write_summary(out_root: Path, race_by_arm: dict[str, list[dict[str, Any]]], fact_by_arm: dict[str, dict[str, Any]]) -> None:
    payload: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "judge": {"race": "gemini-2.5-pro", "fact": "gemini-2.5-flash", "base_url": "https://judge-gateway.example/v1"},
        "arms": {},
    }
    md_lines = [
        "# SEER DeepResearch Bench (10中 + 10英) 实时评测汇总",
        "",
        f"- 更新时间: `{payload['updated_at']}`",
        "- 官方裁判: RACE = `gemini-2.5-pro` | FACT = `gemini-2.5-flash` + Jina (`https://judge-gateway.example/v1",
        "",
        "| 模型 | 评测集 | N (RACE) | Overall | Comp. | Insight | Inst. | Read. | N (FACT) | Cit. Acc. | Eff. Cit. |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for tag, disp in ARMS:
        r_rows = race_by_arm.get(tag, [])
        f_stat = fact_by_arm.get(tag, {})
        arm_obj: dict[str, Any] = {"display_name": disp, "subsets": {}, "per_task": {}}
        for sname, sids in (("All_Completed", None), ("SetA_10", SET_A_IDS), ("SetA9_no_q19", SET_A9_IDS), ("SetB_10", SET_B_IDS)):
            ra = _agg_race(r_rows, sids)
            fa = _agg_fact(f_stat, sids)
            arm_obj["subsets"][sname] = {"race": ra, "fact": fa}
            if ra:
                fn = fa["n"] if fa else 0
                facc = f"{fa['citation_accuracy']:.2f}" if fa else "—"
                feff = f"{fa['effective_citations']:.2f}" if fa else "—"
                md_lines.append(
                    f"| **{disp}** | `{sname}` | {ra['n']} | **{ra['overall']:.2f}** | {ra['comp']:.2f} | {ra['insight']:.2f} | {ra['inst']:.2f} | {ra['read']:.2f} | {fn} | {facc} | {feff} |"
                )
        for r in sorted(r_rows, key=lambda x: int(x["id"])):
            qid = int(r["id"])
            f_item = (f_stat.get("per_task") or {}).get(qid)
            arm_obj["per_task"][str(qid)] = {
                "overall": round(float(r["overall_score"]) * 100, 2),
                "comp": round(float(r["comprehensiveness"]) * 100, 2),
                "insight": round(float(r["insight"]) * 100, 2),
                "inst": round(float(r["instruction_following"]) * 100, 2),
                "read": round(float(r["readability"]) * 100, 2),
                "fact": f_item,
            }
        payload["arms"][tag] = arm_obj

    (out_root / "LIVE_EVAL_SUMMARY.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_root / "LIVE_EVAL_SUMMARY.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--egress-proxy", default="<HTTP_PROXY_URL>")
    parser.add_argument("--race-workers", type=int, default=3)
    parser.add_argument("--fact-workers", type=int, default=4)
    parser.add_argument("--skip-fact", action="store_true")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-sec", type=int, default=90)
    args = parser.parse_args()

    out_root = Path(args.output_root)
    eval_dir = out_root / "drb_eval_gemini25"
    _prepare_eval_workdir(eval_dir)

    query_file = ORIG_DRB_DIR / "data" / "prompt_data" / "query.jsonl"
    query_map = {int(q["id"]): q for q in _load_jsonl(query_file)}
    env = _build_eval_env(out_root, args.egress_proxy)

    while True:
        race_by_arm: dict[str, list[dict[str, Any]]] = {}
        fact_by_arm: dict[str, dict[str, Any]] = {}
        # Phase 1: score RACE across all arms first so live dashboard updates fast
        for tag, _disp in ARMS:
            race_by_arm[tag] = _run_race_incremental(
                eval_dir=eval_dir,
                out_root=out_root,
                tag=tag,
                query_map=query_map,
                env=env,
                max_workers=args.race_workers,
            )
            # Load existing fact summary so _write_summary retains previous FACT stats
            fs_path = out_root / "results" / "fact_gemini25" / tag / "fact_summary.json"
            if fs_path.is_file():
                try:
                    fact_by_arm[tag] = json.loads(fs_path.read_text(encoding="utf-8"))
                except Exception:
                    fact_by_arm[tag] = {}
        _write_summary(out_root, race_by_arm, fact_by_arm)

        # Phase 2: run FACT incrementally across all arms
        if not args.skip_fact:
            for tag, _disp in ARMS:
                fact_by_arm[tag] = _run_fact_incremental(
                    eval_dir=eval_dir,
                    out_root=out_root,
                    tag=tag,
                    query_map=query_map,
                    env=env,
                    fact_workers=args.fact_workers,
                )
            _write_summary(out_root, race_by_arm, fact_by_arm)

        if not args.watch:
            print("[EVAL WATCHER] exiting (watch=False)", flush=True)
            break
        time.sleep(max(15, args.poll_sec))


if __name__ == "__main__":
    main()
