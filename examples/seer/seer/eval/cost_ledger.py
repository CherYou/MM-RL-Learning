"""Per-phase cost ledger for one SEER run (outline → restructure → draft → latex).

Combines two sources, both already produced by today's pipeline:

1. RUN_DIR/task_token_usage.json  (billed requests and tokens, per stage,
   including the `latex` stage and cache fields)
2. Optional stdout logs (`--log`, repeatable): `[LLM] <phase> · finish=...`
   lines give per-sub-phase call counts and truncations; `[LLM] retry k/N
   failed: ...` lines give failed attempts that never reach the token file;
   `[seer][timer]` lines give stage wall time and restarts.

No LLM calls. Prices are optional (`--prices prices.json`, USD per 1M tokens):
    {"default": {"input": 0.3, "cached_input": 0.03, "output": 1.2},
     "deepseek-v4.1-flash": {...}}

Usage:
    python -m seer.eval.cost_ledger --run-dir RUN_DIR [--log run.log ...]
        [--prices prices.json] [--out RUN_DIR/cost_ledger.json]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "seer-cost-ledger-v1"
STAGE_ORDER = ["outline", "restructure-agent", "draft", "latex"]

_LLM_LINE = re.compile(r"\[LLM\]\s+([A-Za-z0-9_\-:.]+)\s+·\s+finish=([A-Za-z_]+|None)")
_RETRY_LINE = re.compile(r"\[LLM\] retry (\d+)/(\d+) failed: (.*?)(?:; sleep ([\d.]+)s)?\s*$")
_FAILED_ALL = re.compile(r"LLM request failed after (\d+) attempts")
_TIMER = re.compile(r"\[seer\]\[timer\]\s+(\S+)\s+(start|done|failed|finished|end)\b.*?at (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)")
_RESUMED = re.compile(r"resumed validated draft trace", re.I)
_QWEN_REPAIR = re.compile(r"Qwen tool response truncated")


def _err_class(msg: str) -> str:
    m = msg.lower()
    if "connection error" in m or "connecterror" in m or "connection reset" in m:
        return "connection"
    if "timed out" in m or "timeout" in m:
        return "timeout"
    if "429" in m or "rate limit" in m or "too many requests" in m:
        return "rate_limit"
    if re.search(r"\b5\d\d\b", m) or "server error" in m or "bad gateway" in m:
        return "server_5xx"
    return "other"


def _parse_ts(s: str) -> datetime | None:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def ledger_from_token_usage(payload: dict[str, Any]) -> dict[str, Any]:
    calls = payload.get("calls") or []
    stages: dict[str, dict[str, Any]] = {}
    for name, t in (payload.get("by_stage") or {}).items():
        stages[name] = dict(t)
    # stage segments: a new segment starts whenever the stage label changes.
    segments: list[dict[str, Any]] = []
    for c in calls:
        st = c.get("stage") or "unknown"
        ts = _parse_ts(str(c.get("recorded_at") or ""))
        if not segments or segments[-1]["stage"] != st:
            segments.append({"stage": st, "first": ts, "last": ts, "requests": 0})
        seg = segments[-1]
        seg["last"] = ts or seg["last"]
        seg["requests"] += 1
    for name, st in stages.items():
        segs = [s for s in segments if s["stage"] == name]
        st["segments"] = len(segs)                  # >1 ⇒ stage was re-entered (restart/resume)
        span = sum(((s["last"] - s["first"]).total_seconds() for s in segs if s["first"] and s["last"]), 0.0)
        st["active_seconds"] = round(span, 1)
        prompt = int(st.get("prompt_tokens") or 0)
        cached = max(int(st.get("cached_tokens") or 0), int(st.get("cache_read_input_tokens") or 0))
        st["cache_hit_rate"] = round(cached / prompt, 4) if prompt else None
        req = int(st.get("requests") or 0)
        st["prompt_tokens_per_request"] = round(prompt / req) if req else None
    # per model per stage (needed for pricing)
    by_stage_model: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for c in calls:
        cnt = by_stage_model[c.get("stage") or "unknown"][c.get("model") or "unknown"]
        cnt["requests"] += 1
        for f in ("prompt_tokens", "completion_tokens", "cached_tokens", "cache_read_input_tokens"):
            cnt[f] += int(c.get(f) or 0)
    return {
        "stages": stages,
        "stage_segments": [
            {"stage": s["stage"], "requests": s["requests"],
             "first": s["first"].isoformat() if s["first"] else None,
             "last": s["last"].isoformat() if s["last"] else None}
            for s in segments
        ],
        "by_stage_model": {s: {m: dict(c) for m, c in d.items()} for s, d in by_stage_model.items()},
        "totals": payload.get("totals") or {},
    }


def ledger_from_logs(paths: list[Path]) -> dict[str, Any]:
    phases: Counter = Counter()
    truncated: Counter = Counter()
    retries: Counter = Counter()
    retry_sleep = 0.0
    exhausted = 0
    resumed = 0
    qwen_repairs = 0
    timers: list[dict[str, str]] = []
    stage_starts: Counter = Counter()
    # Attribute each retry to the most recent phase seen (approximate under concurrency).
    retry_by_phase: Counter = Counter()
    last_phase = "unknown"
    for p in paths:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = _LLM_LINE.search(line)
            if m:
                last_phase = m.group(1)
                phases[last_phase] += 1
                if m.group(2) == "length":
                    truncated[last_phase] += 1
                continue
            m = _RETRY_LINE.search(line)
            if m:
                retries[_err_class(m.group(3))] += 1
                retry_by_phase[last_phase] += 1
                if m.group(4):
                    retry_sleep += float(m.group(4))
                continue
            if _FAILED_ALL.search(line):
                exhausted += 1
            if _RESUMED.search(line):
                resumed += 1
            if _QWEN_REPAIR.search(line):
                qwen_repairs += 1
            m = _TIMER.search(line)
            if m:
                timers.append({"stage": m.group(1), "event": m.group(2), "at": m.group(3)})
                if m.group(2) == "start":
                    stage_starts[m.group(1)] += 1
    logged = sum(phases.values())
    failed = sum(retries.values())
    return {
        "logged_successful_calls_by_phase": dict(phases.most_common()),
        "truncated_finish_length_by_phase": dict(truncated.most_common()),
        "failed_attempts_total": failed,
        "failed_attempts_by_error": dict(retries),
        "failed_attempts_by_phase_approx": dict(retry_by_phase.most_common()),
        "failed_attempt_share": round(failed / (failed + logged), 4) if failed + logged else None,
        "retry_sleep_seconds": round(retry_sleep, 1),
        "requests_exhausted_all_retries": exhausted,
        "resumed_leaf_traces": resumed,
        "qwen_tool_repairs": qwen_repairs,
        "stage_starts": dict(stage_starts),
        "stage_restarts": {k: v - 1 for k, v in stage_starts.items() if v > 1},
        "timer_events": timers[-200:],
    }


def price(by_stage_model: dict, prices: dict) -> dict[str, Any]:
    out: dict[str, Any] = {}
    grand = 0.0
    default = prices.get("default")
    for stage, models in by_stage_model.items():
        tot = 0.0
        for model, c in models.items():
            pr = prices.get(model) or default
            if not pr:
                continue
            cached = max(c.get("cached_tokens", 0), c.get("cache_read_input_tokens", 0))
            uncached = max(c.get("prompt_tokens", 0) - cached, 0)
            tot += (uncached * pr.get("input", 0)
                    + cached * pr.get("cached_input", pr.get("input", 0))
                    + c.get("completion_tokens", 0) * pr.get("output", 0)) / 1e6
        out[stage] = round(tot, 4)
        grand += tot
    out["total"] = round(grand, 4)
    return out


def leaf_counts(run_dir: Path) -> dict[str, int]:
    d = run_dir / "draft-traces"
    ok = err = 0
    if d.is_dir():
        for p in d.glob("section-*.json"):
            try:
                kind = json.loads(p.read_text(encoding="utf-8")).get("kind")
            except Exception:
                continue
            ok += kind == "draft_leaf_agent_trace"
            err += kind == "write_leaf_trace"
    return {"leaves_ok": ok, "leaves_error": err}


def build_ledger(run_dir: Path, logs: list[Path], prices: dict | None) -> dict[str, Any]:
    tu_path = run_dir / "task_token_usage.json"
    tu = json.loads(tu_path.read_text(encoding="utf-8")) if tu_path.exists() else {}
    ledger: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_dir": str(run_dir),
        "task": tu.get("task", {}),
        "token_usage_found": bool(tu),
    }
    if tu:
        ledger.update(ledger_from_token_usage(tu))
    if logs:
        ledger["logs"] = [str(p) for p in logs]
        ledger["log_stats"] = ledger_from_logs(logs)
    ledger["leaves"] = leaf_counts(run_dir)
    if prices and tu:
        ledger["cost_usd"] = price(ledger["by_stage_model"], prices)
    ledger["summary"] = summarize(ledger)
    return ledger


def summarize(ledger: dict[str, Any]) -> dict[str, Any]:
    stages = ledger.get("stages", {})
    tot_req = sum(int(s.get("requests") or 0) for s in stages.values())
    rows = {}
    for name in STAGE_ORDER + [k for k in stages if k not in STAGE_ORDER]:
        s = stages.get(name)
        if not s:
            continue
        rows[name] = {
            "requests": s.get("requests"),
            "share_of_requests": round(int(s.get("requests") or 0) / tot_req, 4) if tot_req else None,
            "prompt_tokens": s.get("prompt_tokens"),
            "completion_tokens": s.get("completion_tokens"),
            "cache_hit_rate": s.get("cache_hit_rate"),
            "segments": s.get("segments"),
            "cost_usd": (ledger.get("cost_usd") or {}).get(name),
        }
    ls = ledger.get("log_stats", {})
    leaves_ok = ledger.get("leaves", {}).get("leaves_ok") or 0
    draft_req = int((stages.get("draft") or {}).get("requests") or 0)
    return {
        "by_stage": rows,
        "billed_requests": tot_req,
        "failed_attempts": ls.get("failed_attempts_total"),
        "failed_attempt_share": ls.get("failed_attempt_share"),
        "truncated_calls": sum((ls.get("truncated_finish_length_by_phase") or {}).values()) if ls else None,
        "draft_requests_per_completed_leaf": round(draft_req / leaves_ok, 2) if leaves_ok else None,
        "stage_restarts": ls.get("stage_restarts"),
        "cost_usd_total": (ledger.get("cost_usd") or {}).get("total"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--log", type=Path, action="append", default=[])
    ap.add_argument("--prices", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    prices = json.loads(a.prices.read_text(encoding="utf-8")) if a.prices else None
    ledger = build_ledger(a.run_dir.resolve(), [p for p in a.log if p.exists()], prices)
    out = a.out or (a.run_dir / "cost_ledger.json")
    out.write_text(json.dumps(ledger, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(ledger["summary"], ensure_ascii=False, indent=2))
    print(f"[ledger] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
