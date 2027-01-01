from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TASK_TOKEN_USAGE_FILENAME = "task_token_usage.json"
SCHEMA_VERSION = "task-token-usage-v1"
_TOKEN_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "cached_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    for method_name in ("model_dump", "dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                dumped = method()
            except Exception:
                continue
            if isinstance(dumped, dict):
                return dumped
    try:
        values = vars(value)
    except TypeError:
        return {}
    return values if isinstance(values, dict) else {}


def _int_at_path(payload: Any, *path: str) -> int:
    current = payload
    for key in path:
        if isinstance(current, dict):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
        if current is None:
            return 0
    try:
        return int(current or 0)
    except (TypeError, ValueError):
        return 0


def normalize_response_usage(response: Any) -> dict[str, Any]:
    usage_value = getattr(response, "usage", None)
    usage = _json_mapping(usage_value)
    available = usage_value is not None and bool(usage)

    prompt_tokens = (
        _int_at_path(usage, "prompt_tokens")
        or _int_at_path(usage, "input_tokens")
    )
    completion_tokens = (
        _int_at_path(usage, "completion_tokens")
        or _int_at_path(usage, "output_tokens")
    )
    total_tokens = (
        _int_at_path(usage, "total_tokens")
        or prompt_tokens + completion_tokens
    )
    cached_tokens = (
        _int_at_path(usage, "prompt_tokens_details", "cached_tokens")
        or _int_at_path(usage, "input_token_details", "cached_tokens")
        or _int_at_path(usage, "input_tokens_details", "cached_tokens")
    )
    cache_creation_tokens = (
        _int_at_path(usage, "cache_creation_input_tokens")
        or _int_at_path(
            usage,
            "input_token_details",
            "cache_creation_input_tokens",
        )
        or _int_at_path(
            usage,
            "input_tokens_details",
            "cache_creation_input_tokens",
        )
    )
    cache_read_tokens = (
        _int_at_path(usage, "cache_read_input_tokens")
        or _int_at_path(usage, "input_token_details", "cache_read_input_tokens")
        or _int_at_path(usage, "input_tokens_details", "cache_read_input_tokens")
    )

    return {
        "usage_available": available,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "cache_creation_input_tokens": cache_creation_tokens,
        "cache_read_input_tokens": cache_read_tokens,
    }


def _new_totals() -> dict[str, int]:
    return {
        "requests": 0,
        "requests_with_usage": 0,
        "requests_without_usage": 0,
        **{field: 0 for field in _TOKEN_FIELDS},
    }


def _add_call_to_totals(totals: dict[str, Any], call: dict[str, Any]) -> None:
    totals["requests"] = int(totals.get("requests") or 0) + 1
    availability_field = (
        "requests_with_usage" if call.get("usage_available")
        else "requests_without_usage"
    )
    totals[availability_field] = int(totals.get(availability_field) or 0) + 1
    for field in _TOKEN_FIELDS:
        totals[field] = int(totals.get(field) or 0) + int(call.get(field) or 0)


class TaskTokenUsageRecorder:
    def __init__(
        self,
        output_path: Path,
        *,
        task_id: str = "",
        question: str = "",
        stage: str = "",
    ) -> None:
        self.output_path = Path(output_path).expanduser().resolve()
        self.stage = stage.strip() or "unknown"
        self._lock = threading.RLock()
        self._payload = self._load_or_create(task_id=task_id, question=question)
        self._update_task_metadata(task_id=task_id, question=question)
        self._write()

    def _load_or_create(self, *, task_id: str, question: str) -> dict[str, Any]:
        if self.output_path.exists():
            try:
                payload = json.loads(self.output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if (
                isinstance(payload, dict)
                and payload.get("schema_version") == SCHEMA_VERSION
            ):
                payload.setdefault("totals", _new_totals())
                payload.setdefault("by_stage", {})
                payload.setdefault("by_model", {})
                payload.setdefault("calls", [])
                return payload

        now = _now_iso()
        return {
            "schema_version": SCHEMA_VERSION,
            "task": {
                "task_id": task_id or self.output_path.parent.name,
                "question": question,
                "run_dir": str(self.output_path.parent),
            },
            "totals": _new_totals(),
            "by_stage": {},
            "by_model": {},
            "calls": [],
            "created_at": now,
            "updated_at": now,
        }

    def _update_task_metadata(self, *, task_id: str, question: str) -> None:
        task = self._payload.setdefault("task", {})
        if task_id:
            task["task_id"] = task_id
        else:
            task.setdefault("task_id", self.output_path.parent.name)
        if question:
            task["question"] = question
        else:
            task.setdefault("question", "")
        task["run_dir"] = str(self.output_path.parent)

    def set_context(
        self,
        *,
        task_id: str = "",
        question: str = "",
        stage: str = "",
    ) -> None:
        with self._lock:
            if stage.strip():
                self.stage = stage.strip()
            self._update_task_metadata(task_id=task_id, question=question)
            self._payload["updated_at"] = _now_iso()
            self._write()

    def record(self, response: Any, *, model: str = "") -> dict[str, Any]:
        usage = normalize_response_usage(response)
        with self._lock:
            calls = self._payload.setdefault("calls", [])
            response_model = str(getattr(response, "model", "") or model or "unknown")
            call = {
                "sequence": len(calls) + 1,
                "recorded_at": _now_iso(),
                "stage": self.stage,
                "model": response_model,
                "response_id": str(getattr(response, "id", "") or ""),
                **usage,
            }
            calls.append(call)

            totals = self._payload.setdefault("totals", _new_totals())
            _add_call_to_totals(totals, call)

            by_stage = self._payload.setdefault("by_stage", {})
            stage_totals = by_stage.setdefault(self.stage, _new_totals())
            _add_call_to_totals(stage_totals, call)

            by_model = self._payload.setdefault("by_model", {})
            model_totals = by_model.setdefault(response_model, _new_totals())
            _add_call_to_totals(model_totals, call)

            self._payload["updated_at"] = _now_iso()
            self._write()
            return call

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._payload, ensure_ascii=False))

    def _write(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.output_path.with_name(
            f".{self.output_path.name}.{os.getpid()}.tmp"
        )
        temp_path.write_text(
            json.dumps(self._payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temp_path, self.output_path)


_RECORDER: TaskTokenUsageRecorder | None = None
_RECORDER_LOCK = threading.RLock()


def configure_task_token_usage(
    run_dir: Path,
    *,
    task_id: str = "",
    question: str = "",
    stage: str = "",
) -> Path:
    global _RECORDER
    output_path = Path(run_dir).expanduser().resolve() / TASK_TOKEN_USAGE_FILENAME
    with _RECORDER_LOCK:
        if _RECORDER is None or _RECORDER.output_path != output_path:
            _RECORDER = TaskTokenUsageRecorder(
                output_path,
                task_id=task_id,
                question=question,
                stage=stage,
            )
        else:
            _RECORDER.set_context(
                task_id=task_id,
                question=question,
                stage=stage,
            )
    return output_path


def record_task_token_usage(response: Any, *, model: str = "") -> None:
    with _RECORDER_LOCK:
        recorder = _RECORDER
    if recorder is None:
        return
    try:
        recorder.record(response, model=model)
    except Exception as exc:
        print(f"[token_usage] failed to record response usage: {exc}")
