import asyncio
import json
import os
import random
import re
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from dotenv import load_dotenv
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletionMessageToolCall

from seer.core.token_usage import record_task_token_usage
from seer.core.config import CONFIG

try:
    from openai.types.chat.chat_completion_message_function_tool_call import (
        ChatCompletionMessageFunctionToolCall as _ToolCallCls,
        Function as _ToolCallFunction,
    )
except ImportError:
    from openai.types.chat.chat_completion_message_tool_call import (
        ChatCompletionMessageToolCall as _ToolCallCls,
        Function as _ToolCallFunction,
    )

load_dotenv()

MAX_CHAT_RETRIES = int(os.getenv("MAX_CHAT_RETRIES", "5"))
# Tool calls should finish with a compact JSON/function payload. A very large
# generation budget lets Qwen spend minutes producing an incomplete `[` before
# the gateway finally reports finish_reason=length.
QWEN_TOOL_MAX_TOKENS = max(1024, int(os.getenv("QWEN_TOOL_MAX_TOKENS", "16384")))
QWEN_TOOL_REPAIR_MAX_TOKENS = max(
    1024, int(os.getenv("QWEN_TOOL_REPAIR_MAX_TOKENS", "4096"))
)
QWEN_TOOL_REPAIR_RETRIES = max(
    0, int(os.getenv("QWEN_TOOL_REPAIR_RETRIES", "1"))
)
# Per-request timeout in seconds; set 0 to disable
LLM_REQUEST_TIMEOUT = float(os.getenv("LLM_REQUEST_TIMEOUT", "300"))
LLM_RETRY_BASE_SECONDS = max(0.0, float(os.getenv("LLM_RETRY_BASE_SECONDS", "0.5")))
LLM_RETRY_MAX_SECONDS = max(
    LLM_RETRY_BASE_SECONDS, float(os.getenv("LLM_RETRY_MAX_SECONDS", "120"))
)
GATEWAY_RETRY_MIN_SECONDS = max(0.0, float(os.getenv("LLM_GATEWAY_RETRY_MIN_SECONDS", "60")))
GATEWAY_SDK_MAX_RETRIES = max(0, int(os.getenv("LLM_GATEWAY_SDK_MAX_RETRIES", "0")))
GATEWAY_DEFAULT_USER_AGENT = os.getenv(
    "LLM_GATEWAY_USER_AGENT", "seer-python-client/1.0"
).strip() or "seer-python-client/1.0"
_CUSTOM_GATEWAY_HOSTS = {
    h.strip().lower().lstrip(".")
    for h in os.getenv("LLM_CUSTOM_USER_AGENT_HOSTS", "").split(",")
    if h.strip()
}


def is_custom_gateway_base_url(base_url: str | None) -> bool:
    """Return whether an OpenAI-compatible base URL matches configured custom gateway hosts."""
    if not _CUSTOM_GATEWAY_HOSTS:
        return False
    raw = str(base_url or "").strip()
    if not raw:
        return False
    try:
        hostname = (urlparse(raw).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return any(hostname == h or hostname.endswith("." + h) for h in _CUSTOM_GATEWAY_HOSTS)


def openai_client_kwargs(
    *,
    api_key: str | None,
    base_url: str | None,
    default_headers: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build OpenAI client kwargs, enabling custom gateway User-Agent when configured."""
    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client_kwargs.update(kwargs)

    headers = dict(default_headers or {})
    topic_budget = os.getenv("SURVEY_TOKEN_BUDGET_TOPIC", "").strip()
    if topic_budget:
        headers["X-SEER-Topic"] = topic_budget
        headers["X-SEER-Budget-Phase"] = "generate"
        client_kwargs.setdefault("max_retries", 0)
    if is_custom_gateway_base_url(base_url) and not any(
        str(name).lower() == "user-agent" for name in headers
    ):
        headers["User-Agent"] = GATEWAY_DEFAULT_USER_AGENT
    # The project wrapper (chat_completions_create) owns retries and the
    # connection circuit breaker; the SDK's hidden retries (default 2) would
    # otherwise multiply every attempt. LLM_SDK_MAX_RETRIES restores them.
    client_kwargs.setdefault("max_retries", int(os.getenv("LLM_SDK_MAX_RETRIES", "0")))
    if is_custom_gateway_base_url(base_url):
        client_kwargs.setdefault("max_retries", GATEWAY_SDK_MAX_RETRIES)
    if headers:
        client_kwargs["default_headers"] = headers
    return client_kwargs


def _coerce_retry_after(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if seconds >= 0 else None


def _exception_retry_after(error: Exception) -> float | None:
    """Extract Retry-After seconds from OpenAI response headers or error body."""
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = _coerce_retry_after(headers.get("retry-after"))
        if retry_after is not None:
            return retry_after

    body = getattr(error, "body", None)
    if isinstance(body, dict):
        candidates = [body, body.get("error")]
        for candidate in candidates:
            if isinstance(candidate, dict):
                retry_after = _coerce_retry_after(candidate.get("retry_after"))
                if retry_after is not None:
                    return retry_after

    # Some OpenAI-compatible gateways expose only the stringified response.
    match = re.search(r"['\"]retry_after['\"]\s*:\s*([0-9]+(?:\.[0-9]+)?)", str(error))
    return _coerce_retry_after(match.group(1)) if match else None


# ── Connection-error circuit breaker ───────────────────────────────────
# When the gateway drops connections, every concurrent worker used to retry on
# its own 0.5s→ backoff, producing retry storms (≈50% of all calls in long
# runs). After LLM_CONN_BREAKER_THRESHOLD consecutive connection failures,
# all workers in the process pause together before trying again.
LLM_CONN_BREAKER_THRESHOLD = max(1, int(os.getenv("LLM_CONN_BREAKER_THRESHOLD", "3")))
LLM_CONN_BREAKER_PAUSE_SECONDS = max(0.0, float(os.getenv("LLM_CONN_BREAKER_PAUSE_SECONDS", "30")))
LLM_CONN_BREAKER_MAX_PAUSE_SECONDS = max(
    LLM_CONN_BREAKER_PAUSE_SECONDS,
    float(os.getenv("LLM_CONN_BREAKER_MAX_PAUSE_SECONDS", "300")),
)
LLM_CONN_RETRY_MIN_SECONDS = max(0.0, float(os.getenv("LLM_CONN_RETRY_MIN_SECONDS", "5")))
_CONN_STATE: dict[str, float] = {"consecutive": 0, "trips": 0, "pause_until": 0.0}
LLM_RETRY_STATS: dict[str, int] = {
    "requests": 0,
    "retries": 0,
    "connection_errors": 0,
    "breaker_trips": 0,
}


def _is_connection_error(error: Exception) -> bool:
    name = type(error).__name__
    if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout", "RemoteProtocolError"}:
        return True
    text = str(error).lower()
    return "connection error" in text or "connection reset" in text or "timed out" in text


def _note_request_success() -> None:
    _CONN_STATE["consecutive"] = 0
    _CONN_STATE["trips"] = 0


def _note_request_failure(error: Exception) -> None:
    LLM_RETRY_STATS["retries"] += 1
    if _is_stream_interruption(error):
        # One stream dying mid-answer says nothing about the gateway as a
        # whole; don't pause every worker for it.
        return
    if not _is_connection_error(error):
        return
    LLM_RETRY_STATS["connection_errors"] += 1
    _CONN_STATE["consecutive"] += 1
    if _CONN_STATE["consecutive"] >= LLM_CONN_BREAKER_THRESHOLD:
        _CONN_STATE["trips"] += 1
        LLM_RETRY_STATS["breaker_trips"] += 1
        pause = min(
            LLM_CONN_BREAKER_PAUSE_SECONDS * (2 ** (_CONN_STATE["trips"] - 1)),
            LLM_CONN_BREAKER_MAX_PAUSE_SECONDS,
        )
        _CONN_STATE["pause_until"] = max(_CONN_STATE["pause_until"], time.monotonic() + pause)
        _CONN_STATE["consecutive"] = 0
        print(
            f"[LLM] {LLM_CONN_BREAKER_THRESHOLD} consecutive connection errors; "
            f"pausing all requests for {pause:.0f}s"
        )


def _breaker_wait_seconds() -> float:
    return max(0.0, _CONN_STATE["pause_until"] - time.monotonic())


def get_llm_retry_stats() -> dict[str, int]:
    return dict(LLM_RETRY_STATS)


def _client_is_custom_gateway(client: Any) -> bool:
    return is_custom_gateway_base_url(str(getattr(client, "base_url", "")))


def _retry_delay_seconds(client: Any, error: Exception, attempt: int) -> float:
    """Return bounded exponential backoff, honoring gateway retry guidance."""
    delay = min(LLM_RETRY_BASE_SECONDS * (2**attempt), LLM_RETRY_MAX_SECONDS)
    retry_after = _exception_retry_after(error)
    if retry_after is not None:
        delay = max(delay, min(retry_after, LLM_RETRY_MAX_SECONDS))

    status_code = getattr(error, "status_code", None)
    if _client_is_custom_gateway(client) and status_code in (408, 409, 429, 500, 502, 503, 504):
        delay = max(delay, min(GATEWAY_RETRY_MIN_SECONDS, LLM_RETRY_MAX_SECONDS))

    if _is_connection_error(error):
        delay = max(delay, min(LLM_CONN_RETRY_MIN_SECONDS * (attempt + 1), LLM_RETRY_MAX_SECONDS))

    # Small jitter prevents concurrent benchmark workers retrying in lockstep.
    jitter = random.uniform(0.0, min(1.0, delay * 0.1)) if delay > 0 else 0.0
    return delay + jitter



def _strip_qwen_only_extra_body(kwargs: dict) -> None:
    # `chat_template_kwargs={"enable_thinking": False}` is a Qwen3-via-vLLM/SGLang
    # extension; generic OpenAI-compatible gateways reject it with a 400. Drop it
    # unless the target model name actually identifies a Qwen model.
    model = str(kwargs.get("model", ""))
    if "qwen" in model.lower():
        extra = dict(kwargs.get("extra_body") or {})
        template_kwargs = dict(extra.get("chat_template_kwargs") or {})
        template_kwargs.setdefault("enable_thinking", False)
        extra["chat_template_kwargs"] = template_kwargs
        kwargs["extra_body"] = extra
        return
    extra = kwargs.get("extra_body")
    if not extra or "chat_template_kwargs" not in extra:
        return
    extra = dict(extra)
    template_kwargs = extra.pop("chat_template_kwargs", None)
    # Preserve explicit non-thinking requests (e.g., citation_grounding_judge,
    # Judge_v, visit_summary) on gateways supporting top-level `enable_thinking`
    # (GLM, DeepSeek, MiMo) so JSON judges do not exhaust max_tokens
    # on hidden reasoning chains.
    if (
        isinstance(template_kwargs, dict)
        and template_kwargs.get("enable_thinking") is False
        and any(tok in model.lower() for tok in ("glm", "deepseek", "mimo"))
    ):
        extra.setdefault("enable_thinking", False)
    if extra:
        kwargs["extra_body"] = extra
    else:
        kwargs.pop("extra_body", None)


def _normalize_deepseek_thinking(kwargs: dict) -> None:
    """Apply the run's thinking policy to every DeepSeek V4 request."""
    model = str(kwargs.get("model", "")).lower()
    if "deepseek-v4" not in model:
        return
    mode = CONFIG.deepseek_thinking
    if mode not in ("default", "enabled", "disabled"):
        raise ValueError("SURVEY_DEEPSEEK_THINKING must be default, enabled or disabled")
    # Forced tool selection still uses the provider's non-thinking protocol.
    tool_choice = kwargs.get("tool_choice")
    if kwargs.get("tools") and tool_choice not in (None, "auto", "none"):
        mode = "disabled"
    if mode == "default":
        return
    extra = dict(kwargs.get("extra_body") or {})
    extra["thinking"] = {"type": mode}
    kwargs["extra_body"] = extra


def _normalize_deepseek_assistant_history(kwargs: dict) -> None:
    """Represent non-thinking turns explicitly when tool thinking resumes.

    DeepSeek requires the reasoning_content field on every assistant turn in
    tool history. Non-thinking forced-tool responses omit it. Preserve actual
    provider reasoning and use an empty field only for turns without reasoning.
    """
    if "deepseek-v4" not in str(kwargs.get("model", "")).lower() or not kwargs.get("tools"):
        return
    messages = kwargs.get("messages")
    if not isinstance(messages, list):
        return
    normalized = []
    for message in messages:
        if isinstance(message, dict):
            payload = dict(message)
        elif callable(getattr(message, "model_dump", None)):
            payload = message.model_dump(mode="json")
        else:
            normalized.append(message)
            continue
        if payload.get("role") == "assistant" and payload.get("reasoning_content") is None:
            payload["reasoning_content"] = ""
        normalized.append(payload)
    kwargs["messages"] = normalized


LLM_MERGE_MIDSTREAM_SYSTEM = os.getenv("LLM_MERGE_MIDSTREAM_SYSTEM", "0").strip().lower() in {
    "1", "true", "yes", "on"
}


def _normalize_qwen_system_messages(kwargs: dict) -> None:
    """Keep chat templates (Qwen, DeepSeek, GLM, etc.) from receiving system messages mid-history.

    Leading system messages are merged into one. System messages that appear
    later (per-round state blocks) are re-labelled as user messages *in place*
    instead of being merged into the leading system prompt: merging would make
    the system prompt differ on every round and defeat provider prompt caching
    for the whole conversation prefix. Set LLM_MERGE_MIDSTREAM_SYSTEM=1 to
    restore the old merge-into-first behaviour.
    """
    messages = kwargs.get("messages")
    if not isinstance(messages, list):
        return

    def _is_system(message: Any) -> bool:
        return isinstance(message, dict) and message.get("role") == "system"

    if not any(_is_system(message) for message in messages):
        return

    if LLM_MERGE_MIDSTREAM_SYSTEM:
        system_messages = [message for message in messages if _is_system(message)]
        non_system_messages = [message for message in messages if not _is_system(message)]
        system_content = "\n\n".join(
            str(message.get("content") or "").strip()
            for message in system_messages
            if str(message.get("content") or "").strip()
        )
        merged_system_message = dict(system_messages[0])
        merged_system_message["content"] = system_content
        kwargs["messages"] = [merged_system_message, *non_system_messages]
        return

    leading: list[Any] = []
    index = 0
    while index < len(messages) and _is_system(messages[index]):
        leading.append(messages[index])
        index += 1
    rest: list[Any] = []
    for message in messages[index:]:
        if _is_system(message):
            content = str(message.get("content") or "").strip()
            if not content:
                continue
            rest.append({"role": "user", "content": "[System state]\n" + content})
        else:
            rest.append(message)
    if not leading:
        kwargs["messages"] = rest
        return
    if len(leading) == 1:
        kwargs["messages"] = [leading[0], *rest]
        return
    merged = dict(leading[0])
    merged["content"] = "\n\n".join(
        str(message.get("content") or "").strip()
        for message in leading
        if str(message.get("content") or "").strip()
    )
    kwargs["messages"] = [merged, *rest]


def _normalize_qwen_tool_choice(kwargs: dict) -> None:
    """Normalize `tool_choice` across Qwen and DeepSeek OpenAI-compatible gateways."""
    model = str(kwargs.get("model", "")).lower()
    tools = kwargs.get("tools")
    if not tools:
        return
    if "qwen" in model and kwargs.get("tool_choice") == "auto":
        kwargs["tool_choice"] = "required"
    elif "deepseek" in model and kwargs.get("tool_choice") == "required":
        # SGLang/vLLM DeepSeek endpoints support named function tool_choice or "auto",
        # whereas literal "required" can hang until ReadTimeout.
        if isinstance(tools, list) and len(tools) == 1:
            fn_name = str((tools[0].get("function") or {}).get("name") or "")
            if fn_name:
                kwargs["tool_choice"] = {"type": "function", "function": {"name": fn_name}}
                return
        kwargs["tool_choice"] = "auto"


def _is_qwen_tool_request(kwargs: dict) -> bool:
    return (
        "qwen" in str(kwargs.get("model", "")).lower()
        and bool(kwargs.get("tools"))
        and kwargs.get("tool_choice") != "none"
    )


def _cap_qwen_tool_tokens(kwargs: dict) -> None:
    """Bound Qwen tool-call generations without changing normal text calls."""
    if not _is_qwen_tool_request(kwargs):
        return
    requested = kwargs.get("max_tokens")
    try:
        requested_int = int(requested)
    except (TypeError, ValueError):
        requested_int = QWEN_TOOL_MAX_TOKENS
    kwargs["max_tokens"] = min(max(1, requested_int), QWEN_TOOL_MAX_TOKENS)


def _qwen_tool_response_needs_repair(response: Any) -> bool:
    """Detect the common local-Qwen truncated bare-JSON tool response."""
    choice = response.choices[0]
    if getattr(choice, "finish_reason", "") != "length":
        return False
    message = choice.message
    if getattr(message, "tool_calls", None):
        return False
    content = str(getattr(message, "content", None) or "").strip()
    if content in {"[", "{", "```json"}:
        return True
    return len(content) <= 256 and (
        (content.startswith("[") and not content.endswith("]"))
        or (content.startswith("{") and not content.endswith("}"))
    )


def get_search_client() -> tuple[AsyncOpenAI, str]:
    """Return (AsyncOpenAI client, model_name) for the search agent."""
    return (
        AsyncOpenAI(**openai_client_kwargs(
            api_key=os.getenv("SEARCH_API_KEY"),
            base_url=os.getenv("SEARCH_BASE_URL"),
        )),
        os.getenv("SEARCH_MODEL", "gpt-4o"),
    )


def get_writer_client() -> tuple[AsyncOpenAI, str]:
    """Return (AsyncOpenAI client, model_name) for the writer agent."""
    return (
        AsyncOpenAI(**openai_client_kwargs(
            api_key=os.getenv("WRITER_API_KEY"),
            base_url=os.getenv("WRITER_BASE_URL"),
        )),
        os.getenv("WRITER_MODEL", "gpt-4o"),
    )


def _get_role_client_model(
    *,
    model_env: str,
    base_url_env: str,
    api_key_env: str,
    fallback_model_env: str = "WRITER_MODEL",
    fallback_base_url_env: str = "WRITER_BASE_URL",
    fallback_api_key_env: str = "WRITER_API_KEY",
    default_model: str = "gpt-4o",
) -> tuple[AsyncOpenAI, str]:
    """Return (client, model) with role-specific env vars + fallback."""
    api_key = os.getenv(api_key_env) or os.getenv(fallback_api_key_env)
    base_url = os.getenv(base_url_env) or os.getenv(fallback_base_url_env)
    model = os.getenv(model_env) or os.getenv(fallback_model_env) or default_model
    return (
        AsyncOpenAI(**openai_client_kwargs(
            api_key=api_key,
            base_url=base_url,
        )),
        model,
    )


def get_checklist_client() -> tuple[AsyncOpenAI, str]:
    """Checklist planner client/model."""
    return _get_role_client_model(
        model_env="CHECKLIST_MODEL",
        base_url_env="CHECKLIST_BASE_URL",
        api_key_env="CHECKLIST_API_KEY",
    )


def get_db_filter_client() -> tuple[AsyncOpenAI, str]:
    """Phase-2 DB relevance filter client/model."""
    return _get_role_client_model(
        model_env="DB_FILTER_MODEL",
        base_url_env="DB_FILTER_BASE_URL",
        api_key_env="DB_FILTER_API_KEY",
        fallback_model_env="SEARCH_MODEL",
        fallback_base_url_env="SEARCH_BASE_URL",
        fallback_api_key_env="SEARCH_API_KEY",
        default_model="deepseek-v4-flash",
    )


def get_outline_client() -> tuple[AsyncOpenAI, str]:
    """Outline generation/critic/revise/polish/review client/model."""
    return _get_role_client_model(
        model_env="OUTLINE_MODEL",
        base_url_env="OUTLINE_BASE_URL",
        api_key_env="OUTLINE_API_KEY",
    )


def get_eval_client() -> tuple[AsyncOpenAI, str]:
    """Evaluation judge client/model."""
    return _get_role_client_model(
        model_env="EVAL_MODEL",
        base_url_env="EVAL_BASE_URL",
        api_key_env="EVAL_API_KEY",
        fallback_model_env="OUTLINE_MODEL",
        fallback_base_url_env="OUTLINE_BASE_URL",
        fallback_api_key_env="OUTLINE_API_KEY",
    )


def get_markdown_client() -> tuple[AsyncOpenAI, str]:
    """Phase-3 markdown writing client/model."""
    return _get_role_client_model(
        model_env="MARKDOWN_MODEL",
        base_url_env="MARKDOWN_BASE_URL",
        api_key_env="MARKDOWN_API_KEY",
    )


def get_citation_judge_client() -> tuple[AsyncOpenAI, str]:
    """Citation judge client/model, isolated from the prose writer.

    The paper-summary endpoint is the first fallback because it is already a
    compact, non-thinking local model in the standard experiment profiles.
    The markdown endpoint remains a final compatibility fallback for profiles
    that predate the role-specific citation settings.
    """
    api_key = (
        os.getenv("CITATION_JUDGE_API_KEY")
        or os.getenv("PAPER_SEARCH_OPENAI_API_KEY")
        or os.getenv("MARKDOWN_API_KEY")
        or os.getenv("WRITER_API_KEY")
    )
    base_url = (
        os.getenv("CITATION_JUDGE_BASE_URL")
        or os.getenv("PAPER_SEARCH_OPENAI_API_BASE")
        or os.getenv("MARKDOWN_BASE_URL")
        or os.getenv("WRITER_BASE_URL")
    )
    model = (
        os.getenv("CITATION_JUDGE_MODEL")
        or os.getenv("PAPER_SEARCH_SUMMARY_MODEL_NAME")
        or os.getenv("MARKDOWN_MODEL")
        or os.getenv("WRITER_MODEL")
        or "gpt-4o"
    )
    return (
        AsyncOpenAI(**openai_client_kwargs(api_key=api_key, base_url=base_url)),
        model,
    )


def get_multimodal_client() -> tuple[AsyncOpenAI, str]:
    """Phase-3 multimodal rendering client/model."""
    return _get_role_client_model(
        model_env="MULTIMODAL_MODEL",
        base_url_env="MULTIMODAL_BASE_URL",
        api_key_env="MULTIMODAL_API_KEY",
    )


def get_latex_client() -> tuple[AsyncOpenAI, str]:
    """Phase-4 LaTeX conversion/polish client/model."""
    return _get_role_client_model(
        model_env="LATEX_MODEL",
        base_url_env="LATEX_BASE_URL",
        api_key_env="LATEX_API_KEY",
    )


# ── Robust transport: streaming, layered timeouts, continuation ─────────
# Some egress proxies cut any HTTP response
# that stays silent for ~60s, which kills long non-streaming generations with a
# bare "Connection error". Streaming keeps bytes flowing; we reassemble the
# chunks into a regular ChatCompletion so callers are unaffected.
#
# LLM_STREAM_MODE:
#   auto   (default) stream every request; if a gateway rejects stream=True,
#          remember that for its base_url and fall back to non-streaming.
#   always stream every request, never fall back.
#   never  plain non-streaming requests (old behaviour).
# The legacy switch LLM_FORCE_STREAM=0/1 still works (0 → never, 1 → auto).
def _env_flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: str, minimum: float = 0.0) -> float:
    try:
        return max(minimum, float(os.getenv(name, default)))
    except ValueError:
        return max(minimum, float(default))


def _resolve_stream_mode() -> str:
    mode = os.getenv("LLM_STREAM_MODE", "").strip().lower()
    if mode in ("auto", "always", "never"):
        return mode
    legacy = os.getenv("LLM_FORCE_STREAM")
    if legacy is not None and legacy.strip().lower() in ("0", "false", "no", "off"):
        return "never"
    return "auto"


LLM_STREAM_MODE = _resolve_stream_mode()
LLM_FORCE_STREAM = LLM_STREAM_MODE != "never"  # kept for backwards compatibility
# Timeouts (seconds). Connect failures are detected fast; a long generation is
# limited only by "no bytes for too long" and by an overall wall-clock cap.
LLM_CONNECT_TIMEOUT = _env_float("LLM_CONNECT_TIMEOUT", "20", 1.0)
LLM_WRITE_TIMEOUT = _env_float("LLM_WRITE_TIMEOUT", "60", 1.0)
# Wait for the first byte of a streamed answer (queueing + prefill of a long
# prompt + thinking models that send nothing for a while).
LLM_STREAM_FIRST_TOKEN_TIMEOUT = _env_float("LLM_STREAM_FIRST_TOKEN_TIMEOUT", "300", 1.0)
# Once tokens flow, a gap longer than this means the stream is dead.
LLM_STREAM_IDLE_TIMEOUT = _env_float("LLM_STREAM_IDLE_TIMEOUT", "120", 1.0)
# Hard cap on one streamed request (0 disables).
LLM_STREAM_TOTAL_TIMEOUT = _env_float("LLM_STREAM_TOTAL_TIMEOUT", "1800")
# Retry delay after a stream that died mid-way (server is alive; retry soon).
LLM_STREAM_RETRY_SECONDS = _env_float("LLM_STREAM_RETRY_SECONDS", "2")
# A stream that breaks after at least this many characters of plain text is
# resumed from where it stopped instead of regenerated from scratch.
LLM_STREAM_SALVAGE_MIN_CHARS = int(_env_float("LLM_STREAM_SALVAGE_MIN_CHARS", "800"))
# finish_reason=length on plain-text answers: ask the model to continue up to
# this many times and stitch the pieces (0 disables). Only for requests whose
# max_tokens >= LLM_LENGTH_CONTINUE_MIN_MAX_TOKENS, without tools / n>1 /
# response_format, so short classification calls keep their hard cap.
LLM_LENGTH_CONTINUE_MAX = int(_env_float("LLM_LENGTH_CONTINUE_MAX", "2"))
LLM_LENGTH_CONTINUE_MIN_MAX_TOKENS = int(
    _env_float("LLM_LENGTH_CONTINUE_MIN_MAX_TOKENS", "1024")
)
LLM_CONTINUE_PROMPT = os.getenv(
    "LLM_CONTINUE_PROMPT",
    "Your previous reply was cut off. Continue it exactly from the next character "
    "after where it stopped. Output only the continuation: do not repeat any "
    "earlier text, do not restart, and do not add code fences, headings or "
    "commentary that were not already open.",
)
_NO_STREAM_BASE_URLS: set[str] = set()
LLM_RETRY_STATS.update(
    {
        "stream_interrupted": 0,
        "stream_salvaged": 0,
        "length_continuations": 0,
        "stream_fallbacks": 0,
    }
)


class LLMStreamStalled(TimeoutError):
    """No chunk arrived within the idle/first-token window (stream timed out)."""


class LLMStreamInterrupted(Exception):
    """A stream broke after partial output; carries what was received."""

    def __init__(self, cause: BaseException, acc: "_StreamAccumulator") -> None:
        super().__init__(f"stream interrupted after {acc.chars} chars: {cause!s}")
        self.cause = cause
        self.acc = acc


def _is_stream_interruption(error: Exception) -> bool:
    return isinstance(error, (LLMStreamStalled, LLMStreamInterrupted))


def _build_timeout(stream: bool) -> Any:
    """Layered httpx timeout: fast connect, long read (= per-byte gap)."""
    try:
        import httpx
    except ImportError:  # pragma: no cover - openai always ships httpx
        return LLM_REQUEST_TIMEOUT if LLM_REQUEST_TIMEOUT > 0 else None
    if stream:
        read = LLM_STREAM_FIRST_TOKEN_TIMEOUT
    else:
        read = LLM_REQUEST_TIMEOUT if LLM_REQUEST_TIMEOUT > 0 else None
    return httpx.Timeout(
        connect=LLM_CONNECT_TIMEOUT,
        read=read,
        write=LLM_WRITE_TIMEOUT,
        pool=LLM_CONNECT_TIMEOUT,
    )


def _client_key(client: Any) -> str:
    return str(getattr(client, "base_url", "") or id(client))


def _should_stream(client: Any, request_kwargs: dict[str, Any]) -> bool:
    if request_kwargs.get("stream"):
        return False  # caller handles its own stream
    if LLM_STREAM_MODE == "never":
        return False
    if LLM_STREAM_MODE == "auto" and _client_key(client) in _NO_STREAM_BASE_URLS:
        return False
    return True


def _is_stream_unsupported_error(error: Exception) -> bool:
    if getattr(error, "status_code", None) not in (400, 404, 405, 415, 422, 501):
        return False
    text = str(error).lower()
    return "stream" in text and any(
        word in text for word in ("support", "not allowed", "invalid", "unknown", "unrecognized")
    )


def _stream_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    out = dict(kwargs)
    out["stream"] = True
    out.setdefault("stream_options", {"include_usage": True})
    return out


class _StreamAccumulator:
    def __init__(self) -> None:
        self.meta: dict[str, Any] = {}
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: Any = None
        self.role = "assistant"
        self.usage: Any = None
        self.chars = 0
        self.chunks = 0

    @property
    def text(self) -> str:
        return "".join(self.content)

    def add(self, chunk: Any) -> None:
        self.chunks += 1
        if not self.meta:
            self.meta = {
                "id": getattr(chunk, "id", None) or "stream",
                "created": getattr(chunk, "created", None) or int(time.time()),
                "model": getattr(chunk, "model", None) or "",
            }
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.usage = usage.model_dump() if hasattr(usage, "model_dump") else usage
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "finish_reason", None):
                self.finish_reason = choice.finish_reason
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            if getattr(delta, "role", None):
                self.role = delta.role
            if getattr(delta, "content", None):
                self.content.append(delta.content)
                self.chars += len(delta.content)
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                self.reasoning.append(rc)
            for tc in getattr(delta, "tool_calls", None) or []:
                idx = getattr(tc, "index", None)
                if idx is None:
                    idx = len(self.tool_calls)
                slot = self.tool_calls.setdefault(
                    idx, {"id": None, "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if getattr(tc, "id", None):
                    slot["id"] = tc.id
                fn = getattr(tc, "function", None)
                if fn is not None:
                    if getattr(fn, "name", None):
                        slot["function"]["name"] += fn.name
                    if getattr(fn, "arguments", None):
                        slot["function"]["arguments"] += fn.arguments

    def build(self) -> Any:
        from openai.types.chat import ChatCompletion

        tool_calls = []
        for i in sorted(self.tool_calls):
            slot = self.tool_calls[i]
            if not slot["id"]:
                slot["id"] = f"call_{i}"
            tool_calls.append(slot)
        message: dict[str, Any] = {
            "role": self.role or "assistant",
            "content": "".join(self.content) if self.content else (None if tool_calls else ""),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        if self.reasoning:
            message["reasoning_content"] = "".join(self.reasoning)
        finish = self.finish_reason or ("tool_calls" if tool_calls else "stop")
        payload = {
            **self.meta,
            "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
        }
        if self.usage is not None:
            payload["usage"] = self.usage
        return ChatCompletion.model_validate(payload)


def _stream_deadline() -> float | None:
    if LLM_STREAM_TOTAL_TIMEOUT <= 0:
        return None
    return time.monotonic() + LLM_STREAM_TOTAL_TIMEOUT


def _close_quietly(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


async def _aclose_quietly(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if not callable(close):
        return
    try:
        result = close()
        if asyncio.iscoroutine(result):
            await result
    except Exception:
        pass


def _create_sync(client: OpenAI, request_kwargs: dict[str, Any]) -> Any:
    if not _should_stream(client, request_kwargs):
        return client.chat.completions.create(**request_kwargs)
    stream = client.chat.completions.create(**_stream_kwargs(request_kwargs))
    if hasattr(stream, "choices") or not hasattr(stream, "__iter__"):
        # Gateway/mock ignored stream=True and returned a full completion.
        return stream
    acc = _StreamAccumulator()
    deadline = _stream_deadline()
    try:
        # Per-byte gaps are bounded by the httpx read timeout; the wall-clock
        # cap is checked between chunks.
        for chunk in stream:
            acc.add(chunk)
            if deadline is not None and time.monotonic() > deadline:
                raise LLMStreamStalled(
                    f"stream exceeded LLM_STREAM_TOTAL_TIMEOUT={LLM_STREAM_TOTAL_TIMEOUT:.0f}s"
                )
    except Exception as exc:
        _close_quietly(stream)
        if acc.chunks:
            raise LLMStreamInterrupted(exc, acc) from exc
        raise
    return acc.build()


async def _create_async(client: AsyncOpenAI, request_kwargs: dict[str, Any]) -> Any:
    if not _should_stream(client, request_kwargs):
        return await client.chat.completions.create(**request_kwargs)
    stream = await client.chat.completions.create(**_stream_kwargs(request_kwargs))
    if hasattr(stream, "choices") or not hasattr(stream, "__aiter__"):
        # Gateway/mock ignored stream=True and returned a full completion.
        return stream
    acc = _StreamAccumulator()
    deadline = _stream_deadline()
    iterator = stream.__aiter__()
    try:
        while True:
            # First substantive token (content or tool_call) may take longer due
            # to prefill or reasoning; empty role-only chunks must not shrink
            # the window to idle prematurely.
            has_output = bool(acc.chars or acc.tool_calls)
            window = LLM_STREAM_IDLE_TIMEOUT if has_output else LLM_STREAM_FIRST_TOKEN_TIMEOUT
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LLMStreamStalled(
                        f"stream exceeded LLM_STREAM_TOTAL_TIMEOUT={LLM_STREAM_TOTAL_TIMEOUT:.0f}s"
                    )
                window = min(window, remaining)
            try:
                chunk = await asyncio.wait_for(iterator.__anext__(), timeout=window)
            except StopAsyncIteration:
                break
            except asyncio.TimeoutError as exc:
                raise LLMStreamStalled(
                    f"stream timed out: no chunk for {window:.0f}s "
                    f"({'idle' if has_output else 'first token'})"
                ) from exc
            acc.add(chunk)
    except Exception as exc:
        await _aclose_quietly(stream)
        if acc.chunks:
            raise LLMStreamInterrupted(exc, acc) from exc
        raise
    return acc.build()


# ── Continuation helpers ───────────────────────────────────────────────
def _response_content(response: Any) -> str:
    try:
        return str(response.choices[0].message.content or "")
    except (AttributeError, IndexError):
        return ""


def _response_has_tool_calls(response: Any) -> bool:
    try:
        return bool(getattr(response.choices[0].message, "tool_calls", None))
    except (AttributeError, IndexError):
        return False


def _continuation_eligible(request_kwargs: dict[str, Any]) -> bool:
    if request_kwargs.get("tools") or request_kwargs.get("functions"):
        return False
    if request_kwargs.get("response_format"):
        return False
    if int(request_kwargs.get("n") or 1) > 1:
        return False
    try:
        max_tokens = int(request_kwargs.get("max_tokens") or request_kwargs.get("max_completion_tokens") or 0)
    except (TypeError, ValueError):
        max_tokens = 0
    # No explicit cap means the server default; continuing is still useful.
    return max_tokens == 0 or max_tokens >= LLM_LENGTH_CONTINUE_MIN_MAX_TOKENS


def _continuation_request(request_kwargs: dict[str, Any], partial: str) -> dict[str, Any]:
    """Original messages unchanged (prompt-cache prefix kept) + partial + ask."""
    out = dict(request_kwargs)
    out["messages"] = list(request_kwargs.get("messages") or []) + [
        {"role": "assistant", "content": partial},
        {"role": "user", "content": LLM_CONTINUE_PROMPT},
    ]
    return out


_FENCE_RE = re.compile(r"^\s*```[A-Za-z0-9_-]*\s*\n")


def _stitch_continuation(partial: str, addition: str) -> str:
    """Join a continuation, dropping a restarted fence and repeated overlap."""
    if not partial:
        return addition
    if not addition:
        return partial
    if _FENCE_RE.match(addition) and partial.count("```") % 2 == 1:
        addition = _FENCE_RE.sub("", addition, count=1)
    tail = partial[-400:]
    for k in range(min(len(tail), len(addition)), 15, -1):
        if addition.startswith(tail[-k:]):
            addition = addition[k:]
            break
    else:
        stripped = addition.lstrip()
        for k in range(min(len(tail), len(stripped)), 15, -1):
            if stripped.startswith(tail[-k:]):
                addition = stripped[k:]
                break
    return partial + addition


def _sum_usage(responses: list[Any]) -> dict[str, int] | None:
    total: dict[str, int] = {}
    found = False
    for response in responses:
        usage = getattr(response, "usage", None)
        if usage is None:
            continue
        found = True
        data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            total[key] = total.get(key, 0) + int(data.get(key) or 0)
    return total if found else None


def _merged_response(last: Any, content: str, finish: str, pieces: list[Any]) -> Any:
    from openai.types.chat import ChatCompletion

    payload = last.model_dump() if hasattr(last, "model_dump") else dict(last)
    choice = payload["choices"][0]
    choice["message"]["content"] = content
    choice["finish_reason"] = finish
    usage = _sum_usage(pieces)
    if usage is not None:
        payload["usage"] = usage
    return ChatCompletion.model_validate(payload)


def _partial_response(acc: "_StreamAccumulator", content: str, pieces: list[Any]) -> Any:
    acc.finish_reason = "length"
    built = acc.build()
    return _merged_response(built, content, "length", pieces or [built])


_NON_RETRYABLE_STATUS = (400, 401, 402, 403, 404, 413, 422)


class _ChatCall:
    """Retry / fallback / continuation state machine shared by sync and async.

    The caller loop asks next_request(), performs it, then reports the outcome
    with on_success() or on_error(); each returns an action tuple:
      ("return", response) · ("retry", delay_seconds) · ("raise", exc)
    """

    def __init__(self, client: Any, kwargs: dict[str, Any]) -> None:
        self.client = client
        self.base = dict(kwargs)
        self.can_continue = _continuation_eligible(self.base)
        self.repair_left = QWEN_TOOL_REPAIR_RETRIES
        self.attempt = 0  # failures in the current logical step
        self.partial = ""  # stitched text produced so far
        self.pieces: list[Any] = []  # completed responses (for usage/merge)
        self.continuations = 0
        self.last_acc: _StreamAccumulator | None = None

    def next_request(self) -> dict[str, Any]:
        LLM_RETRY_STATS["requests"] += 1
        if self.partial:
            return _continuation_request(self.base, self.partial)
        return self.base

    def _finish_with(self, response: Any, content: str) -> tuple[str, Any]:
        if not self.pieces or (len(self.pieces) == 1 and not self.partial):
            return "return", response
        finish = str(getattr(response.choices[0], "finish_reason", "") or "stop")
        return "return", _merged_response(response, content, finish, self.pieces)

    def on_success(self, response: Any) -> tuple[str, Any]:
        _note_request_success()
        record_task_token_usage(response, model=str(self.base.get("model") or ""))
        if (
            not self.partial
            and _is_qwen_tool_request(self.base)
            and _qwen_tool_response_needs_repair(response)
            and self.repair_left > 0
        ):
            self.repair_left -= 1
            self.base = dict(self.base)
            self.base["temperature"] = 0.0
            self.base["max_tokens"] = min(
                int(self.base.get("max_tokens") or QWEN_TOOL_MAX_TOKENS),
                QWEN_TOOL_REPAIR_MAX_TOKENS,
            )
            print(
                "[LLM] Qwen tool response truncated; retrying with "
                f"max_tokens={self.base['max_tokens']}"
            )
            self.attempt = 0
            return "retry", 0.0
        self.pieces.append(response)
        text = _response_content(response)
        content = _stitch_continuation(self.partial, text) if self.partial else text
        finish = str(getattr(response.choices[0], "finish_reason", "") or "")
        stripped = content.strip()
        # Do not stitch degenerate 1-7 char prefixes (e.g. `{"` after thinking
        # exhausted max_tokens) or truncated strict-JSON judge payloads; return
        # finish=length directly so the caller can retry with a larger budget.
        is_strict_json_req = any(
            isinstance(m, dict)
            and any(
                marker in str(m.get("content") or "").lower()
                for marker in ("return strict json", "compact json object only", "valid json object")
            )
            for m in (self.base.get("messages") or [])
        )
        can_stitch_length = (
            len(stripped) >= 8
            and not (is_strict_json_req and stripped.startswith("{"))
        )
        if (
            finish == "length"
            and self.can_continue
            and can_stitch_length
            and not _response_has_tool_calls(response)
            and self.continuations < LLM_LENGTH_CONTINUE_MAX
        ):
            self.continuations += 1
            self.partial = content
            self.attempt = 0
            LLM_RETRY_STATS["length_continuations"] += 1
            print(
                f"[LLM] finish=length after {len(content)} chars; "
                f"continuing ({self.continuations}/{LLM_LENGTH_CONTINUE_MAX})"
            )
            return "retry", 0.0
        return self._finish_with(response, content)

    def _give_up(self, error: Exception) -> tuple[str, Any]:
        # Prefer returning the text we already have (finish=length) over a crash.
        if self.partial and self.pieces:
            last = self.pieces[-1]
            print(f"[LLM] continuation failed ({error!s}); returning partial text")
            return "return", _merged_response(last, self.partial, "length", self.pieces)
        if self.partial and self.last_acc is not None:
            print(f"[LLM] stream retries exhausted ({error!s}); returning salvaged text")
            return "return", _partial_response(self.last_acc, self.partial, self.pieces)
        if isinstance(error, LLMStreamInterrupted):
            error = error.cause if isinstance(error.cause, Exception) else error
        return "raise", RuntimeError(
            f"LLM request failed after {MAX_CHAT_RETRIES} attempts: {error}"
        )

    def on_error(self, error: Exception) -> tuple[str, Any]:
        if LLM_STREAM_MODE == "auto" and _is_stream_unsupported_error(error) and _should_stream(
            self.client, self.base
        ):
            _NO_STREAM_BASE_URLS.add(_client_key(self.client))
            LLM_RETRY_STATS["stream_fallbacks"] += 1
            print("[LLM] gateway rejected stream=True; falling back to non-streaming")
            return "retry", 0.0
        status = getattr(error, "status_code", None)
        if status in _NON_RETRYABLE_STATUS:
            if self.partial and self.pieces:
                # e.g. context window exceeded by the continuation request.
                return self._give_up(error)
            return "raise", error

        interrupted = _is_stream_interruption(error)
        if isinstance(error, LLMStreamInterrupted):
            LLM_RETRY_STATS["stream_interrupted"] += 1
            acc = error.acc
            if (
                self.can_continue
                and not acc.tool_calls
                and acc.chars >= LLM_STREAM_SALVAGE_MIN_CHARS
            ):
                self.partial = _stitch_continuation(self.partial, acc.text)
                self.last_acc = acc
                LLM_RETRY_STATS["stream_salvaged"] += 1
                print(
                    f"[LLM] stream broke after {acc.chars} chars; "
                    "will resume from the received text"
                )
        elif isinstance(error, LLMStreamStalled):
            LLM_RETRY_STATS["stream_interrupted"] += 1

        _note_request_failure(error)
        self.attempt += 1
        if self.attempt >= MAX_CHAT_RETRIES:
            return self._give_up(error)
        if interrupted:
            delay = LLM_STREAM_RETRY_SECONDS * self.attempt
            delay += random.uniform(0.0, min(1.0, delay * 0.1)) if delay > 0 else 0.0
        else:
            delay = _retry_delay_seconds(self.client, error, self.attempt - 1)
        print(
            f"[LLM] retry {self.attempt}/{MAX_CHAT_RETRIES} failed: {error!s}; "
            f"sleep {delay:.1f}s"
        )
        return "retry", delay


def _prepare_kwargs(client: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    _strip_qwen_only_extra_body(kwargs)
    _normalize_deepseek_thinking(kwargs)
    _normalize_deepseek_assistant_history(kwargs)
    _normalize_qwen_system_messages(kwargs)
    _normalize_qwen_tool_choice(kwargs)
    _cap_qwen_tool_tokens(kwargs)
    return dict(kwargs)


def _with_timeout(client: Any, request: dict[str, Any], caller_timeout: bool) -> dict[str, Any]:
    if caller_timeout:
        return request
    if LLM_REQUEST_TIMEOUT <= 0 and not _should_stream(client, request):
        return request
    out = dict(request)
    out["timeout"] = _build_timeout(_should_stream(client, request))
    return out


def chat_completions_create_sync(client: OpenAI, **kwargs: Any) -> Any:
    """
    Sync chat.completions.create with streaming, layered timeouts, retries and
    finish=length continuation. Use this in threads (tool_browse, tool_visit,
    etc.) where async is unavailable. A caller-supplied timeout is respected.
    """
    caller_timeout = "timeout" in kwargs
    call = _ChatCall(client, _prepare_kwargs(client, kwargs))
    while True:
        wait = _breaker_wait_seconds()
        if wait > 0:
            time.sleep(wait)
        request = _with_timeout(client, call.next_request(), caller_timeout)
        try:
            action, value = call.on_success(_create_sync(client, request))
        except Exception as e:
            action, value = call.on_error(e)
        if action == "return":
            return value
        if action == "raise":
            raise value
        if value > 0:
            time.sleep(value)


async def chat_completions_create(client: AsyncOpenAI, **kwargs: Any) -> Any:
    """
    Async chat.completions.create with streaming, layered timeouts, retries and
    finish=length continuation. A caller-supplied timeout is respected.
    Raises RuntimeError after MAX_CHAT_RETRIES failures of one step.
    """
    caller_timeout = "timeout" in kwargs
    call = _ChatCall(client, _prepare_kwargs(client, kwargs))
    while True:
        wait = _breaker_wait_seconds()
        if wait > 0:
            await asyncio.sleep(wait)
        request = _with_timeout(client, call.next_request(), caller_timeout)
        try:
            action, value = call.on_success(await _create_async(client, request))
        except Exception as e:
            action, value = call.on_error(e)
        if action == "return":
            return value
        if action == "raise":
            raise value
        if value > 0:
            await asyncio.sleep(value)


def _one_line_preview(text: str, limit: int) -> str:
    s = " ".join(text.split())
    if len(s) <= limit:
        return s
    return s[: limit - 1] + "…"


def log_llm_response(phase: str, response: Any, text_preview: int = 140) -> None:
    """One-line debug summary: finish_reason, optional text snippet, tool calls."""
    choice = response.choices[0]
    msg = choice.message
    parts = [f"{phase}", f"finish={choice.finish_reason}"]
    content = getattr(msg, "content", None) or ""
    if content.strip():
        parts.append(f"text={_one_line_preview(content, text_preview)!r}")
    tool_calls = getattr(msg, "tool_calls", None) or []
    if tool_calls:
        names = []
        for tc in tool_calls:
            fn = tc.function.name
            raw = tc.function.arguments or ""
            frag = _one_line_preview(raw, 72)
            names.append(f"{fn}({frag!r})")
        parts.append("tools=" + " | ".join(names))
    print("[LLM] " + " · ".join(parts))


def parse_tool_args(arguments: str) -> dict:
    """Safely parse tool call arguments from JSON string."""
    try:
        return json.loads(arguments)
    except json.JSONDecodeError:
        return {}


# ---------------------------------------------------------------------------
# Qwen-style XML tool-call fallback parser
# ---------------------------------------------------------------------------
# Some models (e.g. Qwen served via sglang) occasionally emit tool calls as
# inline XML inside the assistant message content instead of using the OpenAI
# `tool_calls` field.  We parse a few common shapes and synthesise proper
# ChatCompletionMessageToolCall objects so the rest of the agent loop keeps
# working unchanged.
#
# Supported shapes (all wrapped by <tool_call> ... </tool_call>):
#   A) <function=NAME>
#        <parameter=KEY>VALUE</parameter>
#        ...
#      </function>
#   B) {"name": "NAME", "arguments": {...}}   (JSON body)
#   C) NAME\n```json\n{...}\n```               (plain-text then fenced JSON)

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNCTION_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)</function>", re.DOTALL | re.IGNORECASE)
_PARAMETER_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)


def _coerce_value(raw: str) -> Any:
    """Best-effort coerce an XML parameter value to JSON-native type."""
    s = raw.strip()
    if not s:
        return ""
    # Try JSON first (handles numbers, bools, lists, objects, quoted strings)
    try:
        return json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return s


def _parse_single_block(block: str) -> tuple[str, dict] | None:
    body = block.strip()
    # Shape B: JSON body
    if body.startswith("{"):
        try:
            obj = json.loads(body)
            name = obj.get("name") or obj.get("function")
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if name:
                return str(name), dict(args or {})
        except json.JSONDecodeError:
            pass

    # Shape A: <function=...>...<parameter=...>...</parameter></function>
    fn_match = _FUNCTION_RE.search(body)
    if fn_match:
        name = fn_match.group(1).strip()
        params_body = fn_match.group(2)
        args: dict = {}
        for k, v in _PARAMETER_RE.findall(params_body):
            args[k.strip()] = _coerce_value(v)
        return name, args

    return None


def extract_xml_tool_calls(text: str) -> tuple[list[ChatCompletionMessageToolCall], str]:
    """Extract tool calls from raw XML text.  Returns (tool_calls, cleaned_text).

    If no XML tool calls are detected, returns ([], original_text).
    """
    if not text or "<tool_call>" not in text.lower():
        return [], text

    tool_calls: list[ChatCompletionMessageToolCall] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(text):
        parsed = _parse_single_block(block)
        if not parsed:
            continue
        name, args = parsed
        tool_calls.append(
            _ToolCallCls(
                id=f"call_{uuid.uuid4().hex[:16]}",
                type="function",
                function=_ToolCallFunction(
                    name=name,
                    arguments=json.dumps(args, ensure_ascii=False),
                ),
            )
        )

    cleaned = _TOOL_CALL_BLOCK_RE.sub("", text).strip() if tool_calls else text
    return tool_calls, cleaned


def extract_json_tool_calls(
    text: str,
) -> tuple[list[ChatCompletionMessageToolCall], str]:
    """Extract Qwen required-tool output encoded as a bare JSON object or list."""
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return [], text
    items = payload if isinstance(payload, list) else [payload]
    tool_calls: list[ChatCompletionMessageToolCall] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        function = item.get("function")
        if isinstance(function, dict):
            name = function.get("name")
            args = function.get("arguments") or {}
        else:
            name = item.get("name")
            args = item.get("parameters")
            if args is None:
                args = item.get("arguments") or {}
        if not name:
            continue
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        tool_calls.append(
            _ToolCallCls(
                id=f"call_{uuid.uuid4().hex[:16]}",
                type="function",
                function=_ToolCallFunction(
                    name=str(name),
                    arguments=json.dumps(args, ensure_ascii=False),
                ),
            )
        )
    return (tool_calls, "" if tool_calls else text)


def extract_tool_calls_from_message(message: Any) -> list[Any]:
    """Return tool_calls from a ChatCompletion message, falling back to XML parsing.

    Mutates ``message.tool_calls`` and ``message.content`` when XML fallback
    succeeds, so downstream code can keep using the standard tool_calls field.
    """
    tool_calls = list(getattr(message, "tool_calls", None) or [])
    assistant_text = (message.content or "").strip()
    if not tool_calls and assistant_text:
        xml_tcs, cleaned = extract_xml_tool_calls(assistant_text)
        if xml_tcs:
            message.tool_calls = xml_tcs
            message.content = cleaned or None
            tool_calls = list(xml_tcs)
    if not tool_calls and assistant_text:
        json_tcs, cleaned = extract_json_tool_calls(assistant_text)
        if json_tcs:
            message.tool_calls = json_tcs
            message.content = cleaned or None
            tool_calls = list(json_tcs)
    return tool_calls
