"""Preflight check for SEER/.env on <COMPUTE_NODE> via node egress proxy (never prints API keys)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from dotenv import dotenv_values
from openai import OpenAI

os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("HTTPS_PROXY", "<HTTP_PROXY_URL>")
os.environ.setdefault("HTTP_PROXY", "<HTTP_PROXY_URL>")

env_path = Path(__file__).resolve().parents[2] / '.env'
env = dotenv_values(env_path)
api_key = str(env.get("WRITER_API_KEY") or "").strip()
base_url = str(env.get("WRITER_BASE_URL") or "https://api.openai-compatible.example/v1").strip()

out = {}
client = OpenAI(api_key=api_key, base_url=base_url, timeout=20.0, max_retries=0)
for model in ("glm-5.3-flash", "deepseek-v4.1-flash"):
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply OK"}],
            max_tokens=8,
        )
        out[model] = {"ok": True, "reply": (resp.choices[0].message.content or "").strip()[:20]}
    except Exception as exc:
        msg = f"{type(exc).__name__} (HTTP {getattr(exc, 'status_code', 'n/a')}): {str(exc)[:160]}"
        if api_key and len(api_key) > 6:
            msg = msg.replace(api_key, "[REDACTED]")
        out[model] = {"ok": False, "error": msg}

print(json.dumps(out, ensure_ascii=False, indent=2))
