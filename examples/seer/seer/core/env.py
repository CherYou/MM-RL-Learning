"""Local environment loader for SEER.

Load order:
1. ``SURVEY_ENV_FILE`` if explicitly provided;
2. ``SEER/.env``;
3. process default dotenv lookup.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_LOCAL_ENV = PROJECT_ROOT / ".env"


def _resolve_explicit_env() -> Path | None:
    raw = os.getenv("SURVEY_ENV_FILE", "").strip()
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()
    return path


def _should_override_env() -> bool:
    return os.getenv("SURVEY_ENV_OVERRIDE", "").strip().lower() in {"1", "true", "yes", "on"}


def load_survey_env() -> Path | None:
    explicit = _resolve_explicit_env()
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    candidates.append(_DEFAULT_LOCAL_ENV)
    override = _should_override_env()

    for path in candidates:
        if path.exists():
            # Respect explicit caller environment variables (e.g. WRITER_MODEL=glm-5.3-flash)
            # unless SURVEY_ENV_OVERRIDE=1 is explicitly requested.
            load_dotenv(path, override=override)
            return path
    load_dotenv(override=override)
    return None


LOADED_ENV_PATH = load_survey_env()
