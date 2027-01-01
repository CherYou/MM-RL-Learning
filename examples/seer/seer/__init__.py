"""SEER: evidence-grounded multi-agent survey generation."""

from .agents.outline_react import build_outline_tree, run_outline_react_agent
from .core.settings import (
    AutoDraftConfig,
    AutoOutlineConfig,
    DRAFT_CONFIG,
    OUTLINE_CONFIG,
    load_draft_config,
    load_outline_config,
)

__all__ = [
    "build_outline_tree",
    "run_outline_react_agent",
    "AutoOutlineConfig",
    "AutoDraftConfig",
    "OUTLINE_CONFIG",
    "DRAFT_CONFIG",
    "load_outline_config",
    "load_draft_config",
]
