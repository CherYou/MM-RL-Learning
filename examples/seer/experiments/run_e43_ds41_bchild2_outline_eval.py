#!/usr/bin/env python3
"""Step E4.3: Re-run DeepSeek-V4.1-Flash 7-topic DSB outline-only construction & GLM-5.3-Flash
cross-model blind rubric + pairwise win-rate under production defaults:
  - max_expanded_children_per_node = 2 (B_child = 2)
  - max_total_leaves = 30
Outputs directly to `experiments/results_archive/dsb7_blind_outline_bchild2/`.
"""
from __future__ import annotations

import asyncio
import dataclasses
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = REPO_ROOT / "experiments" / "review_audit_20261214"
for p in (str(REPO_ROOT), str(AUDIT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

load_dotenv(REPO_ROOT / ".env", override=False)
os.environ["WEB_SEARCH_ENGINE"] = "jina"

import run_live_gateway_experiments as rlt  # type: ignore
import seer.agents.outline_react as ora  # type: ignore


async def main() -> int:
    rlt._install_hooks()
    out_root = REPO_ROOT / "experiments" / "results_archive" / "dsb7_blind_outline_bchild2"
    out_root.mkdir(parents=True, exist_ok=True)
    rlt.LIVE_OUT = out_root

    # Intercept dataclasses.replace on ora.CONFIG inside run_suite2 so B_child=2 & max_total_leaves=30 take effect
    _orig_replace = dataclasses.replace

    def _patched_replace(obj, /, **changes):
        if obj is ora.CONFIG:
            changes["max_expanded_children_per_node"] = 2
            changes["max_total_leaves"] = 30
        return _orig_replace(obj, **changes)

    rlt.dataclasses.replace = _patched_replace
    try:
        res = await rlt.run_suite2_live_e2e_tree_construction(
            models=("deepseek-v4.1-flash",),
            max_topics=7,
        )
    finally:
        rlt.dataclasses.replace = _orig_replace

    ds = res.get("deepseek-v4.1-flash") or {}
    print("\n=== [STEP E4.3 COMPLETE] DeepSeek-V4.1-Flash (B_child=2, max_total_leaves=30) ===", flush=True)
    print("Telemetry:", ds.get("seer_full_recursive_telemetry"))
    print("Direct Quality:", ds.get("direct_outline_quality_comparison"))
    print("Repair Correctness:", ds.get("repair_correctness"))
    print("Win Rates:", ds.get("blinded_pairwise_win_rates"))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
