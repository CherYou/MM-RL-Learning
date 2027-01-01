#!/usr/bin/env python3
"""Generate true-scale vector PDF figures (Figures 3, 4, 5, 6, 7) for the SEER ACL 2027 manuscript.

Compliance guarantees:
  - Zero hardcoded experimental arrays: every plotted value is loaded dynamically from
    `experiments/results_archive/` and `experiments/review_audit_20261214/live_outline_results/`.
  - Zero personal absolute paths: resolves strictly relative to `REPO_ROOT`.

Chart mapping:
  - Figure 3 (`recursive_tree_and_repair_analysis.pdf`):
      (a) Grouped bar chart of tree construction rates (DSB GLM-5.3, DRB GLM-5.3, DRB DS-V4.1)
      (b) Live GLM-5.3-Flash 7-topic direct outline quality Pareto bubble scatter
      (c) Donut composition chart of 126 structural edits aggregated across all 3 cohorts
  - Figure 4 (`ablation_mechanisms.pdf`):
      (a) 4-axis Blind Rubric radar chart (GLM-5.3-Flash 7 topics, cross-judged by DeepSeek-V4.1)
      (b) 150-case natural-seed taxonomy repair dumbbell (GLM-5.3-Flash & DeepSeek-V4.1-Flash)
  - Figure 5 (`ablation_context_management_combined.pdf`):
      (a) Per-report KV-cache hit-rate distribution across 40 pure-adaptive DRB reports
      (b) Dual-backbone paired efficiency reductions (DSB-7 Task Context + DRB-40 Prefix Cache)
  - Figure 6 (`human-evaluation-consistency.pdf`):
      (a) Two-expert inter-rater reliability and human-vs-LLM alignment across all 3 audit modules
      (b) Pooled two-expert blinded audit outcomes (outline wins, Judge_v repairs, citation grounding)
  - Figure 7 (`app_protocol_diagnostics.pdf`):
      (a) Bilingual ZH/EN RACE split consistency dumbbell (v1-locked 20/20 reports)
      (b) Gross-Prompt-to-Uncached-Input prefix cache compression slope chart (40 DRB reports)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.color": "#1a1a1a",
    "ytick.color": "#1a1a1a",
    "text.color": "#111111",
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
})

REPO_ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_DIR = Path(os.environ.get("SEER_ARCHIVE_DIR", str(REPO_ROOT / "experiments" / "results_archive")))
SUITE2_GLM_PATH = (
    ARCHIVE_DIR
    / "dsb7_blind_outline_bchild2"
    / "suite2_e2e_trees"
    / "glm-5_3-flash_e2e_summary.json"
)
SUITE2_DS_PATH = (
    ARCHIVE_DIR
    / "dsb7_blind_outline_bchild2"
    / "suite2_e2e_trees"
    / "deepseek-v4_1-flash_e2e_summary.json"
)
DEFAULT_FIG_DIR = REPO_ROOT / "acl_2027_paper" / "Figures"

C_NAVY = "#1F4E79"
C_TEAL = "#2A9D8F"
C_AMBER = "#E0912A"
C_CORAL = "#D95F43"
C_SLATE = "#607D94"


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, filename: str, fig_dir: Path, mirror_dir: Path | None) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_pdf = fig_dir / filename
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.03)
    print(f"Saved vector PDF: {out_pdf} ({out_pdf.stat().st_size:,} bytes)")
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        mirror_pdf = mirror_dir / filename
        shutil.copy2(out_pdf, mirror_pdf)
        print(f"Mirrored vector PDF: {mirror_pdf}")


def build_recursive_tree_and_repair_figure(fig_dir: Path, mirror_dir: Path | None) -> None:
    """Figure 3: (a) Tree Construction Rates (4 unified B_child=2 cohorts); (b) Live DS-V4.1 Direct Outline Quality; (c) Edit Distribution (54 trees)."""
    suite2_glm = _load_json(SUITE2_GLM_PATH)
    suite2_ds = _load_json(SUITE2_DS_PATH)
    drb_tree = _load_json(ARCHIVE_DIR / "drb_20tasks_20261221" / "tree_telemetry.json")

    s2_glm_tel = suite2_glm["seer_full_recursive_telemetry"]
    s2_ds_tel = suite2_ds["seer_full_recursive_telemetry"]
    drb_glm = drb_tree["glm_5_3_flash"]
    drb_ds = drb_tree["deepseek_v4_1_flash"]

    fig = plt.figure(figsize=(6.45, 2.08))
    ax1 = fig.add_axes([0.062, 0.22, 0.285, 0.64])
    ax2 = fig.add_axes([0.432, 0.22, 0.255, 0.64])
    ax3 = fig.add_axes([0.752, 0.23, 0.230, 0.63])

    # ---------------- Panel (a): Grouped Bar Chart (4 Unified B_child=2 Tree Cohorts) ----------------
    cohorts = ["DSB\nGLM", "DSB\nDS", "DRB\nGLM", "DRB\nDS"]
    uneven = [
        round(100.0 * float(s2_glm_tel["uneven_depth_tree_rate"]), 1),
        round(100.0 * float(s2_ds_tel["uneven_depth_tree_rate"]), 1),
        float(drb_glm["uneven_depth_rate_pct"]),
        float(drb_ds["uneven_depth_rate_pct"]),
    ]
    revise = [
        round(100.0 * float(s2_glm_tel["tree_backtracking_frequency"]), 1),
        round(100.0 * float(s2_ds_tel["tree_backtracking_frequency"]), 1),
        float(drb_glm["tree_revision_rate_pct"]),
        float(drb_ds["tree_revision_rate_pct"]),
    ]

    x = np.arange(len(cohorts))
    w = 0.35
    b1 = ax1.bar(x - w / 2, uneven, width=w, color=C_TEAL, edgecolor="#1b635a", linewidth=0.7, label="Uneven Depth")
    b2 = ax1.bar(x + w / 2, revise, width=w, color=C_NAVY, edgecolor="#13314d", linewidth=0.7, label="Tree Revision")

    for rect, val in zip(b1, uneven):
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.03, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#185c53")
    for rect, val in zip(b2, revise):
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.03, val + 2.2, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_NAVY)

    ax1.set_ylim(0, 158)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xticks(x)
    ax1.set_xticklabels(cohorts, fontsize=7.6)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("(a) Tree Construction", fontweight="bold", pad=6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, edgecolor="#dcdcdc", fontsize=7.2, handlelength=1.0, borderpad=0.25)

    # ---------------- Panel (b): Live DS-V4.1 B_child=2 7-Topic Direct Outline Quality Pareto ----------------
    topics = suite2_ds["topics"]
    arm_specs = [
        ("single_react", "w/o Recursion", C_AMBER, 125),
        ("seer_no_backtrack", "w/o Revision", C_CORAL, 150),
        ("seer_full", "Full SEER", C_NAVY, 215),
    ]
    pts: dict[str, dict[str, float]] = {}
    for arm_key, label, col, sz in arm_specs:
        red = statistics.mean(t[arm_key]["intrinsic_quality"]["cross_branch_redundant_pairs_count"] for t in topics)
        viol = statistics.mean(t[arm_key]["intrinsic_quality"]["total_structural_violations"] for t in topics)
        cov = statistics.mean(t[arm_key]["intrinsic_quality"]["corpus_concept_coverage_recall"] * 100.0 for t in topics)
        rub = statistics.mean(t[arm_key]["llm_rubric"]["overall_outline_score"] for t in topics)
        pts[arm_key] = {"red": red, "viol": viol, "cov": cov, "rub": rub}
        ax2.scatter([red], [cov], s=sz, color=col, edgecolors="#1a1a1a", linewidths=0.85, zorder=4)

    viol_drop_pct = 100.0 * (1.0 - pts["seer_full"]["viol"] / max(1e-6, pts["seer_no_backtrack"]["viol"]))

    # Subtle shaded optimal region (low redundancy <= 2.3, high coverage >= 48%)
    ax2.axvspan(-0.15, 2.3, ymin=0.52, ymax=1.0, color="#e6f4f1", alpha=0.72, zorder=0)

    p_sr, p_nb, p_sf = pts["single_react"], pts["seer_no_backtrack"], pts["seer_full"]
    ax2.text(p_sr["red"] + 0.22, p_sr["cov"] + 0.8, f"w/o Rec.\nRubric {p_sr['rub']:.2f}", ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#995f10")
    ax2.text(p_nb["red"] - 0.10, p_nb["cov"] - 6.0, f"w/o Rev.\nRubric {p_nb['rub']:.2f}", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#a63c24")
    ax2.text(p_sf["red"] - 0.18, p_sf["cov"] + 4.4, f"Full SEER\nRubric {p_sf['rub']:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=C_NAVY)

    ax2.annotate(
        "",
        xy=(p_sf["red"] + 0.24, p_sf["cov"] + 0.2),
        xytext=(p_nb["red"] - 0.24, p_nb["cov"] + 0.2),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.15, ls="--", shrinkA=2, shrinkB=2),
        zorder=3,
    )
    ax2.text(
        0.5 * (p_sf["red"] + p_nb["red"]) + 0.18,
        max(p_sf["cov"], p_nb["cov"]) + 3.0,
        f"-{viol_drop_pct:.0f}% viol.",
        ha="center",
        va="bottom",
        fontsize=7.2,
        fontweight="bold",
        color=C_NAVY,
    )

    ax2.set_xlim(-0.15, 4.45)
    ax2.set_ylim(20, 74)
    ax2.set_xticks([0, 1, 2, 3, 4])
    ax2.set_yticks([25, 40, 55, 70])
    ax2.set_xlabel("Redundant Branch Pairs")
    ax2.set_ylabel("Concept Coverage (%)")
    ax2.set_title("(b) Live Outline Quality", fontweight="bold", pad=6)
    ax2.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---------------- Panel (c): Donut Composition Chart (Aggregated Across All 4 Unified B_child=2 Cohorts) ----------------
    op_totals: dict[str, int] = {}
    for src_ops in (
        s2_glm_tel["structural_edits_by_op_total"],
        s2_ds_tel["structural_edits_by_op_total"],
        drb_glm["edits_by_op"],
        drb_ds["edits_by_op"],
    ):
        for op, cnt in src_ops.items():
            op_totals[op] = op_totals.get(op, 0) + int(cnt)

    n_merge = op_totals.get("merge_duplicate", 0)
    n_delete = op_totals.get("delete_off_topic", 0)
    n_other = sum(v for k, v in op_totals.items() if k not in ("merge_duplicate", "delete_off_topic"))
    total_edits = n_merge + n_delete + n_other

    counts = [n_merge, n_delete, n_other]
    donut_colors = [C_NAVY, C_CORAL, C_TEAL]
    wedges, _ = ax3.pie(
        counts,
        colors=donut_colors,
        startangle=140,
        counterclock=False,
        wedgeprops=dict(width=0.38, edgecolor="white", linewidth=1.3),
        radius=0.98,
    )
    ax3.text(0, 0.02, f"{total_edits}\nEdits", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#13314d")

    ax3.legend(
        wedges,
        [
            f"Merge {100.0 * n_merge / total_edits:.1f}%",
            f"Delete {100.0 * n_delete / total_edits:.1f}%",
            f"Move/Prune {100.0 * n_other / total_edits:.1f}%",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=1,
        frameon=False,
        fontsize=7.6,
        handlelength=1.0,
        labelspacing=0.22,
    )
    ax3.set_title("(c) Edit Distribution", fontweight="bold", pad=4)

    _save_fig(fig, "recursive_tree_and_repair_analysis.pdf", fig_dir, mirror_dir)
    plt.close(fig)


def build_ablation_mechanisms_figure(fig_dir: Path, mirror_dir: Path | None) -> None:
    """Figure 4: (a) 4-Axis Blind Rubric Radar (GLM-5.3); (b) 150-Case Repair Dumbbell."""
    suite2_glm = _load_json(SUITE2_GLM_PATH)
    rep150 = _load_json(ARCHIVE_DIR / "taxonomy_repair_150cases" / "summary.json")

    topics = suite2_glm["topics"]
    dim_keys = [
        ("Purity", "taxonomic_axis_purity"),
        ("Coverage", "coverage_completeness"),
        ("Depth Fit", "hierarchical_abstraction_consistency"),
        ("Exclusivity", "mutual_exclusivity"),
    ]

    def _arm_radar(arm: str) -> tuple[list[float], float]:
        vals = [statistics.mean(t[arm]["llm_rubric"][dk] for t in topics) for _, dk in dim_keys]
        ov = statistics.mean(t[arm]["llm_rubric"]["overall_outline_score"] for t in topics)
        return vals, ov

    v_seer, ov_seer = _arm_radar("seer_full")
    v_single, ov_single = _arm_radar("single_react")
    v_nobt, ov_nobt = _arm_radar("seer_no_backtrack")

    fig = plt.figure(figsize=(3.12, 1.88))
    ax1 = fig.add_axes([0.02, 0.25, 0.35, 0.61], polar=True)
    ax2 = fig.add_axes([0.66, 0.23, 0.32, 0.63])

    # ---------------- Panel (a): 4-Axis Radar Chart ----------------
    categories = [lbl for lbl, _ in dim_keys]
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles_c = angles + [angles[0]]
    ax1.set_theta_offset(np.pi / 4)
    ax1.set_theta_direction(-1)

    ax1.plot(angles_c, v_seer + [v_seer[0]], color=C_NAVY, lw=1.65, marker="o", ms=3.5, label=f"SEER {ov_seer:.2f}")
    ax1.fill(angles_c, v_seer + [v_seer[0]], color=C_NAVY, alpha=0.16)
    ax1.plot(angles_c, v_single + [v_single[0]], color=C_SLATE, lw=1.3, ls="--", marker="s", ms=3.0, label=f"w/o Rec. {ov_single:.2f}")
    ax1.plot(angles_c, v_nobt + [v_nobt[0]], color=C_CORAL, lw=1.3, ls=":", marker="^", ms=3.3, label=f"w/o Rev. {ov_nobt:.2f}")

    ax1.set_ylim(2.2, 4.35)
    ax1.set_yticks([2.8, 3.4, 4.0])
    ax1.set_yticklabels(["2.8", "3.4", "4.0"], fontsize=7.3, color="#444444")
    ax1.set_rlabel_position(315)
    ax1.set_xticks(angles)
    ax1.set_xticklabels(categories, fontsize=7.4, fontweight="bold")
    ax1.tick_params(axis="x", pad=2.5)
    ax1.grid(color="#cccccc", linestyle="--", linewidth=0.55)
    ax1.spines["polar"].set_color("#bbbbbb")
    ax1.set_title("(a) Blind Rubric", fontsize=8.6, fontweight="bold", pad=9)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=1,
        frameon=False,
        fontsize=7.3,
        handlelength=1.3,
        labelspacing=0.14,
    )

    # ---------------- Panel (b): 150-Case Ground-Truth Repair Mechanism Dumbbell ----------------
    mech_map = [
        ("Full SEER", "judge_v_lca_validate_commit"),
        ("w/o Stable ID", "global_md_rewrite"),
        ("w/o Subtree", "judge_v_legacy_2level"),
        ("w/o Judge", "heuristic_overlap"),
    ]
    mechs = [lbl for lbl, _ in mech_map]

    def _repair_pct(model_key: str, method_key: str) -> float:
        m = rep150[model_key]["methods"][method_key]
        raw = m["repair_success_all_ci"]
        val = float(raw[0] if isinstance(raw, list) else raw["point"])
        return round(val * 100.0 if val <= 1.0 else val, 1)

    glm_rep = [_repair_pct("glm_5_3_flash", mk) for _, mk in mech_map]
    ds_rep = [_repair_pct("deepseek_v4_1_flash", mk) for _, mk in mech_map]
    ym = np.arange(len(mechs))

    ax2.axhspan(-0.38, 0.38, color="#e6f4f1", alpha=0.88, zorder=0)
    for i in range(len(mechs)):
        ax2.plot([min(glm_rep[i], ds_rep[i]), max(glm_rep[i], ds_rep[i])], [ym[i], ym[i]], color="#556b7d", lw=1.6, zorder=2)

    ax2.scatter(glm_rep, ym, s=28, color=C_NAVY, edgecolors="#111111", linewidths=0.6, zorder=4, label="GLM-5.3")
    ax2.scatter(ds_rep, ym, s=28, marker="D", color=C_TEAL, edgecolors="#111111", linewidths=0.6, zorder=4, label="DS-V4.1")

    ev_raw = rep150["deepseek_v4_1_flash"]["methods"]["judge_v_lca_validate_commit"]["target_evidence_retention_ci"]
    ev_ret = float(ev_raw[0] if isinstance(ev_raw, list) else ev_raw["point"])
    ev_ret_pct = ev_ret * 100.0 if ev_ret <= 1.0 else ev_ret
    ax2.text(83.0, 0.0, f"{ev_ret_pct:.0f}% Paper", ha="right", va="center", fontsize=7.3, fontweight="bold", color="#185c53")
    ax2.set_yticks(ym)
    ax2.set_yticklabels(mechs, fontsize=7.6, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_ylim(3.48, -0.52)
    ax2.set_xlim(0, 106)
    ax2.set_xticks([0, 50, 100])
    ax2.tick_params(axis="x", labelsize=7.6)
    ax2.set_xlabel("Repair Rate (%)", fontsize=8.1)
    ax2.set_title("(b) 150-Case Repair", fontsize=8.6, fontweight="bold", pad=6)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        framealpha=0.94,
        edgecolor="#dcdcdc",
        fontsize=7.3,
        handletextpad=0.25,
        labelspacing=0.18,
        borderpad=0.25,
    )

    _save_fig(fig, "ablation_mechanisms.pdf", fig_dir, mirror_dir)
    plt.close(fig)


def build_ablation_and_cache_figure(fig_dir: Path, mirror_dir: Path | None) -> None:
    """Figure 5: (a) 40-Report v1-Locked KV-Cache Distribution; (b) Dual-Backbone Paired Efficiency Savings."""
    drb_tok = _load_json(ARCHIVE_DIR / "drb_20tasks_20261221" / "token_summary.json")
    dsb7_ctx = _load_json(ARCHIVE_DIR / "dsb7_task_context_ablation" / "token_and_truncation_summary.json")

    fig = plt.figure(figsize=(3.12, 2.62))
    ax2 = fig.add_axes([0.16, 0.63, 0.81, 0.28])
    ax3 = fig.add_axes([0.38, 0.11, 0.59, 0.32])

    # ---------------- Panel (a): Box + Strip Distribution (40 v1-Locked DRB Reports) ----------------
    def _dist(mkey: str) -> tuple[list[float], list[float], list[float]]:
        rows = drb_tok["models"][mkey]["per_task"]
        r_out = [float(x["outline_hit_pct"]) for x in rows if x.get("outline_hit_pct") is not None]
        r_drf = [float(x["draft_hit_pct"]) for x in rows if x.get("draft_hit_pct") is not None]
        r_all = [float(x["overall_hit_pct"]) for x in rows if x.get("overall_hit_pct") is not None]
        return r_out, r_drf, r_all

    g_out, g_drf, g_all = _dist("glm_5_3_flash")
    d_out, d_drf, d_all = _dist("deepseek_v4_1_flash")
    data_lists = [g_out, g_drf, g_all, d_out, d_drf, d_all]
    x_labels = ["Out.", "Drf.", "All", "Out.", "Drf.", "All"]
    positions = [0, 0.9, 1.8, 3.0, 3.9, 4.8]
    box_colors = [C_SLATE, C_TEAL, C_NAVY, C_SLATE, C_TEAL, C_NAVY]

    bp = ax2.boxplot(
        data_lists,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="white", linewidth=1.25),
        whiskerprops=dict(color="#444444", linewidth=0.75),
        capprops=dict(color="#444444", linewidth=0.75),
    )
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
        patch.set_edgecolor("#222222")
        patch.set_linewidth(0.7)

    rng = np.random.default_rng(42)
    for pos, vals, col in zip(positions, data_lists, box_colors):
        jitter = rng.uniform(-0.13, 0.13, size=len(vals))
        ax2.scatter(np.full(len(vals), pos) + jitter, vals, s=8, color=col, edgecolors="#111111", linewidths=0.3, alpha=0.85, zorder=4)

    ax2.axvline(2.4, color="#888888", linestyle=":", linewidth=0.85)
    ax2.text(0.9, 82, "GLM-5.3", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#222222")
    ax2.text(3.9, 82, "DS-V4.1", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#222222")

    ax2.set_ylim(11, 86)
    ax2.set_yticks([25, 50, 75])
    ax2.set_xticks(positions)
    ax2.set_xticklabels(x_labels, fontsize=7.7)
    ax2.set_ylabel("Hit Rate (%)", fontsize=8.1)
    ax2.set_title("(a) 40-Report KV-Cache Hit Rate", fontsize=8.7, fontweight="bold", pad=4)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.55)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # ---------------- Panel (b): Dual-Backbone Paired Efficiency Savings (Paired Lollipop) ----------------
    glm_ctx = dsb7_ctx["glm-5.3-flash"]
    ds_ctx = dsb7_ctx["deepseek-v4.1-flash"]
    glm_drb = drb_tok["models"]["glm_5_3_flash"]
    ds_drb = drb_tok["models"]["deepseek_v4_1_flash"]

    labels_c = [
        "DSB Truncations",
        "DSB Uncached In.",
        "DRB Draft Cache",
        "DRB All Cache",
    ]
    glm_vals = [
        float(glm_ctx["truncation_reduction_pct"]),
        float(glm_ctx["uncached_total_reduction_pct"]),
        float(glm_drb["micro_draft_cache_hit_pct"]),
        float(glm_drb["micro_overall_cache_hit_pct"]),
    ]
    ds_vals = [
        float(ds_ctx["truncation_reduction_pct"]),
        float(ds_ctx["uncached_total_reduction_pct"]),
        float(ds_drb["micro_draft_cache_hit_pct"]),
        float(ds_drb["micro_overall_cache_hit_pct"]),
    ]

    yc = np.arange(len(labels_c))
    off = 0.17
    for idx_y in range(len(labels_c)):
        ax3.hlines(yc[idx_y] - off, 0, glm_vals[idx_y], color=C_NAVY, lw=1.6, zorder=2)
        ax3.hlines(yc[idx_y] + off, 0, ds_vals[idx_y], color=C_TEAL, lw=1.6, zorder=2)
    ax3.scatter(glm_vals, yc - off, s=26, color=C_NAVY, edgecolors="#111111", linewidths=0.55, zorder=4, label="GLM-5.3")
    ax3.scatter(ds_vals, yc + off, s=26, marker="D", color=C_TEAL, edgecolors="#111111", linewidths=0.55, zorder=4, label="DS-V4.1")

    for idx_y, v in enumerate(glm_vals):
        ax3.text(v + 2.4, yc[idx_y] - off - 0.03, f"{v:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color=C_NAVY)
    for idx_y, v in enumerate(ds_vals):
        ax3.text(v + 2.4, yc[idx_y] + off + 0.04, f"{v:.1f}%", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#185c53")

    ax3.set_yticks(yc)
    ax3.set_yticklabels(labels_c, fontsize=7.5, fontweight="bold")
    ax3.invert_yaxis()
    ax3.set_ylim(3.55, -0.55)
    ax3.set_xlim(0, 112)
    ax3.set_xticks([0, 30, 60, 90])
    ax3.tick_params(axis="x", labelsize=7.6)
    ax3.set_xlabel("Reduction / Hit Rate (%)", fontsize=8.0)
    ax3.set_title("(b) Dual-Backbone Savings", x=0.35, fontsize=8.5, fontweight="bold", pad=15)
    ax3.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.55)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    ax3.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 0.99),
        ncol=2,
        frameon=False,
        fontsize=7.3,
        handletextpad=0.25,
        columnspacing=0.9,
        borderpad=0.1,
    )

    _save_fig(fig, "ablation_context_management_combined.pdf", fig_dir, mirror_dir)
    plt.close(fig)


def build_appendix_diagnostic_figure(fig_dir: Path, mirror_dir: Path | None) -> None:
    """Figure 7 (Appendix): (a) Bilingual RACE Split Dumbbell; (b) Prompt-to-Uncached Compression Slope."""
    race = _load_json(ARCHIVE_DIR / "drb_20tasks_20261221" / "bilingual_race_summary.json")
    drb_tok = _load_json(ARCHIVE_DIR / "drb_20tasks_20261221" / "token_summary.json")

    fig = plt.figure(figsize=(6.45, 2.18))
    ax1 = fig.add_axes([0.13, 0.21, 0.42, 0.65])
    ax2 = fig.add_axes([0.66, 0.21, 0.31, 0.65])

    # ---------------- Panel (a): Paired Horizontal Dumbbell Plot ----------------
    dim_spec = [
        ("Overall", "overall"),
        ("Comprehen.", "comprehensiveness"),
        ("Insight", "insight"),
        ("Instruction", "instruction_following"),
        ("Readability", "readability"),
    ]
    dims = [lbl for lbl, _ in dim_spec]
    glm_zh = [float(race["glm_5_3_flash"]["zh"][k]) for _, k in dim_spec]
    glm_en = [float(race["glm_5_3_flash"]["en"][k]) for _, k in dim_spec]
    ds_zh = [float(race["deepseek_v4_1_flash"]["zh"][k]) for _, k in dim_spec]
    ds_en = [float(race["deepseek_v4_1_flash"]["en"][k]) for _, k in dim_spec]

    y = np.arange(len(dims))
    off = 0.16

    for i in range(len(dims)):
        ax1.plot([glm_en[i], glm_zh[i]], [y[i] - off, y[i] - off], color=C_NAVY, lw=1.7, zorder=2)
    ax1.scatter(glm_zh, y - off, s=36, color=C_NAVY, edgecolors="#111111", linewidths=0.65, zorder=4, label="GLM-5.3 ZH")
    ax1.scatter(glm_en, y - off, s=36, facecolor="white", edgecolors=C_NAVY, linewidths=1.3, zorder=4, label="GLM-5.3 EN")

    for i in range(len(dims)):
        ax1.plot([ds_en[i], ds_zh[i]], [y[i] + off, y[i] + off], color=C_TEAL, lw=1.7, ls="--", zorder=2)
    ax1.scatter(ds_zh, y + off, s=34, marker="D", color=C_TEAL, edgecolors="#111111", linewidths=0.65, zorder=4, label="DS-V4.1 ZH")
    ax1.scatter(ds_en, y + off, s=34, marker="D", facecolor="white", edgecolors=C_TEAL, linewidths=1.3, zorder=4, label="DS-V4.1 EN")

    ax1.set_yticks(y)
    ax1.set_yticklabels(dims, fontsize=8.0)
    ax1.invert_yaxis()
    ax1.set_xlim(49.6, 62.6)
    ax1.set_xticks([50, 53, 56, 59, 62])
    ax1.set_xlabel("RACE Score")
    ax1.set_title("(a) Bilingual Split Consistency", fontweight="bold", pad=6)
    ax1.grid(axis="x", linestyle="--", alpha=0.35, linewidth=0.6)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower right",
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#dcdcdc",
        fontsize=7.4,
        handletextpad=0.35,
        labelspacing=0.20,
        borderpad=0.30,
    )

    # ---------------- Panel (b): Prompt-to-Uncached Token Slope Plot ----------------
    ds_m = drb_tok["models"]["deepseek_v4_1_flash"]
    glm_m = drb_tok["models"]["glm_5_3_flash"]

    ds_unc = statistics.mean(float(r["uncached_tokens"]) / 1e6 for r in ds_m["per_task"])
    glm_unc = statistics.mean(float(r["uncached_tokens"]) / 1e6 for r in glm_m["per_task"])
    ds_pre, ds_drf_pre = float(ds_m["mean_gross_prompt_m"]), float(ds_m["mean_draft_prompt_m"])
    ds_drf_post = float(ds_m["mean_draft_uncached_m"])
    glm_pre, glm_drf_pre = float(glm_m["mean_gross_prompt_m"]), float(glm_m["mean_draft_prompt_m"])
    glm_drf_post = float(glm_m["mean_draft_uncached_m"])
    x_pos = [0, 1]
    trajectories = [
        ("DS-V4.1 All", ds_pre, ds_unc, C_TEAL, "-", "o", 0.28, 5.15),
        ("DS-V4.1 Draft", ds_drf_pre, ds_drf_post, C_TEAL, "--", "D", -0.36, 3.70),
        ("GLM-5.3 All", glm_pre, glm_unc, C_NAVY, "-", "o", 0.30, 2.50),
        ("GLM-5.3 Draft", glm_drf_pre, glm_drf_post, C_NAVY, "--", "s", -0.42, 1.25),
    ]

    for lbl, v_pre, v_post, col, ls, mk, dy_l, y_lbl_r in trajectories:
        ax2.plot(x_pos, [v_pre, v_post], color=col, lw=1.8, ls=ls, marker=mk, ms=4.5, zorder=3)
        tag = "All" if "All" in lbl else "Drf."
        ax2.text(-0.07, v_pre + dy_l, f"{v_pre:.2f}M", ha="right", va="center", fontsize=7.4, fontweight="bold", color=col)
        ax2.plot([1.03, 1.11], [v_post, y_lbl_r], color=col, lw=0.65, ls=":", alpha=0.75, zorder=2)
        ax2.text(1.13, y_lbl_r, f"{v_post:.2f}M {tag}", ha="left", va="center", fontsize=7.3, fontweight="bold", color=col)

    ax2.text(0.54, (ds_pre + ds_unc) / 2.0 + 0.65, f"DS-V4.1: {ds_m['micro_overall_cache_hit_pct']:.1f}% Cached", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#185c53", rotation=-26)
    ax2.text(0.46, (glm_drf_pre + glm_drf_post) / 2.0 - 0.48, f"GLM-5.3: {glm_m['micro_overall_cache_hit_pct']:.1f}% Cached", ha="center", va="top", fontsize=7.3, fontweight="bold", color=C_NAVY, rotation=-12)

    ax2.set_xlim(-0.48, 1.82)
    ax2.set_ylim(0.2, 11.6)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["Gross Prompt", "Uncached Input"], fontsize=8.0, fontweight="bold")
    ax2.set_yticks([2, 4, 6, 8, 10])
    ax2.set_ylabel("Tokens per Report (M)")
    ax2.set_title("(b) Prefix Cache Compression", fontweight="bold", pad=6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.6)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    _save_fig(fig, "app_protocol_diagnostics.pdf", fig_dir, mirror_dir)
    plt.close(fig)


def build_human_evaluation_consistency_figure(fig_dir: Path, mirror_dir: Path | None) -> None:
    """Figure 6: (a) Inter-Rater & Judge Alignment Lollipop; (b) Two-Expert Blinded Audit Outcomes."""
    hv = _load_json(ARCHIVE_DIR / "human_verification_20261229" / "human_verification_summary.json")

    m1 = hv["module1_outline_triplets"]
    m2 = hv["module2_judge_v_repairs"]
    m3 = hv["module3_citation_grounding"]

    fig = plt.figure(figsize=(3.12, 2.46))
    ax1 = fig.add_axes([0.38, 0.63, 0.59, 0.30])
    ax2 = fig.add_axes([0.38, 0.10, 0.59, 0.28])

    # ---------------- Panel (a): Inter-Rater & Human-LLM Agreement (Horizontal Lollipop) ----------------
    metrics_spec = [
        (r"Outline Rubric ($r$)", float(m1["rating_agreement"]["pooled_all_dims_n132"]["pearson_r"]), C_NAVY, "o"),
        (r"Outline Pairs ($\alpha$)", float(m1["within_triplet_pairwise_n33"]["krippendorff_alpha_ordinal"]), C_NAVY, "o"),
        (r"GLM vs LLM ($r$)", float(m1["human_vs_cross_family_llm_judge"]["glm_backbone_deepseek_judge_14_outlines"]["human_avg_vs_llm_pearson_r"]), C_SLATE, "s"),
        (r"Repair Effect ($\alpha$)", float(m2["semantic_effect_3class"]["krippendorff_alpha_ordinal"]), C_TEAL, "D"),
        ("Scope Kept (AC1)", float(m2["scope_preservation_3class"]["gwets_ac1"]), C_TEAL, "D"),
        ("Cit. Support (AC1)", float(m3["support_verdict_3class"]["gwets_ac1"]), C_AMBER, "^"),
    ]
    labels_a = [m[0] for m in metrics_spec]
    vals_a = [m[1] for m in metrics_spec]
    cols_a = [m[2] for m in metrics_spec]
    mks_a = [m[3] for m in metrics_spec]
    ya = np.arange(len(labels_a))

    ax1.axvline(0.60, color="#777777", linestyle="--", linewidth=0.8, zorder=1)
    for i, (v, col, mk) in enumerate(zip(vals_a, cols_a, mks_a)):
        ax1.hlines(ya[i], 0.0, v, color=col, lw=1.7, zorder=2)
        ax1.scatter([v], [ya[i]], s=30, marker=mk, color=col, edgecolors="#1a1a1a", linewidths=0.6, zorder=4)
        ax1.text(
            v + 0.045,
            ya[i],
            f"{v:.3f}",
            va="center",
            ha="left",
            fontsize=7.4,
            fontweight="bold",
            color="#1a1a1a",
        )

    ax1.set_yticks(ya)
    ax1.set_yticklabels(labels_a, fontsize=7.5, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_ylim(len(labels_a) - 0.42, -0.58)
    ax1.set_xlim(0.0, 1.25)
    ax1.set_xticks([0.0, 0.3, 0.6, 0.9])
    ax1.tick_params(axis="x", labelsize=7.5)
    ax1.set_xlabel("Agreement / Correlation", fontsize=8.0, labelpad=2)
    ax1.set_title("(a) Inter-Rater & Judge Alignment", x=0.32, fontsize=8.6, fontweight="bold", pad=5)
    ax1.grid(axis="x", linestyle="--", alpha=0.32, linewidth=0.55)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # ---------------- Panel (b): Pooled Two-Expert Blinded Audit Outcomes (%) ----------------
    eff_p = m2["semantic_effect_3class"]["pooled_rates"]
    scp_p = m2["scope_preservation_3class"]["pooled_rates"]
    sup_p = m3["support_verdict_3class"]["pooled_rates"]
    nec_p = m3["necessity_2class"]["pooled_rates"]
    win_rate = float(m1["live_3way_seer_ablation_cohort_n7"]["seer_full_vs_no_backtracking_7pairs"]["both_raters_win_rate"])

    rows_b = [
        ("SEER > No-Rev.", win_rate * 100.0, 0.0, 0.0),
        ("Repair Effect", float(eff_p["beneficial"]) * 100.0, float(eff_p["neutral"]) * 100.0, float(eff_p["harmful"]) * 100.0),
        ("Scope Kept", float(scp_p["preserved"]) * 100.0, float(scp_p["partial_loss"]) * 100.0, float(scp_p["severe_loss"]) * 100.0),
        ("Cit. Support", float(sup_p["supported"]) * 100.0, float(sup_p["partial"]) * 100.0, float(sup_p["unsupported"]) * 100.0),
        ("Cit. Necessary", float(nec_p["necessary"]) * 100.0, 0.0, float(nec_p["redundant"]) * 100.0),
    ]
    labels_b = [r[0] for r in rows_b]
    pos_v = np.array([r[1] for r in rows_b])
    mid_v = np.array([r[2] for r in rows_b])
    neg_v = np.array([r[3] for r in rows_b])
    yb = np.arange(len(labels_b))

    h = 0.62
    ax2.barh(yb, pos_v, height=h, color=C_NAVY, edgecolor="#222222", linewidth=0.5, label="Positive", zorder=3)
    ax2.barh(yb, mid_v, left=pos_v, height=h, color=C_AMBER, edgecolor="#222222", linewidth=0.5, label="Partial", zorder=3)
    ax2.barh(yb, neg_v, left=pos_v + mid_v, height=h, color=C_CORAL, edgecolor="#222222", linewidth=0.5, label="Negative", zorder=3)

    for i in range(len(labels_b)):
        if pos_v[i] >= 28:
            lbl = "100%" if abs(pos_v[i] - 100.0) < 1e-6 else f"{pos_v[i]:.1f}%"
            ax2.text(pos_v[i] / 2.0, yb[i], lbl, va="center", ha="center", fontsize=7.4, fontweight="bold", color="white", zorder=4)
        if mid_v[i] >= 28:
            ax2.text(pos_v[i] + mid_v[i] / 2.0, yb[i], f"{mid_v[i]:.1f}%", va="center", ha="center", fontsize=7.4, fontweight="bold", color="#1a1a1a", zorder=4)

    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels_b, fontsize=7.5, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_ylim(len(labels_b) - 0.42, -0.58)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.tick_params(axis="x", labelsize=7.5)
    ax2.set_xlabel("Pooled Two-Expert Share (%)", fontsize=8.0, labelpad=2)
    ax2.set_title("(b) Blinded Human Audit Outcomes", x=0.32, fontsize=8.6, fontweight="bold", pad=16)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.35, 1.00),
        ncol=3,
        frameon=False,
        fontsize=7.3,
        handlelength=0.85,
        handletextpad=0.25,
        columnspacing=0.70,
        borderpad=0.05,
    )

    _save_fig(fig, "human-evaluation-consistency.pdf", fig_dir, mirror_dir)
    # Also refresh assets/Figures mirror (PDF + high-DPI PNG) for visual preview parity
    assets_fig_dir = REPO_ROOT / "assets" / "Figures"
    if assets_fig_dir.is_dir():
        shutil.copy2(fig_dir / "human-evaluation-consistency.pdf", assets_fig_dir / "human-evaluation-consistency.pdf")
        fig.savefig(assets_fig_dir / "human-evaluation-consistency.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate zero-hardcode ACL 2027 vector PDF figures.")
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    ap.add_argument("--mirror-dir", type=Path, default=Path(os.environ["SEER_FIG_MIRROR_DIR"]) if os.environ.get("SEER_FIG_MIRROR_DIR") else None)
    args = ap.parse_args()

    build_recursive_tree_and_repair_figure(args.fig_dir, args.mirror_dir)
    build_ablation_mechanisms_figure(args.fig_dir, args.mirror_dir)
    build_ablation_and_cache_figure(args.fig_dir, args.mirror_dir)
    build_human_evaluation_consistency_figure(args.fig_dir, args.mirror_dir)
    build_appendix_diagnostic_figure(args.fig_dir, args.mirror_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
