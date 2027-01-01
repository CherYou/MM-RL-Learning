#!/usr/bin/env python3
"""Safe read-only incremental mirror + compressed archive backup for SEER & baseline results.

Target persistent shared storage: ${SEER_REPO_ROOT}_backups
Never reads or copies `.env` or secret files. Never modifies source directories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

SEER_ROOT = Path(__file__).resolve().parents[2]
BACKUP_ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'backups'
MIRROR_DIR = BACKUP_ROOT / "live_mirror"
ARCHIVE_DIR = BACKUP_ROOT / "archives"

OUTPUT_DIRS = [
    "baselines_glm53_15topics_20261217",
    "main_table_glm53_true_20261218",
    "main_table_glm53_best_20261217",
    "citation_eval_kimi_20261218",
    "baseline_kimi_eval_20261217",
    "baselines_qwen35_35b_a3b_20261220",
    "main_table_qwen35_35b_a3b_20261220",
    "baselines_qwen38_27b_20261220",
    "main_table_qwen38_27b_20261220",
    "main_table_refresh_20261214",
]

CODE_SUBDIRS = [
    "seer",
    "tests",
    "experiments/review_audit_20261214",
    "dashboard",
]

CODE_ROOT_FILES = [
    "pyproject.toml",
    "README.md",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_dir(src: Path, dst: Path, excludes: list[str] | None = None) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    rsync = shutil.which("rsync")
    if rsync:
        cmd = [rsync, "-a", "--no-specials", "--no-devices"]
        for ex in excludes or []:
            cmd.extend(["--exclude", ex])
        cmd.extend([str(src).rstrip("/") + "/", str(dst).rstrip("/") + "/"])
        # Tolerate rsync code 24 (vanished source files while active runs write temp files)
        rc = subprocess.run(cmd, check=False).returncode
        if rc not in (0, 23, 24):
            raise RuntimeError(f"rsync failed rc={rc} for {src}")
        return

    # Pure-Python fallback
    ex_set = set(excludes or [])
    dst.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src):
        rel = Path(root).relative_to(src)
        dirs[:] = [d for d in dirs if d not in ex_set and not any(d.startswith(e.rstrip("*")) for e in ex_set if e.endswith("*"))]
        target_dir = dst / rel
        target_dir.mkdir(parents=True, exist_ok=True)
        for fn in files:
            if fn in ex_set or fn.startswith(".env"):
                continue
            sp = Path(root) / fn
            dp = target_dir / fn
            try:
                if sp.is_symlink():
                    continue
                if not dp.exists() or sp.stat().st_mtime > dp.stat().st_mtime + 0.5 or sp.stat().st_size != dp.stat().st_size:
                    shutil.copy2(sp, dp)
            except FileNotFoundError:
                continue


def _write_summary_snapshot() -> dict[str, Any] | None:
    collector = SEER_ROOT / "experiments/review_audit_20261214/collect_progress_json.py"
    if not collector.is_file():
        return None
    try:
        out = subprocess.check_output([sys.executable, str(collector)], text=True, timeout=60)
        data = json.loads(out)
    except Exception as exc:
        print(f"[BACKUP WARN] collector failed: {exc}", flush=True)
        return None

    (MIRROR_DIR / "SUMMARY_SNAPSHOT.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        f"# SEER & Baselines 实验进度与成绩备份快照",
        f"",
        f"- 生成时间: `{data.get('generated_at')}`",
        f"- 统一裁判: `{data.get('judge_model')}`",
        f"- 备份根目录: `{BACKUP_ROOT}`",
        f"",
        f"| 实验组 | Backbone | 完稿 | Rubric WT (n) | Core | Writing | Depth | Cite Recall (n) | Cite Prec | Valid |",
        f"| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for a in data.get("arms") or []:
        r = a.get("rubric") or {}
        c = a.get("citation") or {}
        r_wt = f"{r['wt']:.2f} ({r.get('n', 0)})" if r.get("status") == "done" else f"{r.get('status', '-')}"
        r_c = f"{r['core']:.2f}" if r.get("status") == "done" else "—"
        r_w = f"{r['writ']:.2f}" if r.get("status") == "done" else "—"
        r_d = f"{r['depth']:.2f}" if r.get("status") == "done" else "—"
        if c.get("status") == "done":
            c_rec = f"{c['recall']:.3f} ({c.get('n', 0)})"
            c_pre = f"{c['precision']:.3f}"
            c_val = f"{c['valid']:.3f}"
        elif c.get("status") == "running":
            c_rec = f"running ({c.get('n_done', 0)}/15)"
            c_pre = "—"
            c_val = "—"
        else:
            c_rec = c_pre = c_val = "—"
        lines.append(
            f"| {a.get('name')} (`{a.get('id')}`) | `{a.get('backbone')}` | {a.get('gen_done')}/15 | {r_wt} | {r_c} | {r_w} | {r_d} | {c_rec} | {c_pre} | {c_val} |"
        )
    (MIRROR_DIR / "SUMMARY_SNAPSHOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


def _create_archive(prefix: str, keep_rolling: int = 6) -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    tmp_path = ARCHIVE_DIR / f".{prefix}_{ts}.tar.gz.tmp"
    final_path = ARCHIVE_DIR / f"{prefix}_{ts}.tar.gz"

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        name = ti.name
        base = os.path.basename(name)
        if base.startswith(".env") or base.endswith(".tmp") or "__pycache__" in name:
            return None
        if "/_evidence_" in name or base.startswith("_evidence_"):
            return None
        return ti

    with tarfile.open(tmp_path, "w:gz", compresslevel=5) as tf:
        tf.add(MIRROR_DIR, arcname="SEER_backup", filter=_filter)
    os.replace(tmp_path, final_path)

    digest = _sha256_file(final_path)
    (ARCHIVE_DIR / f"{final_path.name}.sha256").write_text(f"{digest}  {final_path.name}\n", encoding="utf-8")

    # Prune old rolling archives (never prune milestone_* archives)
    if prefix == "seer_rolling":
        rolling = sorted(ARCHIVE_DIR.glob("seer_rolling_*.tar.gz"))
        for old in rolling[:-keep_rolling]:
            try:
                old.unlink()
                sha = ARCHIVE_DIR / f"{old.name}.sha256"
                if sha.is_file():
                    sha.unlink()
            except Exception:
                pass
    return final_path


def run_once(*, archive_prefix: str = "seer_rolling", make_archive: bool = True, keep_rolling: int = 6) -> dict[str, Any]:
    t0 = time.time()
    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    (MIRROR_DIR / "outputs").mkdir(parents=True, exist_ok=True)
    (MIRROR_DIR / "code").mkdir(parents=True, exist_ok=True)

    # 1. Sync experiment outputs (read-only on source, excluding redundant evidence symlinks & secrets)
    for dname in OUTPUT_DIRS:
        src = SEER_ROOT / "outputs" / dname
        if src.is_dir():
            _sync_dir(
                src,
                MIRROR_DIR / "outputs" / dname,
                excludes=["_evidence_*", "*.tmp", ".env*", "__pycache__"],
            )

    # 2. Sync code snapshot (strictly excluding .env / secrets / caches)
    for sub in CODE_SUBDIRS:
        src = SEER_ROOT / sub
        if src.is_dir():
            _sync_dir(
                src,
                MIRROR_DIR / "code" / sub,
                excludes=[".env*", "__pycache__", "*.pyc", ".pytest_cache", ".git"],
            )
    for fn in CODE_ROOT_FILES:
        src = SEER_ROOT / fn
        if src.is_file():
            shutil.copy2(src, MIRROR_DIR / "code" / fn)

    # 3. Write consolidated human & machine summary
    snap = _write_summary_snapshot()

    # 4. Create compressed archive with SHA256
    arch_info: dict[str, Any] = {}
    if make_archive:
        arch = _create_archive(archive_prefix, keep_rolling=keep_rolling)
        arch_info = {
            "archive": str(arch),
            "size_mb": round(arch.stat().st_size / (1024 * 1024), 2),
        }

    # Count backed-up surveys & eval reports
    md_count = sum(1 for p in (MIRROR_DIR / "outputs").rglob("*.md") if p.is_file() and not p.is_symlink() and p.stat().st_size > 2000)
    rubric_count = sum(1 for _ in (MIRROR_DIR / "outputs").rglob("deepsurvey_rubric.json"))
    cite_count = sum(1 for _ in (MIRROR_DIR / "outputs/citation_eval_kimi_20261218").rglob("report.json")) if (MIRROR_DIR / "outputs/citation_eval_kimi_20261218").is_dir() else 0

    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "mirror_dir": str(MIRROR_DIR),
        "md_files_gt2kb": md_count,
        "rubric_jsons": rubric_count,
        "citation_reports": cite_count,
        **arch_info,
    }
    (BACKUP_ROOT / "LAST_BACKUP.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[BACKUP OK] {json.dumps(meta, ensure_ascii=False)}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="Run a single backup pass and exit")
    ap.add_argument("--milestone", action="store_true", help="Pin archive as milestone_* (never auto-pruned)")
    ap.add_argument("--interval", type=int, default=1800, help="Seconds between incremental mirror syncs in daemon mode")
    ap.add_argument("--archive-every", type=int, default=2, help="Create a rolling tar.gz archive every N syncs")
    ap.add_argument("--keep-rolling", type=int, default=6, help="Number of rolling tar.gz archives to retain")
    args = ap.parse_args()

    if args.once:
        prefix = "milestone" if args.milestone else "seer_rolling"
        run_once(archive_prefix=prefix, make_archive=True, keep_rolling=args.keep_rolling)
        return 0

    cycle = 0
    while True:
        cycle += 1
        try:
            make_arch = (cycle == 1) or (cycle % max(1, args.archive_every) == 0)
            run_once(archive_prefix="seer_rolling", make_archive=make_arch, keep_rolling=args.keep_rolling)
        except Exception as exc:
            print(f"[BACKUP ERR] cycle={cycle}: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(max(300, args.interval))


if __name__ == "__main__":
    raise SystemExit(main())
