#!/usr/bin/env python3
"""Colab Cell 7 runner: patch _install_heavy_stubs -> insert(0), run SurveyForge #06 & #07
against warm 127.0.0.1:8001 Qwen3.5-35B-A3B vLLM, and sync full archive + DONE_SF_MANIFEST.json to Drive."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

DRIVE_OUT = Path("/content/drive/MyDrive/SEER_Colab_20261224/qwen35_main_table_finish_20261225")
DRIVE_OUT.mkdir(parents=True, exist_ok=True)
LOG_F = DRIVE_OUT / "surveyforge_cell7.log"
SF_OUT = Path("/content/qwen35_finish/baselines_qwen35_35b_a3b_20261220")
SCRIPT_P = Path(__file__).resolve().parents[3] / 'experiments' / 'review_audit_20261214' / 'run_glm53_baselines_15topics.py'


def log(msg: str) -> None:
    print(msg, flush=True)
    with LOG_F.open("a", encoding="utf-8") as lf:
        lf.write(msg + "\n")


def main() -> int:
    log(f"=== SurveyForge Cell 7 START {time.strftime('%Y-%m-%d %H:%M:%S')} ===")
    assert SCRIPT_P.is_file(), f"Missing script: {SCRIPT_P} (was Cell 1 run on this runtime?)"

    # 1. Verified 1-line fix: ensure lightweight stubs intercept before Colab's partial heavy packages
    txt = SCRIPT_P.read_text(encoding="utf-8")
    if "sys.meta_path.append(_DummySubmoduleFinder())" in txt:
        txt = txt.replace(
            "sys.meta_path.append(_DummySubmoduleFinder())",
            "sys.meta_path.insert(0, _DummySubmoduleFinder())",
        )
        SCRIPT_P.write_text(txt, encoding="utf-8")
        log("Patched _install_heavy_stubs: sys.meta_path.append -> insert(0)")
    else:
        log("_install_heavy_stubs already patched.")

    # 2. Verify vLLM :8001 is alive
    try:
        with urllib.request.urlopen("http://127.0.0.1:8001/v1/models", timeout=8) as r:
            body = r.read().decode("utf-8", errors="ignore")
            log("vLLM :8001 READY: " + body[:220])
    except Exception as exc:
        log(f"FATAL: vLLM :8001 not reachable ({exc}). Please re-run Cell 3 first.")
        return 2

    # 3. Run SurveyForge #06 & #07 with up to 4 idempotent passes
    env = dict(os.environ)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    env["PYTHONUNBUFFERED"] = "1"

    gen_dir = SF_OUT / "surveyforge_Qwen3_5-35B-A3B" / "generated"
    for pass_idx in range(1, 5):
        done_mds = sorted(p.name for p in gen_dir.glob("*.md") if p.stat().st_size > 2000) if gen_dir.is_dir() else []
        if len(done_mds) >= 2:
            log(f"Both SurveyForge #06 & #07 COMPLETE: {done_mds}")
            break
        cmd = [
            sys.executable, "-u", str(SCRIPT_P),
            "--baselines", "surveyforge",
            "--model", "Qwen3.5-35B-A3B",
            "--topic-ids", "6,7",
            "--gen-api-url", "http://127.0.0.1:8001/v1",
            "--gen-api-key", "EMPTY",
            "--concurrency", "2",
            "--output-root", str(SF_OUT),
            "--skip-eval",
        ]
        log(f"\n=== SurveyForge Pass {pass_idx}/4 (topics 6,7, concurrency=2) ===")
        t0 = time.time()
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.stdout is not None
        with LOG_F.open("a", encoding="utf-8") as lf:
            for line in p.stdout:
                print(line, end="", flush=True)
                lf.write(line)
                lf.flush()
        rc = p.wait()
        log(f"Pass {pass_idx} exited rc={rc} in {time.time()-t0:.1f}s")
        if rc != 0:
            log("Non-zero exit code; aborting retries so traceback can be inspected.")
            break

    # 4. Sync SurveyForge artifacts, pack zero-secret archive + SHA256 + DONE_SF_MANIFEST.json
    src_sf = SF_OUT / "surveyforge_Qwen3_5-35B-A3B"
    dst_sf = DRIVE_OUT / "baselines_qwen35_35b_a3b_20261220" / "surveyforge_Qwen3_5-35B-A3B"
    if src_sf.is_dir():
        shutil.copytree(src_sf, dst_sf, dirs_exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        tar_p = DRIVE_OUT / f"surveyforge_qwen35_06_07_full_{ts}.tar.gz"
        with tarfile.open(tar_p, "w:gz") as tf:
            for fp in sorted(src_sf.rglob("*")):
                if fp.is_file() and not fp.name.startswith(".env"):
                    tf.add(fp, arcname=f"surveyforge_Qwen3_5-35B-A3B/{fp.relative_to(src_sf).as_posix()}")
            if LOG_F.is_file():
                tf.add(LOG_F, arcname="surveyforge_cell7.log")
        sha = hashlib.sha256(tar_p.read_bytes()).hexdigest()
        mds = sorted(p.name for p in (src_sf / "generated").glob("*.md") if p.stat().st_size > 2000) if (src_sf / "generated").is_dir() else []
        word_counts = {
            p.name: len(p.read_text(encoding="utf-8", errors="ignore").split())
            for p in sorted((src_sf / "generated").glob("*.md"))
            if p.stat().st_size > 2000
        } if (src_sf / "generated").is_dir() else {}
        manifest = {
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "archive": tar_p.name,
            "archive_mb": round(tar_p.stat().st_size / 1e6, 2),
            "sha256": sha,
            "surveyforge_mds": mds,
            "word_counts": word_counts,
        }
        (DRIVE_OUT / "DONE_SF_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (DRIVE_OUT / "SHA256SUMS_SF.txt").write_text(f"{sha}  {tar_p.name}\n", encoding="utf-8")
        log("ALL DONE & SYNCED:\n" + json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
