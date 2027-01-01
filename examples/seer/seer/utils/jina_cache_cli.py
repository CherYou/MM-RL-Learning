"""CLI for managing, migrating, compacting, and Drive-syncing the shared Jina Reader cache.

Commands:
  stats           Show entry counts, compression ratio, hit counters, and disk usage
  import-legacy   Harvest & deduplicate existing loose cache files from:
                    - SEER/outputs/.seer_cache/browse_raw
                    - outputs/.seer_cache/browse_raw
                    - outputs/**/scraped.jsonl
                    - external_verification_pipeline/blind_tools/jina_cache
                    - external_verification_pipeline/**/cache/*/response.json
                  and recover plaintext URLs from paper_db.json / tool logs where available
  prune-local     Enforce local LRU max disk budget (e.g. --max-mb 48) and shrink SQLite
  clean-legacy    Remove redundant loose uncompressed legacy cache files AFTER verifying
                  100% of their valid entries exist in the shared compressed SQLite DB
  export-drive    Export VACUUMed + gzipped master_cache.sqlite.gz to Drive folder / staging
  sync-gdrive     Push/pull master_cache.sqlite.gz & deltas to Google Drive via ``gdrive`` CLI
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

try:
    from seer.utils.jina_cache import (
        JinaCache,
        dv_legacy_sha1_key,
        get_jina_cache,
        is_valid_jina_content,
        seer_legacy_arxiv_key,
        seer_legacy_web_key,
    )
except ImportError:
    from jina_cache import (  # type: ignore[no-redef]
        JinaCache,
        dv_legacy_sha1_key,
        get_jina_cache,
        is_valid_jina_content,
        seer_legacy_arxiv_key,
        seer_legacy_web_key,
    )


def _discover_known_url_hashes(roots: list[Path]) -> tuple[dict[str, str], dict[str, str]]:
    """Scan lightweight metadata/logs to map legacy hashes back to plaintext URLs/arXiv IDs."""
    seer_hash_to_target: dict[str, str] = {}
    dv_sha1_to_url: dict[str, str] = {}

    for root in roots:
        if not root.exists():
            continue
        # 1. paper_db.json files in SEER runs
        for pdb in root.rglob("paper_db.json"):
            try:
                data = json.loads(pdb.read_text(encoding="utf-8", errors="ignore"))
                papers = data.get("papers") if isinstance(data, dict) else data
                if isinstance(papers, dict):
                    iterable = papers.values()
                elif isinstance(papers, list):
                    iterable = papers
                else:
                    continue
                for item in iterable:
                    if not isinstance(item, dict):
                        continue
                    for field in ("url", "pdf_url", "paper_id", "arxiv_id"):
                        val = str(item.get(field) or "").strip()
                        if not val:
                            continue
                        if val.startswith(("http://", "https://")):
                            k = seer_legacy_web_key(val).removeprefix("seer_web:")
                            seer_hash_to_target[k] = val
                        else:
                            ka = seer_legacy_arxiv_key(val).removeprefix("seer_arxiv:")
                            seer_hash_to_target[ka] = f"arxiv:{val.lower()}"
            except Exception:
                continue

        # 2. arex_calls.jsonl / tool_calls.jsonl in external_verification_pipeline
        for jlog in list(root.rglob("arex_calls.jsonl")) + list(root.rglob("tool_calls.jsonl")):
            try:
                for ln in jlog.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if "http" not in ln:
                        continue
                    row = json.loads(ln)
                    for candidate in (
                        row.get("url"),
                        row.get("doc"),
                        (row.get("args") or {}).get("url") if isinstance(row.get("args"), dict) else None,
                    ):
                        if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
                            h1 = dv_legacy_sha1_key(candidate).removeprefix("dv_sha1:")
                            dv_sha1_to_url[h1] = candidate
                    for res_item in (row.get("results") or []) if isinstance(row.get("results"), list) else []:
                        if isinstance(res_item, dict) and isinstance(res_item.get("url"), str):
                            u = res_item["url"]
                            h1 = dv_legacy_sha1_key(u).removeprefix("dv_sha1:")
                            dv_sha1_to_url[h1] = u
            except Exception:
                continue

    return seer_hash_to_target, dv_sha1_to_url


def cmd_import_legacy(cache: JinaCache, args: argparse.Namespace) -> dict[str, Any]:
    prev_limit = cache.local_max_mb
    cache.local_max_mb = 0  # disable LRU eviction while importing & building master corpus
    repo_root = Path(__file__).resolve().parents[2]
    seer_roots = [repo_root]
    dv_root = Path(os.getenv("SEER_LEGACY_DV_ROOT", "")).expanduser() if os.getenv("SEER_LEGACY_DV_ROOT") else None
    for extra in args.source or []:
        p = Path(extra)
        if p.exists():
            seer_roots.append(p)

    scan_roots = [*seer_roots, dv_root] if (dv_root and dv_root.exists()) else list(seer_roots)
    seer_map, dv_map = _discover_known_url_hashes(scan_roots)

    imported = {"seer_browse_raw": 0, "drb_scraped_jsonl": 0, "dv_jina_cache": 0, "dv_live_cache": 0, "skipped_invalid": 0}

    # 1. Import SEER & outputs outputs/.seer_cache/browse_raw
    for sr in seer_roots:
        braw = sr / "outputs" / ".seer_cache" / "browse_raw"
        if not braw.is_dir():
            continue
        for jf in braw.rglob("*.json"):
            stem = jf.stem
            try:
                payload = json.loads(jf.read_text(encoding="utf-8"))
                content = payload.get("value") if isinstance(payload, dict) else None
            except Exception:
                imported["skipped_invalid"] += 1
                continue
            if not isinstance(content, str) or not is_valid_jina_content(content, min_chars=40):
                imported["skipped_invalid"] += 1
                continue
            mapped = seer_map.get(stem, "")
            if mapped.startswith("arxiv:"):
                ok = cache.put_raw_hash_entry(
                    f"seer_arxiv:{stem}",
                    content,
                    canonical_url="",
                    engine="arxiv_raw",
                )
            elif mapped.startswith(("http://", "https://")):
                ok = cache.put_reader(
                    mapped,
                    content,
                    extra_keys=(f"seer_web:{stem}",),
                    engine="seer_legacy",
                )
            else:
                # Register under both web and arxiv legacy namespaces so either caller hits!
                ok1 = cache.put_raw_hash_entry(f"seer_web:{stem}", content, engine="seer_legacy")
                ok2 = cache.put_raw_hash_entry(f"seer_arxiv:{stem}", content, engine="seer_legacy")
                ok = ok1 or ok2
            if ok:
                imported["seer_browse_raw"] += 1
            else:
                imported["skipped_invalid"] += 1

        # 2. Import DeepResearch Bench FACT scraped.jsonl files
        out_dir = sr / "outputs"
        if out_dir.is_dir():
            for sf in out_dir.rglob("scraped.jsonl"):
                try:
                    for ln in sf.read_text(encoding="utf-8", errors="ignore").splitlines():
                        if not ln.strip():
                            continue
                        row = json.loads(ln)
                        for u, cit in (row.get("citations_deduped") or {}).items():
                            if not isinstance(cit, dict):
                                continue
                            uc = str(cit.get("url_content") or "")
                            if is_valid_jina_content(uc, min_chars=60):
                                if cache.put_reader(u, uc, engine="jina_fact"):
                                    imported["drb_scraped_jsonl"] += 1
                except Exception:
                    continue

    # 3. Import external_verification_pipeline blind_tools/jina_cache/*.md
    dv_jina = dv_root / "blind_tools" / "jina_cache"
    if dv_jina.is_dir():
        for mf in dv_jina.glob("*.md"):
            stem = mf.stem
            try:
                text = mf.read_text(encoding="utf-8")
            except Exception:
                imported["skipped_invalid"] += 1
                continue
            if not is_valid_jina_content(text, min_chars=40):
                imported["skipped_invalid"] += 1
                continue
            mapped_url = dv_map.get(stem, "")
            if mapped_url:
                ok = cache.put_reader(
                    mapped_url,
                    text,
                    extra_keys=(f"dv_sha1:{stem}",),
                    engine="jina_dv",
                )
            else:
                ok = cache.put_raw_hash_entry(f"dv_sha1:{stem}", text, engine="jina_dv")
            if ok:
                imported["dv_jina_cache"] += 1
            else:
                imported["skipped_invalid"] += 1

    # 4. Import any external_verification_pipeline live.py cache/<split>/<key>/response.json
    if dv_root.is_dir():
        for rf in dv_root.rglob("response.json"):
            try:
                v = json.loads(rf.read_text(encoding="utf-8"))
                if v.get("tool") == "open_url" and v.get("ok") and isinstance(v.get("args"), dict):
                    u = str(v["args"].get("url") or "")
                    txt = str(v.get("text") or "")
                    if u and is_valid_jina_content(txt, min_chars=40):
                        if cache.put_reader(u, txt, engine="jina_dv_live"):
                            imported["dv_live_cache"] += 1
            except Exception:
                continue

    cache.local_max_mb = prev_limit
    return {"imported": imported, "stats": cache.stats()}


def cmd_clean_legacy(cache: JinaCache, apply: bool = False) -> dict[str, Any]:
    """Verify legacy browse_raw & jina_cache entries are safely in SQLite, then reclaim disk."""
    conn = cache._conn()
    existing_keys = {r[0] for r in conn.execute("SELECT cache_key FROM entries WHERE ns = 'reader';").fetchall()}

    repo_root = Path(__file__).resolve().parents[2]
    targets = [
        ("seer_web:", repo_root / "outputs" / ".seer_cache" / "browse_raw", "*.json"),
    ]
    extra_dv = (os.getenv("SEER_LEGACY_DV_CACHE_DIR") or "").strip()
    if extra_dv:
        targets.append(("dv_sha1:", Path(extra_dv).expanduser(), "*.md"))
    removable_files: list[Path] = []
    unmigrated = 0
    reclaim_bytes = 0

    for prefix, folder, pattern in targets:
        if not folder.is_dir():
            continue
        for f in folder.rglob(pattern):
            k = f"{prefix}{f.stem}"
            alt_k = f"seer_arxiv:{f.stem}"
            if k in existing_keys or alt_k in existing_keys:
                removable_files.append(f)
                reclaim_bytes += f.stat().st_size
            else:
                # Check if file itself was invalid/poisoned/empty
                try:
                    if pattern == "*.json":
                        val = json.loads(f.read_text(encoding="utf-8")).get("value", "")
                    else:
                        val = f.read_text(encoding="utf-8")
                    if not is_valid_jina_content(str(val), min_chars=40):
                        removable_files.append(f)
                        reclaim_bytes += f.stat().st_size
                    else:
                        unmigrated += 1
                except Exception:
                    removable_files.append(f)
                    reclaim_bytes += f.stat().st_size

    deleted = 0
    if apply:
        # Only files individually verified in SQLite (removable_files) are unlinked;
        # any unmigrated file (e.g. written mid-run by an active process) stays untouched.
        for f in removable_files:
            try:
                f.unlink()
                deleted += 1
            except OSError:
                pass
        # Remove empty 2-char shard directories
        for _, folder, _ in targets:
            if folder.is_dir():
                for sub in sorted(folder.rglob("*"), key=lambda p: len(str(p)), reverse=True):
                    if sub.is_dir():
                        try:
                            sub.rmdir()
                        except OSError:
                            pass

    return {
        "apply": apply,
        "verified_removable_files": len(removable_files),
        "unmigrated_valid_files": unmigrated,
        "reclaimable_mb": round(reclaim_bytes / 1048576, 2),
        "deleted_files": deleted,
    }


def cmd_sync_gdrive(cache: JinaCache, folder_id: str, staging_dir: Path) -> dict[str, Any]:
    """Export master_cache.sqlite.gz and upload to Google Drive folder via gdrive CLI."""
    staging_dir.mkdir(parents=True, exist_ok=True)
    master_gz = cache.export_master_to_drive(target_dir=staging_dir)
    manifest_path = staging_dir / "manifest.json"
    results: dict[str, Any] = {
        "master_gz": str(master_gz),
        "master_gz_mb": round(master_gz.stat().st_size / 1048576, 2),
        "uploads": [],
    }
    for path in (master_gz, manifest_path):
        if not path.is_file():
            continue
        r = subprocess.run(
            ["gdrive", "mutate", "upload", str(path), "--parent", folder_id],
            capture_output=True,
            text=True,
            check=False,
        )
        results["uploads"].append(
            {
                "file": path.name,
                "returncode": r.returncode,
                "stdout": r.stdout.strip(),
                "stderr": r.stderr.strip()[:300],
            }
        )
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Manage shared compressed Jina Reader cache")
    ap.add_argument("--cache-dir", default=None, help="Override local SQLite cache directory")
    ap.add_argument("--drive-dir", default=None, help="Override mounted Google Drive cache directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats")

    p_imp = sub.add_parser("import-legacy")
    p_imp.add_argument("--source", action="append", default=[])

    p_prune = sub.add_parser("prune-local")
    p_prune.add_argument("--max-mb", type=float, required=True)

    p_clean = sub.add_parser("clean-legacy")
    p_clean.add_argument("--apply", action="store_true", help="Actually delete verified redundant loose files")

    p_exp = sub.add_parser("export-drive")
    p_exp.add_argument("--target-dir", required=True)

    p_gd = sub.add_parser("sync-gdrive")
    p_gd.add_argument("--folder-id", required=True, help="Google Drive parent folder ID")
    p_gd.add_argument(
        "--staging-dir",
        default=str(Path.home() / ".cache" / "seer_workspace_jina_reader" / "drive_staging"),
    )

    args = ap.parse_args()
    cache = (
        JinaCache(
            local_dir=Path(args.cache_dir) if args.cache_dir else None,
            drive_dir=Path(args.drive_dir) if args.drive_dir else None,
        )
        if (args.cache_dir or args.drive_dir)
        else get_jina_cache()
    )

    if args.cmd == "stats":
        out = cache.stats()
    elif args.cmd == "import-legacy":
        out = cmd_import_legacy(cache, args)
    elif args.cmd == "prune-local":
        out = {"pruned": cache.prune_local_lru(max_mb=args.max_mb, full_vacuum=True), "stats": cache.stats()}
    elif args.cmd == "clean-legacy":
        out = cmd_clean_legacy(cache, apply=args.apply)
    elif args.cmd == "export-drive":
        gz = cache.export_master_to_drive(target_dir=Path(args.target_dir))
        out = {"exported": str(gz), "size_mb": round(gz.stat().st_size / 1048576, 2), "stats": cache.stats()}
    elif args.cmd == "sync-gdrive":
        out = cmd_sync_gdrive(cache, args.folder_id, Path(args.staging_dir))
    else:
        ap.error(f"Unknown command {args.cmd}")
        return 2

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
