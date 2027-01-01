#!/usr/bin/env python3


"""Fast (<0.5s) stdlib-only progress collector for SEER & baseline experiments across


GLM-5.3-Flash, DeepSeek-V4.1-Flash, Qwen3.5-35B-A3B, and Qwen3.8-27B on shared NFS."""





from __future__ import annotations





import json


import re


import subprocess


import time


from pathlib import Path


from typing import Any





ROOT = Path(__file__).resolve().parents[2]


B_GLM_ROOT = ROOT / "outputs/baselines_glm53_15topics_20261217"


SEER_GLM_ROOT = ROOT / "outputs/main_table_glm53_true_20261218"


SEER_DS_ROOT = ROOT / "outputs/main_table_glm53_best_20261217"





B_Q35_ROOT = ROOT / "outputs/baselines_qwen35_35b_a3b_20261220"


SEER_Q35_ROOT = ROOT / "outputs/main_table_qwen35_35b_a3b_20261220"





B_Q38_ROOT = ROOT / "outputs/baselines_qwen38_27b_20261220"


SEER_Q38_ROOT = ROOT / "outputs/main_table_qwen38_27b_20261220"





CITE_ROOT = ROOT / "outputs/citation_eval_kimi_20261218"


HIST_ROOT = ROOT / "outputs/baseline_kimi_eval_20261217"


DRB_ROOT = ROOT / "outputs/deepresearch_bench_10zh_10en_20261221"





DRB_SET_A_IDS = {10, 19, 20, 23, 49, 56, 71, 76, 88, 97}


DRB_SET_A9_IDS = {10, 20, 23, 49, 56, 71, 76, 88, 97}


DRB_SET_B_IDS = {7, 8, 13, 29, 39, 62, 72, 89, 93, 95}


DRB_ZH_IDS = {10, 19, 20, 23, 49, 7, 8, 13, 29, 39}


DRB_EN_IDS = {56, 71, 76, 88, 97, 62, 72, 89, 93, 95}


DRB_ARMS = (


    ("seer_glm_5_3_flash", "SEER (GLM-5.3-Flash)", "GLM-5.3-Flash"),


    ("seer_deepseek_v4_1_flash", "SEER (DeepSeek-V4.1-Flash)", "DeepSeek-V4.1-Flash"),


)


DRB_HISTORICAL_SEER = [


    {


        "id": "hist_seer_dpskv4f",


        "name": "SEER (DeepSeek-v4-flash) [原表 Set A-9, 9题]",


        "backbone": "DeepSeek-v4-flash",


        "subset_note": "Set A-9 (9题, 缺q19)",


        "n_race": 9,


        "overall": 57.00,


        "comp": 58.57,


        "insight": 60.65,


        "inst": 54.23,


        "read": 49.34,


        "cit_acc": 79.13,


        "cit_eff": 218.36,


    },


    {


        "id": "hist_seer_dpskv4p",


        "name": "SEER (DeepSeek-v4-pro) [原表 Set A, 10题]",


        "backbone": "DeepSeek-v4-pro",


        "subset_note": "Set A (10题, 5中+5英)",


        "n_race": 10,


        "overall": 55.45,


        "comp": 56.07,


        "insight": 59.03,


        "inst": 53.43,


        "read": 48.18,


        "cit_acc": 80.54,


        "cit_eff": 238.59,


    },


    {


        "id": "hist_seer_qwen35",


        "name": "SEER (Qwen3.5-35B-A3B) [原表 2题]",


        "backbone": "Qwen3.5-35B-A3B",


        "subset_note": "2题 (q46中+q92英)",


        "n_race": 2,


        "overall": 51.11,


        "comp": 51.90,


        "insight": 54.62,


        "inst": 49.05,


        "read": 43.11,


        "cit_acc": 62.83,


        "cit_eff": 204.47,


    },


]





TOPICS: list[tuple[int, str, str]] = [


    (1, "Life Sciences", "Microbial Enzymes in Pollutant Bioremediation"),


    (2, "Life Sciences", "Lactic Acid Bacteria and Bacteriocins"),


    (3, "Nutrition", "Dietary Sugars and Body Weight in Randomised Controlled Trials"),


    (4, "Chemistry", "Flavonoids and Phenolic Compounds from Medicinal Plants"),


    (5, "Psychology", "Neuroimaging Studies of Internet and Gaming Addiction"),


    (6, "Psychology", "Technology-Delivered Interventions for Youth Depression and Anxiety"),


    (7, "Machine Learning", "Multimodal Machine Learning Taxonomy"),


    (8, "Machine Learning", "Deep Learning Applications in Computer Vision"),


    (9, "Machine Learning", "3D Gaussian Splatting"),


    (10, "LLMs", "Hallucination in LLMs"),


    (11, "LLMs", "Instruction Tuning for LLMs"),


    (12, "LLMs", "Acceleration for LLMs"),


    (13, "LLMs", "LLMs-based Agents"),


    (14, "Interdisciplinary", "LLMs in Medicine"),


    (15, "Interdisciplinary", "Challenges of LLMs in Education"),


]








def _slug(text: str) -> str:


    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:56]








def _read_json(path: Path) -> Any:


    try:


        return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


    except Exception:


        return None








def _is_recent(path: Path, sec: float = 300.0) -> bool:


    try:


        return path.is_file() and (time.time() - path.stat().st_mtime) < sec


    except Exception:


        return False








def _parse_rubric(eval_dir: Path) -> dict[str, Any]:


    jf = eval_dir / "deepsurvey_rubric.json"


    if jf.is_file():


        d = _read_json(jf) or {}


        agg = d.get("aggregate") or {}


        g = agg.get("groups") or {}


        return {


            "status": "done",


            "n": len(d.get("topics") or []),


            "wt": round((agg.get("weighted_total") or 0) * 2, 2),


            "core": round((g.get("core_quality", {}).get("score") or 0) * 2, 2),


            "writ": round((g.get("writing_quality", {}).get("score") or 0) * 2, 2),


            "depth": round((g.get("content_depth", {}).get("score") or 0) * 2, 2),


        }


    sec_dir = eval_dir / "sections"


    if sec_dir.is_dir():


        tdirs = [d for d in sec_dir.iterdir() if d.is_dir()]


        chunks = sum(len(list(d.glob("*.json"))) for d in tdirs)


        if tdirs or chunks:


            return {"status": "running", "n": len(tdirs), "chunks": chunks}


    return {"status": "pending", "n": 0}








def _parse_citation_arm(arm_id: str, cite_log_lines: list[str]) -> dict[str, Any]:


    arm_dir = CITE_ROOT / arm_id


    gsum = _read_json(CITE_ROOT / "citation_scores_summary.json")


    if isinstance(gsum, dict):


        for r in gsum.get("arms") or []:


            if r.get("arm_id") == arm_id:


                return {


                    "status": "done",


                    "n": r.get("n", 0),


                    "recall": round(float(r.get("citation_recall") or 0), 3),


                    "precision": round(float(r.get("citation_precision") or 0), 3),


                    "valid": round(float(r.get("valid_ratio") or 0), 3),


                }


    # Check direct citation_quality.json / report.json inside arm_dir


    for cand in ("citation_quality.json", "report.json", "citation_eval.json", "deepsurvey_citation.json", "summary.json"):


        rp = arm_dir / cand


        if rp.is_file():


            d = _read_json(rp) or {}


            docs_arr = d.get("documents") or []


            agg = d.get("aggregate") or d.get("metrics") or {}


            if docs_arr and agg:


                return {


                    "status": "done",


                    "n": len(docs_arr),


                    "recall": round(float(agg.get("Citation Recall", agg.get("citation_recall", 0)) or 0), 3),


                    "precision": round(float(agg.get("Citation Precision", agg.get("citation_precision", 0)) or 0), 3),


                    "valid": round(float(agg.get("Valid Ratio", agg.get("valid_ratio", 0)) or 0), 3),


                }





    docs = []


    seen_topics: set[str] = set()


    pat = re.compile(rf"\[DOC DONE\]\s+{re.escape(arm_id)}\s+\|\s+(.+?)\s+\|\s+Rec=([0-9.]+)\s+Prec=([0-9.]+)\s+Valid=([0-9.]+)")


    for ln in cite_log_lines:


        m = pat.search(ln)


        if m:


            tname = m.group(1).strip()


            if tname not in seen_topics:


                seen_topics.add(tname)


                docs.append({


                    "topic": tname,


                    "recall": float(m.group(2)),


                    "precision": float(m.group(3)),


                    "valid": float(m.group(4)),


                })


    claims_dir = arm_dir / "claims"


    active_docs = len([d for d in claims_dir.iterdir() if d.is_dir()]) if claims_dir.is_dir() else 0


    cached_claims = sum(len(list(d.glob("*.json"))) for d in claims_dir.iterdir() if d.is_dir()) if claims_dir.is_dir() else 0


    if docs or active_docs:


        out: dict[str, Any] = {


            "status": "running",


            "n_done": len(docs),


            "active_docs": active_docs,


            "cached_claims": cached_claims,


            "docs": docs,


        }


        if docs:


            out["recall_partial"] = round(sum(x["recall"] for x in docs) / len(docs), 3)


            out["precision_partial"] = round(sum(x["precision"] for x in docs) / len(docs), 3)


            out["valid_partial"] = round(sum(x["valid"] for x in docs) / len(docs), 3)


        return out


    return {"status": "pending", "n_done": 0}








def _collect_active_processes() -> list[dict[str, Any]]:


    procs: list[dict[str, Any]] = []


    try:


        out = subprocess.check_output(["ps", "-eo", "pid,etime,pcpu,cmd"], text=True, errors="ignore")


    except Exception:


        return procs


    for ln in out.splitlines()[1:]:


        parts = ln.strip().split(None, 3)


        if len(parts) < 4:


            continue


        pid, etime, pcpu, cmd = parts


        if "python" not in cmd.lower():


            continue


        role = ""


        if "run_eval_queue_all.py" in cmd:


            role = "Kimi-k3.1-Pro 评测总控 (Rubric + Citation 自动守护)"


        elif "auto_backup_seer.py" in cmd:


            role = "自动定时备份守护 (${SEER_REPO_ROOT}_backups)"


        elif "deepsurvey_rubric_eval" in cmd:


            role = "DeepSurvey Rubric 评分工作进程 (kimi-k3.1-pro)"


        elif "run_citation_metrics_eval" in cmd:


            role = "Citation Recall/Precision/Valid 评测 (kimi-k3.1-pro)"


        elif "run_drb_20tasks.py" in cmd:


            m = re.search(r"--model\s+(\S+)", cmd)


            role = f"DRB 20题生成驱动 ({m.group(1)})" if m else "DRB 20题生成驱动"


        elif "rerun_drb_improved.py" in cmd:


            m = re.search(r"--task-ids\s+(\S+)", cmd)


            role = f"DRB 通用修复优化重跑 ({m.group(1)})" if m else "DRB 通用修复优化重跑"


        elif "run_drb_eval_watcher.py" in cmd:


            role = "DRB 评测守护 (RACE gemini-2.5-pro + FACT gemini-2.5-flash)"


        elif "deepresearch_bench_race.py" in cmd:


            m = re.search(r"deepresearch_bench_race\.py\s+(\S+)", cmd)


            role = f"DRB RACE 评分中 ({m.group(1)})" if m else "DRB RACE 评分中"


        elif any(s in cmd for s in ("utils.extract", "utils.deduplicate", "utils.scrape", "utils.validate", "utils.stat")):


            m = re.search(r"utils\.(\w+)", cmd)


            role = f"DRB FACT 引用核查 ({m.group(1)})" if m else "DRB FACT 引用核查"


        elif "run_main_table_refresh" in cmd:


            role = "SEER 主控"


        elif "-m seer" in cmd:


            m_drb = re.search(r"deepresearch_bench_10zh_10en_20261221/(runs|runs_v2)/(seer_[^/\s]+)/(q_\d+_[a-z]+)", cmd)


            if m_drb:


                prefix = "DRB 优化重跑" if m_drb.group(1) == "runs_v2" else "DRB 生成"


                tag_lbl = "GLM-5.3-Flash" if "glm" in m_drb.group(2) else "DeepSeek-V4.1-Flash"


                role = f"{prefix} [{tag_lbl}] {m_drb.group(3)}"


            else:


                m = re.search(r"--topic\s+(.+?)\s+--min-depth", cmd)


                role = f"SEER 生成中: {m.group(1)[:36]}" if m else "SEER 子进程"


        elif "run_glm53_baselines_15topics" in cmd:


            role = "外部 Baselines 15题生成"


        if role:


            procs.append({"pid": int(pid), "etime": etime, "cpu": pcpu, "role": role})


    return procs








def _detect_remote_baseline_active(queue_log: Path, bname: str) -> tuple[bool, set[int]]:


    """Inspect a GPU queue log on shared NFS to see if `bname` is currently active and which topic IDs started."""


    if not _is_recent(queue_log, 600.0):


        return False, set()


    try:


        lines = queue_log.read_text(errors="ignore").splitlines()[-120:]


    except Exception:


        return False, set()


    cur_b = ""


    started: set[int] = set()


    done: set[int] = set()


    for l in lines:


        m_hdr = re.search(r"================ BASELINE:\s*(\w+)\s*\(", l)


        if m_hdr:


            cur_b = m_hdr.group(1).lower()


            started.clear()


            done.clear()


        elif "SEER_CHAIN_START" in l:


            cur_b = "seer"


        m_s = re.search(r"\[START\]\s+(\w+)\s+\|\s+#(\d+)", l)


        if m_s and m_s.group(1).lower() == bname:


            started.add(int(m_s.group(2)))


        m_d = re.search(r"\[DONE \w+\]\s+(\w+)\s+\|\s+#(\d+)", l)


        if m_d and m_d.group(1).lower() == bname:


            done.add(int(m_d.group(2)))


    return (cur_b == bname), (started - done)








def _inspect_baseline_arm(


    arm_id: str,


    name: str,


    group: str,


    bdir: Path,


    backbone: str,


    cite_id: str,


    cite_log_lines: list[str],


    active_cmds: str,


    queue_log: Path | None = None,


) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:


    gdir = bdir / "generated"


    mdir = bdir / "meta"


    topic_cells: dict[int, dict[str, Any]] = {}


    words_list: list[int] = []


    tok_list: list[int] = []


    models_seen: set[str] = set()





    bname_short = arm_id.split("_")[0]


    rem_active, rem_running_ids = _detect_remote_baseline_active(queue_log, bname_short) if queue_log else (False, set())





    for tid, domain, topic in TOPICS:


        md = gdir / f"{topic}.md"


        if md.is_file() and md.stat().st_size > 2000:


            w = len(md.read_text(encoding="utf-8", errors="ignore").split())


            words_list.append(w)


            tok = 0


            for mf in mdir.glob(f"{tid:02d}_*.json") if mdir.is_dir() else []:


                mo = _read_json(mf) or {}


                if mo.get("model"):


                    models_seen.add(str(mo["model"]))


                tok = int((mo.get("usage") or {}).get("total_tokens") or 0)


            if tok:


                tok_list.append(tok)


            topic_cells[tid] = {"state": "done", "words": w, "tok_m": round(tok / 1e6, 2) if tok else None}


        elif tid in rem_running_ids:


            topic_cells[tid] = {"state": "running", "phase": "生成中"}


        else:


            topic_cells[tid] = {"state": "pending"}





    gen_done = sum(1 for c in topic_cells.values() if c["state"] == "done")


    gen_state = "done" if gen_done >= 15 else ("running" if (rem_active or (bname_short in active_cmds and group == "baseline_glm53")) else ("pending" if gen_done == 0 else "paused"))


    rubric = _parse_rubric(bdir / "eval_kimi/deepsurvey")


    citation = _parse_citation_arm(cite_id, cite_log_lines)





    row = {


        "id": arm_id,


        "name": name,


        "group": group,


        "backbone": ", ".join(sorted(models_seen)) if models_seen else backbone,


        "judge": "kimi-k3.1-pro",


        "gen_done": gen_done,


        "gen_total": 15,


        "gen_state": gen_state,


        "mean_words": int(sum(words_list) / len(words_list)) if words_list else None,


        "mean_tok_m": round(sum(tok_list) / len(tok_list) / 1e6, 2) if tok_list else None,


        "rubric": rubric,


        "citation": citation,


    }


    return row, topic_cells








def _inspect_seer_arm(


    arm_id: str,


    name: str,


    group: str,


    root_dir: Path,


    arm_subdir: str,


    default_backbone: str,


    cite_id: str,


    cite_log_lines: list[str],


    active_cmds: str,


) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:


    arm_sub = root_dir / arm_subdir


    topic_cells: dict[int, dict[str, Any]] = {}


    words_list: list[int] = []


    tok_list: list[int] = []


    imgs_list: list[int] = []


    models_seen: set[str] = set()





    for tid, domain, topic in TOPICS:


        d = arm_sub / f"{tid:02d}_{_slug(topic)}"


        if not d.is_dir():


            matches = list(arm_sub.glob(f"{tid:02d}_*")) if arm_sub.is_dir() else []


            d = matches[0] if matches else d


        if not d.is_dir():


            topic_cells[tid] = {"state": "pending"}


            continue


        mds = [p for p in sorted(d.glob("survey-*.md")) if p.name != "survey-partial.md" and p.stat().st_size > 2000]


        tu = _read_json(d / "task_token_usage.json") or {}


        for mname in (tu.get("by_model") or {}).keys():


            models_seen.add(str(mname))


        tot_tok = int((tu.get("totals") or {}).get("total_tokens") or 0)


        imgs = len(list((d / "mm-assets").glob("*.png"))) if (d / "mm-assets").is_dir() else 0


        if mds:


            w = len(mds[-1].read_text(encoding="utf-8", errors="ignore").split())


            words_list.append(w)


            if tot_tok:


                tok_list.append(tot_tok)


            imgs_list.append(imgs)


            topic_cells[tid] = {


                "state": "done",


                "words": w,


                "imgs": imgs,


                "tok_m": round(tot_tok / 1e6, 2) if tot_tok else None,


            }


        else:


            rl = d / "runner.log"


            is_running = (topic in active_cmds and str(root_dir.name) in active_cmds) or _is_recent(rl, 300.0)


            phase = ""


            if rl.is_file():


                lines = rl.read_text(errors="ignore").splitlines()


                for l in reversed(lines[-40:]):


                    m = re.search(r"\[Phase3\]\s+(\d+/\d+)\s+drafted", l)


                    if m:


                        phase = f"撰写 {m.group(1)}"


                        break


                    if "final mm rendered" in l:


                        phase = "配图渲染"


                        break


                    if "citation_grounding" in l or "citation-grounding" in l:


                        phase = "引用核查"


                        break


                    if "polish_leaf" in l:


                        phase = "章节润色"


                        break


                    if "auto_outline" in l:


                        phase = "递归大纲"


                        break


            topic_cells[tid] = {


                "state": "running" if is_running else "paused",


                "phase": phase or ("运行中" if is_running else "已存断点"),


                "tok_m": round(tot_tok / 1e6, 2) if tot_tok else None,


            }





    gen_done = sum(1 for c in topic_cells.values() if c["state"] == "done")


    gen_running = sum(1 for c in topic_cells.values() if c["state"] == "running")


    gen_state = "done" if gen_done >= 15 else ("running" if gen_running > 0 or str(root_dir.name) in active_cmds else ("pending" if gen_done == 0 else "paused"))


    rubric = _parse_rubric(root_dir / "eval_kimi/deepsurvey")


    citation = _parse_citation_arm(cite_id, cite_log_lines)





    row = {


        "id": arm_id,


        "name": name,


        "group": group,


        "backbone": ", ".join(sorted(models_seen)) if models_seen else default_backbone,


        "judge": "kimi-k3.1-pro",


        "gen_done": gen_done,


        "gen_running": gen_running,


        "gen_total": 15,


        "gen_state": gen_state,


        "mean_words": int(sum(words_list) / len(words_list)) if words_list else None,


        "mean_imgs": round(sum(imgs_list) / len(imgs_list), 1) if imgs_list else None,


        "mean_tok_m": round(sum(tok_list) / len(tok_list) / 1e6, 2) if tok_list else None,


        "rubric": rubric,


        "citation": citation,


    }


    return row, topic_cells








def _load_jsonl(path: Path) -> list[dict[str, Any]]:


    rows: list[dict[str, Any]] = []


    if not path.is_file():


        return rows


    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():


        s = ln.strip()


        if not s:


            continue


        try:


            obj = json.loads(s)


            if isinstance(obj, dict):


                rows.append(obj)


        except Exception:


            continue


    return rows








def _parse_seer_phase(rl: Path) -> str:


    if not rl.is_file():


        return ""


    try:


        lines = rl.read_text(encoding="utf-8", errors="ignore").splitlines()


    except Exception:


        return ""


    for l in reversed(lines[-50:]):


        m = re.search(r"\[Phase3\]\s+(\d+/\d+)\s+drafted", l)


        if m:


            return f"撰写 {m.group(1)}"


        if "final mm rendered" in l or "render_mm" in l:


            return "配图渲染"


        if "citation_grounding" in l or "citation-grounding" in l:


            return "引用核查"


        if "polish_leaf" in l or "polish" in l.lower():


            return "章节润色"


        if "auto_outline" in l or "Phase1" in l:


            return "递归大纲"


        if "Phase2" in l or "evidence" in l.lower() or "search" in l.lower():


            return "检索证据"


    return ""








def _agg_drb_race(rows: list[dict[str, Any]], subset: set[int] | None = None) -> dict[str, Any] | None:


    sel = [r for r in rows if subset is None or int(r["id"]) in subset]


    if not sel:


        return None


    n = len(sel)





    def _avg(k: str) -> float:


        vals = [float(r[k]) for r in sel]


        mean = sum(vals) / n


        return round(mean * 100 if mean <= 1.5 else mean, 2)





    return {


        "n": n,


        "ids": sorted(int(r["id"]) for r in sel),


        "overall": _avg("overall_score"),


        "comp": _avg("comprehensiveness"),


        "insight": _avg("insight"),


        "inst": _avg("instruction_following"),


        "read": _avg("readability"),


    }








def _agg_drb_fact(per_task: dict[str, dict[str, Any]], subset: set[int] | None = None) -> dict[str, Any] | None:


    sel = [v for k, v in per_task.items() if subset is None or int(k) in subset]


    if not sel:


        return None


    n = len(sel)


    tot_c = sum(int(v.get("total_citations") or 0) for v in sel)


    tot_v = sum(int(v.get("valid_citations") or 0) for v in sel)


    return {


        "n": n,


        "citation_accuracy": round((tot_v / tot_c * 100) if tot_c else 0.0, 2),


        "effective_citations": round(tot_v / n, 2),


        "citations_per_task": round(tot_c / n, 2),


    }








def _collect_drb(active_cmds: str) -> dict[str, Any]:


    manifest = _read_json(DRB_ROOT / "sample_manifest.json") or {}


    selected = manifest.get("selected") or []


    tasks: list[dict[str, Any]] = []


    for item in selected:


        tid = int(item["id"])


        lang = str(item.get("language") or "en")


        prompt = str(item.get("prompt") or "").strip().replace("\n", " ")


        tasks.append({


            "id": tid,


            "language": lang,


            "split": "SetA" if tid in DRB_SET_A_IDS else "SetB",


            "in_set_a9": tid in DRB_SET_A9_IDS,


            "topic": str(item.get("topic") or ""),


            "prompt_short": (prompt[:82] + "…") if len(prompt) > 82 else prompt,


            "prompt": prompt[:240],


        })





    lb_data = _read_json(DRB_ROOT / "leaderboard_per_task_20.json") or {}


    lb_models = lb_data.get("models") or []


    lb_subsets = lb_data.get("subsets") or {}


    lb_per_task = lb_data.get("per_task") or {}





    eval_summary = _read_json(DRB_ROOT / "LIVE_EVAL_SUMMARY.json") or {}


    watcher_running = "run_drb_eval_watcher.py" in active_cmds





    arms_out: list[dict[str, Any]] = []


    matrix_out: dict[str, dict[str, dict[str, Any]]] = {}





    for tag, disp, default_bb in DRB_ARMS:


        runs_dir = DRB_ROOT / "runs" / tag


        race_jsonl = DRB_ROOT / "results" / "race_gemini25" / tag / "raw_results.jsonl"


        race_rows = [r for r in _load_jsonl(race_jsonl) if "error" not in r and "overall_score" in r]


        # Deduplicate by task id keeping latest


        race_by_id: dict[int, dict[str, Any]] = {}


        for r in race_rows:


            race_by_id[int(r["id"])] = r


        race_rows_dedup = [race_by_id[k] for k in sorted(race_by_id)]





        fact_sum = _read_json(DRB_ROOT / "results" / "fact_gemini25" / tag / "fact_summary.json") or {}


        fact_pt: dict[str, dict[str, Any]] = {str(k): v for k, v in (fact_sum.get("per_task") or {}).items()}


        fact_by_task_dir = DRB_ROOT / "results" / "fact_gemini25" / tag / "by_task"





        cells: dict[str, dict[str, Any]] = {}


        chars_list: list[int] = []


        tok_list: list[int] = []


        models_seen: set[str] = set()


        done_zh = 0


        done_en = 0


        done_set_a = 0


        done_set_b = 0





        for t in tasks:


            tid = t["id"]


            lang = t["language"]


            qdir = runs_dir / f"q_{tid:03d}_{lang}"


            tu = _read_json(qdir / "task_token_usage.json") or {} if qdir.is_dir() else {}


            for mname in (tu.get("by_model") or {}).keys():


                models_seen.add(str(mname))


            tot_tok = int((tu.get("totals") or {}).get("total_tokens") or 0)





            cell: dict[str, Any]


            if not qdir.is_dir():


                cell = {"state": "pending"}


            else:


                mds = [


                    p for p in sorted(qdir.glob("survey-*.md"))


                    if p.name != "survey-partial.md" and p.stat().st_size > 2000


                ]


                if mds:


                    txt = mds[-1].read_text(encoding="utf-8", errors="ignore")


                    ch = len(txt)


                    chars_list.append(ch)


                    if tot_tok:


                        tok_list.append(tot_tok)


                    if lang == "zh":


                        done_zh += 1


                    else:


                        done_en += 1


                    if tid in DRB_SET_A_IDS:


                        done_set_a += 1


                    else:


                        done_set_b += 1


                    cell = {


                        "state": "done",


                        "chars": ch,


                        "tok_m": round(tot_tok / 1e6, 2) if tot_tok else None,


                    }


                else:


                    rl = qdir / "runner.log"


                    marker = f"{tag}/q_{tid:03d}_{lang}"


                    is_running = (marker in active_cmds) or _is_recent(rl, 300.0)


                    phase = _parse_seer_phase(rl)


                    cell = {


                        "state": "running" if is_running else "paused",


                        "phase": phase or ("运行中" if is_running else "已存断点"),


                        "tok_m": round(tot_tok / 1e6, 2) if tot_tok else None,


                    }





            if tid in race_by_id:


                rr = race_by_id[tid]


                def _s(k: str) -> float:


                    v = float(rr[k])


                    return round(v * 100 if v <= 1.5 else v, 2)


                cell["race"] = {


                    "overall": _s("overall_score"),


                    "comp": _s("comprehensiveness"),


                    "insight": _s("insight"),


                    "inst": _s("instruction_following"),


                    "read": _s("readability"),


                }





            if str(tid) in fact_pt:


                fp = fact_pt[str(tid)]


                cell["fact"] = {


                    "acc": fp.get("accuracy"),


                    "eff": fp.get("valid_citations"),


                    "tot": fp.get("total_citations"),


                }


            elif fact_by_task_dir.is_dir():


                ftdir = fact_by_task_dir / f"q_{tid:03d}"


                if ftdir.is_dir() and not (ftdir / "fact_result.txt").is_file():


                    if (ftdir / "scraped.jsonl").is_file():


                        cell["fact_step"] = "核验中"


                    elif (ftdir / "deduplicated.jsonl").is_file():


                        cell["fact_step"] = "抓取中"


                    elif (ftdir / "extracted.jsonl").is_file():


                        cell["fact_step"] = "去重中"


                    elif (ftdir / "raw.jsonl").is_file():


                        cell["fact_step"] = "抽引中"





            cells[str(tid)] = cell





        gen_done = done_zh + done_en


        gen_running = sum(1 for c in cells.values() if c["state"] == "running")


        driver_running = f"run_drb_20tasks.py" in active_cmds and (


            ("glm-5.3-flash" in active_cmds and "glm" in tag)


            or ("deepseek-v4.1-flash" in active_cmds and "deepseek" in tag)


        )


        gen_state = (


            "done" if gen_done >= 20


            else ("running" if (gen_running > 0 or driver_running) else ("pending" if gen_done == 0 else "paused"))


        )





        race_subsets = {


            "All_Completed": _agg_drb_race(race_rows_dedup, None),


            "SET_A_UNION_B_20": _agg_drb_race(race_rows_dedup, DRB_SET_A_IDS | DRB_SET_B_IDS),


            "SET_A_10": _agg_drb_race(race_rows_dedup, DRB_SET_A_IDS),


            "SET_A_9": _agg_drb_race(race_rows_dedup, DRB_SET_A9_IDS),


            "SET_B_10": _agg_drb_race(race_rows_dedup, DRB_SET_B_IDS),


            "ZH_10": _agg_drb_race(race_rows_dedup, DRB_ZH_IDS),


            "EN_10": _agg_drb_race(race_rows_dedup, DRB_EN_IDS),


        }


        race_n = len(race_rows_dedup)


        race_running = (f"deepresearch_bench_race.py {tag}" in active_cmds) or (watcher_running and gen_done > race_n)


        race_status = "done" if race_n >= 20 else ("running" if race_running else ("partial" if race_n > 0 else "pending"))





        fact_subsets = {


            "All_Completed": _agg_drb_fact(fact_pt, None),


            "SET_A_UNION_B_20": _agg_drb_fact(fact_pt, DRB_SET_A_IDS | DRB_SET_B_IDS),


            "SET_A_10": _agg_drb_fact(fact_pt, DRB_SET_A_IDS),


            "SET_A_9": _agg_drb_fact(fact_pt, DRB_SET_A9_IDS),


            "SET_B_10": _agg_drb_fact(fact_pt, DRB_SET_B_IDS),


            "ZH_10": _agg_drb_fact(fact_pt, DRB_ZH_IDS),


            "EN_10": _agg_drb_fact(fact_pt, DRB_EN_IDS),


        }


        fact_n = len(fact_pt)


        fact_running = (watcher_running and gen_done > fact_n and any(


            s in active_cmds for s in ("utils.extract", "utils.deduplicate", "utils.scrape", "utils.validate")


        ))


        fact_status = "done" if fact_n >= 20 else ("running" if fact_running else ("partial" if fact_n > 0 else "pending"))





        # Compute exact matched-N baseline averages on the exact RACE task IDs completed by this arm


        matched_ids = (race_subsets["All_Completed"] or {}).get("ids") or []


        matched_baselines: dict[str, dict[str, Any]] = {}


        if matched_ids and lb_per_task:


            for m in lb_models:


                mkey = m["key"]


                pt_map = lb_per_task.get(mkey) or {}


                vals = [pt_map[str(tid)] for tid in matched_ids if str(tid) in pt_map]


                if vals:


                    nn = len(vals)


                    matched_baselines[mkey] = {


                        "n": nn,


                        "overall": round(sum(v["overall"] for v in vals) / nn, 2),


                        "comp": round(sum(v["comp"] for v in vals) / nn, 2),


                        "insight": round(sum(v["insight"] for v in vals) / nn, 2),


                        "inst": round(sum(v["inst"] for v in vals) / nn, 2),


                        "read": round(sum(v["read"] for v in vals) / nn, 2),


                    }





        arms_out.append({


            "id": tag,


            "name": disp,


            "backbone": ", ".join(sorted(models_seen)) if models_seen else default_bb,


            "gen_done": gen_done,


            "gen_running": gen_running,


            "gen_total": 20,


            "gen_done_zh": done_zh,


            "gen_done_en": done_en,


            "gen_done_set_a": done_set_a,


            "gen_done_set_b": done_set_b,


            "gen_state": gen_state,


            "mean_chars": int(sum(chars_list) / len(chars_list)) if chars_list else None,


            "mean_tok_m": round(sum(tok_list) / len(tok_list) / 1e6, 2) if tok_list else None,


            "race_status": race_status,


            "race_n": race_n,


            "race_ids": matched_ids,


            "race_subsets": race_subsets,


            "fact_status": fact_status,


            "fact_n": fact_n,


            "fact_subsets": fact_subsets,


            "matched_baselines": matched_baselines,


        })


        matrix_out[tag] = cells





    # Compact per-task leaderboard scores for the 5 paper baselines (for matrix display)


    per_task_ref: dict[str, dict[str, float]] = {}


    for t in tasks:


        sid = str(t["id"])


        per_task_ref[sid] = {}


        for mkey, short_k in (


            ("zhipu_deep_research", "zhipu"),


            ("xiaoyi", "xiaoyi"),


            ("grep-v5", "grep"),


            ("MindDR-V1.5", "mind"),


            ("gemini-2.5-pro-deepresearch", "gemini"),


        ):


            rec = (lb_per_task.get(mkey) or {}).get(sid)


            if rec:


                per_task_ref[sid][short_k] = rec["overall"]





    return {


        "title": "DeepResearch Bench (10中 + 10英, 20题)",


        "judge_race": "gemini-2.5-pro",


        "judge_fact": "gemini-2.5-flash + Jina",


        "judge_endpoint": "judge-gateway.example",


        "watcher_running": watcher_running,


        "eval_updated_at": eval_summary.get("updated_at") or "",


        "tasks": tasks,


        "arms": arms_out,


        "matrix": matrix_out,


        "baseline_models": lb_models,


        "baseline_subsets": lb_subsets,


        "baseline_per_task": per_task_ref,


        "historical_seer": DRB_HISTORICAL_SEER,


    }








def collect() -> dict[str, Any]:


    try:


        active_cmds = subprocess.check_output(["ps", "-eo", "cmd"], text=True, errors="ignore")


    except Exception:


        active_cmds = ""





    cite_log_lines: list[str] = []


    for lf in (CITE_ROOT / "driver.log", CITE_ROOT / "eval_queue_all.log"):


        if lf.is_file():


            cite_log_lines.extend(lf.read_text(errors="ignore").splitlines())





    arms: list[dict[str, Any]] = []


    matrix: dict[str, dict[int, dict[str, Any]]] = {}





    # 1. GLM-5.3-Flash & DeepSeek-V4.1-Flash SEER


    r, cells = _inspect_seer_arm("seer_glm53", "SEER (GLM-5.3-Flash, 新版最佳配置)", "seer_api", SEER_GLM_ROOT, "glm-5_3-flash_seer_refactored", "GLM-5.3-Flash", "seer_glm53_true", cite_log_lines, active_cmds)


    arms.append(r); matrix["seer_glm53"] = cells





    r, cells = _inspect_seer_arm("seer_deepseek", "SEER (DeepSeek-V4.1-Flash, 新版)", "seer_api", SEER_DS_ROOT, "glm-5_3-flash_seer_refactored", "DeepSeek-V4.1-Flash", "seer_deepseek_best", cite_log_lines, active_cmds)


    arms.append(r); matrix["seer_deepseek"] = cells





    # 2. All 5 GLM-5.3-Flash external baselines


    for arm_id, name, folder, cite_id in (


        ("autosurvey_glm53", "AutoSurvey", "autosurvey_glm-5_3-flash", "autosurvey_glm53"),


        ("surveyforge_glm53", "SurveyForge", "surveyforge_glm-5_3-flash", "surveyforge_glm53"),


        ("surveyx_glm53", "SurveyX", "surveyx_glm-5_3-flash", "surveyx_glm53"),


        ("lira_glm53", "LiRA", "lira_glm-5_3-flash", "lira_glm53"),


        ("surveygen_glm53", "SurveyGen", "surveygen_glm-5_3-flash", "surveygen_glm53"),


    ):


        r, cells = _inspect_baseline_arm(arm_id, name, "baseline_glm53", B_GLM_ROOT / folder, "glm-5.3-flash", cite_id, cite_log_lines, active_cmds)


        arms.append(r); matrix[arm_id] = cells





    # 3. Qwen3.5-35B-A3B (<AUTHOR_USER>-job-1 GPUs 0,1)


    q35_log = B_Q35_ROOT / "queue.log"


    for bname, disp in (("autosurvey", "AutoSurvey"), ("surveyforge", "SurveyForge"), ("surveygen", "SurveyGen"), ("surveyx", "SurveyX"), ("lira", "LiRA")):


        aid = f"{bname}_qwen35_35b_a3b"


        r, cells = _inspect_baseline_arm(aid, disp, "qwen35_35b_a3b", B_Q35_ROOT / f"{bname}_Qwen3_5-35B-A3B", "Qwen3.5-35B-A3B", aid, cite_log_lines, active_cmds, q35_log)


        arms.append(r); matrix[aid] = cells


    r, cells = _inspect_seer_arm("seer_qwen35_35b_a3b", "SEER (Qwen3.5-35B-A3B)", "qwen35_35b_a3b", SEER_Q35_ROOT, "Qwen3_5-35B-A3B_seer_refactored", "Qwen3.5-35B-A3B", "seer_qwen35_35b_a3b", cite_log_lines, active_cmds)


    arms.append(r); matrix["seer_qwen35_35b_a3b"] = cells





    # 4. Qwen3.8-27B (<AUTHOR_USER>-job-1 GPUs 2,3)


    q38_log = B_Q38_ROOT / "queue.log"


    for bname, disp in (("autosurvey", "AutoSurvey"), ("surveyforge", "SurveyForge"), ("surveygen", "SurveyGen"), ("surveyx", "SurveyX"), ("lira", "LiRA")):


        aid = f"{bname}_qwen38_27b"


        r, cells = _inspect_baseline_arm(aid, disp, "qwen38_27b", B_Q38_ROOT / f"{bname}_Qwen3_8-27B", "Qwen3.8-27B", aid, cite_log_lines, active_cmds, q38_log)


        arms.append(r); matrix[aid] = cells


    r, cells = _inspect_seer_arm("seer_qwen38_27b", "SEER (Qwen3.8-27B)", "qwen38_27b", SEER_Q38_ROOT, "Qwen3_8-27B_seer_refactored", "Qwen3.8-27B", "seer_qwen38_27b", cite_log_lines, active_cmds)


    arms.append(r); matrix["seer_qwen38_27b"] = cells





    # 5. Historical Kimi-k3.1-Pro reference rows


    hmd = HIST_ROOT / "baseline_scores_summary.md"


    hist_md_rows: list[dict[str, Any]] = []


    if hmd.is_file():


        for ln in hmd.read_text(errors="ignore").splitlines():


            if ln.startswith("| `"):


                cols = [c.strip().strip("*`") for c in ln.strip("|").split("|")]


                if len(cols) >= 7:


                    hist_md_rows.append({


                        "arm": cols[0],


                        "system": cols[1],


                        "n": int(cols[2]) if cols[2].isdigit() else cols[2],


                        "wt": float(cols[3]),


                        "core": float(cols[4]),


                        "writ": float(cols[5]),


                        "depth": float(cols[6]),


                    })





    def _tail(path: Path, n: int = 5) -> list[str]:


        if not path.is_file():


            return []


        return [l.strip()[:160] for l in path.read_text(errors="ignore").splitlines() if l.strip()][-n:]





    logs = {


        "eval_queue": _tail(CITE_ROOT / "eval_queue_all.log", 6),


        "qwen35_gpu": _tail(q35_log, 6),


        "qwen38_gpu": _tail(q38_log, 6),


        "citation_eval": _tail(CITE_ROOT / "driver.log", 4),


        "drb_glm53": _tail(DRB_ROOT / "driver_glm53_flash.log", 6),


        "drb_deepseek": _tail(DRB_ROOT / "driver_deepseek_v41_flash.log", 6),


        "drb_eval": _tail(DRB_ROOT / "eval_watcher_gemini25.log", 8),


    }





    return {


        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),


        "host": "<COMPUTE_NODE> (DRB 生成 + 统一评测) + <AUTHOR_USER>-job-1 (4×H100 生成)",


        "baseline_backbone": "GLM-5.3-Flash · DeepSeek-V4.1-Flash · Qwen3.5-35B-A3B · Qwen3.8-27B",


        "judge_model": "DSB: kimi-k3.1-pro | DRB: gemini-2.5-pro (RACE) + gemini-2.5-flash (FACT)",


        "topics": [{"id": tid, "domain": dom, "topic": top} for tid, dom, top in TOPICS],


        "arms": arms,


        "matrix": matrix,


        "historical_rubric": hist_md_rows,


        "drb": _collect_drb(active_cmds),


        "processes": _collect_active_processes(),


        "logs": logs,


    }








if __name__ == "__main__":


    print(json.dumps(collect(), ensure_ascii=False))


