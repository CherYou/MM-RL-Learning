#!/usr/bin/env python3

"""Build turnkey Colab notebook to deploy Qwen3.5-35B-A3B via vLLM and finish:

  1. SurveyForge (Qwen3.5-35B-A3B): missing Topics #06 & #07 (13/15 -> 15/15)

  2. SEER (Qwen3.5-35B-A3B)       : missing Topic  #08       (14/15 -> 15/15)

"""

from __future__ import annotations



import json

from pathlib import Path



OUT_DIR = Path(__file__).resolve().parents[3] / 'outputs' / 'colab_qwen35_finish'

OUT_DIR.mkdir(parents=True, exist_ok=True)

NB_PATH = OUT_DIR / "SEER_Qwen35_35B_A3B_MainTable_Finish.ipynb"





def md_cell(text: str) -> dict:

    return {

        "cell_type": "markdown",

        "metadata": {},

        "source": [ln + "\n" for ln in text.strip("\n").splitlines()],

    }





def code_cell(code: str) -> dict:

    return {

        "cell_type": "code",

        "execution_count": None,

        "metadata": {},

        "outputs": [],

        "source": [ln + "\n" for ln in code.strip("\n").splitlines()],

    }





CELLS = [

    md_cell(

        """# SEER & SurveyForge 主表补齐（`Qwen3.5-35B-A3B` on Google Colab）



本 Notebook 在 Google Colab GPU 上通过 **vLLM** 部署 `Qwen3.5-35B-A3B`（与原 `<USER>-job-1` 4×H100 完全一致的 `qwen3_coder` 工具解析 + `qwen3` 推理思考解析 + `--language-model-only` + `--enable-prefix-caching`，并将 `--max-model-len` 从 `65536` 提升至 `98304/131072` 以彻底解决 Topic #08 的 `65537 > 65536` 报错），补齐主表最后 **3 篇**缺失实验：



1. **SurveyForge (`Qwen3.5-35B-A3B`)**：`13/15 → 15/15`

   - `#06` Technology-Delivered Interventions for Youth Depression and Anxiety

   - `#07` Multimodal Machine Learning Taxonomy

2. **SEER (`Qwen3.5-35B-A3B`)**：`14/15 → 15/15`

   - `#08` Deep Learning Applications in Computer Vision



### 推荐 Runtime 配置

- **首选（最推荐 & 通常有货）**：**`G4 GPU`（NVIDIA RTX PRO 6000 Blackwell，96 GB 显存！）**、**`H100 80GB`** 或 **`A100 80GB`**（自动加载官方 `Qwen/Qwen3.5-35B-A3B-FP8`，`max-model-len=131072`，约 25–45 分钟跑完全部 3 篇）

- **备选**：`A100 40GB`（自动切换官方 `Qwen/Qwen3.5-35B-A3B-GPTQ-Int4`，`max-model-len=98304`）

- **不适用**：`L4 (22.5 GB)` / `T4 (15 GB)`（Int4 权重本身已占 ~19 GB，放不下 SEER Topic #08 的 `65,537+` 长上下文 KV Cache）

- **产物自动同步至 Drive**：`MyDrive/SEER_Colab_20261224/qwen35_main_table_finish_20261225/`（零密钥打包 + SHA256，供本机拉回并统一跑 Kimi-k3.1-Pro 裁判）。

"""

    ),

    code_cell(

        """# === Cell 1: 检查 GPU、挂载 Google Drive、解压源码与种子库、配置软链 ===

import os, shutil, subprocess, tarfile

from pathlib import Path



from google.colab import drive

drive.mount('/content/drive', force_remount=False)



# 1. Inspect GPU

gpu_out = subprocess.check_output(

    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],

    text=True

).strip()

print("GPU:", gpu_out)

gpu_name, mem_mb_s, cc_s = [x.strip() for x in gpu_out.splitlines()[0].split(",")]

mem_gb = float(mem_mb_s) / 1024.0

cc = float(cc_s)

print(f"Detected GPU={gpu_name} | VRAM={mem_gb:.1f} GB | ComputeCap={cc}")

assert mem_gb >= 36.0, (

    f"VRAM ({mem_gb:.1f} GB, e.g. L4 22.5GB / T4 15GB) cannot fit Qwen3.5-35B-A3B + >=73K context needed by SEER Topic #08. "

    "Please switch Runtime -> Change runtime type -> G4 GPU (RTX PRO 6000 96GB) or A100 / H100."

)



# 2. Verify Drive archives

DRIVE_ROOT = Path("/content/drive/MyDrive/SEER_Colab_20261224")

CODE_TAR = DRIVE_ROOT / "seer_code_light.tar.gz"

INPUTS_TAR = DRIVE_ROOT / "full_evidence" / "benchmark_inputs_and_extra_logs.tar.gz"

ENV_FILE = DRIVE_ROOT / ".env"

DRIVE_OUT = DRIVE_ROOT / "qwen35_main_table_finish_20261225"

DRIVE_OUT.mkdir(parents=True, exist_ok=True)



for p in (CODE_TAR, INPUTS_TAR, ENV_FILE):

    assert p.is_file(), f"Missing required Drive file: {p}"

    print(f"OK: {p} ({p.stat().st_size / 1e6:.2f} MB)")



# 3. Extract code & ONLY the required seed papers + HumanSurvey heuristic DB

WORK = Path("/content/seer_qwen35_work")

WORK.mkdir(parents=True, exist_ok=True)

SEER_DIR = WORK / "SEER"

SAA_DIR = WORK / "seer"



if not (SEER_DIR / "seer").is_dir():

    print("Extracting seer_code_light.tar.gz ...")

    with tarfile.open(CODE_TAR, "r:gz") as tf:

        tf.extractall(WORK)

else:

    print("Code already extracted.")



SEED_PREFIX = "seer/outputs/deepsurvey_topics_dpskv4p_main_20260719_231928/"

HUMAN_PREFIX = "seer/external/survey_eval/SurveyBench/data/HumanSurvey/"

if not (WORK / SEED_PREFIX).is_dir() or not (WORK / HUMAN_PREFIX).is_dir():

    print("Extracting DSB seed papers + HumanSurvey outlines from benchmark_inputs_and_extra_logs.tar.gz ...")

    with tarfile.open(INPUTS_TAR, "r:gz") as tf:

        members = [m for m in tf.getmembers() if m.name.startswith(SEED_PREFIX) or m.name.startswith(HUMAN_PREFIX)]

        print(f"Extracting {len(members)} benchmark input files ...")

        tf.extractall(WORK, members=members)

else:

    print("Seed papers & HumanSurvey already extracted.")



# 4. Ensure workspace directory links inside repo outputs

LINK_PARENT = Path(__file__).resolve().parents[3] / 'outputs' / 'colab_links'

LINK_PARENT.mkdir(parents=True, exist_ok=True)

for name, target in [("SEER", SEER_DIR), ("seer", SAA_DIR)]:

    lp = LINK_PARENT / name

    if lp.is_symlink() or lp.exists():

        if lp.is_symlink():

            lp.unlink()

        elif lp.is_dir():

            shutil.rmtree(lp)

    lp.symlink_to(target)

    print(f"Symlink: {lp} -> {target}")



# Copy private .env securely (chmod 600)

shutil.copy2(ENV_FILE, SEER_DIR / ".env")

os.chmod(SEER_DIR / ".env", 0o600)



# Verify inputs

seed_runs = sorted((WORK / SEED_PREFIX / "runs").glob("*/papers.jsonl"))

human_mds = sorted((WORK / HUMAN_PREFIX).glob("*.md"))

print(f"Verified SEED_ROOT runs: {len(seed_runs)} papers.jsonl | HumanSurvey: {len(human_mds)} .md files")

assert len(seed_runs) >= 15 and len(human_mds) >= 15

"""

    ),

    code_cell(

        """# === Cell 2: 安装 vLLM (支持 Qwen3.5-MoE) 与 SEER / SurveyForge 依赖 ===

import subprocess, sys



pkgs = [

    "vllm",

    "huggingface_hub[hf_transfer]",

    "rank-bm25",

    "python-dotenv",

    "openai",

    "tqdm",

    "httpx",

    "requests",

    "tiktoken",

    "tenacity",

    "aiohttp",

    "pyyaml",

    "beautifulsoup4",

    "lxml",

    "pypdf",

    "markdown",

    "scipy",

]

print("Installing vLLM and SEER dependencies (this takes ~2-3 minutes on a fresh runtime)...")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)

import vllm

print("Installed vLLM version:", vllm.__version__)

"""

    ),

    code_cell(

        """# === Cell 3: 自动选择最优精度并启动 Qwen3.5-35B-A3B vLLM 服务 (127.0.0.1:8001) ===

import json, os, subprocess, time, urllib.request

from pathlib import Path



# 可选手动覆盖模型（留空则按 GPU 显存自动选择最优官方权重）

# 可选值: "Qwen/Qwen3.5-35B-A3B-FP8", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", "Qwen/Qwen3.5-35B-A3B"

OVERRIDE_HF_MODEL = ""

OVERRIDE_MAX_LEN = 0



gpu_out = subprocess.check_output(

    ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],

    text=True

).strip()

gpu_name, mem_mb_s, cc_s = [x.strip() for x in gpu_out.splitlines()[0].split(",")]

mem_gb = float(mem_mb_s) / 1024.0

cc = float(cc_s)



# Auto-pick HF model & context length (>= 73728 so SEER Topic #08's 65537-token prompt never overflows!)

if OVERRIDE_HF_MODEL:

    candidates = [(OVERRIDE_HF_MODEL, OVERRIDE_MAX_LEN or 98304, [])]

elif mem_gb >= 74.0:

    # A100 80GB / H100 80GB: official Qwen fine-grained FP8 (~37GB weights -> huge 131K KV cache!)

    # Fallback to official GPTQ-Int4 if FP8 kernel unsupported on older CUDA build

    candidates = [

        ("Qwen/Qwen3.5-35B-A3B-FP8", 131072, []),

        ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", 131072, []),

    ]

elif mem_gb >= 36.0:

    # A100 40GB: official GPTQ-Int4 (~20GB weights -> plenty of room for 98K context!)

    candidates = [

        ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", 98304, []),

        ("QuantTrio/Qwen3.5-35B-A3B-AWQ", 98304, []),

    ]

else:

    # L4 24GB: Int4 + fp8 KV cache for >=73K context

    candidates = [

        ("Qwen/Qwen3.5-35B-A3B-GPTQ-Int4", 73728, ["--kv-cache-dtype", "fp8"]),

        ("QuantTrio/Qwen3.5-35B-A3B-AWQ", 73728, ["--kv-cache-dtype", "fp8"]),

    ]



# Kill any previous vllm server on port 8001

subprocess.run("pkill -f 'vllm.*8001' || true", shell=True)

time.sleep(2)



OUT_WORK = Path("/content/qwen35_finish")

OUT_WORK.mkdir(parents=True, exist_ok=True)

VLLM_LOG = OUT_WORK / "vllm_qwen35_35b_a3b.log"



env = dict(os.environ)

env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

env["VLLM_USE_V1"] = "1"



ACTIVE_HF_MODEL = None

ACTIVE_MAX_LEN = None



for hf_model, max_len, extra_args in candidates:

    if OVERRIDE_MAX_LEN:

        max_len = OVERRIDE_MAX_LEN

    cmd = [

        "vllm", "serve", hf_model,

        "--served-model-name", "Qwen3.5-35B-A3B",

        "--host", "127.0.0.1",

        "--port", "8001",

        "--max-model-len", str(max_len),

        "--gpu-memory-utilization", "0.90",

        "--enable-prefix-caching",

        "--enable-auto-tool-choice",

        "--tool-call-parser", "qwen3_coder",

        "--reasoning-parser", "qwen3",

        "--language-model-only",

        "--trust-remote-code",

        *extra_args,

    ]

    print("Launching vLLM:", " ".join(cmd))

    with VLLM_LOG.open("wb") as lf:

        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)



    # Wait up to 15 min (first run downloads weights from HuggingFace)

    ready = False

    t0 = time.time()

    while time.time() - t0 < 900:

        if proc.poll() is not None:

            print(f"vLLM exited early with rc={proc.returncode} for {hf_model}! Tail of log:")

            print(VLLM_LOG.read_text(encoding="utf-8", errors="ignore")[-2500:])

            break

        try:

            with urllib.request.urlopen("http://127.0.0.1:8001/v1/models", timeout=3) as r:

                if r.status == 200:

                    ready = True

                    print(f"vLLM READY in {time.time()-t0:.1f}s! Models:", r.read().decode("utf-8"))

                    break

        except Exception:

            pass

        if int(time.time() - t0) % 30 == 0:

            lines = VLLM_LOG.read_text(encoding="utf-8", errors="ignore").splitlines()

            print(f"[{int(time.time()-t0)}s] waiting... last: {(lines[-1] if lines else '')[:120]}")

        time.sleep(5)



    if ready:

        ACTIVE_HF_MODEL = hf_model

        ACTIVE_MAX_LEN = max_len

        break



assert ACTIVE_HF_MODEL is not None, "Failed to start vLLM server. Inspect /content/qwen35_finish/vllm_qwen35_35b_a3b.log."



# Smoke-test reasoning + tool calling

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="EMPTY")

resp = client.chat.completions.create(

    model="Qwen3.5-35B-A3B",

    messages=[{"role": "user", "content": "Say OK in 3 words."}],

    max_tokens=64,

)

print("Smoke test reply:", resp.choices[0].message.content)

(OUT_WORK / "vllm_serving_meta.json").write_text(json.dumps({

    "gpu_name": gpu_name,

    "vram_gb": round(mem_gb, 1),

    "compute_cap": cc,

    "hf_model": ACTIVE_HF_MODEL,

    "served_model_name": "Qwen3.5-35B-A3B",

    "max_model_len": ACTIVE_MAX_LEN,

    "tool_call_parser": "qwen3_coder",

    "reasoning_parser": "qwen3",

    "language_model_only": True,

    "enable_prefix_caching": True,

}, indent=2), encoding="utf-8")

"""

    ),

    code_cell(

        """# === Cell 4: 补跑 SurveyForge (Qwen3.5-35B-A3B) 缺失的 2 题 (#06 & #07) 并实时回传 Drive ===

import os, shutil, subprocess, sys, time

from pathlib import Path



OUT_WORK = Path("/content/qwen35_finish")

SF_OUT = OUT_WORK / "baselines_qwen35_35b_a3b_20261220"

DRIVE_OUT = Path("/content/drive/MyDrive/SEER_Colab_20261224/qwen35_main_table_finish_20261225")

DRIVE_OUT.mkdir(parents=True, exist_ok=True)



env = dict(os.environ)

env["NO_PROXY"] = "127.0.0.1,localhost"

env["no_proxy"] = "127.0.0.1,localhost"

env["PYTHONUNBUFFERED"] = "1"



# Up to 3 idempotent passes so transient SurveyForge outline IndexError retries cleanly

for pass_idx in range(1, 4):

    sf_dir = SF_OUT / "surveyforge_Qwen3_5-35B-A3B"

    done_06 = any(sf_dir.glob("06_*.md")) and (sf_dir / "meta" / "06_technology_delivered_interventions_for_youth_depression_.json").is_file()

    done_07 = any(sf_dir.glob("07_*.md")) and (sf_dir / "meta" / "07_multimodal_machine_learning_taxonomy.json").is_file()

    if done_06 and done_07:

        print("Both SurveyForge #06 and #07 are COMPLETE!")

        break

    print(f"=== SurveyForge Qwen3.5-35B-A3B Pass {pass_idx}/3 (topics 6,7) ===")

    cmd = [

        sys.executable, "-u",

        "${SEER_REPO_ROOT}/experiments/review_audit_20261214/run_glm53_baselines_15topics.py",

        "--baselines", "surveyforge",

        "--model", "Qwen3.5-35B-A3B",

        "--topic-ids", "6,7",

        "--gen-api-url", "http://127.0.0.1:8001/v1",

        "--gen-api-key", "EMPTY",

        "--concurrency", "1",

        "--output-root", str(SF_OUT),

        "--skip-eval",

    ]

    t0 = time.time()

    r = subprocess.run(cmd, env=env, check=False)

    print(f"Pass {pass_idx} exited rc={r.returncode} in {time.time()-t0:.1f}s")



# Sync SurveyForge outputs to Google Drive immediately

dst_sf = DRIVE_OUT / "baselines_qwen35_35b_a3b_20261220" / "surveyforge_Qwen3_5-35B-A3B"

if (SF_OUT / "surveyforge_Qwen3_5-35B-A3B").is_dir():

    shutil.copytree(SF_OUT / "surveyforge_Qwen3_5-35B-A3B", dst_sf, dirs_exist_ok=True)

    print("Synced SurveyForge #06/#07 to Drive:", dst_sf)

    for p in sorted(dst_sf.rglob("*")):

        if p.is_file():

            print(f"  {p.relative_to(dst_sf)} ({p.stat().st_size:,} B)")

"""

    ),

    code_cell(

        """# === Cell 5: 补跑 SEER (Qwen3.5-35B-A3B) 缺失的 1 题 (#08) 并实时回传 Drive ===

import os, shutil, subprocess, sys, time

from pathlib import Path



OUT_WORK = Path("/content/qwen35_finish")

SEER_OUT = OUT_WORK / "main_table_qwen35_35b_a3b_20261220"

DRIVE_OUT = Path("/content/drive/MyDrive/SEER_Colab_20261224/qwen35_main_table_finish_20261225")

DRIVE_OUT.mkdir(parents=True, exist_ok=True)



env = dict(os.environ)

env["NO_PROXY"] = "127.0.0.1,localhost"

env["no_proxy"] = "127.0.0.1,localhost"

env["PYTHONUNBUFFERED"] = "1"



# Use Jina Embeddings v3 (auto-probe global api.jina.ai vs China mirror api.jinaai.cn)

import requests

for raw_ln in (Path(__file__).resolve().parents[3] / '.env').read_text(encoding="utf-8", errors="ignore").splitlines():

    if raw_ln.strip().startswith("JINA_API_KEY="):

        jk = raw_ln.split("=", 1)[1].strip().strip('"').strip("'")

        if jk:

            best_url = "https://api.jina.ai/v1"

            for cand in ("https://api.jina.ai/v1", "https://api.jinaai.cn/v1"):

                try:

                    rr = requests.post(

                        f"{cand}/embeddings",

                        headers={"Authorization": f"Bearer {jk}", "Content-Type": "application/json"},

                        json={"model": "jina-embeddings-v3", "input": ["ping"]},

                        timeout=10,

                    )

                    if rr.status_code == 200:

                        best_url = cand

                        print("Jina Embeddings v3 reachable via:", best_url)

                        break

                except Exception as exc:

                    print(f"Jina probe {cand} failed: {exc}")

            env["SURVEY_EMBEDDING_API_KEY"] = jk

            env["SURVEY_EMBEDDING_BASE_URL"] = best_url

            env["SURVEY_EMBEDDING_MODEL"] = "jina-embeddings-v3"

            env["SURVEY_EMBEDDING_DIMENSION"] = "1024"

            env["SURVEY_EMBEDDING_BATCH"] = "32"

            env["SURVEY_EMBEDDING_CONCURRENCY"] = "4"

            env["SURVEY_EMBEDDING_CACHE_DIR"] = "/content/qwen35_finish/emb_cache"

        break



cmd = [

    sys.executable, "-u",

    "${SEER_REPO_ROOT}/experiments/review_audit_20261214/run_main_table_refresh.py",

    "--models", "Qwen3.5-35B-A3B",

    "--topic-ids", "8",

    "--gen-api-url", "http://127.0.0.1:8001/v1",

    "--gen-api-key", "EMPTY",

    "--stage", "pipeline",

    "--concurrency", "1",

    "--seed-papers-root", str(SEER_DIR / "outputs" / "seed_papers"),

    "--offline-db-only",

    "--env-file", "${SEER_REPO_ROOT}/.env",

    "--egress-proxy", "",

    "--output-root", str(SEER_OUT),

]

print("Launching SEER Qwen3.5-35B-A3B Topic #08 ...")

t0 = time.time()

r = subprocess.run(cmd, env=env, check=False)

print(f"SEER Topic #08 finished rc={r.returncode} in {time.time()-t0:.1f}s")



# Compute cost_ledger.json for Topic #08

t8_dir = SEER_OUT / "Qwen3_5-35B-A3B_seer_refactored" / "08_deep_learning_applications_in_computer_vision"

if t8_dir.is_dir():

    subprocess.run([

        sys.executable, "-m", "seer.eval.cost_ledger",

        "--run-dir", str(t8_dir),

        "--log", str(t8_dir / "runner.log"),

        "--out", str(t8_dir / "cost_ledger.json"),

    ], cwd="${SEER_REPO_ROOT}", env=env, check=False)



# Sync SEER #08 + vLLM serving logs to Google Drive

dst_seer = DRIVE_OUT / "main_table_qwen35_35b_a3b_20261220"

if SEER_OUT.is_dir():

    shutil.copytree(SEER_OUT, dst_seer, dirs_exist_ok=True)

for f in ("vllm_qwen35_35b_a3b.log", "vllm_serving_meta.json"):

    fp = OUT_WORK / f

    if fp.is_file():

        shutil.copy2(fp, DRIVE_OUT / f)

print("Synced SEER #08 + vLLM metadata to Drive:", DRIVE_OUT)

"""

    ),

    code_cell(

        """# === Cell 6: 零密钥全量打包、SHA256 校验与完成清单写入 Drive ===

import hashlib, json, tarfile, time

from pathlib import Path



DRIVE_OUT = Path("/content/drive/MyDrive/SEER_Colab_20261224/qwen35_main_table_finish_20261225")

OUT_WORK = Path("/content/qwen35_finish")



FORBIDDEN = {".env", ".eval_judge.env"}

ts = time.strftime("%Y%m%d_%H%M%S")

tar_path = DRIVE_OUT / f"qwen35_35b_a3b_missing3_full_{ts}.tar.gz"



with tarfile.open(tar_path, "w:gz") as tf:

    for p in sorted(OUT_WORK.rglob("*")):

        if not p.is_file():

            continue

        if "emb_cache" in p.parts:

            continue

        if p.name in FORBIDDEN or (p.name.startswith(".env.") and p.name != ".env.example"):

            continue

        tf.add(p, arcname=f"qwen35_finish/{p.relative_to(OUT_WORK).as_posix()}")



# Verify zero leaks + SHA256

leaks = []

n_members = 0

with tarfile.open(tar_path, "r:gz") as tf:

    for m in tf.getmembers():

        n_members += 1

        bn = Path(m.name).name

        if bn in FORBIDDEN or (bn.startswith(".env.") and bn != ".env.example"):

            leaks.append(m.name)

assert not leaks, f"SECRET LEAK DETECTED: {leaks}"



h = hashlib.sha256()

with tar_path.open("rb") as f:

    for chunk in iter(lambda: f.read(1 << 20), b""):

        h.update(chunk)

sha = h.hexdigest()



# Summarize outputs

sf_dir = DRIVE_OUT / "baselines_qwen35_35b_a3b_20261220" / "surveyforge_Qwen3_5-35B-A3B"

t8_dir = DRIVE_OUT / "main_table_qwen35_35b_a3b_20261220" / "Qwen3_5-35B-A3B_seer_refactored" / "08_deep_learning_applications_in_computer_vision"

sf_mds = sorted(p.name for p in sf_dir.glob("*.md")) if sf_dir.is_dir() else []

t8_mds = sorted(p.name for p in t8_dir.glob("survey-*.md") if p.name != "survey-partial.md") if t8_dir.is_dir() else []



manifest = {

    "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),

    "archive": tar_path.name,

    "archive_mb": round(tar_path.stat().st_size / 1e6, 2),

    "members": n_members,

    "leaks": len(leaks),

    "sha256": sha,

    "surveyforge_completed_mds": sf_mds,

    "seer_topic08_completed_mds": t8_mds,

    "vllm_meta": json.loads((DRIVE_OUT / "vllm_serving_meta.json").read_text()) if (DRIVE_OUT / "vllm_serving_meta.json").is_file() else {},

}

(DRIVE_OUT / "DONE_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

(DRIVE_OUT / "SHA256SUMS.txt").write_text(f"{sha}  {tar_path.name}\\n", encoding="utf-8")

print(json.dumps(manifest, ensure_ascii=False, indent=2))

"""

    ),

]



nb = {

    "nbformat": 4,

    "nbformat_minor": 0,

    "metadata": {

        "colab": {

            "provenance": [],

            "gpuType": "G4",

            "machine_shape": "hm",

        },

        "kernelspec": {"name": "python3", "display_name": "Python 3"},

        "language_info": {"name": "python"},

        "accelerator": "GPU",

    },

    "cells": CELLS,

}



NB_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"Wrote Colab notebook: {NB_PATH} ({NB_PATH.stat().st_size} bytes)")

