# SEER (Anonymous Open-Source Code & Configuration Release)

**Automated Survey Generation via Recursive Backtracking Multi-Deep-Research-Agent Systems**

This directory (`examples/seer/`) contains the complete, double-blind anonymized inference, retrieval, drafting, LaTeX export, and evaluation codebase for **SEER**, together with pinned environment specifications (`requirements.txt`, `requirements-lock.txt`) and unit tests (`tests/`). Third-party external benchmark suites are omitted from this lightweight release.

## 1. Directory Layout

- `seer/`: Core multi-agent package
  - `agents/`: Budgeted recursive outline planner (`outline_react.py`), parent subtree adjudicator (`Judge_v`), and leaf section writer (`draft_leaf.py`)
  - `pipeline/`: End-to-end CLI (`cli.py`), parallel drafting (`drafting.py`), claim-level citation NLI verification & repair (`citations.py`, `citation_repair.py`), postprocessing (`postprocess.py`), and deterministic chunkwise LaTeX export (`latex.py`)
  - `prompts/`: System and stage prompt templates
  - `retrieval/` & `tools/`: Shared `PaperDB`, dense+BM25 hybrid retriever, academic/web search, browsing, and multimodal chart synthesis tools
  - `utils/`: OpenAI-compatible client, KV-cache-friendly message formatting, and shared Jina Reader cache
- `experiments/`: Evaluation, aggregation, vector-figure plotting, and benchmark runner scripts
- `external/survey_eval/`: DeepSurvey Bench hierarchical rubric (`deepsurvey_rubric_eval.py`) and claim-level NLI citation evaluator (`deepsurvey_citation_eval.py`)
- `external/deep_research_bench/`: Official DeepResearch Bench `Gemini-2.5-Pro` RACE (`thinkingBudget=2560`) and `Gemini-2.5-Flash` FACT (`thinkingBudget=0`) evaluation suite, including `reference.jsonl` and deterministic local citation stripper (`DEEPRESEARCH_CLEAN_MODE=local`)
- `external/baselines/`: Open-source baseline implementations (`AutoSurvey`, `SurveyForge`, `SurveyX`, `LiRA`)
- `tests/`: Unit test suite (`pytest tests/`)

## 2. Environment Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
# Optional exact lockfile reproduction:
pip install -r requirements-lock.txt
```

Copy `.env.example` to `.env` (kept outside version control) and configure `SEARCH_API_KEY`, `SEARCH_BASE_URL`, `SEARCH_MODEL`, `WRITER_API_KEY`, `WRITER_BASE_URL`, `WRITER_MODEL`, `JINA_API_KEY`, and optional evaluation judge variables.

## 3. Running SEER

```bash
# Phase 1+2: Recursive outline construction & bottom-up Judge_v revision
python -m seer --stage outline --topic "Hallucination in LLMs" --min-depth 1 --max-depth 3

# Full end-to-end pipeline (outline -> parallel drafting -> citation NLI -> deterministic LaTeX)
python -m seer --stage pipeline --topic "Hallucination in LLMs" --min-depth 1 --max-depth 3

# Offline controlled-corpus mode (DeepSurvey Bench protocol over a frozen papers.jsonl seed pool)
SURVEY_OFFLINE_PAPER_DB_ONLY=1 SURVEY_AUTO_DRAFT_EXTERNAL_EVIDENCE_ENABLED=0 \
  python -m seer --stage pipeline --topic "3D Gaussian Splatting" --min-depth 1 --max-depth 3 --no-latex

# Paired task-oriented context ablation (--task-context on vs. off)
python -m seer --stage draft --outline-result RUN_DIR --task-context off
```
