# Hearth Fibre — RAG Help Centre Answer Bot

A lightweight, evidence-grounded Hybrid RAG customer support bot for **Hearth Fibre** (a home broadband provider in India). Prioritizes accuracy, faithfulness, citation traceability, freshness awareness, and safe abstention over answer coverage.

## Features Implemented

- **Ingestion & Metadata Preservation (`src/ingestion.py`)**: Loads Markdown help-centre articles (`A01`–`A40`) and `questions.csv` (`Q01`–`Q60`), preserving `article_id`, `title`, `url`, `publication_date`, `updated_date`, `effective_date`, `version`, `supersedes`, and `superseded_by`.
- **Preprocessing & Outdated Policy Detection (`src/preprocessing.py`)**: Cleans formatting while retaining numbers, pricing, dates, and policy conditions; flags superseded/deprecated articles; splits articles into overlapping ~400-token chunks (50-token overlap).
- **Hybrid RAG Retrieval (`src/retrieval.py`)**: Combines `all-MiniLM-L6-v2` cosine similarity (top 10) and `scikit-learn` TF-IDF keyword search (top 10) via Reciprocal Rank Fusion (`k=60`), returning top 5–8 deduplicated chunks. Caches embeddings to `cache/embeddings.npy` with automatic content-hash invalidation.
- **Grounded Generation & Guardrails (`src/generator.py`, `src/guardrails.py`, `src/prompts.py`)**:
  - Supports **Google Gemini** and **OpenAI** REST APIs via environment variables (`LLM_PROVIDER`), with timeouts, limited retries, and token/cost tracking.
  - Validates structured JSON responses with **Pydantic** (`BotResponse`).
  - Blocks prompt-injection overrides, prevents unauthorized promises (refunds, fee waivers, guaranteed Wi-Fi speeds, free upgrades, engineer arrival times), validates citations against retrieved articles, detects outdated-policy misuse, and allows at most 1 regeneration before safe abstention.
- **Evaluation & Reporting (`src/evaluation.py`, `main.py`)**: Combines rule-based audits and optional LLM-as-a-Judge evaluation, exports `answers.csv` (`id,answer,article_ids`), `outputs/answers.json`, `outputs/answers.csv`, `outputs/evaluation_report.json`, and `outputs/summary.json`, and prints a terminal summary.
- **Optional Streamlit UI (`app.py`)**: Interactive Q&A, expandable citations, retrieved evidence inspection, KB preview, and evaluation dashboard.

## Setup

1. **Install dependencies** (Python 3.11+ recommended; also tested with Python 3.9+):
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` and set either `GEMINI_API_KEY` (with `LLM_PROVIDER=gemini`) or `OPENAI_API_KEY` (with `LLM_PROVIDER=openai`).

3. **Provide the dataset**:
   - Place the 40 Markdown help centre articles (`A01`–`A40`) inside `data/articles/` (or `articles/` at the project root).
   - Customer questions are already placed at `data/questions.csv` (`Q01`–`Q60`).

## Running

### Batch Pipeline (All 60 Questions)
```bash
python main.py
```
Outputs generated:
- `answers.csv` (`id,answer,article_ids`)
- `outputs/answers.json`
- `outputs/answers.csv`
- `outputs/evaluation_report.json`
- `outputs/summary.json`

### Optional Streamlit Interface
```bash
streamlit run app.py
```

### Automated Tests
```bash
pytest -v
```
