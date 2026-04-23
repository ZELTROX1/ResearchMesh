# Literature Review Generator

A modular NLP pipeline that transforms a corpus of research paper abstracts into a structured, citation-aware literature review.

## Highlights

- End-to-end pipeline: preprocessing → analysis → synthesis → rendering
- Hybrid analysis stack:
  - Statistical analysis (TF-IDF, similarity, clustering)
  - Semantic analysis (embeddings, FAISS/local fallback)
  - Topic modeling (LDA + BERTopic-oriented flow)
  - Methodology extraction and conflict detection
  - Research gap detection
- Multi-output rendering: Markdown and JSON
- FastAPI endpoints for submission, validation, status tracking, and retrieval
- Structured error model with machine-readable error codes

## Project structure

- src/literature_review_generator/preprocessing: spaCy preprocessing
- src/literature_review_generator/analysis: statistical, semantic, topic, methodology, gap modules
- src/literature_review_generator/synthesis: Groq-backed and template synthesis engines
- src/literature_review_generator/citation: citation indexing and formatting
- src/literature_review_generator/output: markdown/json renderer
- src/literature_review_generator/evaluation: quality metrics and validation
- src/literature_review_generator/api: FastAPI app
- src/literature_review_generator/core: config, models, interfaces, pipeline, errors, cache

## Quick start

```bash
cd /home/zeltrox/Documents/project/nlp_project
source .venv/bin/activate
pip install -e .
python -m pytest -q tests/test_simple.py tests/test_basic_functionality.py
```

Run API:

```bash
uvicorn literature_review_generator.api.main:app --host 0.0.0.0 --port 8000 --reload
```

Open API docs:

- http://127.0.0.1:8000/docs

## Architecture documentation

See:

- architechture/architechture.md

This contains system-level component flow and sequence diagrams.
