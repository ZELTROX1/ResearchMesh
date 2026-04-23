# Literature Review Generator

An NLP system for turning a corpus of research paper abstracts into a structured, citation-aware literature review.

## What it does

- Preprocesses abstracts with spaCy-style linguistic analysis.
- Computes TF-IDF keywords, cosine similarity, and document clusters.
- Builds semantic embeddings and semantic clusters.
- Discovers themes with LDA and BERTopic-style topic modeling.
- Extracts methodologies and detects cross-paper methodological conflicts.
- Detects explicit and inferred research gaps.
- Generates a review through either Groq or a built-in template fallback.
- Renders Markdown and JSON output.
- Exposes a FastAPI interface with async jobs, validation, and structured errors.

## Current behavior

- Input size: `3` to `100` papers for full review generation.
- Abstracts with fewer than `50` words are accepted but logged with warnings.
- If no Groq API key is configured, the default pipeline falls back to a local template synthesis engine.
- Heavy model components degrade to local deterministic fallbacks when needed so the project remains runnable in constrained environments.

## Installation

```bash
pip install -e .
python3 -m spacy download en_core_web_sm
```

Optional environment variables:

```bash
export LRG_GROQ_API_KEY="your-groq-api-key"
export LRG_LOG_LEVEL="INFO"
```

## Python usage

```python
from literature_review_generator import LiteratureReviewPipeline, ResearchPaper

papers = [
    ResearchPaper(
        id="paper1",
        title="Deep Learning for Natural Language Processing",
        authors=["Smith, J.", "Johnson, A."],
        year=2023,
        abstract=(
            "This study evaluates transformer-based methods for natural language "
            "processing tasks across multiple benchmark datasets and compares them "
            "with earlier neural approaches using a consistent evaluation protocol."
        ),
    ),
    ResearchPaper(
        id="paper2",
        title="Machine Learning Methods for Text Classification",
        authors=["Brown, K."],
        year=2022,
        abstract=(
            "We compare supervised machine learning pipelines for text classification, "
            "analyze dataset effects, and report methodological tradeoffs across "
            "feature engineering and end-to-end neural modeling."
        ),
    ),
    ResearchPaper(
        id="paper3",
        title="Survey of Semantic Representation Learning",
        authors=["Davis, L."],
        year=2021,
        abstract=(
            "This survey reviews semantic representation learning, emphasizing topic "
            "structure, contextual embeddings, evaluation settings, and open gaps in "
            "cross-domain generalization for NLP systems."
        ),
    ),
]

pipeline = LiteratureReviewPipeline.create_default()
result = pipeline.process_corpus(papers, output_format="markdown")

print(result["rendered_output"])
```

## API usage

Start the server:

```bash
uvicorn literature_review_generator.api.main:app --host 0.0.0.0 --port 8000
```

Submit a corpus:

```bash
curl -X POST "http://localhost:8000/api/v1/literature-review" \
  -H "Content-Type: application/json" \
  -d '{
    "papers": [
      {
        "title": "Paper A",
        "authors": ["Author One"],
        "year": 2023,
        "abstract": "This paper evaluates transformer-based classification workflows across multiple datasets and reports methodological tradeoffs for reproducible benchmarking."
      },
      {
        "title": "Paper B",
        "authors": ["Author Two"],
        "year": 2022,
        "abstract": "We study semantic similarity methods, compare embedding strategies, and identify limitations in evaluation coverage across task domains."
      },
      {
        "title": "Paper C",
        "authors": ["Author Three"],
        "year": 2021,
        "abstract": "This survey synthesizes topic modeling research, outlines underexplored themes, and discusses open empirical gaps in robust theme discovery."
      }
    ],
    "output_format": "json"
  }'
```

Available endpoints:

- `POST /api/v1/literature-review`
- `GET /api/v1/literature-review/{job_id}`
- `GET /api/v1/literature-review/{job_id}/status`
- `POST /api/v1/validate-corpus`

## Structured errors

API failures use a consistent error shape:

```json
{
  "error_code": "CORPUS_VALIDATION_FAILED",
  "category": "input",
  "message": "Corpus validation failed",
  "stage": "validation",
  "details": {
    "errors": ["Corpus must contain at least 3 papers for literature review generation"]
  },
  "retryable": false,
  "timestamp": "2026-04-22T00:00:00"
}
```

## Testing

Focused validated suite:

```bash
pytest -q tests/test_simple.py tests/test_basic_functionality.py tests/test_methodology_gap_quality.py tests/test_api.py
```

## Remaining work

- Performance optimization and real cache management.
- Richer observability and metrics.
- Broader property-based and end-to-end integration tests.
