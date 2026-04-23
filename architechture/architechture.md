# Literature Review Generator Architecture

This document describes the system architecture and end-to-end data flow.

## 1) High-level component architecture

```mermaid
flowchart TD
    A[Client / Caller] --> B[FastAPI Layer\napi/main.py]
    B --> C[Request Validation\ncore/validation.py]
    B --> D[LiteratureReviewPipeline\ncore/pipeline.py]

    D --> E[Preprocessing\npreprocessing/spacy_preprocessor.py]
    E --> F[Statistical Analysis\nanalysis/statistical_analyzer.py]
    E --> G[Semantic Analysis\nanalysis/semantic_analyzer.py]
    E --> H[Topic Modeling\nanalysis/topic_modeler.py]
    E --> I[Methodology Extraction\nanalysis/methodology_extractor.py]

    H --> J[Gap Detection\nanalysis/gap_detector.py]
    I --> J

    F --> K[Synthesis Engine\nsynthesis/groq_synthesis_engine.py\n or template_synthesis_engine.py]
    G --> K
    H --> K
    I --> K
    J --> K

    K --> L[Citation Handler\ncitation/citation_handler.py]
    L --> M[Output Renderer\noutput/output_renderer.py]
    M --> N[Quality Evaluator\nevaluation/quality_evaluator.py]

    N --> O[Response Payload\n(JSON / Markdown)]
    O --> A

    P[Config + Logging + Cache\ncore/config.py + core/cache.py] -.-> D
    P -.-> E
    P -.-> G
    P -.-> B
```

## 2) Pipeline execution sequence

```mermaid
sequenceDiagram
    autonumber
    participant U as User
    participant API as FastAPI
    participant PL as Pipeline
    participant PP as Preprocessor
    participant SA as Statistical Analyzer
    participant SE as Semantic Analyzer
    participant TM as Topic Modeler
    participant ME as Methodology Extractor
    participant GD as Gap Detector
    participant SY as Synthesis Engine
    participant CI as Citation Handler
    participant OR as Output Renderer
    participant QE as Quality Evaluator

    U->>API: POST /api/v1/literature-review
    API->>API: Validate request and corpus constraints
    API->>PL: process_corpus(papers, output_format)

    PL->>PP: process_corpus()
    PP-->>PL: processed_documents

    PL->>SA: analyze(processed_documents)
    SA-->>PL: statistical_results

    PL->>SE: analyze(processed_documents)
    SE-->>PL: semantic_results

    PL->>TM: analyze(processed_documents, embeddings)
    TM-->>PL: topic_results

    PL->>ME: analyze(processed_documents)
    ME-->>PL: methodology_results

    PL->>GD: analyze(processed_documents, topic_results, methodology_results)
    GD-->>PL: gap_results

    PL->>SY: generate_review(analysis_results, papers)
    SY-->>PL: literature_review

    PL->>CI: create_citation_index(papers)
    CI-->>PL: bibliography mapping

    PL->>OR: render_markdown()/render_json()
    OR-->>PL: rendered_output

    PL->>QE: evaluate(review, papers) [optional]
    QE-->>PL: quality_metrics

    PL-->>API: result payload
    API-->>U: response (200/202)
```

## 3) Runtime behavior notes

- Input corpus constraints are enforced before processing.
- Asynchronous job mode is used for larger corpora.
- Semantic analysis supports transformer embeddings with deterministic local fallback.
- Synthesis uses Groq when configured; otherwise template fallback is used.
- Rendering supports Markdown and JSON output.

## 4) Cross-cutting concerns

- Configuration: central configuration model from YAML + environment overrides.
- Error handling: structured errors with categories, stages, and error codes.
- Caching: in-memory cache and optional Redis-backed cache manager.
- Logging: request-stage and pipeline-stage logging for diagnostics.
