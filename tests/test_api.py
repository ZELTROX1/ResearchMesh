"""
API tests for the FastAPI application.
"""

import asyncio
import json
from datetime import datetime

from fastapi import BackgroundTasks
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.requests import Request

from literature_review_generator.api import main as api_main
from literature_review_generator.core.errors import LiteratureReviewError
from literature_review_generator.core.models import CorpusRequest, LiteratureReview, ReviewMetadata
from literature_review_generator.output.output_renderer import OutputRenderer


class StubPipeline:
    def __init__(self):
        self.output_renderer = OutputRenderer()

    def process_corpus(self, papers, output_format="markdown", status_callback=None):
        if status_callback is not None:
            status_callback(
                api_main.ProcessingStatus(
                    job_id="",
                    status="processing",
                    progress=0.5,
                    current_stage="synthesis",
                )
            )

        review = LiteratureReview(
            introduction="Intro",
            thematic_sections=[],
            methodology_comparison="Methods",
            research_gaps="Gaps",
            conclusion="Conclusion",
            bibliography=[],
            metadata=ReviewMetadata(
                generation_time=datetime.now(),
                corpus_size=len(papers),
                processing_time=0.2,
                model_versions={"synthesis_engine": "stub"},
            ),
        )
        rendered_output = (
            self.output_renderer.render_json(review)
            if output_format == "json"
            else self.output_renderer.render_markdown(review)
        )
        return {
            "literature_review": review,
            "rendered_output": rendered_output,
            "quality_metrics": None,
            "processing_time": 0.2,
        }


def _paper_payload(index: int) -> dict:
    return {
        "title": f"Paper {index}",
        "authors": [f"Author {index}"],
        "year": 2023,
        "abstract": "Short abstract for testing the API layer without invoking external services.",
    }


def test_submit_literature_review_sync(monkeypatch):
    monkeypatch.setattr(api_main, "get_pipeline", lambda: StubPipeline())
    request_model = CorpusRequest(
        papers=[_paper_payload(1), _paper_payload(2), _paper_payload(3)],
        output_format="json",
    )

    response = asyncio.run(
        api_main.submit_literature_review(request_model, BackgroundTasks())
    )

    assert response.status == "completed"
    assert response.review["content"]["introduction"] == "Intro"


def test_submit_literature_review_async(monkeypatch):
    monkeypatch.setattr(api_main, "get_pipeline", lambda: StubPipeline())
    api_main._JOB_STORE.clear()

    request_model = CorpusRequest(
        papers=[_paper_payload(index) for index in range(1, 22)],
        output_format="markdown",
    )

    queued_response = asyncio.run(
        api_main.submit_literature_review(request_model, BackgroundTasks())
    )

    assert isinstance(queued_response, JSONResponse)
    queued_payload = json.loads(queued_response.body)
    assert queued_payload["status"] == "queued"

    api_main._process_async_job(queued_payload["job_id"], request_model)

    status_response = asyncio.run(api_main.get_processing_status(queued_payload["job_id"]))
    assert status_response.status == "completed"

    review_response = asyncio.run(api_main.get_literature_review(queued_payload["job_id"]))
    assert review_response.status == "completed"


def test_validate_corpus_endpoint():
    request_model = CorpusRequest(
        papers=[_paper_payload(1), _paper_payload(2), _paper_payload(3)],
    )

    response = asyncio.run(api_main.validate_corpus(request_model))

    assert response["is_valid"] is True
    assert response["paper_count"] == 3


def test_submit_literature_review_rejects_small_corpus(monkeypatch):
    monkeypatch.setattr(api_main, "get_pipeline", lambda: StubPipeline())
    request_model = CorpusRequest(
        papers=[_paper_payload(1), _paper_payload(2)],
        output_format="json",
    )

    try:
        asyncio.run(api_main.submit_literature_review(request_model, BackgroundTasks()))
        assert False, "Expected LiteratureReviewError for small corpus"
    except LiteratureReviewError as exc:
        assert exc.error_code == "CORPUS_VALIDATION_FAILED"
        assert exc.http_status == 400


def test_literature_review_error_handler_returns_structured_payload():
    request = Request({"type": "http", "method": "GET", "path": "/api/v1/test", "headers": []})
    error = LiteratureReviewError(
        "Structured failure",
        error_code="STRUCTURED_FAILURE",
        category=api_main.ErrorCategory.PROCESSING,
        http_status=503,
        stage="pipeline",
        details={"foo": "bar"},
        retryable=True,
    )

    response = asyncio.run(api_main.literature_review_error_handler(request, error))
    payload = json.loads(response.body)

    assert response.status_code == 503
    assert payload["error_code"] == "STRUCTURED_FAILURE"
    assert payload["category"] == "processing"
    assert payload["details"]["foo"] == "bar"


def test_request_validation_error_handler_returns_structured_payload():
    request = Request({"type": "http", "method": "POST", "path": "/api/v1/test", "headers": []})
    exc = RequestValidationError(
        [
            {
                "type": "missing",
                "loc": ("body", "papers"),
                "msg": "Field required",
                "input": {},
            }
        ]
    )

    response = asyncio.run(api_main.request_validation_error_handler(request, exc))
    payload = json.loads(response.body)

    assert response.status_code == 400
    assert payload["error_code"] == "REQUEST_VALIDATION_FAILED"
    assert payload["details"]["validation_errors"][0]["field"] == "body.papers"
