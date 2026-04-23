"""
FastAPI application for the Literature Review Generator.
"""

from __future__ import annotations

import logging
import time
from collections import defaultdict, deque
from datetime import datetime
from functools import lru_cache
from threading import Lock
from typing import Any, Deque, Dict, List
from uuid import uuid4

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from ..core.config import get_config, setup_logging
from ..core.errors import LiteratureReviewError, ensure_structured_error
from ..core.models import (
    CorpusRequest,
    ErrorCategory,
    ErrorResponse,
    LiteratureReviewResponse,
    ProcessingStatus,
    ResearchPaper,
)
from ..core.pipeline import LiteratureReviewPipeline
from ..core.validation import CorpusValidator


setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Literature Review Generator API", version="0.1.0")

_JOB_STORE: Dict[str, Dict[str, Any]] = {}
_JOB_LOCK = Lock()
_RATE_LIMIT_WINDOWS: Dict[str, Deque[float]] = defaultdict(deque)
_RATE_LIMIT_LOCK = Lock()


@app.exception_handler(LiteratureReviewError)
async def literature_review_error_handler(
    request: Request,
    exc: LiteratureReviewError,
) -> JSONResponse:
    """Return structured error payloads for application errors."""
    logger.warning(
        "application error path=%s code=%s stage=%s message=%s",
        request.url.path,
        exc.error_code,
        exc.stage,
        exc.message,
    )
    return JSONResponse(
        status_code=exc.http_status,
        content=exc.to_response().model_dump(mode="json"),
    )


@app.exception_handler(RequestValidationError)
async def request_validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Normalize FastAPI request validation errors."""
    details = {
        "validation_errors": [
            {
                "field": ".".join(str(part) for part in error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]
    }
    payload = ErrorResponse(
        error_code="REQUEST_VALIDATION_FAILED",
        category=ErrorCategory.INPUT,
        message="Request validation failed",
        stage="request_validation",
        details=details,
        retryable=False,
    )
    logger.warning("request validation error path=%s details=%s", request.url.path, details)
    return JSONResponse(status_code=400, content=payload.model_dump(mode="json"))


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Normalize HTTP exceptions to the shared error shape."""
    payload = ErrorResponse(
        error_code=f"HTTP_{exc.status_code}",
        category=ErrorCategory.INPUT if exc.status_code < 500 else ErrorCategory.SYSTEM,
        message=str(exc.detail),
        stage="http",
        details={},
        retryable=exc.status_code >= 500,
    )
    logger.warning("http error path=%s status=%s detail=%s", request.url.path, exc.status_code, exc.detail)
    return JSONResponse(status_code=exc.status_code, content=payload.model_dump(mode="json"))


@lru_cache(maxsize=1)
def get_pipeline() -> LiteratureReviewPipeline:
    """Create and cache the default pipeline."""
    return LiteratureReviewPipeline.create_default()


def _client_id(request: Request) -> str:
    return request.client.host if request.client and request.client.host else "unknown"


async def enforce_rate_limit(request: Request) -> None:
    """Simple in-memory rate limiter."""
    client_id = _client_id(request)
    now = time.time()
    config = get_config()

    with _RATE_LIMIT_LOCK:
        window = _RATE_LIMIT_WINDOWS[client_id]
        while window and now - window[0] > 60:
            window.popleft()

        if len(window) >= config.api.rate_limit_per_minute:
            raise LiteratureReviewError(
                "Rate limit exceeded. Try again in a minute.",
                error_code="RATE_LIMIT_EXCEEDED",
                category=ErrorCategory.INPUT,
                http_status=429,
                stage="request_validation",
                details={"client_id": client_id, "limit_per_minute": config.api.rate_limit_per_minute},
            )

        window.append(now)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log requests with timing and client metadata."""
    started_at = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - started_at) * 1000
    logger.info(
        "request method=%s path=%s client=%s status=%s duration_ms=%.2f",
        request.method,
        request.url.path,
        _client_id(request),
        response.status_code,
        duration_ms,
    )
    return response


def _request_to_papers(request_model: CorpusRequest) -> List[ResearchPaper]:
    papers = []
    for index, paper in enumerate(request_model.papers, start=1):
        papers.append(
            ResearchPaper(
                id=f"paper_{index}",
                title=paper.title,
                authors=paper.authors,
                year=paper.year,
                abstract=paper.abstract,
                doi=paper.doi,
                journal=paper.journal,
            )
        )
    return papers


def _validate_submission_or_raise(papers: List[ResearchPaper]) -> None:
    """Run validation before submission and raise structured errors for invalid corpora."""
    validator = CorpusValidator()
    validation_result = validator.validate_corpus(papers)
    if validation_result.is_valid:
        return

    raise LiteratureReviewError(
        "Corpus validation failed",
        error_code="CORPUS_VALIDATION_FAILED",
        category=ErrorCategory.INPUT,
        http_status=400,
        stage="validation",
        details={
            "errors": validation_result.errors,
            "warnings": validation_result.warnings,
            "paper_count": validation_result.paper_count,
        },
    )


def _serialize_review_result(
    pipeline: LiteratureReviewPipeline,
    result: Dict[str, Any],
    output_format: str,
) -> Dict[str, Any]:
    literature_review = result["literature_review"]

    if output_format == "json":
        return result["rendered_output"]

    return {
        "format": output_format,
        "rendered_output": result["rendered_output"],
        "structured_review": pipeline.output_renderer.render_json(literature_review),
    }


def _store_status(job_id: str, payload: Dict[str, Any]) -> None:
    with _JOB_LOCK:
        _JOB_STORE[job_id] = payload


def _update_status(job_id: str, **updates: Any) -> None:
    with _JOB_LOCK:
        if job_id not in _JOB_STORE:
            _JOB_STORE[job_id] = {"job_id": job_id}
        _JOB_STORE[job_id].update(updates)


def _process_async_job(job_id: str, request_model: CorpusRequest) -> None:
    pipeline = get_pipeline()
    created_at = _JOB_STORE[job_id]["created_at"]

    def status_callback(status: ProcessingStatus) -> None:
        _update_status(
            job_id,
            status=status.status,
            progress=status.progress,
            current_stage=status.current_stage,
            error_message=status.error_message,
            error_code=status.error_code,
        )

    try:
        papers = _request_to_papers(request_model)
        _validate_submission_or_raise(papers)
        result = pipeline.process_corpus(
            papers,
            output_format=request_model.output_format,
            status_callback=status_callback,
        )
        _update_status(
            job_id,
            status="completed",
            progress=1.0,
            current_stage="completed",
            review=_serialize_review_result(pipeline, result, request_model.output_format),
            processing_time=result["processing_time"],
            quality_metrics=result["quality_metrics"],
            completed_at=datetime.now(),
            created_at=created_at,
            error_code=None,
        )
    except Exception as exc:
        structured_error = ensure_structured_error(
            exc,
            error_code="ASYNC_JOB_FAILED",
            category=ErrorCategory.SYSTEM,
            http_status=500,
            stage="async_processing",
        )
        logger.error("Async literature review job %s failed: %s", job_id, structured_error.message, exc_info=True)
        _update_status(
            job_id,
            status="failed",
            progress=0.0,
            error_message=structured_error.message,
            error_code=structured_error.error_code,
            completed_at=datetime.now(),
        )


@app.post(
    "/api/v1/literature-review",
    response_model=LiteratureReviewResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def submit_literature_review(
    request_model: CorpusRequest,
    background_tasks: BackgroundTasks,
) -> LiteratureReviewResponse:
    """Submit a corpus for synchronous or asynchronous processing."""
    pipeline = get_pipeline()
    created_at = datetime.now()

    papers = _request_to_papers(request_model)
    _validate_submission_or_raise(papers)

    if len(papers) > get_config().api.async_threshold:
        job_id = str(uuid4())
        _store_status(
            job_id,
            {
                "job_id": job_id,
                "status": "queued",
                "progress": 0.0,
                "current_stage": "queued",
                "created_at": created_at,
                "completed_at": None,
                "review": None,
                "processing_time": None,
                "quality_metrics": None,
                "error_message": None,
            },
        )
        background_tasks.add_task(_process_async_job, job_id, request_model)
        return JSONResponse(
            status_code=202,
            content=LiteratureReviewResponse(
                job_id=job_id,
                status="queued",
                review=None,
                processing_time=None,
                quality_metrics=None,
                created_at=created_at,
                completed_at=None,
            ).model_dump(mode="json"),
        )

    result = pipeline.process_corpus(papers, output_format=request_model.output_format)

    job_id = str(uuid4())
    completed_at = datetime.now()
    return LiteratureReviewResponse(
        job_id=job_id,
        status="completed",
        review=_serialize_review_result(pipeline, result, request_model.output_format),
        processing_time=result["processing_time"],
        quality_metrics=result["quality_metrics"],
        created_at=created_at,
        completed_at=completed_at,
    )


@app.get(
    "/api/v1/literature-review/{job_id}",
    response_model=LiteratureReviewResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_literature_review(job_id: str) -> LiteratureReviewResponse:
    """Retrieve a generated literature review by job id."""
    with _JOB_LOCK:
        job = _JOB_STORE.get(job_id)

    if job is None:
        raise LiteratureReviewError(
            "Job not found",
            error_code="JOB_NOT_FOUND",
            category=ErrorCategory.INPUT,
            http_status=404,
            stage="retrieval",
            details={"job_id": job_id},
        )

    if job["status"] != "completed":
        return JSONResponse(
            status_code=202,
            content=LiteratureReviewResponse(
                job_id=job_id,
                status=job["status"],
                review=None,
                processing_time=job.get("processing_time"),
                quality_metrics=job.get("quality_metrics"),
                created_at=job["created_at"],
                completed_at=job.get("completed_at"),
            ).model_dump(mode="json"),
        )

    return LiteratureReviewResponse(
        job_id=job_id,
        status=job["status"],
        review=job["review"],
        processing_time=job.get("processing_time"),
        quality_metrics=job.get("quality_metrics"),
        created_at=job["created_at"],
        completed_at=job.get("completed_at"),
    )


@app.get(
    "/api/v1/literature-review/{job_id}/status",
    response_model=ProcessingStatus,
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_processing_status(job_id: str) -> ProcessingStatus:
    """Check the status of an asynchronous processing job."""
    with _JOB_LOCK:
        job = _JOB_STORE.get(job_id)

    if job is None:
        raise LiteratureReviewError(
            "Job not found",
            error_code="JOB_NOT_FOUND",
            category=ErrorCategory.INPUT,
            http_status=404,
            stage="status",
            details={"job_id": job_id},
        )

    return ProcessingStatus(
        job_id=job_id,
        status=job["status"],
        progress=job.get("progress", 0.0),
        current_stage=job.get("current_stage"),
        error_message=job.get("error_message"),
        error_code=job.get("error_code"),
    )


@app.post(
    "/api/v1/validate-corpus",
    dependencies=[Depends(enforce_rate_limit)],
)
async def validate_corpus(request_model: CorpusRequest) -> Dict[str, Any]:
    """Validate a corpus without running the full pipeline."""
    papers = _request_to_papers(request_model)

    validator = CorpusValidator()
    validation_result = validator.validate_corpus(papers)
    estimates = validator.estimate_processing_requirements(papers)

    if not validation_result.is_valid:
        raise LiteratureReviewError(
            "Corpus validation failed",
            error_code="CORPUS_VALIDATION_FAILED",
            category=ErrorCategory.INPUT,
            http_status=400,
            stage="validation",
            details={
                "errors": validation_result.errors,
                "warnings": validation_result.warnings,
                "paper_count": validation_result.paper_count,
            },
        )

    return {
        **validation_result.model_dump(),
        "estimated_processing_requirements": estimates,
    }
