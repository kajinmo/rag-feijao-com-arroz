"""Unit tests for GeminiEntityJudge selective retry/fail-fast and structured logging."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import pytest

from wiki_er.adapters.gemini_judge import GeminiEntityJudge, is_retryable_gemini_error
from wiki_er.domain.models import RetrievedChunk, SubjectRecord
from wiki_er.logging_config import JsonLogFormatter


class _FakeApiError(Exception):
    """Minimal exception mimicking `google.genai.errors.APIError` with a `.code` attribute."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class _FakeModelsApi:
    """Stub for `client.models` returning a scripted sequence of responses/exceptions."""

    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.call_count = 0

    def generate_content(self, **kwargs: object) -> object:
        self.call_count += 1
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def _valid_response(title: str = "Silvio Santos") -> SimpleNamespace:
    payload = {
        "is_match": True,
        "matched_title": title,
        "confidence_score": 0.98,
        "reasoning": "Nome civil confirmado.",
    }
    return SimpleNamespace(text=json.dumps(payload))


def _sample_subject() -> SubjectRecord:
    return SubjectRecord(
        record_id="CUST-001",
        full_name="Senor Abravanel",
        cpf="111.111.111-11",
        context="Empresário fundador do SBT.",
    )


def _sample_chunks() -> list[RetrievedChunk]:
    return [RetrievedChunk("Silvio Santos", 0, "Senor Abravanel, Silvio Santos.", 0.91)]


def test_is_retryable_gemini_error_distinguishes_transient_and_permanent() -> None:
    assert is_retryable_gemini_error(_FakeApiError(429, "RESOURCE_EXHAUSTED")) is True
    assert is_retryable_gemini_error(_FakeApiError(503, "Service Unavailable")) is True
    assert is_retryable_gemini_error(TimeoutError("Read timed out")) is True
    assert is_retryable_gemini_error(RuntimeError("Empty response")) is True

    assert is_retryable_gemini_error(_FakeApiError(400, "Invalid argument")) is False
    assert is_retryable_gemini_error(_FakeApiError(401, "API key invalid")) is False
    assert is_retryable_gemini_error(_FakeApiError(403, "Permission denied")) is False
    assert is_retryable_gemini_error(ValueError("Bad schema")) is False


def test_gemini_judge_retries_transient_429_and_succeeds() -> None:
    models_api = _FakeModelsApi(
        outcomes=[
            _FakeApiError(429, "Rate limit exceeded"),
            _FakeApiError(503, "Backend temporarily unavailable"),
            _valid_response("Silvio Santos"),
        ]
    )
    fake_client = SimpleNamespace(models=models_api)

    judge = GeminiEntityJudge(
        api_key="test-key",
        max_retries=3,
        retry_min_wait_seconds=0.0,
        retry_max_wait_seconds=0.0,
        client=fake_client,  # type: ignore[arg-type]
    )
    verdict = judge.judge(_sample_subject(), _sample_chunks())

    assert models_api.call_count == 3
    assert verdict.is_match is True
    assert verdict.matched_title == "Silvio Santos"


def test_gemini_judge_fails_fast_on_permanent_401_without_retrying() -> None:
    models_api = _FakeModelsApi(
        outcomes=[
            _FakeApiError(401, "Invalid API key"),
            _valid_response("Silvio Santos"),
        ]
    )
    fake_client = SimpleNamespace(models=models_api)

    judge = GeminiEntityJudge(
        api_key="bad-key",
        max_retries=3,
        retry_min_wait_seconds=0.0,
        retry_max_wait_seconds=0.0,
        client=fake_client,  # type: ignore[arg-type]
    )

    with pytest.raises(_FakeApiError, match="Invalid API key"):
        judge.judge(_sample_subject(), _sample_chunks())

    # Fail-fast guarantee: only 1 API call was made, never retried.
    assert models_api.call_count == 1


def test_json_log_formatter_emits_valid_structured_json() -> None:
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="wiki_er.services.resolution_service",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Resolved %s",
        args=("CUST-001",),
        exc_info=None,
    )
    parsed = json.loads(formatter.format(record))

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "wiki_er.services.resolution_service"
    assert parsed["message"] == "Resolved CUST-001"
    assert "timestamp" in parsed
