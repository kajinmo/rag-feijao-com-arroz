"""Concrete Entity Resolution Judge adapter backed by Google Gemini Structured Output."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from wiki_er.domain.models import EntityVerdict, RetrievedChunk, SubjectRecord
from wiki_er.domain.prompts import build_judge_prompt

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_RETRYABLE_HTTP_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
logger = logging.getLogger(__name__)


def is_retryable_gemini_error(exc: BaseException) -> bool:
    """Return True only for transient API/network failures; fail fast on permanent errors.

    Retries:
    - HTTP 429 (rate limit / quota exhausted) and 5xx server errors
    - Network timeouts and transient connection failures
    - Empty responses from the model (`RuntimeError`)

    Fails fast (no retry):
    - HTTP 400 (bad request), 401/403 (invalid API key), 404 (unknown model)
    - Validation / programming errors (`ValueError`, `TypeError`)
    """
    if isinstance(exc, (TimeoutError, ConnectionError, RuntimeError)):
        return True

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code in _RETRYABLE_HTTP_CODES

    message = str(exc).lower()
    if any(token in message for token in ("429", "resource_exhausted", "rate limit", "503", "unavailable", "timeout")):
        return True
    return False


def _log_retry_attempt(retry_state: RetryCallState) -> None:
    """Log each retry backoff in structured WARNING format for observability."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    sleep_seconds = retry_state.next_action.sleep if retry_state.next_action else 0.0
    logger.warning(
        "Transient Gemini error on attempt %d; retrying in %.2fs: %s",
        retry_state.attempt_number,
        sleep_seconds,
        exc,
    )


class _GeminiVerdictSchema(BaseModel):
    """Pydantic DTO used exclusively to enforce Gemini's JSON Structured Output.

    Kept private to this adapter so `domain/` stays free of Pydantic and SDK
    dependencies, then mapped into the pure domain `EntityVerdict`.
    """

    is_match: bool = Field(
        description=(
            "True ONLY if the internal record and one of the Wikipedia passages "
            "clearly refer to the exact same physical person."
        )
    )
    matched_title: str | None = Field(
        default=None,
        description=(
            "Exact Wikipedia article title from the retrieved passages when "
            "is_match is True; otherwise null."
        ),
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Confidence score between 0.0 and 1.0.",
    )
    reasoning: str = Field(
        description=(
            "Concise justification in Brazilian Portuguese explaining why it is "
            "or is not a match."
        )
    )


class GeminiEntityJudge:
    """Adapter implementing `EntityJudgePort` using Google Gemini (`google-genai`)."""

    def __init__(
        self,
        api_key: str,
        model_name: str = DEFAULT_GEMINI_MODEL,
        request_delay_seconds: float = 0.0,
        max_retries: int = 3,
        retry_min_wait_seconds: float = 1.0,
        retry_max_wait_seconds: float = 20.0,
        client: genai.Client | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        if max_retries <= 0:
            raise ValueError("max_retries must be a positive integer.")

        # Allow injecting a custom/fake client for fast offline resilience unit tests.
        self._client = client if client is not None else genai.Client(api_key=api_key)
        self._model_name = model_name
        self._request_delay_seconds = max(0.0, request_delay_seconds)
        self._max_retries = max_retries
        self._retry_min_wait_seconds = max(0.0, retry_min_wait_seconds)
        self._retry_max_wait_seconds = max(self._retry_min_wait_seconds, retry_max_wait_seconds)
        self._has_called = False

    def _invoke_once(self, prompt: str) -> _GeminiVerdictSchema:
        """Execute a single deterministic Gemini Structured Output request."""
        response = self._client.models.generate_content(
            model=self._model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=_GeminiVerdictSchema,
            ),
        )
        if not response.text:
            raise RuntimeError("Gemini returned an empty response.")
        return _GeminiVerdictSchema.model_validate_json(response.text)

    def _call_gemini(self, prompt: str) -> _GeminiVerdictSchema:
        """Send the prompt to Gemini with selective retry and random exponential backoff."""
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_random_exponential(
                multiplier=1,
                min=self._retry_min_wait_seconds,
                max=self._retry_max_wait_seconds,
            ),
            retry=retry_if_exception(is_retryable_gemini_error),
            before_sleep=_log_retry_attempt,
            reraise=True,
        )
        return retrying(self._invoke_once, prompt)

    def judge(
        self,
        subject: SubjectRecord,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> EntityVerdict:
        """Build the domain prompt, query Gemini, and map the JSON DTO to `EntityVerdict`."""
        if self._has_called and self._request_delay_seconds > 0.0:
            logger.debug(
                "Applying rate-limit delay of %.2fs before judging %s",
                self._request_delay_seconds,
                subject.record_id,
            )
            time.sleep(self._request_delay_seconds)
        self._has_called = True

        prompt = build_judge_prompt(subject, retrieved_chunks)
        dto = self._call_gemini(prompt)

        # Normalize `matched_title` to satisfy the domain invariant when `is_match` is False.
        normalized_title = dto.matched_title.strip() if dto.is_match and dto.matched_title else None

        verdict = EntityVerdict(
            is_match=dto.is_match,
            matched_title=normalized_title,
            confidence_score=dto.confidence_score,
            reasoning=dto.reasoning,
        )
        logger.debug(
            "Gemini judged %s -> is_match=%s matched_title=%r confidence=%.2f",
            subject.record_id,
            verdict.is_match,
            verdict.matched_title,
            verdict.confidence_score,
        )
        return verdict
