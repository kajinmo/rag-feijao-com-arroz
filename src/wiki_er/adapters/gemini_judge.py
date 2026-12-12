"""Concrete Entity Resolution Judge adapter backed by Google Gemini Structured Output."""

from __future__ import annotations

import time
from collections.abc import Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from wiki_er.domain.models import EntityVerdict, RetrievedChunk, SubjectRecord
from wiki_er.domain.prompts import build_judge_prompt

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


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
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be a non-empty string.")
        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name
        self._request_delay_seconds = max(0.0, request_delay_seconds)
        self._has_called = False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=15),
        reraise=True,
    )
    def _call_gemini(self, prompt: str) -> _GeminiVerdictSchema:
        """Send the prompt to Gemini with deterministic temperature=0.0 and retry."""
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

    def judge(
        self,
        subject: SubjectRecord,
        retrieved_chunks: Sequence[RetrievedChunk],
    ) -> EntityVerdict:
        """Build the domain prompt, query Gemini, and map the JSON DTO to `EntityVerdict`."""
        if self._has_called and self._request_delay_seconds > 0.0:
            time.sleep(self._request_delay_seconds)
        self._has_called = True

        prompt = build_judge_prompt(subject, retrieved_chunks)
        dto = self._call_gemini(prompt)

        # Normalize `matched_title` to satisfy the domain invariant when `is_match` is False.
        normalized_title = dto.matched_title.strip() if dto.is_match and dto.matched_title else None

        return EntityVerdict(
            is_match=dto.is_match,
            matched_title=normalized_title,
            confidence_score=dto.confidence_score,
            reasoning=dto.reasoning,
        )
