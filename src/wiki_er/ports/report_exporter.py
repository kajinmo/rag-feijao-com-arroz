"""Port for exporting Entity Resolution results and evaluation metrics."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from wiki_er.domain.models import EvaluationMetrics, ResolutionResult


class ReportExporterPort(Protocol):
    """Contract for persisting structured evaluation reports (e.g., JSON, Markdown)."""

    def export_json(
        self,
        results: Sequence[ResolutionResult],
        metrics: EvaluationMetrics,
        output_path: Path,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        """Write a machine-readable JSON evaluation report and return its path."""
        ...

    def export_markdown(
        self,
        results: Sequence[ResolutionResult],
        metrics: EvaluationMetrics,
        output_path: Path,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        """Write a human-readable Markdown evaluation report and return its path."""
        ...
