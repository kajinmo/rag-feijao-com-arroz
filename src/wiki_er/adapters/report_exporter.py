"""Concrete report exporter adapter writing JSON and Markdown evaluation reports."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from wiki_er.domain.models import EvaluationMetrics, ResolutionResult


class FileReportExporter:
    """Persist Entity Resolution results and formal metrics as JSON and Markdown files."""

    def export_json(
        self,
        results: Sequence[ResolutionResult],
        metrics: EvaluationMetrics,
        output_path: Path,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        """Write a structured JSON report suitable for CI, dashboards, or audits."""
        payload = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
            "metrics": asdict(metrics),
            "results": [
                {
                    "record_id": res.subject.record_id,
                    "full_name": res.subject.full_name,
                    "expected_wiki_title": res.subject.expected_wiki_title or None,
                    "is_match": res.verdict.is_match,
                    "matched_title": res.verdict.matched_title,
                    "confidence_score": res.verdict.confidence_score,
                    "outcome": res.outcome.value,
                    "reasoning": res.verdict.reasoning,
                    "retrieved_titles": [chunk.title for chunk in res.retrieved_chunks],
                }
                for res in results
            ],
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return output_path

    def export_markdown(
        self,
        results: Sequence[ResolutionResult],
        metrics: EvaluationMetrics,
        output_path: Path,
        metadata: dict[str, object] | None = None,
    ) -> Path:
        """Write a clean GitHub-Flavored Markdown report for human review."""
        lines: list[str] = [
            "# Entity Resolution Evaluation Report",
            "",
            f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        ]
        if metadata:
            for key, value in metadata.items():
                lines.append(f"- **{key}:** `{value}`")

        lines.extend(
            [
                "",
                "## Summary Metrics",
                "",
                "| Metric | Value |",
                "| :--- | :---: |",
                f"| Total Subjects | {metrics.total} |",
                f"| True Positives (TP) | {metrics.tp} |",
                f"| True Negatives (TN) | {metrics.tn} |",
                f"| False Positives (FP) | {metrics.fp} |",
                f"| False Negatives (FN) | {metrics.fn} |",
                f"| Wrong Entity | {metrics.wrong_entity} |",
                f"| **Accuracy** | **{metrics.accuracy:.2%}** |",
                f"| **Precision** | **{metrics.precision:.2%}** |",
                f"| **Recall** | **{metrics.recall:.2%}** |",
                f"| **F1-Score** | **{metrics.f1_score:.2%}** |",
                f"| **False Positive Rate (FPR)** | **{metrics.fpr:.2%}** |",
                "",
                "## Per-Subject Verdicts",
                "",
                "| ID | Subject | Expected | Predicted | Confidence | Outcome |",
                "| :--- | :--- | :--- | :--- | :---: | :---: |",
            ]
        )

        for res in results:
            expected = res.subject.expected_wiki_title or "(none)"
            predicted = res.verdict.matched_title or "(none)"
            lines.append(
                f"| `{res.subject.record_id}` | {res.subject.full_name} | "
                f"{expected} | {predicted} | {res.verdict.confidence_score:.2f} | "
                f"`{res.outcome.value}` |"
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path
