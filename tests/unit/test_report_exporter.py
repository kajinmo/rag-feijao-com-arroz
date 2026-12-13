"""Unit tests for FileReportExporter (JSON and Markdown output)."""

from __future__ import annotations

import json
from pathlib import Path

from wiki_er.adapters.report_exporter import FileReportExporter
from wiki_er.domain.evaluation import compute_metrics
from wiki_er.domain.models import (
    EntityVerdict,
    MatchOutcome,
    ResolutionResult,
    RetrievedChunk,
    SubjectRecord,
)


def _sample_results() -> list[ResolutionResult]:
    return [
        ResolutionResult(
            subject=SubjectRecord(
                record_id="CUST-001",
                full_name="Senor Abravanel",
                cpf="111.111.111-11",
                context="Fundador do SBT.",
                expected_wiki_title="Silvio Santos",
            ),
            retrieved_chunks=(
                RetrievedChunk("Silvio Santos", 0, "Senor Abravanel...", 0.032),
            ),
            verdict=EntityVerdict(
                is_match=True,
                matched_title="Silvio Santos",
                confidence_score=0.99,
                reasoning="Nome civil confirmado.",
            ),
            outcome=MatchOutcome.TP,
        ),
        ResolutionResult(
            subject=SubjectRecord(
                record_id="CUST-002",
                full_name="Roberto Carlos Silva",
                cpf="222.222.222-22",
                context="Dentista em Curitiba.",
                expected_wiki_title="",
            ),
            retrieved_chunks=(
                RetrievedChunk("Roberto Carlos", 0, "Cantor brasileiro...", 0.025),
            ),
            verdict=EntityVerdict(
                is_match=False,
                matched_title=None,
                confidence_score=0.96,
                reasoning="Homônimo.",
            ),
            outcome=MatchOutcome.TN,
        ),
    ]


def test_file_report_exporter_writes_valid_json_and_markdown(tmp_path: Path) -> None:
    results = _sample_results()
    metrics = compute_metrics(results)
    exporter = FileReportExporter()

    json_path = exporter.export_json(
        results=results,
        metrics=metrics,
        output_path=tmp_path / "reports" / "eval.json",
        metadata={"search_mode": "hybrid", "model": "gemini-3.5-flash-lite"},
    )
    md_path = exporter.export_markdown(
        results=results,
        metrics=metrics,
        output_path=tmp_path / "reports" / "eval.md",
        metadata={"search_mode": "hybrid"},
    )

    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["metadata"]["search_mode"] == "hybrid"
    assert data["metrics"]["precision"] == 1.0
    assert data["metrics"]["fpr"] == 0.0
    assert len(data["results"]) == 2
    assert data["results"][0]["matched_title"] == "Silvio Santos"

    assert md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "# Entity Resolution Evaluation Report" in md_text
    assert "| **Precision** | **100.00%** |" in md_text
    assert "| **False Positive Rate (FPR)** | **0.00%** |" in md_text
    assert "`CUST-001`" in md_text
    assert "`CUST-002`" in md_text
