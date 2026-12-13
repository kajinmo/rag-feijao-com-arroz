"""Unit tests for the unified `wiki-er` CLI argument parser."""

from __future__ import annotations

from pathlib import Path

import pytest

from wiki_er.entrypoints.cli import build_parser


def test_cli_parses_ingest_subcommand_with_custom_flags() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["--log-level", "DEBUG", "--log-format", "json", "ingest", "--limit", "250"]
    )
    assert args.command == "ingest"
    assert args.log_level == "DEBUG"
    assert args.log_format == "json"
    assert args.limit == 250


def test_cli_parses_index_subcommand_defaults() -> None:
    parser = build_parser()
    args = parser.parse_args(["index"])
    assert args.command == "index"
    assert args.chunk_size == 800
    assert args.chunk_overlap == 150
    assert args.batch_size == 64


def test_cli_parses_resolve_subcommand_with_hybrid_and_reports() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "resolve",
            "--search-mode",
            "hybrid",
            "--top-k",
            "7",
            "--max-retries",
            "4",
            "--report-json",
            "reports/eval.json",
            "--report-md",
            "reports/eval.md",
        ]
    )
    assert args.command == "resolve"
    assert args.search_mode == "hybrid"
    assert args.top_k == 7
    assert args.max_retries == 4
    assert args.report_json == Path("reports/eval.json")
    assert args.report_md == Path("reports/eval.md")


def test_cli_rejects_invalid_search_mode() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["resolve", "--search-mode", "magic"])
