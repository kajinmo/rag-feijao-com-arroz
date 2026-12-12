"""Concrete subject repository adapter backed by a local CSV file."""

from __future__ import annotations

import csv
from pathlib import Path

from wiki_er.domain.models import SubjectRecord


class CsvSubjectRepository:
    """Load internal KYC/Entity Resolution subject records from a UTF-8 CSV file."""

    def __init__(self, csv_path: Path) -> None:
        self._csv_path = csv_path

    def load_all(self) -> list[SubjectRecord]:
        """Parse every row of the CSV into an immutable `SubjectRecord`."""
        if not self._csv_path.exists():
            raise FileNotFoundError(
                f"Subject CSV not found at: {self._csv_path}"
            )

        subjects: list[SubjectRecord] = []
        with self._csv_path.open("r", encoding="utf-8", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            for row in reader:
                subjects.append(
                    SubjectRecord(
                        record_id=(row.get("record_id") or "").strip(),
                        full_name=(row.get("full_name") or "").strip(),
                        cpf=(row.get("synthetic_cpf") or row.get("cpf") or "").strip(),
                        context=(row.get("context") or "").strip(),
                        expected_wiki_title=(row.get("expected_wiki_title") or "").strip(),
                    )
                )

        return subjects
