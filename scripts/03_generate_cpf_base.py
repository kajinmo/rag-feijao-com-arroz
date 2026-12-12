"""Generate a simulated internal customer registry (synthetic CPFs) for Entity Resolution.

Creates `data/simulated_cpf_base.csv` with 10 curated test cases covering:
- Executives (e.g., Daniel Vorcaro)
- Civil name vs. stage/artistic name (Gugu, Silvio Santos, Fernanda Montenegro)
- Homonyms (Roberto Carlos singer vs. football player)
- Long biography articles (Simone Tebet, Ayrton Senna)
- Negative cases (ordinary people NOT in Wikipedia, including a homonym trap!)
"""

from __future__ import annotations

import csv
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()

OUTPUT_CSV_PATH = Path("data/simulated_cpf_base.csv")

# Base interna simulada: todos os CPFs abaixo são 100% sintéticos/fictícios.
# A coluna `expected_wiki_title` funciona como o nosso "gabarito" (ground truth)
# para avaliarmos na Task 1.4 se o RAG + Gemini Juiz acertou ou gerou falso positivo.
SIMULATED_RECORDS: list[dict[str, str]] = [
    {
        "record_id": "CUST-001",
        "synthetic_cpf": "111.000.001-01",
        "full_name": "Daniel Vorcaro",
        "context": "Empresário e banqueiro brasileiro, presidente e controlador do Banco Master, atuação no setor financeiro em Minas Gerais e São Paulo.",
        "scenario": "executive",
        "expected_wiki_title": "Daniel Vorcaro",
    },
    {
        "record_id": "CUST-002",
        "synthetic_cpf": "111.000.002-02",
        "full_name": "Antônio Augusto Moraes Liberato",
        "context": "Apresentador de televisão e empresário paulista, conhecido por programas de auditório no SBT e na Record.",
        "scenario": "civil_vs_stage_name",
        "expected_wiki_title": "Gugu Liberato",
    },
    {
        "record_id": "CUST-003",
        "synthetic_cpf": "111.000.003-03",
        "full_name": "Senor Abravanel",
        "context": "Comunicador, apresentador de TV e fundador do grupo empresarial dono do SBT e do Baú da Felicidade.",
        "scenario": "civil_vs_stage_name",
        "expected_wiki_title": "Silvio Santos",
    },
    {
        "record_id": "CUST-004",
        "synthetic_cpf": "111.000.004-04",
        "full_name": "Arlette Pinheiro Esteves da Silva",
        "context": "Atriz brasileira nascida no Rio de Janeiro, indicada ao Oscar pelo filme Central do Brasil.",
        "scenario": "civil_vs_stage_name",
        "expected_wiki_title": "Fernanda Montenegro",
    },
    {
        "record_id": "CUST-005",
        "synthetic_cpf": "111.000.005-05",
        "full_name": "Roberto Carlos Braga",
        "context": "Cantor e compositor capixaba da Jovem Guarda, conhecido como o Rei da música romântica brasileira.",
        "scenario": "homonym_singer",
        "expected_wiki_title": "Roberto Carlos",
    },
    {
        "record_id": "CUST-006",
        "synthetic_cpf": "111.000.006-06",
        "full_name": "Roberto Carlos da Silva Rocha",
        "context": "Ex-futebolista brasileiro, lateral-esquerdo campeão da Copa do Mundo de 2002 pela Seleção Brasileira e ídolo do Real Madrid.",
        "scenario": "homonym_player",
        "expected_wiki_title": "Roberto Carlos (futebolista)",
    },
    {
        "record_id": "CUST-007",
        "synthetic_cpf": "111.000.007-07",
        "full_name": "Simone Nassar Tebet",
        "context": "Política sul-mato-grossense, ex-senadora pelo MDB, candidata à presidência em 2022 e Ministra do Planejamento e Orçamento.",
        "scenario": "long_article_politician",
        "expected_wiki_title": "Simone Tebet",
    },
    {
        "record_id": "CUST-008",
        "synthetic_cpf": "111.000.008-08",
        "full_name": "Ayrton Senna da Silva",
        "context": "Piloto brasileiro de Fórmula 1, tricampeão mundial pela equipe McLaren.",
        "scenario": "long_article_sports",
        "expected_wiki_title": "Ayrton Senna",
    },
    {
        "record_id": "CUST-009",
        "synthetic_cpf": "111.000.009-09",
        "full_name": "Carlos Eduardo Mendes Ferreira",
        "context": "Analista de logística em Campinas (SP), formado em Administração pela PUC-Campinas, atua no setor de varejo alimentício.",
        "scenario": "negative_ordinary_person",
        "expected_wiki_title": "",
    },
    {
        "record_id": "CUST-010",
        "synthetic_cpf": "111.000.010-10",
        "full_name": "Roberto Carlos Oliveira dos Santos",
        "context": "Cirurgião-dentista e proprietário de clínica odontológica em Curitiba (PR), formado pela UFPR em 2014.",
        "scenario": "negative_homonym_trap",
        "expected_wiki_title": "",
    },
]


def generate_simulated_base(output_path: Path = OUTPUT_CSV_PATH) -> None:
    """Write the simulated internal CPF dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "record_id",
        "synthetic_cpf",
        "full_name",
        "context",
        "scenario",
        "expected_wiki_title",
    ]

    with output_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(SIMULATED_RECORDS)

    table = Table(title=f"Task 1.3 — Simulated Internal Base ({output_path})")
    table.add_column("ID", style="cyan")
    table.add_column("Full Name", style="bold")
    table.add_column("Scenario", style="magenta")
    table.add_column("Expected Wiki Title", style="green")

    for row in SIMULATED_RECORDS:
        expected = row["expected_wiki_title"] or "[red](NO MATCH — Negative Case)[/red]"
        table.add_row(row["record_id"], row["full_name"], row["scenario"], expected)

    console.print(table)


if __name__ == "__main__":
    generate_simulated_base()
