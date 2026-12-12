"""Ports layer: structural contracts (`typing.Protocol`) for external boundaries."""

from wiki_er.ports.article_store import ArticleRepositoryPort
from wiki_er.ports.embedder import EmbedderPort
from wiki_er.ports.judge import EntityJudgePort
from wiki_er.ports.subject_store import SubjectRepositoryPort
from wiki_er.ports.vector_store import VectorStorePort
from wiki_er.ports.wiki_source import WikiSourcePort, WikitextCleanerPort

__all__ = [
    "ArticleRepositoryPort",
    "EmbedderPort",
    "EntityJudgePort",
    "SubjectRepositoryPort",
    "VectorStorePort",
    "WikiSourcePort",
    "WikitextCleanerPort",
]
