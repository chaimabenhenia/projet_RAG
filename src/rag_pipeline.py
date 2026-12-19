"""Orchestration : question → retrieval → prompt → génération → réponse + sources."""

import re
from dataclasses import dataclass, field

from src import config
from src.llm import generate
from src.prompt import INSUFFICIENT_MSG, build_messages
from src.retriever import retrieve


@dataclass
class RAGResult:
    question: str
    answer: str
    sufficient: bool
    sources: list[dict] = field(default_factory=list)    # [{"source", "page"}] cités dans la réponse
    retrieved: list[dict] = field(default_factory=list)  # tous les chunks récupérés (diagnostic)


def _cited_numbers(answer: str) -> list[int]:
    """Numéros cités : [1], [1][2], [1, 3], [1-3], 【1】…"""
    numbers = []
    for group in re.findall(r"[\[【]\s*(\d+(?:\s*[,;\-–‑]\s*\d+)*)\s*[\]】]", answer):
        for part in re.split(r"\s*[,;]\s*", group):
            bounds = [int(n) for n in re.split(r"\s*[\-–‑]\s*", part)]
            numbers.extend(range(bounds[0], bounds[-1] + 1))
    return numbers


def _cited_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """Sources (fichier, page) des extraits réellement cités dans la réponse, sans doublons.

    Si aucune citation n'est reconnue, toutes les sources du contexte sont listées.
    """
    numbers = _cited_numbers(answer)
    cited = [chunks[n - 1] for n in numbers if 1 <= n <= len(chunks)] or chunks
    sources, seen = [], set()
    for c in cited:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"source": c["source"], "page": c["page"]})
    return sorted(sources, key=lambda s: (s["source"], s["page"]))


def answer_question(question: str, k: int = config.TOP_K) -> RAGResult:
    retrieved = retrieve(question, k=k)
    context = [c for c in retrieved if c["relevant"]]

    # Aucun chunk assez proche : inutile d'appeler le LLM
    if not context:
        return RAGResult(question, INSUFFICIENT_MSG, sufficient=False, retrieved=retrieved)

    answer = generate(build_messages(question, context))
    if INSUFFICIENT_MSG.rstrip(".") in answer:
        return RAGResult(question, answer, sufficient=False, retrieved=retrieved)

    return RAGResult(
        question,
        answer,
        sufficient=True,
        sources=_cited_sources(answer, context),
        retrieved=retrieved,
    )
