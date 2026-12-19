"""Retrieval top-k avec seuil de pertinence."""

from src import config
from src.embeddings import embed_query
from src.vector_store import get_collection, query


def retrieve(question: str, k: int = config.TOP_K, max_distance: float = config.MAX_DISTANCE) -> list[dict]:
    """Retourne les k chunks les plus proches, chacun marqué `relevant` selon le seuil de distance."""
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError("L'index est vide : lancez d'abord `python ingest.py`.")
    hits = query(collection, embed_query(question), k)
    for hit in hits:
        hit["relevant"] = hit["distance"] <= max_distance
    return hits
