"""Accès au vector store ChromaDB persistant."""

import chromadb

from src import config


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def get_collection(client: chromadb.ClientAPI | None = None):
    """Collection en distance cosinus. Les embeddings sont fournis par nous (pas d'embedding_function Chroma)."""
    client = client or get_client()
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )


def reset_collection():
    """Supprime puis recrée la collection (réindexation complète)."""
    client = get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass  # la collection n'existait pas encore
    return get_collection(client)


def add_chunks(collection, chunks: list[dict], embeddings: list[list[float]], batch_size: int = 500) -> None:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
            embeddings=embeddings[start : start + batch_size],
        )


def query(collection, query_embedding: list[float], k: int) -> list[dict]:
    """Retourne les k chunks les plus proches, triés par distance croissante."""
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "id": id_,
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "distance": dist,
        }
        for id_, doc, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        )
    ]
