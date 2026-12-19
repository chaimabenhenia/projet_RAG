"""Construit l'index : chargement → nettoyage → chunking → embeddings → ChromaDB.

Usage : python ingest.py
"""

from collections import Counter

from src import config
from src.chunking import chunk_pages
from src.embeddings import embed_texts
from src.loader import load_pdfs
from src.preprocessing import preprocess_pages
from src.vector_store import add_chunks, reset_collection


def main() -> None:
    pages = load_pdfs(config.DATA_DIR)
    print(f"Pages chargées : {len(pages)}")

    pages = preprocess_pages(pages)
    print(f"Pages avec texte après nettoyage : {len(pages)}")

    chunks = chunk_pages(pages)
    print(f"Chunks : {len(chunks)} (taille {config.CHUNK_SIZE}, chevauchement {config.CHUNK_OVERLAP})")
    for source, n in Counter(c["metadata"]["source"] for c in chunks).items():
        print(f"  - {source} : {n} chunks")

    print(f"Calcul des embeddings ({config.EMBEDDING_MODEL})…")
    embeddings = embed_texts([c["text"] for c in chunks])

    collection = reset_collection()
    add_chunks(collection, chunks, embeddings)
    print(f"Index « {config.COLLECTION_NAME} » : {collection.count()} chunks dans {config.CHROMA_DIR}")


if __name__ == "__main__":
    main()
