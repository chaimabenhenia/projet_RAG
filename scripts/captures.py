"""Affiche les sorties à capturer pour le rapport.

Usage : python scripts/captures.py <n°> [question]
  1  documents chargés
  2  extrait de texte avant / après prétraitement
  3  deux chunks réels avec métadonnées
  4  résultat d'indexation (nombre de vecteurs + dimension)
  5  question + top-k chunks récupérés avec sources
  6  question + réponse finale + sources
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402

DEFAULT_QUESTION = "Quel est l'objectif stratégique de consommation d'eau par nuitée fixé par la Tunisie ?"


def capture_1():
    from src.loader import load_pdfs

    pages = load_pdfs(config.DATA_DIR)
    print(f"Dossier : {config.DATA_DIR}")
    for source, n in Counter(p["source"] for p in pages).items():
        chars = sum(len(p["text"]) for p in pages if p["source"] == source)
        print(f"  - {source} : {n} pages, {chars} caractères")
    print(f"Total : {len(pages)} pages chargées")


def capture_2(source="Guide_pour_un_tourisme_durable_.pdf", page=4):
    # Page 4 du guide : contient l'en-tête d'imprimeur supprimé par le prétraitement
    from src.loader import load_pdfs
    from src.preprocessing import clean_text

    raw = next(p for p in load_pdfs(config.DATA_DIR) if p["source"] == source and p["page"] == page)
    print(f"=== {source}, page {page} — texte BRUT (PyMuPDF) ===")
    print(raw["text"][:600])
    print(f"\n=== Même page APRÈS prétraitement (clean_text) ===")
    print(clean_text(raw["text"])[:600])


def capture_3():
    from src.vector_store import get_collection

    data = get_collection().get(include=["documents", "metadatas"])
    picks = [data["metadatas"].index(m) for m in data["metadatas"] if m["chunk_index"] == 0][:1]
    picks += [i for i, m in enumerate(data["metadatas"]) if m["source"].startswith("Guide") and m["page"] == 9][:1]
    for i in picks:
        print(f"--- id : {data['ids'][i]}")
        print(f"    métadonnées : {data['metadatas'][i]}")
        print(f"    longueur : {len(data['documents'][i])} caractères")
        print(f"    contenu : {data['documents'][i]}\n")


def capture_4():
    from src.vector_store import get_collection

    col = get_collection()
    emb = col.get(limit=1, include=["embeddings"])["embeddings"][0]
    print(f"Collection        : {col.name}")
    print(f"Dossier Chroma    : {config.CHROMA_DIR}")
    print(f"Vecteurs indexés  : {col.count()}")
    print(f"Dimension         : {len(emb)}")
    print(f"Modèle d'embedding: {config.EMBEDDING_MODEL}")
    print(f"Index             : {col.configuration_json['hnsw']}")


def capture_5(question):
    from src.retriever import retrieve

    print(f"Question : {question}")
    print(f"Top-k = {config.TOP_K}, seuil de distance = {config.MAX_DISTANCE}\n")
    for i, c in enumerate(retrieve(question), start=1):
        status = "utilisé" if c["relevant"] else "écarté"
        print(f"[{i}] distance={c['distance']:.3f} ({status}) — {c['source']}, page {c['page']}")
        print(f"    {c['text'][:300]}…\n")


def capture_6(question):
    from src.rag_pipeline import answer_question

    r = answer_question(question)
    print(f"Question : {question}\n")
    print(f"Réponse ({config.GROQ_MODEL}) :\n{r.answer}\n")
    print("Sources :" if r.sources else "Sources : aucune")
    for s in r.sources:
        print(f"  - {s['source']}, page {s['page']}")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in "123456":
        sys.exit(__doc__)
    n, question = sys.argv[1], " ".join(sys.argv[2:]) or DEFAULT_QUESTION
    {"1": capture_1, "2": capture_2, "3": capture_3, "4": capture_4}.get(n, lambda: None)()
    if n == "5":
        capture_5(question)
    if n == "6":
        capture_6(question)
