"""Calcul des embeddings avec sentence-transformers."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer

from src import config


@lru_cache(maxsize=1)
def get_model(model_name: str = config.EMBEDDING_MODEL) -> SentenceTransformer:
    """Charge le modèle une seule fois par processus."""
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    # Vecteurs normalisés : la distance cosinus de Chroma est alors cohérente
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
    )
    return vectors.tolist()


def embed_query(question: str) -> list[float]:
    return embed_texts([question])[0]
