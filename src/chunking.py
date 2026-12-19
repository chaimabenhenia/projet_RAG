"""Découpage des pages en chunks avec métadonnées (source + page)."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src import config


def chunk_pages(
    pages: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Découpe chaque page séparément pour que chaque chunk ait une page exacte.

    Retourne des dicts {"id", "text", "metadata": {"source", "page", "chunk_index"}}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks = []
    for page in pages:
        for i, piece in enumerate(splitter.split_text(page["text"])):
            chunks.append(
                {
                    "id": f"{page['source']}::p{page['page']}::c{i}",
                    "text": piece,
                    "metadata": {
                        "source": page["source"],
                        "page": page["page"],
                        "chunk_index": i,
                    },
                }
            )
    return chunks
