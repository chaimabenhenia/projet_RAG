"""Chargement des PDF page par page avec PyMuPDF."""

from pathlib import Path

import pymupdf


def load_pdf(path: Path) -> list[dict]:
    """Retourne une liste de pages : {"text", "source", "page"} (page numérotée à partir de 1)."""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            # Ordre natif du PDF (pas de sort=True : le tri fait perdre des ligatures,
            # ex. « fin » → « fn », « offre » → « ofre » dans catalogue-Intime.pdf)
            text = page.get_text("text")
            pages.append({"text": text, "source": path.name, "page": i})
    return pages


def load_pdfs(data_dir: Path) -> list[dict]:
    """Charge tous les PDF d'un dossier."""
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"Aucun PDF trouvé dans {data_dir}")
    pages = []
    for pdf in pdfs:
        pages.extend(load_pdf(pdf))
    return pages
