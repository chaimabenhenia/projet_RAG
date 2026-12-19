"""Vérifie que chaque PDF de data/ contient du texte extractible avec PyMuPDF."""

import sys
from pathlib import Path

import pymupdf

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"Aucun PDF trouvé dans {DATA_DIR}")

    print(f"{'Fichier':<45} {'Pages':>5} {'Caractères':>11} {'Pages vides':>11}")
    for pdf in pdfs:
        with pymupdf.open(pdf) as doc:
            counts = [len(page.get_text().strip()) for page in doc]
        empty = sum(1 for c in counts if c == 0)
        print(f"{pdf.name:<45} {len(counts):>5} {sum(counts):>11} {empty:>11}")


if __name__ == "__main__":
    main()
