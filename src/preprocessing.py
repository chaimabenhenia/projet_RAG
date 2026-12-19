"""Nettoyage du texte extrait des PDF."""

import re
import unicodedata


def clean_text(text: str) -> str:
    """Normalise le texte d'une page tout en conservant les paragraphes."""
    # Unicode : accents composés (é = e + ´ → é), ligatures (ﬁ → fi), espaces insécables
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "")  # tiret conditionnel invisible

    # Mots coupés en fin de ligne : "touris-\nme" → "tourisme"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    lines = [line.strip() for line in text.splitlines()]
    # Lignes ne contenant qu'un numéro de page, et en-têtes d'imprimeur
    # (ex. « montage guide tourisme oted 12/05/10 9:25 Page 4 »)
    lines = [
        line
        for line in lines
        if not re.fullmatch(r"\d{1,4}", line)
        and not re.search(r"\d{2}/\d{2}/\d{2}\s+\d{1,2}:\d{2}\s+Page\s+\d+$", line)
    ]
    text = "\n".join(lines)

    # Paragraphes : 2+ sauts de ligne → séparateur de paragraphe ;
    # saut de ligne simple → espace (retour à la ligne de mise en page)
    text = re.sub(r"\n{2,}", " ", text)
    text = text.replace("\n", " ")
    text = text.replace(" ", "\n\n")

    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def preprocess_pages(pages: list[dict], min_chars: int = 30) -> list[dict]:
    """Nettoie chaque page et écarte les pages (quasi) vides."""
    cleaned = []
    for page in pages:
        text = clean_text(page["text"])
        if len(text) >= min_chars:
            cleaned.append({**page, "text": text})
    return cleaned
