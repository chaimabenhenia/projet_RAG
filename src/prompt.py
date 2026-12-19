"""Construction du prompt envoyé au LLM."""

INSUFFICIENT_MSG = (
    "Je ne dispose pas d'informations suffisantes dans les documents fournis pour répondre à cette question."
)

SYSTEM_PROMPT = f"""Tu es un assistant documentaire spécialisé dans le tourisme en Tunisie.
Tu réponds en français, uniquement à partir des extraits numérotés fournis dans le contexte.

Règles :
- N'utilise aucune connaissance extérieure aux extraits.
- Après chaque information, cite l'extrait utilisé avec son numéro entre crochets, par exemple [1] ou [2][3].
- Si les extraits ne permettent pas de répondre, réponds exactement : « {INSUFFICIENT_MSG} »
- Si les extraits ne répondent que partiellement, donne la partie disponible et précise ce qui manque.
- Sois clair et concis."""


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(
        f"[{i}] (source : {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def build_messages(question: str, chunks: list[dict]) -> list[dict]:
    user = f"Contexte :\n\n{format_context(chunks)}\n\nQuestion : {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
