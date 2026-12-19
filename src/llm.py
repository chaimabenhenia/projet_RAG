"""Génération via l'API Groq."""

from groq import Groq

from src import config


def generate(messages: list[dict]) -> str:
    if not config.GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY manquante : renseignez-la dans le fichier .env (voir .env.example).")
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        messages=messages,
        temperature=config.TEMPERATURE,
        max_tokens=config.MAX_TOKENS,
    )
    return response.choices[0].message.content.strip()
