"""Paramètres centralisés du projet RAG (tourisme en Tunisie).

Les secrets (GROQ_API_KEY) et le modèle Groq sont lus depuis l'environnement
ou depuis un fichier .env local, jamais écrits dans le code.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# --- Chemins ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
CHROMA_DIR = BASE_DIR / "chroma_db"

load_dotenv(BASE_DIR / ".env")

# --- Chunking (en caractères) ---
# 600/100 plutôt que 1000/150 : les chunks de 1000 mélangeaient plusieurs sujets
# (ex. eau + énergie + climat en page 9 du guide), ce qui diluait leur embedding.
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100

# --- Embeddings ---
# Modèle multilingue (gère bien le français), vecteurs de dimension 768.
# Remplace paraphrase-multilingual-MiniLM-L12-v2 (384 dim.), qui ratait des passages pertinents.
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

# --- Vector store ---
COLLECTION_NAME = "tourisme_tunisie"

# --- Retrieval ---
TOP_K = 5
# Distance cosinus maximale pour considérer un chunk comme pertinent
# (au-delà, on répond « information insuffisante »). À ajuster après tests.
MAX_DISTANCE = 0.6

# --- LLM (Groq) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
# `or` : une ligne « GROQ_MODEL= » vide dans .env utilise aussi le modèle par défaut
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"
TEMPERATURE = 0.1
# gpt-oss est un modèle à raisonnement : ses tokens de réflexion comptent dans cette limite
MAX_TOKENS = 2048
