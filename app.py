"""Interface Streamlit de l'assistant documentaire.

Usage : streamlit run app.py
"""

import streamlit as st

from src import config
from src.embeddings import get_model
from src.rag_pipeline import RAGResult, answer_question
from src.vector_store import get_collection

st.set_page_config(page_title="Assistant tourisme Tunisie", page_icon="🌴", layout="wide")


@st.cache_resource(show_spinner="Chargement du modèle d'embedding…")
def warm_up():
    get_model()


def render_result(result: RAGResult, diagnostic: bool) -> None:
    if result.sufficient:
        st.markdown(result.answer)
    else:
        st.warning(result.answer)

    if result.sources:
        st.markdown("**Sources :**")
        for s in result.sources:
            st.markdown(f"- {s['source']}, page {s['page']}")

    if diagnostic:
        with st.expander(f"🔍 Diagnostic : {len(result.retrieved)} chunks récupérés", expanded=True):
            st.caption(f"Seuil de distance cosinus : {config.MAX_DISTANCE} (plus petit = plus proche)")
            for i, c in enumerate(result.retrieved, start=1):
                status = "✅ utilisé" if c["relevant"] else "❌ écarté (trop éloigné)"
                st.markdown(
                    f"**#{i} — {c['source']}, page {c['page']}** · distance `{c['distance']:.3f}` · {status}"
                )
                st.text(c["text"])


# --- Barre latérale ---
with st.sidebar:
    st.header("Paramètres")
    diagnostic = st.toggle("Mode diagnostic", value=False)
    k = st.slider("Nombre de chunks (top-k)", 1, 10, config.TOP_K)
    st.divider()
    try:
        n_chunks = get_collection().count()
    except Exception as e:  # base Chroma illisible ou absente
        n_chunks = 0
        st.error(f"Index inaccessible : {e}")
    st.caption(f"Index : {n_chunks} chunks · Modèle LLM : {config.GROQ_MODEL}")
    if st.button("Effacer l'historique"):
        st.session_state.history = []

st.title("🌴 Assistant documentaire — Tourisme en Tunisie")

if n_chunks == 0:
    st.error("L'index est vide. Lancez d'abord `python ingest.py`.")
    st.stop()

warm_up()
st.session_state.setdefault("history", [])

# --- Historique de la session ---
for past in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(past.question)
    with st.chat_message("assistant"):
        render_result(past, diagnostic)

# --- Nouvelle question ---
if question := st.chat_input("Posez votre question sur le tourisme en Tunisie…"):
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche et génération…"):
                result = answer_question(question, k=k)
        except Exception as e:
            st.error(f"Erreur : {e}")
        else:
            st.session_state.history.append(result)
            render_result(result, diagnostic)
