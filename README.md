# Assistant documentaire RAG : tourisme en Tunisie

Mini-projet RAG (Retrieval-Augmented Generation). L'application répond à des questions sur le tourisme en Tunisie en s'appuyant uniquement sur deux documents PDF, et indique pour chaque réponse le fichier et la page d'où vient l'information.

Documents utilisés (dossier `data/`) :
- `catalogue-Intime.pdf` : extrait du catalogue « Tunisie intime » de l'ONTT (16 pages), sur les régions, l'hébergement et la cuisine ;
- `Guide_pour_un_tourisme_durable_.pdf` : guide du ministère de l'Environnement et de l'ANPE, édition 2010 (14 pages), sur le tourisme durable et ses indicateurs.

## Technologies

- PyMuPDF pour lire les PDF
- langchain-text-splitters pour le découpage en chunks
- sentence-transformers (`paraphrase-multilingual-mpnet-base-v2`) pour les embeddings
- ChromaDB en mode persistant comme base vectorielle
- API Groq pour le LLM (`openai/gpt-oss-120b` par défaut)
- Streamlit pour l'interface

## Organisation du code

```
app.py               interface Streamlit
ingest.py            construction de l'index
src/config.py        tous les paramètres (chemins, chunks, modèles, top-k...)
src/loader.py        lecture des PDF page par page
src/preprocessing.py nettoyage du texte
src/chunking.py      découpage + métadonnées (source, page)
src/embeddings.py    calcul des vecteurs
src/vector_store.py  accès à ChromaDB
src/retriever.py     recherche des k chunks les plus proches
src/prompt.py        construction du prompt
src/llm.py           appel à Groq
src/rag_pipeline.py  enchaînement complet question -> réponse
scripts/             vérification des PDF et sorties pour le rapport
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Il faut ensuite mettre sa clé Groq dans `.env` (`GROQ_API_KEY=...`). `GROQ_MODEL` peut rester vide, le modèle par défaut est alors utilisé. Le fichier `.env` n'est pas versionné.

## Lancement

```bash
python ingest.py
streamlit run app.py
```

`ingest.py` est à relancer seulement si on change les documents ou les paramètres de découpage. Au premier lancement, le modèle d'embedding est téléchargé (environ 1 Go).

Dans l'interface, on pose sa question en bas de la page. La barre latérale permet d'activer le mode diagnostic (affichage des chunks récupérés avec leur distance), de changer le nombre de chunks et d'effacer l'historique de la session.

## Fonctionnement

1. Chaque page des PDF est extraite puis nettoyée : normalisation Unicode, mots coupés en fin de ligne recollés, numéros de page et en-tête d'impression supprimés.
2. Les pages sont découpées en chunks de 600 caractères avec 100 caractères de chevauchement. Chaque chunk garde le nom du fichier et le numéro de page. On obtient 81 chunks.
3. Les chunks sont transformés en vecteurs de dimension 768 et stockés dans ChromaDB (index HNSW, distance cosinus).
4. Pour une question, on récupère les 5 chunks les plus proches. Ceux dont la distance dépasse 0,6 sont écartés.
5. Les chunks retenus sont numérotés dans le prompt avec leur source et leur page, et le modèle doit citer les numéros qu'il utilise.
6. Si aucun chunk n'est assez proche, ou si le modèle juge que les extraits ne suffisent pas, l'application affiche un message d'information insuffisante au lieu d'inventer une réponse.

## Choix et ajustements

Quelques réglages ont été modifiés après les premiers tests :

- L'option `sort=True` de PyMuPDF faisait disparaître certaines ligatures dans le catalogue (« fn » au lieu de « fin », « ofre » au lieu de « offre »). L'extraction se fait donc dans l'ordre natif du PDF.
- Le guide contient sur chaque page un en-tête d'impression (« montage guide tourisme oted 12/05/10 9:25 Page N »), qui est retiré au nettoyage.
- Au départ, j'utilisais le modèle `paraphrase-multilingual-MiniLM-L12-v2` avec des chunks de 1000 caractères. La question sur la consommation d'eau des hôtels ne trouvait pas le bon passage (page 9 du guide), parce que le chunk mélangeait eau, énergie et climat. Le passage au modèle mpnet a amélioré la séparation des questions hors sujet, mais c'est surtout la réduction à 600 caractères qui a fait remonter ce passage en première position.
- Le seuil de 0,6 a été choisi en regardant les distances : entre 0,16 et 0,37 pour le meilleur chunk des questions couvertes par les documents, et au-dessus de 0,69 pour des questions sans rapport (football, programmation, géographie).

## Exemples de tests

| Question | Résultat |
|---|---|
| Objectif de consommation d'eau par nuitée | 300 litres par nuitée, guide p. 9 |
| Que faire dans le désert près de Douz ? | campements, ski de dunes, ULM, source chaude..., catalogue p. 1-2 |
| Risques de non-durabilité du tourisme | risques économiques, socio-culturels et structurels, guide p. 6 à 9 |
| Prix d'un billet d'avion Paris-Tunis | information insuffisante |
| Capitale du Japon | information insuffisante (aucun chunk sous le seuil) |

## Limites

- La recherche est uniquement sémantique et limitée à 5 chunks. Pour une question qui demande de rassembler plusieurs passages, certains peuvent manquer (par exemple les risques environnementaux de la page 9).
- Le guide donne deux chiffres différents pour la part de la capacité hôtelière sur le littoral (88 % page 5, 85 % pages 7 et 9), et le modèle n'en cite qu'un sans signaler l'écart.
- L'historique est affiché mais pas envoyé au modèle, donc une question de suivi comme « et à Djerba ? » n'est pas comprise.

Pistes d'amélioration : combiner recherche par mots-clés (BM25) et recherche sémantique, récupérer plus de chunks puis les reclasser avec un cross-encoder, et demander au modèle de signaler les chiffres contradictoires.
