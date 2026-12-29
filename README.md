# Assistant supply chain : LlamaIndex et fine-tuning

Petit projet d'apprentissage. Les procédures et les données sont fictives.

- `rag.py` : RAG avec LlamaIndex (découpage Markdown, recherche BM25). Azure OpenAI en option.
- `finetune.py` : fine-tuning d'un petit réseau Keras (pré-entraînement, gel, dégel).

## Lancer (Python 3.10 à 3.13)

Windows (PowerShell) :

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    python rag.py "Que faire si un fournisseur a 8 jours de retard ?"
    python finetune.py
    pytest -q

Sous macOS ou Linux, activer avec `source .venv/bin/activate`.

## Azure OpenAI (optionnel, payant)

Définir `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT` et `AZURE_OPENAI_DEPLOYMENT`.

## Limites

- Recherche par mots-clés uniquement, sans embeddings.
- Le fine-tuning porte sur un petit classifieur, pas sur un LLM.
- Jeu de données minuscule et généré : les scores ne prouvent rien sur des données réelles.
- L'appel à Azure OpenAI n'a pas été testé.
