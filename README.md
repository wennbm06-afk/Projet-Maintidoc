# MaintiDoc - équipe BAID-RAOUI-WENN (livrable 2)

Prototype de test : on choisit un utilisateur, on pose une question simple et
le système répond. Il sert uniquement à vérifier la chaîne
**interface Streamlit -> API FastAPI -> service de recherche**.
La réponse vient d'un mode « écho » (aucun modèle) ; la vraie recherche RAG
et la génération viendront ensuite.

## Installation

Prérequis : Python 3.11 ou plus (Docker seulement plus tard, pour Qdrant).

```bash
python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1
# Linux / macOS        : source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # facultatif pour l'instant
```

## Lancement

Deux terminaux, depuis la racine du projet, avec le `.venv` activé :

```bash
# Terminal 1 : API sur http://127.0.0.1:8000 (doc interactive : /docs)
uvicorn src.interface.api:app --reload

# Terminal 2 : page de test sur http://localhost:8501
python -m streamlit run src/interface/app.py
```

Test rapide de l'API sans interface :

```bash
curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"question":"Comment changer une bougie ?","utilisateur":"tech_voiture"}'
```

Un utilisateur inconnu reçoit une erreur **403**.

## Tests

```bash
pytest
```

Les tests utilisent le mode écho : aucun appel réseau.

## Changer de moteur de réponse

Tout le choix se fait dans la fonction `generer_reponse()` de
`src/recherche/service.py`. Pour passer à Ollama ou à l'API Claude, il suffit
de remplacer le corps de cette fonction (la clé éventuelle va dans `.env`,
jamais dans le dépôt).

## Arborescence

```
config/utilisateurs.yaml   utilisateurs fictifs (tech_voiture/Wenn/famille_1, tech_moto/Yahya/famille_2)
src/acces/                 chargement des utilisateurs, contrôle d'accès
src/recherche/service.py   rechercher(question, utilisateur, photo=None)
src/interface/             API FastAPI (api.py) et page Streamlit (app.py)
src/ingestion/             à venir
src/indexation/            à venir (Qdrant)
scripts/                   ingest.py, evaluer_recherche.py (squelettes)
tests/test_acces.py        tests de POST /search
eval/                      jeux d'évaluation (à venir)
docs/diagrammes, docs/veille
corpus/                    corpus du livrable 1
docker-compose.yml         Qdrant (pas encore utilisé)
```

## À faire

Ingestion du corpus, index Qdrant (texte + image), fusion RRF, filtrage par
groupe, génération de la réponse, évaluation (Recall@5, MRR@10), veille.
