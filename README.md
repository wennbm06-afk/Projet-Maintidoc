# MaintiDoc - équipe BAID-RAOUI-WENN (livrable 2 : RAG multimodal)

Assistant documentaire pour techniciens de maintenance (Jeep Wrangler JL 2026 et
Honda SH150i 2020-2024). Le livrable 2 couvre **l'ingestion**, **l'indexation
texte et images**, **la recherche multimodale** et **le contrôle d'accès** :
une question (avec ou sans photo) renvoie les 5 éléments les plus pertinents
(document, page, type d'élément, extrait ou miniature, score), **uniquement**
parmi les documents que l'utilisateur a le droit de consulter. La génération de
la réponse par le modèle vision-langage est prévue en semaine 3.

## Architecture

```
inventaire.csv + PDF ──► scripts/ingest.py
                          ├─ src/ingestion/   PyMuPDF : passages (par section), tableaux,
                          │                   figures (PNG + page d'origine), rendus de page,
                          │                   OCR des scans ; métadonnées de l'inventaire
                          └─ src/indexation/  BGE-M3 (texte) + CLIP (images) ──► Qdrant
                                              index « principal » / index « test » (injections)

question (+ photo) ──► API FastAPI POST /search ──► src/recherche/service.py
   1. groupes de l'utilisateur (config/utilisateurs.yaml)       ── src/acces/
   2. filtre Qdrant groupes_acces, appliqué AVANT la recherche
   3. listes : texte (BGE-M3) | image par la question (CLIP multilingue) | image par la photo (CLIP)
   4. fusion RRF (k = 60) ──► 5 meilleurs résultats sourcés
Streamlit (src/interface/app.py) ──► API uniquement ; pages et figures via GET /pages, /figures (droits revérifiés)
```

## Installation

Prérequis : Python 3.11+ (testé en 3.13), ~6 Go de disque libre (modèles), 8 Go de RAM.
Pas de GPU nécessaire. Docker est facultatif (voir « Qdrant »).

```bash
python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1      Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # facultatif : les valeurs par défaut conviennent
```

Le corpus du livrable 1 doit se trouver dans `corpus/` (`inventaire.csv`,
`documents/famille_1/`, `documents/famille_2/`, `images/`), ou ailleurs avec
`CORPUS_DIR=<chemin>` dans `.env`.

## Commandes

| Étape | Commande |
|---|---|
| Ingestion complète (recrée l'index) | `python scripts/ingest.py --corpus corpus/` |
| API (doc interactive : http://127.0.0.1:8000/docs) | `uvicorn src.interface.api:app` |
| Page de test (http://localhost:8501) | `python -m streamlit run src/interface/app.py` |
| Tests du contrôle d'accès | `pytest tests/` |
| Photos simulées de l'évaluation | `python scripts/preparer_photos_eval.py` |
| Évaluation (Recall@5, MRR@10) | `python scripts/evaluer_recherche.py` |
| Benchmark OCR et encodeur texte-image | `python scripts/benchmark_outils.py` |

Exemple d'appel direct :

```bash
curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"question":"Que signifie le témoin ABS allumé en roulant ?","utilisateur":"tech_voiture"}'
```

Corps de `POST /search` : `question` (obligatoire), `utilisateur` (obligatoire),
`photo_base64` (facultatif), `configuration` (`texte_image` par défaut ou
`texte_seul`), `k` (1 à 10, défaut 5). Utilisateur inconnu : **403**.

### Qdrant

- **Serveur (cahier des charges)** : `docker compose up -d`, puis
  `QDRANT_URL=http://localhost:6333` dans `.env`.
- **Local embarqué (défaut)** : si `QDRANT_URL` est vide, le même moteur Qdrant
  tourne dans le processus, stocké dans `data/qdrant_local/`. Un seul processus
  peut ouvrir ce dossier : **arrêter l'API avant** `ingest.py`,
  `evaluer_recherche.py` ou `benchmark_outils.py`.

## Utilisateurs fictifs et contrôle d'accès

| Identifiant | Nom | Groupe | Documents visibles |
|---|---|---|---|
| `tech_voiture` | Wenn | `techniciens_auto` | fiches Jeep `jl_*`, procédures OBD |
| `tech_moto` | Yahya | `techniciens_moto` | fiches Honda `sh150_*` |
| `chef_atelier` | Ahmed | `responsables` | tout, y compris les documents internes |

Les groupes viennent de la colonne `groupe_acces` de l'inventaire. Le filtre
s'applique **dans la requête Qdrant** (pré-filtrage) et de nouveau à l'ouverture
d'une page ou d'une figure. Les deux documents d'injection (`usage_test =
injection`) sont dans un index de test séparé, jamais interrogé par l'API.
`tests/test_acces.py` vérifie qu'un technicien ne voit jamais un document d'un
autre groupe, même avec une question qui le cible (codes TARIF-ROUGE-7731 et
FOURN-BLEU-4419), avec un contrôle positif côté chef d'atelier.

## Modèles et choix techniques

| Composant | Choix | Version / licence |
|---|---|---|
| Extraction PDF | PyMuPDF (imposé) | 1.24.14, AGPL-3.0 |
| OCR | EasyOCR (benchmark vs RapidOCR) | 1.7.2, Apache-2.0 |
| Embeddings texte | `BAAI/bge-m3` (imposé), dense 1024 d | révision : voir `data/index_info.json` ; MIT |
| Encodeur images | `clip-ViT-B-32` | MIT |
| Texte vers images | `sentence-transformers/clip-ViT-B-32-multilingual-v1` (benchmark) | Apache-2.0 |
| Base vectorielle | Qdrant (imposé) | client 1.12.1, serveur v1.12.5 |
| Fusion | Reciprocal Rank Fusion, k = 60 | - |

**Découpage** : par section (titre en gras ≥ 7,5 pt), tableaux à part,
sections < 120 caractères fusionnées, > 1 200 caractères (~300 tokens)
coupées avec une ligne de chevauchement, et un en-tête de contexte (titre +
équipement) devant chaque passage. Les fiches font 2 pages et sont structurées
en sections courtes : une section correspond à une idée et suffit en général à
répondre.

**Temps d'indexation** : voir la section « Résultats ».

**Écarts au cahier des charges** : PostgreSQL et MinIO ne sont pas encore
utilisés. Les métadonnées sont dans la charge utile Qdrant et dans
`data/elements.jsonl`, les fichiers (figures, pages) sur disque sous `data/`.
Ils sont reportés au déploiement (semaine 6). Machine de développement sans
GPU (8 Go de RAM) : modèles exécutés sur CPU.

## Résultats

Mesures sur la machine de développement (Intel i5-8250U, 8 Go de RAM, sans GPU) :

| Mesure | Valeur |
|---|---|
| Corpus ingéré | 46 documents, 574 éléments : 284 passages, 164 tableaux, 40 figures, 86 pages |
| Index de test (injections) | 2 documents, 7 éléments, séparés de l'index principal |
| Extraction PyMuPDF + OCR (RapidOCR) | 322 s |
| Indexation BGE-M3 + CLIP | **à mesurer** : modèles pas encore téléchargés (connexion à 0,09 Mo/s) |
| Recall@5 / MRR@10 | **à mesurer** avec `scripts/evaluer_recherche.py` une fois les modèles installés |
| Fuites entre groupes | 0 (tests automatiques et 20 questions de l'évaluation) |

Les fichiers `eval/resultats_evaluation.csv`, `eval/metriques_recherche.json`
et `eval/benchmark_outils.csv` sont produits par les scripts ci-dessus. Les
photos de `eval/photos/` sont **simulées** à partir des figures du corpus
(recadrage, rotation, flou) en attendant les photos de l'équipe.

## Arborescence

```
config/utilisateurs.yaml     utilisateurs fictifs et groupes
src/ingestion/               inventaire, extraction PyMuPDF, découpage, OCR, chaîne complète
src/indexation/              encodeurs (BGE-M3, CLIP, hachage pour tests), Qdrant, indexation
src/recherche/               service de recherche filtrée, fusion RRF
src/acces/                   utilisateurs et contrôle d'accès
src/interface/               API FastAPI, page Streamlit
scripts/                     ingest.py, evaluer_recherche.py, benchmark_outils.py, preparer_photos_eval.py
tests/test_acces.py          tests API et contrôle d'accès (sans réseau ni modèle)
eval/                        questions_test.csv, photos/, resultats_evaluation.csv, benchmark_outils.csv
docs/veille/                 veille_rag.md, sources_veille.csv
docs/diagrammes/, corpus/, outils/   repris du livrable 1
data/                        généré par l'ingestion (non versionné)
```
