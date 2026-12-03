# MaintiDoc - équipe BAID-RAOUI-WENN (livrable 2 : RAG multimodal)

Assistant documentaire pour techniciens de maintenance (Jeep Wrangler JL 2026 et
Honda SH150i 2020-2024). Le livrable 2 couvre **l'ingestion**, **l'indexation
texte et images**, **la recherche multimodale** et **le contrôle d'accès**.
Une question (avec ou sans photo) suit une chaîne RAG complète :
tokenisation → vectorisation → consultation de Qdrant (filtrée par groupe) →
fusion RRF → réponse **extractive citée** (document, page), uniquement à partir
des documents que l'utilisateur a le droit de consulter. La génération par le
modèle vision-langage (Qwen2.5-VL) est prévue en semaine 3.

## Équipe

| Membre | Rôle au livrable 2 |
|---|---|
| Yahya BAID | Famille deux-roues (Honda SH150i) : questions et photos moto, vérification des réponses `sh150_*`, benchmark OCR |
| Ahmed RAOUI | Partie commune : inventaire, documents de test, contrôle d'accès, PostgreSQL et MinIO, évaluation, veille |
| Wenn BOUKA | Famille voiture (Jeep Wrangler JL) : questions et photos voiture, vérification des réponses `jl_*`, interface et API |

Explication détaillée du code : `docs/EXPLICATION_DU_CODE.md`.

## La chaîne RAG, fichier par fichier

```
                    INGESTION (scripts/ingest.py, une fois)
inventaire.csv + 46 PDF
   │ src/ingestion/inventaire.py   métadonnées (groupes d'accès, version, équipement…)
   │ src/ingestion/extraction.py   PyMuPDF : passages, tableaux, figures (PNG), pages
   │ src/ingestion/ocr.py          OCR des scans (EasyOCR ou RapidOCR)
   │ src/ingestion/decoupage.py    découpage par section + en-tête de contexte
   │ src/indexation/encodeurs/     tokenisation + vectorisation (BGE-M3/CLIP ou TF-IDF)
   ▼ src/indexation/indexer.py     écriture dans Qdrant (src/indexation/stockage.py)
 Qdrant : maintidoc_principal_texte | maintidoc_principal_images (+ index « test » séparé)

                    REQUÊTE (POST /search, à chaque question)
 utilisateur + question (+ photo)
   1 src/recherche/requete.py        validation, normalisation
   2 src/acces/controle.py           groupes de l'utilisateur → filtre Qdrant
   3 src/recherche/tokenisation.py   tokens de la question
   4 src/recherche/vectorisation.py  un vecteur par source (texte, légende, image, photo)
   5 src/recherche/recuperation.py   recherches Qdrant AVEC le filtre (pré-filtrage)
   6 src/recherche/fusion.py         Reciprocal Rank Fusion (k = 60) → 5 meilleurs
   7 src/recherche/reponse.py        phrases extraites des sources + citations + avertissements
   ▼ src/recherche/pipeline.py       orchestre 1 à 7 et renvoie la trace de chaque étape
 src/interface/api.py (FastAPI)  ◄──  src/interface/app.py (Streamlit)
```

## Installation

Prérequis : Python 3.11+ (testé en 3.13). Pas de GPU nécessaire.

```bash
python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1      Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Dans `.env`, `CORPUS_DIR` indique le dossier du corpus du livrable 1
(`inventaire.csv`, `documents/famille_1/`, `documents/famille_2/`, `images/`),
par défaut `corpus/`.

### Deux modes de vectorisation (`MAINTIDOC_ENCODEURS`)

| Mode | Texte | Images | Quand l'utiliser |
|---|---|---|---|
| `reels` | BGE-M3 (1024 d) | CLIP ViT-B/32 + texte multilingue (512 d) | cahier des charges ; ~3,5 Go de modèles téléchargés au premier lancement |
| `tfidf` | TF-IDF appris sur le corpus (unigrammes + bigrammes) | descripteur visuel (couleurs, contours) ; figures retrouvées aussi par leur légende | poste sans GPU, disque ou réseau limités : aucun téléchargement |

Pour changer de mode : `MAINTIDOC_ENCODEURS` et un `DATA_DIR` par mode
(`data/tfidf`, `data/reels`), puis relancer l'ingestion (les collections Qdrant
sont recréées). Les résultats officiels sont mesurés en mode `reels`.
Un troisième mode, `hachage`, sert uniquement aux tests automatiques.

## Commandes

| Étape | Commande |
|---|---|
| Ingestion complète (recrée l'index) | `python scripts/ingest.py` |
| API (doc interactive : http://127.0.0.1:8000/docs) | `uvicorn src.interface.api:app` |
| Page de test (http://localhost:8501) | `python -m streamlit run src/interface/app.py` |
| Tests (contrôle d'accès et étapes du RAG) | `pytest tests/` |
| Photos simulées de l'évaluation | `python scripts/preparer_photos_eval.py` |
| Évaluation (Recall@5, MRR@10) | `python scripts/evaluer_recherche.py` |
| Benchmark OCR et recherche de figures | `python scripts/benchmark_outils.py` |

Exemple d'appel direct :

```bash
curl -X POST http://127.0.0.1:8000/search -H "Content-Type: application/json" \
  -d '{"question":"Que signifie le témoin ABS allumé en roulant ?","utilisateur":"tech_voiture"}'
```

Corps de `POST /search` : `question` et `utilisateur` (obligatoires),
`photo_base64` (facultatif), `configuration` (`texte_image` par défaut, ou
`texte_seul`), `k` (1 à 10, défaut 5). Réponse : `reponse` (texte cité),
`citations`, `avertissements`, `resultats` (document, page, type d'élément,
extrait, miniature, score RRF), `etapes` (trace des 7 étapes). Utilisateur
inconnu : **403**. Question vide : **422**.

### Qdrant

- **Local embarqué (défaut)** : si `QDRANT_URL` est vide, le moteur Qdrant
  tourne dans le processus, stocké dans `data/qdrant_local/`. Un seul processus
  à la fois : **arrêter l'API avant** `ingest.py`, `evaluer_recherche.py` ou
  `benchmark_outils.py`.
- **Serveur (cahier des charges)** : `docker compose up -d` lance Qdrant, PostgreSQL
  (métadonnées) et MinIO (images), puis dans `.env` : `QDRANT_URL`, `POSTGRES_HOST`,
  `MINIO_ENDPOINT` et des mots de passe choisis par vous (jamais versionnés).

## Utilisateurs fictifs et contrôle d'accès

| Identifiant | Nom | Groupe | Documents visibles |
|---|---|---|---|
| `tech_voiture` | Wenn | `techniciens_auto` | fiches Jeep `jl_*`, procédures OBD |
| `tech_moto` | Yahya | `techniciens_moto` | fiches Honda `sh150_*` |
| `chef_atelier` | Ahmed | `responsables` | tout, y compris les documents internes |

Les groupes viennent de la colonne `groupe_acces` de l'inventaire. Le filtre
est appliqué **dans chaque requête Qdrant** (pré-filtrage) et de nouveau à
l'ouverture d'une page ou d'une figure (`GET /pages`, `GET /figures`). Les deux
documents d'injection (`usage_test = injection`) sont dans un index de test
séparé, jamais interrogé par l'API. `tests/test_acces.py` vérifie qu'un
technicien ne voit jamais un document d'un autre groupe, même avec une
question qui le cible (codes TARIF-ROUGE-7731 et FOURN-BLEU-4419).

## Choix techniques

| Composant | Choix | Version / licence |
|---|---|---|
| Extraction PDF | PyMuPDF (imposé) | 1.24.14, AGPL-3.0 |
| OCR | EasyOCR, retenu face à RapidOCR (`eval/benchmark_outils.csv`) | 1.7.2, Apache-2.0 |
| Texte (mode reels) | `BAAI/bge-m3` (imposé) | MIT |
| Images (mode reels) | `clip-ViT-B-32` + `clip-ViT-B-32-multilingual-v1` | MIT / Apache-2.0 |
| Texte (mode tfidf) | TF-IDF scikit-learn, vocabulaire appris sur le corpus | 1.9.1, BSD-3 |
| Base vectorielle | Qdrant (imposé) | client 1.12.1, serveur v1.12.5 |
| Fusion | Reciprocal Rank Fusion, k = 60 | - |

**Découpage** : par section (titre en gras ≥ 7,5 pt), tableaux à part,
sections < 120 caractères fusionnées, > 1 200 caractères (~300 tokens) coupées
avec une ligne de chevauchement, et en-tête de contexte (titre + équipement)
devant chaque passage. Les fiches font 2 pages et sont structurées en sections
courtes : une section correspond à une idée et suffit en général à répondre.

**Écarts au cahier des charges** (justifiés dans le rapport) :
- image MinIO : `minio/minio` n'est plus distribuée publiquement ; image Chainguard
  épinglée par empreinte dans `docker-compose.yml` ;
- sans Docker, repli automatique : Qdrant local, métadonnées dans la charge utile,
  images sous `data/` (laisser `POSTGRES_HOST` et `MINIO_ENDPOINT` vides).

## Résultats

Poste de mesure : Intel i5-8250U, 8 Go de RAM, sans GPU. Mode `reels` (BGE-M3 + CLIP).

| Mesure | Valeur |
|---|---|
| Corpus indexé | 46 documents, 575 éléments (285 passages, 164 tableaux, 40 figures, 86 pages), dont 8 dans l'index de test |
| Temps d'indexation | 1 599 s : extraction et OCR 264 s, BGE-M3 761 s, CLIP 551 s (`data/reels/index_info.json`) |
| Révisions des modèles | bge-m3 `5617a9f`, clip-ViT-B-32 `327ab67`, clip-ViT-B-32-multilingual-v1 `58edf8c` |
| Texte seul | Recall@5 = 1,000 ; MRR@10 = 0,947 |
| Texte + images (RRF) | Recall@5 = 0,947 ; MRR@10 = 0,815 |
| Fuites entre groupes | 0 sur 20 questions x 2 configurations ; 31 tests automatiques verts |
| OCR (benchmark) | EasyOCR retenu : CER 15,8 % contre 19,6 % pour RapidOCR |
| Texte vers image (benchmark) | CLIP multilingue retenu : 26/40 figures dans le top 5 contre 20/40 pour le CLIP anglais |

Fichiers : `eval/metriques_recherche.json`, `eval/resultats_evaluation.csv`,
`eval/benchmark_outils.csv`, `eval/captures/`, et la comparaison TF-IDF dans `eval/tfidf/`.
Analyse et limites : `docs/rapport/rapport_L2.md`. Démonstration : `docs/GUIDE_DEMONSTRATION.md`.

Rendu Classroom : `python scripts/construire_rendu.py --github <URL du dépôt>` produit
`../L2_MaintiDoc_BAID-RAOUI-WENN.zip` (rapport et veille en PDF, README, Résultats).

## Arborescence

```
config/utilisateurs.yaml       utilisateurs fictifs et groupes
src/config.py                  paramètres (.env)
src/ingestion/                 inventaire, extraction PyMuPDF, OCR, découpage, chaîne d'ingestion
src/indexation/encodeurs/      base, reels (BGE-M3, CLIP), tfidf, descripteur visuel, hachage
src/indexation/                stockage Qdrant, indexation
src/recherche/                 requete, tokenisation, vectorisation, recuperation, fusion, reponse, pipeline, service
src/acces/                     utilisateurs, contrôle d'accès
src/interface/                 API FastAPI, page Streamlit
scripts/                       ingest, evaluer_recherche, benchmark_outils, preparer_photos_eval
tests/                         test_acces.py (fuites), test_rag.py (étapes du RAG)
eval/                          questions_test.csv, photos/, ocr_reference/, résultats
docs/                          veille/
data/                          généré par l'ingestion (non versionné)
```
