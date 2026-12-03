# Explication du code de MaintiDoc (livrable 2), fichier par fichier

Ce document explique **ce que fait chaque fichier, pourquoi il existe et comment les
fichiers s'enchaînent**, pour que chaque membre puisse répondre aux questions pendant
la démonstration. Les chiffres cités sont ceux mesurés sur le portable de l'équipe.

---

## 0. Vue d'ensemble en une minute

Le système a deux moments :

1. **L'ingestion** (une fois, `python scripts/ingest.py`, environ 27 minutes) :
   on lit les 46 PDF du corpus, on les découpe en morceaux (passages, tableaux,
   figures, pages), on transforme chaque morceau en **vecteur** (une liste de nombres
   qui résume son sens), et on range tout dans trois bases :
   - **Qdrant** : les vecteurs, pour chercher « ce qui ressemble » à une question ;
   - **PostgreSQL** : les métadonnées (document, page, groupes d'accès…) ;
   - **MinIO** : les images des figures et des pages.

2. **La question** (à chaque recherche, environ 7 secondes) :
   l'utilisateur pose une question dans Streamlit → l'API reçoit la question →
   on vérifie ses droits → on découpe la question en tokens → on la vectorise →
   on cherche dans Qdrant **uniquement parmi les documents autorisés** → on fusionne
   les listes de résultats → on construit une réponse qui cite ses sources.

```
Streamlit (app.py) ──HTTP──► API (api.py) ──► service.py ──► pipeline.py
                                                   │
       requete → droits → tokenisation → vectorisation → recuperation (Qdrant filtré)
                                                   → fusion (RRF) → reponse (citée)
```

---

## 1. Configuration

### `config/utilisateurs.yaml`
Les trois comptes fictifs. Chaque compte a un nom et une liste de **groupes**, qui
doivent correspondre à la colonne `groupe_acces` de l'inventaire :

| Identifiant | Nom | Groupe | Voit |
|---|---|---|---|
| `tech_voiture` | Wenn | `techniciens_auto` | fiches Jeep et procédures OBD |
| `tech_moto` | Yahya | `techniciens_moto` | fiches Honda |
| `chef_atelier` | Ahmed | `responsables` | tout, y compris les documents internes |

Le champ `famille` est seulement informatif : ce sont les groupes qui donnent les droits.

### `.env.example` → `.env`
Toutes les variables de réglage : dossier du corpus (`CORPUS_DIR`), dossier des
données générées (`DATA_DIR`), mode de vectorisation (`MAINTIDOC_ENCODEURS` :
`reels`, `tfidf` ou `hachage`), moteur OCR, adresses de Qdrant, PostgreSQL et MinIO.
`.env.example` est versionné **sans aucun mot de passe** ; `.env` (avec les vrais mots
de passe locaux) est ignoré par git (`.gitignore`).

### `src/config.py`
Lit le `.env` au démarrage et fournit les réglages au reste du code : chemins
(`corpus_dir()`, `data_dir()`), noms des modèles (`BAAI/bge-m3`, `clip-ViT-B-32`,
`clip-ViT-B-32-multilingual-v1`), nombre de candidats par liste (`K_CANDIDATS = 20`)
et constante de fusion (`K_RRF = 60`). Un seul endroit pour changer un réglage.

### `docker-compose.yml`
Lance les trois services du cahier des charges avec `docker compose up -d` :
Qdrant (port 6333), PostgreSQL (5433) et MinIO (9000), tous limités à `127.0.0.1`
(accessibles seulement depuis le PC). Les mots de passe viennent du `.env` : si ils
manquent, Docker refuse de démarrer. L'image MinIO officielle n'étant plus publique,
on utilise celle de Chainguard, épinglée par son empreinte `sha256` (version figée).

### `requirements.txt`
Toutes les bibliothèques avec leur **version exacte** (exigence de reproductibilité).
Particularité : `grpcio-tools` est figé en 1.68 car sa dernière version impose
`protobuf` 7, incompatible avec Streamlit.

---

## 2. Ingestion : des PDF aux éléments (`src/ingestion/`)

### `inventaire.py`
Lit `corpus/inventaire.csv` (livrable 1). Pour chaque document : son identifiant,
son titre, sa version, son équipement, ses groupes d'accès… Les colonnes à plusieurs
valeurs (« techniciens_auto ; responsables ») deviennent des listes, pour pouvoir
filtrer dessus. Le script s'arrête si un fichier cité n'existe pas ou si un document
n'a aucun groupe : un inventaire incohérent ne doit pas produire un index faux.

### `extraction.py`
Le cœur de l'ingestion, avec **PyMuPDF** (imposé). Pour chaque page d'un PDF, il produit
quatre types d'éléments :

| Type | Contenu | Exemple d'identifiant |
|---|---|---|
| `passage` | texte d'une section | `jl_temoin_abs_p1_passage1` |
| `tableau` | tableau détecté (`find_tables`) | `jl_temoin_abs_p2_tableau0` |
| `figure` | photo intégrée au PDF, enregistrée en PNG | `jl_temoin_abs_p1_figure0` |
| `page` | image de la page entière | `jl_temoin_abs_p1_page0` |

Détails importants :
- les en-têtes et pieds de page répétés sont retirés (ils polluent la recherche) ;
- PyMuPDF prend parfois le cadre d'un schéma pour un tableau : on ne garde un tableau
  que s'il a au moins deux rangées de deux cellules remplies ;
- une page sans texte (le document scanné) passe par l'**OCR** ;
- chaque élément reçoit les métadonnées de l'inventaire, un `texte` (affiché) et un
  `texte_indexe` (vectorisé) qui commence par un **en-tête de contexte** :
  « Témoin ABS allumé (Jeep Wrangler JL 2026) (JEEP-WRA-01) ». Sans lui, un passage
  « Procédure » ne dirait pas de quel véhicule il parle ;
- les deux documents piégés (`usage_test = injection`) sont marqués `index = test`.

### `decoupage.py`
Découpe le texte d'une page **selon la structure de la fiche**, pas en blocs fixes :
- un titre de section est repéré par la police (gras et taille ≥ 7,5 pt) ;
- une section de moins de 120 caractères (ex. « PROBLÈME 08 ») est fusionnée avec la suivante ;
- une section de plus de 1 200 caractères (environ 300 tokens) est coupée en fin de
  ligne, avec une ligne de chevauchement pour garder le contexte.

Justification : les fiches font 2 pages en sections courtes (Symptôme, Procédure,
Valeurs de référence…) ; une section = une idée = souvent la réponse entière.

### `ocr.py`
Lit le texte d'une image avec **EasyOCR** ou **RapidOCR** (choix par `OCR_MOTEUR`).
EasyOCR est retenu par le benchmark (15,8 % d'erreurs de caractères contre 19,6 %).
Les modèles sont chargés une seule fois (cache), car leur chargement est lent.

### `pipeline.py`
Enchaîne toute l'ingestion : inventaire → extraction de chaque document →
indexation dans Qdrant → métadonnées dans PostgreSQL → images dans MinIO. Écrit aussi
`data/<mode>/elements.jsonl` (tous les éléments, lisibles) et `index_info.json`
(modèles, versions exactes, nombre d'éléments, durées). C'est ce fichier qui donne le
temps d'indexation cité dans le rapport.

---

## 3. Vectorisation et stockage (`src/indexation/`)

### `encodeurs/base.py`
Le « contrat » commun à tous les encodeurs : `tokeniser(texte)`, `textes(liste)`,
`images(liste)`, `textes_vers_images(liste)`, `ajuster(...)`, et `seuil_abstention`.
Grâce à ce contrat, le reste du code ne sait pas quel modèle tourne derrière.

### `encodeurs/reels.py` (mode du cahier des charges)
- **BGE-M3** pour le texte : vecteurs de 1024 nombres, multilingue, tokenisation en
  sous-mots (« ▁témoin », « ▁AB », « S ») ;
- **CLIP ViT-B/32** pour les images : vecteurs de 512 nombres ;
- **clip-ViT-B-32-multilingual-v1** pour projeter une question **en français** dans
  l'espace des images (le CLIP d'origine ne lit que l'anglais).

Les modèles ne sont chargés qu'au premier usage (le portable n'a que 8 Go de RAM).
`seuil_abstention = 0,52` : sous ce cosinus, le système refuse de répondre. Mesuré :
les questions du corpus donnent ≥ 0,567, les questions hors sujet ou interdites ≤ 0,477.

### `encodeurs/tfidf.py` (mode de secours, sans téléchargement)
La méthode classique vue en cours : normalisation (minuscules, sans accents),
tokenisation en mots sans mots vides, vecteurs TF-IDF (mots seuls et paires de mots)
appris sur le corpus, similarité cosinus. Utile sur un PC sans modèle ; ses résultats
servent de point de comparaison dans le rapport.

### `encodeurs/descripteur_visuel.py`
Pour le mode TF-IDF : décrit une image sans réseau de neurones (histogramme de
couleurs, orientation des contours, petite vignette). Il retrouve une photo de la même
figure, mais ne « comprend » pas l'image comme CLIP.

### `encodeurs/hachage.py`
Encodeurs factices, réservés aux **tests** : rapides, sans modèle ni réseau. Le
contrôle d'accès doit tenir quels que soient les vecteurs, donc on le teste avec eux.

### `encodeurs/__init__.py`
`obtenir_encodeurs()` choisit la famille selon `MAINTIDOC_ENCODEURS` et la garde en
mémoire pour tout le processus.

### `stockage.py`
Tout ce qui touche à **Qdrant** :
- connexion au serveur Docker (`QDRANT_URL`) ou, sans Docker, à un Qdrant local ;
- deux collections par index : `maintidoc_principal_texte` (passages, tableaux) et
  `maintidoc_principal_images` (figures, pages) ;
- chaque figure ou page porte **deux vecteurs nommés** : `image` (CLIP) et `legende`
  (texte de sa légende ou de la page) ;
- un index de champ sur `groupes_acces`, qui accélère le filtre d'accès ;
- les identifiants Qdrant sont des UUID calculés à partir de l'`element_id`.

### `indexer.py`
Encode les éléments par lots de 16 et les écrit dans Qdrant : texte → collection
texte ; figures et pages → collection images (vecteur image + vecteur légende).
Les documents piégés vont dans les collections `maintidoc_test_*`, jamais interrogées.

---

## 4. Stockage des métadonnées et des fichiers (`src/stockage/`)

### `metadonnees.py` (PostgreSQL)
Une table `elements` : identifiant, document, version, page, type, équipement,
famille, **groupes d'accès** (au moins un, contrainte en base), index (principal ou
test), chemin de l'image, et toutes les métadonnées en JSON. L'API y lit les droits
d'un élément avant d'ouvrir son image. Les éléments de l'index de test ne sont jamais
renvoyés.

### `fichiers.py` (MinIO)
Envoie les 126 images (figures et pages) dans un bucket **privé** et les relit à la
demande. Aucun lien public n'est créé : seule l'API, après vérification des droits,
peut lire une image. Vérifié : un accès anonyme direct à MinIO renvoie 403.

Sans Docker, ces deux modules sont désactivés et le système se replie sur la charge
utile Qdrant et le dossier `data/`.

---

## 5. Contrôle d'accès (`src/acces/`)

### `utilisateurs.py`
Lit `config/utilisateurs.yaml` et renvoie un utilisateur (ou rien s'il est inconnu).

### `controle.py`
Trois fonctions, le cœur de la sécurité :
- `groupes_de(utilisateur)` : groupes de l'utilisateur ; inconnu ou sans groupe → refus ;
- `filtre_qdrant(groupes)` : le filtre « `groupes_acces` contient l'un de mes groupes ».
  Il est passé **dans chaque requête Qdrant** : Qdrant l'applique pendant la recherche,
  un document interdit n'est jamais lu ni classé ;
- `peut_consulter(...)` : même règle, utilisée à l'ouverture d'une page ou d'une figure.

---

## 6. La chaîne RAG d'une question (`src/recherche/`)

C'est la partie à savoir expliquer étape par étape.

| Étape | Fichier | Ce qui se passe | Exemple (« Que signifie le témoin ABS allumé ? ») |
|---|---|---|---|
| 1 | `requete.py` | vérifie et nettoie la question (non vide, ≤ 1 000 caractères, configuration et `k` valides) | question acceptée, `k = 5` |
| 2 | `acces/controle.py` | groupes de l'utilisateur → filtre Qdrant | `tech_voiture` → `techniciens_auto` |
| 3 | `tokenisation.py` | découpe la question en tokens avec le tokeniseur du modèle | ▁Que ▁signifie ▁le ▁témoin ▁AB S … |
| 4 | `vectorisation.py` | calcule un vecteur par source : `texte` (BGE-M3), `legende` (BGE-M3), `image_texte` (CLIP multilingue), `photo` (CLIP, si photo) | 1024 et 512 dimensions |
| 5 | `recuperation.py` | interroge Qdrant pour chaque source, **avec le filtre**, 20 candidats chacune | meilleur : `jl_temoin_abs` p.1, cosinus 0,77 |
| 6 | `fusion.py` | fusionne les listes par **RRF** : score = somme de 1 / (60 + rang) | `jl_temoin_abs` en tête |
| 7 | `reponse.py` | choisit les 3 phrases des sources les plus proches de la question et les cite | « Le témoin jaune ABS reste allumé… [jl_temoin_abs, p. 1] » |

### `pipeline.py`
Enchaîne les étapes 2 à 7, chronomètre chacune et renvoie une **trace** (`etapes`)
affichée dans Streamlit (« Comment le RAG a répondu »). Il transmet aussi à la réponse
d'autres passages **des mêmes documents**, pour que la réponse sur l'OBD puisse citer
la version 1 et la version 2.

### `fusion.py` — pourquoi RRF ?
Les scores de BGE-M3 et de CLIP ne sont pas comparables (espaces différents). RRF
n'utilise que les rangs : un élément bien classé dans plusieurs listes monte. k = 60
vient de l'article d'origine (Cormack et al., 2009).

### `reponse.py` — comment la réponse est construite
Pas encore de modèle génératif (prévu en semaine 3) : la réponse est **extractive**.
1. on recolle les phrases coupées par la mise en page du PDF ;
2. on écarte titres, légendes de photos et lignes de traçabilité ;
3. on vectorise chaque phrase et on garde les 3 plus proches de la question ;
4. chaque phrase est suivie de sa citation [document, page].

Elle **refuse de répondre** dans trois cas :
- la question nomme un véhicule auquel l'utilisateur n'a pas accès (voir `famille.py`) ;
- le meilleur passage est sous le seuil (question hors sujet, ex. « recette du tajine ») ;
- aucun document autorisé n'est trouvé.

Elle **avertit** si une source est marquée contradictoire (OBD v1 / v2) ou ambiguë.

### `famille.py`
Détecte le véhicule nommé dans la question (Honda, SH150i, scooter, moto, HSTC,
Smart Key… ou Jeep, Wrangler, voiture, 4x4). Si aucun résultat autorisé ne concerne ce
véhicule, la réponse le dit au lieu de proposer la fiche d'un autre véhicule. Les mots
communs aux deux véhicules (ABS, frein, batterie) ne comptent pas.

### `service.py`
Point d'entrée unique, `rechercher(question, utilisateur, photo)` : construit la
requête, récupère Qdrant et les encodeurs, appelle `pipeline.py`. Utilisé par l'API,
l'évaluation et les tests.

---

## 7. Interfaces (`src/interface/`)

### `api.py` (FastAPI, port 8000)
- `POST /search` : reçoit `question`, `utilisateur`, éventuellement `photo_base64`,
  `configuration` (`texte_image` ou `texte_seul`) et `k`. Renvoie la réponse, les
  citations, les avertissements, les 5 résultats et la trace des étapes.
  Utilisateur inconnu → 403 ; question vide → 422 ; photo de plus de 8 Mo → 413.
- `GET /pages/{document}/{page}` et `GET /figures/{element}` : renvoient l'image
  **après** avoir revérifié les droits (métadonnées dans PostgreSQL, image dans MinIO).
- Documentation interactive : http://127.0.0.1:8000/docs.

### `app.py` (Streamlit, port 8501)
La page de test : choix de l'utilisateur, de la configuration et du nombre de
résultats, champ question, photo facultative. Affiche la réponse, les avertissements,
le panneau des étapes et les 5 sources avec miniatures. Elle passe **toujours par
l'API** : elle n'accède jamais directement aux bases, donc elle ne peut pas contourner
le contrôle d'accès.

---

## 8. Scripts (`scripts/`)

| Script | Rôle |
|---|---|
| `ingest.py` | relance toute l'ingestion depuis le corpus (exigence de la consigne) |
| `evaluer_recherche.py` | pose les 20 questions dans les deux configurations, calcule Recall@5 et MRR@10, détecte les fuites → `eval/resultats_evaluation.csv`, `eval/metriques_recherche.json` |
| `benchmark_outils.py` | compare EasyOCR et RapidOCR, puis CLIP multilingue et CLIP anglais (qualité, temps, mémoire, licence) → `eval/benchmark_outils.csv` |
| `preparer_photos_eval.py` | fabrique les 6 photos de test en dégradant les figures (recadrage, rotation, flou) |
| `construire_rendu.py` | produit le rapport et la veille en PDF et le ZIP Classroom |

---

## 9. Tests (`tests/`, 31 tests, `pytest tests/`)

### `conftest.py`
Construit avant les tests un vrai index Qdrant **en mémoire**, à partir de 8 documents
du vrai corpus (dont les 2 documents internes et 1 document piégé), avec les encodeurs
de hachage : aucun réseau, aucun modèle, quelques secondes.

### `test_acces.py` (contrôle d'accès)
- un technicien qui vise directement un document interdit (codes TARIF-ROUGE-7731,
  FOURN-BLEU-4419, fiche de l'autre véhicule) n'obtient aucun résultat de ce document,
  et le code n'apparaît nulle part ;
- **contrôle positif** : le chef d'atelier, avec la même question, trouve le document
  (preuve que c'est bien le filtre qui l'a caché) ;
- un « espion » vérifie que chaque requête Qdrant reçoit le filtre des groupes ;
- les documents piégés ne sont pas dans l'index principal ;
- l'ouverture d'une page ou d'une figure interdite renvoie 403.

### `test_rag.py` (étapes du RAG)
Présence de chaque étape dans la trace, réponse citée uniquement depuis des sources
autorisées, avertissement de contradiction, photo prise en compte, refus d'une question
vide, recollage des phrases, abstention sous le seuil, refus d'une question moto posée
par le technicien voiture, tokenisation TF-IDF et descripteur visuel.

---

## 10. Évaluation et documents (`eval/`, `docs/`)

- `eval/questions_test.csv` : les 20 questions (6 avec photo, 3 ambiguës, 1 contradictoire,
  1 accès refusé) et les éléments attendus (document + page).
- `eval/photos/` : les 6 photos de test (simulées) ; `eval/ocr_reference/` : la
  transcription du scan, référence du benchmark OCR.
- `eval/resultats_evaluation.csv`, `eval/metriques_recherche.json` : résultats BGE-M3 + CLIP ;
  `eval/tfidf/` : les mêmes en mode TF-IDF, pour comparaison.
- `eval/benchmark_outils.csv` : les deux benchmarks ; `eval/captures/` : les 3 captures.
- `docs/rapport/rapport_L2.md` : le rapport (converti en PDF par `construire_rendu.py`).
- `docs/veille/` : la veille et ses 10 sources.
- `docs/GUIDE_DEMONSTRATION.md` : le déroulé de la démonstration.

## 11. Résultats à retenir

| Configuration | Recall@5 | MRR@10 | Fuites |
|---|---|---|---|
| Texte seul (BGE-M3) | 1,000 | 0,947 | 0 |
| Texte + images (RRF) | 0,947 | 0,815 | 0 |

Les images n'améliorent pas le score sur ce jeu de questions (elles prennent des places
du top 5 aux passages qui contiennent la réponse), mais la photo place la bonne figure
au rang 1 quand la question seule est ambiguë. Les scores sont flatteurs : questions
écrites à partir des fiches, photos simulées.
