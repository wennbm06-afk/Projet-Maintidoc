# MaintiDoc — Livrable 2 : RAG multimodal (ingestion, recherche, contrôle d'accès)

**Équipe BAID-RAOUI-WENN** : Yahya BAID, Ahmed RAOUI, Wenn BOUKA — Module IA générative multimodale, EMSI, 2026.

> Rédigé par l'équipe, avec l'aide d'un assistant IA pour la mise en forme, comme au livrable 1. Les mesures viennent des scripts du dépôt ; les fichiers cités sont dans le dossier Résultats du rendu.

## 1. Architecture et écarts par rapport au livrable 1

Une question (texte, photo facultative) suit une chaîne en sept étapes, un module Python par étape :

| Étape | Module | Rôle |
|---|---|---|
| 1. Requête | `src/recherche/requete.py` | validation, normalisation |
| 2. Droits | `src/acces/controle.py` | groupes de l'utilisateur → filtre Qdrant |
| 3. Tokenisation | `src/recherche/tokenisation.py` | sous-mots de BGE-M3 (affichés) |
| 4. Vectorisation | `src/recherche/vectorisation.py` | un vecteur par source : texte, légende, image, photo |
| 5. Consultation | `src/recherche/recuperation.py` | recherches Qdrant filtrées par groupe |
| 6. Fusion | `src/recherche/fusion.py` | Reciprocal Rank Fusion, k = 60 |
| 7. Réponse | `src/recherche/reponse.py` | phrases extraites des sources, citées, avec abstention |

L'ingestion (`scripts/ingest.py`) lit l'inventaire, extrait les PDF, vectorise et écrit dans Qdrant (vecteurs), PostgreSQL (métadonnées) et MinIO (images), lancés par `docker-compose.yml`. L'API FastAPI (`POST /search`, `GET /pages`, `GET /figures`) et la page Streamlit complètent l'ensemble.

**Écarts au livrable 1**, avec leur justification :

- *Index* : le L1 proposait ChromaDB ou FAISS ; nous utilisons Qdrant, imposé par le cahier des charges et capable de filtrer pendant la recherche.
- *Réponse* : extractive (phrases recopiées des sources, avec citation) en attendant Qwen2.5-VL en semaine 3. Elle ne peut citer qu'un document autorisé.
- *Utilisateurs* : trois comptes fictifs (`tech_voiture`, `tech_moto`, `chef_atelier`), groupes repris de la colonne `groupe_acces` de l'inventaire.
- *Inventaire* : inchangé. La colonne `verifie_par` indique encore « relecture en cours » ; les documents sont indexés malgré tout, ce qui reste à régulariser.
- *Mode de secours* : une vectorisation TF-IDF (`MAINTIDOC_ENCODEURS=tfidf`) permet de faire tourner le système sans télécharger les 3,3 Go de modèles. Elle n'est pas utilisée pour les résultats de ce rapport, sauf comparaison explicite.

## 2. Résumé de la veille

La veille (document séparé, 10 sources ouvertes le 2026-12-02) justifie cinq décisions appliquées dans le code :
découpage selon la structure des fiches [S8] ; en-tête de contexte devant chaque passage, inspiré de [S5] ;
fusion par rangs RRF avec k = 60 [S2] ; filtrage par groupe dans la base vectorielle, Qdrant filtrant pendant
la recherche [S3] ; documents piégés isolés dans un index séparé, contenus externes traités comme des données [S9].
Sont reportés en semaine 5 : recherche hybride avec vecteurs creux, reclassement, évaluation de la génération [S7].
ColPali [S6] est écarté faute de GPU.

## 3. Choix d'ingestion

- **Extraction** (PyMuPDF) : texte, tableaux (`find_tables`), photos intégrées, rendu de chaque page. En-têtes et pieds de page répétés sont retirés ; les cadres de schémas pris pour des tableaux sont écartés (au moins deux rangées de deux cellules remplies).
- **OCR** : le seul document scanné (`bulletin_technique_piege_scan`) passe par EasyOCR, retenu par benchmark (section 4).
- **Découpage** : par section, détectée par la police (gras, au moins 7,5 pt). Une section de moins de 120 caractères est fusionnée avec la suivante ; au-delà de 1 200 caractères (environ 300 tokens), elle est coupée avec une ligne de chevauchement. Les fiches font deux pages et sont organisées en sections courtes : une section correspond à une idée et suffit en général à répondre, alors qu'un bloc fixe couperait les tableaux.
- **Métadonnées** (reprises de l'inventaire) : `document_id`, `version`, `page`, `element_id`, `type_element`, `equipement_id`, `famille`, `groupes_acces`, `usage_test`, `format`.
- **Conservation des originaux** : chaque figure est enregistrée en PNG avec sa page d'origine, dans MinIO, pour le modèle vision-langage de la semaine 3.

Résultat : 46 documents, 575 éléments (285 passages, 164 tableaux, 40 figures, 86 pages), dont 8 éléments dans l'index de test.

Exemple d'élément indexé (tableau de `jl_temoin_abs`, page 2) :

```json
{"element_id": "jl_temoin_abs_p2_tableau0", "document_id": "jl_temoin_abs",
 "version": "v1.0 (2026-11)", "page": 2, "type_element": "tableau",
 "equipement_id": ["JEEP-WRA-01"], "famille": ["voiture"],
 "groupes_acces": ["techniciens_auto", "responsables"], "usage_test": "normal",
 "section": "Valeurs de référence (Wrangler JL 2026)",
 "texte": "Élément | Valeur | Source\nDurée de l'autotest | Jusqu'à 4 secondes | OM p. 138 ..."}
```

## 4. Indexation, recherche et benchmarks

| Rôle | Modèle (révision Hugging Face) | Dimension |
|---|---|---|
| Texte | `BAAI/bge-m3` (5617a9f) | 1024 |
| Images | `clip-ViT-B-32` (327ab67) | 512 |
| Question vers images | `clip-ViT-B-32-multilingual-v1` (58edf8c) | 512 |

Chaque figure et chaque page porte deux vecteurs nommés dans Qdrant : `image` (CLIP) et `legende` (BGE-M3 sur sa légende ou le texte de la page). Une question interroge quatre sources (texte, légende, image par la question, image par la photo), fusionnées par RRF.

**Temps d'indexation** (i5-8250U, 8 Go de RAM, sans GPU) : 1 599 s au total, dont 264 s d'extraction et d'OCR, 761 s de vectorisation BGE-M3 et 551 s pour CLIP.

**Benchmarks** (mêmes données, même machine, `eval/benchmark_outils.csv`) :

| Composant | Option | Qualité | Temps | Mémoire | Licence | Décision |
|---|---|---|---|---|---|---|
| OCR | EasyOCR | CER 13,9 % sur le scan ; 15,8 % sur 5 pages | 459 s | 3,04 Go | Apache-2.0 | Retenu |
| OCR | RapidOCR | CER 32,8 % sur le scan ; 19,6 % sur 5 pages | 90 s | 0,88 Go | Apache-2.0 | Écarté |
| Texte-image | CLIP + texte multilingue | question → figure : 26/40 top 5 (14 au rang 1) | 38 s | 1,09 Go | MIT + Apache-2.0 | Retenu |
| Texte-image | CLIP d'origine (texte anglais) | question → figure : 20/40 top 5 (10 au rang 1) | 27 s | 1,05 Go | MIT | Écarté |

Le CER compte aussi les différences d'ordre de lecture avec la référence : il majore l'erreur réelle. RapidOCR perd les espaces sur le scan. Pour la recherche par photo, les deux options partagent le même encodeur d'images et retrouvent 40/40 figures dans le top 5 (35 au rang 1).

## 5. Contrôle d'accès

- Le filtre `groupes_acces ∈ groupes de l'utilisateur` est passé à **chaque** requête Qdrant : Qdrant l'applique pendant la recherche, un document interdit n'est jamais lu ni classé.
- `GET /pages` et `GET /figures` revérifient les droits (métadonnées lues dans PostgreSQL) avant de lire l'image dans MinIO, dont le bucket refuse l'accès anonyme.
- Les deux documents piégés sont dans un index séparé, jamais interrogé par l'API.
- Question sur un véhicule non autorisé (ex. « témoin HSTC du scooter » posée par un technicien voiture) : refus explicite, au lieu de répondre avec la fiche la plus proche de l'autre véhicule (`src/recherche/famille.py`).
- Utilisateur inconnu : 403 ; question vide : 422.

**Tests automatiques** (`pytest tests/`, 31 tests, tous verts) : quatre tests de fuite posent une question qui vise directement un document interdit (codes TARIF-ROUGE-7731 et FOURN-BLEU-4419, fiche de l'autre famille) et vérifient qu'aucun résultat ni la réponse n'en contient ; un contrôle positif montre que le chef d'atelier retrouve ces documents ; un espion vérifie que le filtre est transmis à Qdrant ; des tests couvrent l'ouverture des pages et figures. Sur les 20 questions de l'évaluation, dans les deux configurations : **0 fuite**.

## 6. Résultats de l'évaluation

20 questions (6 avec photo, 3 ambiguës, 1 contradictoire, 1 accès refusé), éléments attendus annotés en `document_id` + page. Les 19 questions qui attendent un document entrent dans les métriques.

| Configuration | Recall@5 | MRR@10 | Recall@5 (questions photo) | Fuites | Temps moyen |
|---|---|---|---|---|---|
| Texte seul (BGE-M3) | **1,000** | **0,947** | 1,000 | 0 | 7,2 s |
| Texte + images (RRF) | 0,947 | 0,815 | 1,000 | 0 | 5,7 s |
| *Pour comparaison : TF-IDF, texte seul* | 1,000 | 0,892 | 1,000 | 0 | 0,5 s |
| *TF-IDF, texte + images* | 0,947 | 0,882 | 0,833 | 0 | 0,1 s |

**Les images n'améliorent pas ces chiffres.** Les figures et pages, plus nombreuses dans les listes visuelles, prennent des places du top 5 aux passages textuels, qui contiennent la réponse. Le bénéfice des images se voit ailleurs : la photo place la bonne figure au rang 1 (Q18).

**Analyse de trois échecs**

| Question | Résultat obtenu | Cause probable | Piste de correction |
|---|---|---|---|
| Q03 « Quelle huile pour le moteur 3.6L et quelle capacité ? » | Texte + images : premier bon élément au rang 7 (rang 1 en texte seul) | Les listes visuelles placent en tête les figures et la page du compartiment moteur, qui ne contiennent pas le chiffre demandé | Pondérer les sources dans RRF selon la question ; garder au moins trois passages textuels dans le top 5 |
| Q06 « Faut-il effacer les codes OBD-II à la réception ? » | Texte + images : rang 4, derrière des pages de vidange et d'usure des pneus | Question abstraite sans contenu visuel : CLIP renvoie des pages au hasard, que RRF remonte | Ne pas interroger CLIP quand la question ne décrit rien de visible ; seuil de similarité minimal par source |
| Q18 « Le liquide de refroidissement est sous ce repère » | Texte seul : rang 2, la fiche du liquide de frein passe devant | Les deux fiches partagent « niveau », « liquide », « repère » ; sans la photo, la question est ambiguë | La configuration avec photo trouve la bonne fiche au rang 1 ; demander une photo ou une précision dans ce cas |

**Limites** : 19 questions rédigées par l'équipe à partir des fiches (vocabulaire proche, ce qui avantage aussi le TF-IDF) ; photos simulées à partir des figures indexées (recadrage, rotation, flou), à remplacer par de vraies photos ; seuil d'abstention (cosinus 0,52) réglé sur ces mêmes questions et sur 12 questions hors corpus.

**Bonus** : Recall@5 et MRR@10 sont calculés par `scripts/evaluer_recherche.py` (`eval/metriques_recherche.json`).

<div style="page-break-before: always"></div>

## 7. Captures d'écran

![Recherche texte : réponse citée, utilisateur tech_voiture](captures/recherche_texte.png)

<div style="page-break-before: always"></div>

![Recherche avec photo : la figure de la jauge d'huile au rang 1](captures/recherche_photo.png)

<div style="page-break-before: always"></div>

![Accès refusé : tech_moto demande le code de la grille tarifaire interne](captures/acces_refuse.png)

## 8. Difficultés et répartition du travail

**Difficultés** : poste sans GPU et 8 Go de RAM (indexation de 27 minutes, réponse en 6 à 7 s) ; connexion lente et certificat TLS non reconnu par Python, contourné en utilisant le magasin de certificats de Windows, la vérification restant active ; image MinIO retirée de Docker Hub (remplacée par l'image Chainguard, épinglée par empreinte) ; tableaux et schémas mal distingués par l'extraction ; phrases coupées par la mise en page, recollées avant la réponse.

**Répartition** :

| Membre | Contribution au livrable 2 |
|---|---|
| Yahya BAID | Famille deux-roues (Honda SH150i) : questions moto du jeu d'évaluation, photos de test moto, vérification des réponses et des citations sur les fiches `sh150_*`, benchmark OCR |
| Ahmed RAOUI | Partie commune : inventaire et documents de test, contrôle d'accès et tests de fuite, PostgreSQL et MinIO, évaluation (Recall@5, MRR@10), veille |
| Wenn BOUKA | Famille voiture (Jeep Wrangler JL) : questions voiture du jeu d'évaluation, photos de test voiture, vérification des réponses sur les fiches `jl_*` et `proc_*`, interface Streamlit et intégration de l'API |
