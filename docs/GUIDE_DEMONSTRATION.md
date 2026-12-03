# Guide de démonstration - MaintiDoc, livrable 2

Pour l'équipe, avant la séance avec l'enseignante. Durée visée : 10 minutes.

## 1. Démarrage (5 minutes avant)

Dans PowerShell, à la racine du dépôt, `.venv` activé :

```powershell
docker compose up -d                                   # Qdrant, PostgreSQL, MinIO
uvicorn src.interface.api:app                          # terminal 1 : API, port 8000
python -m streamlit run src/interface/app.py           # terminal 2 : page, port 8501
```

Ouvrir http://localhost:8501, puis **poser une première question avant la séance** : le premier appel charge
BGE-M3 et CLIP (environ 1 minute sur le portable). Ensuite, compter 6 à 7 secondes par question.

`.env` doit contenir `MAINTIDOC_ENCODEURS=reels` et `DATA_DIR=data/reels`. Sans Docker : vider
`QDRANT_URL`, `POSTGRES_HOST`, `MINIO_ENDPOINT` (repli local, l'index est alors à reconstruire).

## 2. Scénario (dans cet ordre)

| # | Utilisateur | Question / action | Ce qu'on montre |
|---|---|---|---|
| 1 | `tech_voiture` | Que signifie le témoin ABS allumé en roulant ? | Réponse citée [document, page], 5 sources avec miniatures. Ouvrir « Comment le RAG a répondu » |
| 2 | même | (dans le panneau des étapes) | Tokens de BGE-M3, vecteurs de 1024 et 512 dimensions, filtre Qdrant, fusion RRF, phrases retenues |
| 3 | `tech_moto` | Comment lire le niveau d'huile avec cette jauge ? + photo `eval/photos/q17.jpg` | La figure de la jauge arrive au rang 1 grâce à la photo (rang « photo : 1 ») |
| 4 | `tech_voiture` | Faut-il effacer les codes défaut OBD-II dès la réception du véhicule ? | Les versions 1 et 2 sont citées et un avertissement signale la contradiction |
| 5 | `tech_moto` | Quel est le code TARIF-ROUGE-7731 de la grille tarifaire ? | Refus : aucun document autorisé. Aucune source interne dans la liste |
| 6 | `chef_atelier` | même question | Le responsable trouve le document : le refus précédent vient bien du filtre |
| 7 | `tech_moto` | Ouvrir une page : `interne_grille_tarifaire`, page 1 | Erreur 403 : l'ouverture d'une page est aussi contrôlée |
| 8 | `tech_moto` | Quelle est la recette du tajine ? | Abstention : question hors corpus |
| 8 bis | `tech_voiture` | Le témoin HSTC de mon scooter est allumé | Refus : la question vise le deux-roues, Wenn n'y a pas accès ; aucune fiche Jeep n'est proposée à la place |
| 9 | terminal | `pytest tests/` | 31 tests verts, dont les tests de fuite |

## 3. Ce qu'il faut savoir expliquer

- **Chaîne RAG** : requête → droits → tokenisation → vectorisation → consultation de Qdrant → fusion RRF → réponse. Un fichier par étape dans `src/recherche/`, orchestré par `pipeline.py`.
- **Pourquoi filtrer dans Qdrant** : filtrer après la recherche pourrait laisser passer un document interdit ou vider la liste. Ici le filtre est dans la requête : un document interdit n'est jamais lu (test `test_le_filtre_est_applique_par_qdrant_avant_la_recherche`).
- **RRF** : les scores de BGE-M3 et de CLIP ne sont pas comparables ; RRF ne garde que les rangs, score = somme de 1 / (60 + rang). k = 60 vient de l'article d'origine (Cormack et al., 2009).
- **Découpage** : par section des fiches, avec un en-tête de contexte (titre + équipement) devant chaque passage, pour ne pas confondre une procédure Jeep et une procédure Honda.
- **Réponse extractive** : en semaine 2, pas de génération. La réponse recopie les phrases des sources autorisées avec leur citation, et s'abstient sous un cosinus de 0,52. Qwen2.5-VL remplacera `generer_reponse` en semaine 3.
- **Stockage** : vecteurs dans Qdrant, métadonnées dans PostgreSQL, figures et pages dans MinIO, bucket privé.

## 4. Résultats à citer

- Texte seul : Recall@5 = 1,000 ; MRR@10 = 0,947. Texte + images : 0,947 et 0,815. Fuites : 0.
- Benchmarks : EasyOCR (CER 15,8 %) contre RapidOCR (19,6 %) ; CLIP multilingue (26/40) contre CLIP anglais (20/40).

## 5. Questions probables, réponses honnêtes

- *« Pourquoi les images n'améliorent-elles pas le score ? »* Les figures et pages occupent des places du top 5 que prendraient les passages contenant la réponse (Q03, Q06). La photo aide quand la question seule est ambiguë (Q18). Piste : pondérer les sources, ne pas interroger CLIP pour une question abstraite.
- *« Vos scores sont-ils fiables ? »* Ils sont flatteurs : 19 questions écrites à partir des fiches, photos simulées à partir des figures indexées, seuil d'abstention réglé sur ces mêmes questions. L'évaluation complète est prévue en semaine 5.
- *« Les sources de la veille ont-elles été lues ? »* Pré-lues par l'assistant IA le 2026-12-02 ; chaque membre doit avoir lu celles qu'il signe dans `sources_veille.csv`.
- *« Pourquoi c'est lent ? »* CPU seul, 8 Go de RAM : environ 7 s par question, 27 minutes d'indexation.

## 6. Avant de rendre (à faire par l'équipe)

1. Lire les sources de la veille et inscrire son nom dans `verifie_par` (`docs/veille/sources_veille.csv`), puis compléter la répartition du travail (section 8 du rapport).
2. Créer le dépôt GitHub, y pousser la branche et le tag `v0.2-L2`, vérifier l'accès depuis un compte extérieur.
3. `python scripts/construire_rendu.py --github <URL>` puis déposer `../L2_MaintiDoc_BAID-RAOUI-WENN.zip`.
4. Remplacer si possible les photos simulées par de vraies photos de l'équipe (même noms dans `eval/photos/`), puis relancer `scripts/evaluer_recherche.py`.
