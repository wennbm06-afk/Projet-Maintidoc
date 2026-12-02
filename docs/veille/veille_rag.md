# Veille sur les bonnes pratiques RAG - MaintiDoc (livrable 2)

> **Statut : à signer par l'équipe.** Document préparé avec un assistant IA (Claude),
> qui a ouvert les 10 sources le 2026-12-02 (S1, S6, S7 : résumé seulement ; S4, S10 :
> en partie). La consigne exige une lecture par un membre, qui inscrit son nom dans
> `verifie_par`. Les décisions décrivent ce qui est codé dans le dépôt.

## 1. Méthode

- **Questions posées** : quelle taille de passage pour des fiches de 2 pages ?
  Comment retrouver une figure à partir d'une question en français ? Comment
  fusionner des résultats texte et image dont les scores ne sont pas
  comparables ? Où appliquer le filtrage par groupe pour qu'aucune fuite ne soit
  possible ? Comment mesurer la recherche avec peu de questions ?
- **Outils** : documentation officielle (Qdrant, PyMuPDF, Sentence-Transformers),
  articles arXiv, assistant IA pour proposer des pistes et un premier plan.
- **Période** : semaine 2 (fin novembre 2026).

## 2. Fiches thématiques

### 2.1 Découpage des documents

- **Problème** : un passage trop long dilue l'information (le vecteur moyenne
  plusieurs idées) ; trop court, il perd le contexte (« Procédure » sans dire
  de quel véhicule).
- **Approches courantes** : blocs de taille fixe avec chevauchement ; découpage
  selon la structure du document [S8] (qui conseille aussi de reformater les tableaux) ; ajout d'un contexte au
  passage avant l'indexation : selon [S5], les échecs du top 20 passent de 5,7 % à 3,7 %
  (mesure de l'éditeur, sur ses propres données).
- **Avantages / limites** : la taille fixe est simple mais coupe au milieu des
  tableaux ; la structure suit la logique du document mais dépend de la mise en
  page ; le contexte ajouté améliore la recherche mais allonge les textes.
- **Retenu pour MaintiDoc** : découpage **par section** (titres repérés à la
  police : gras, ≥ 7,5 pt), tableaux extraits à part avec `find_tables` [S10],
  sections < 120 caractères fusionnées, > 1 200 caractères coupées avec une
  ligne de chevauchement, et **en-tête de contexte** (titre de la fiche +
  `equipement_id`) devant chaque passage. Raison : toutes les fiches du corpus
  ont la même structure en sections et tableaux numérotés.

### 2.2 Recherche hybride et fusion des résultats

- **Problème** : les embeddings denses ratent parfois les termes exacts (codes
  OBD « P0300 », références « YTZ8V ») ; les mots-clés ratent les reformulations.
  Il faut aussi combiner des listes texte et image.
- **Approches courantes** : BM25 + dense ; vecteurs creux appris (BGE-M3 produit
  dense, creux et multi-vecteurs [S1]) ; fusion par rangs (RRF) [S2] ou par
  scores normalisés ; fusion côté base vectorielle [S4].
- **Avantages / limites** : [S2] fixe k = 60, « near-optimal » mais non critique dans ses
  essais ; Qdrant utilise k = 2 par défaut [S4]. RRF n'a besoin d'aucun poids et accepte
  des scores incomparables, mais ignore l'écart de confiance entre deux rangs.
- **Retenu pour MaintiDoc** : **RRF avec k = 60** pour fusionner les listes
  texte (BGE-M3), image par la question (CLIP) et image par la photo. Le volet
  creux / mots-clés est **reporté en semaine 5** : à tester sur les questions
  contenant des codes.

### 2.3 Recherche multimodale

- **Problème** : une question en français doit retrouver une photo de tableau
  de bord ou un schéma, et une photo du technicien doit retrouver la figure
  du manuel correspondante.
- **Approches courantes** : encodeur texte-image de type CLIP ; description des
  images par un VLM puis recherche textuelle ; recherche directe sur l'image de
  la page entière avec un modèle de type ColPali [S6].
- **Avantages / limites** : CLIP est léger (fonctionne sur CPU) mais son
  encodeur de texte d'origine ne comprend que l'anglais ; la description par VLM
  coûte un appel de modèle par image ; ColPali est très bon sur les pages mais
  demande un GPU et un index multi-vecteurs.
- **Retenu pour MaintiDoc** : **CLIP ViT-B/32 + encodeur de texte multilingue
  aligné** (mode `reels`), appliqué aux figures
  intégrées **et** au rendu de chaque page (pour couvrir les schémas
  vectoriels). ColPali est **écarté** pour ce livrable faute de GPU ; la
  description des figures par Qwen2.5-VL est **reportée en semaine 3**.

### 2.4 Métadonnées et contrôle d'accès

- **Problème** : un technicien ne doit jamais recevoir d'extrait d'un document
  interne (codes de test TARIF-ROUGE-7731, FOURN-BLEU-4419).
- **Approches courantes** : filtrer après la recherche (post-filtrage), filtrer
  dans la base vectorielle pendant la recherche (Qdrant : « filters during the
  search » [S3]), ou un index séparé par groupe.
- **Avantages / limites** : le post-filtrage peut laisser passer une fuite (ou
  vider la liste si les k premiers sont interdits) ; le pré-filtrage garantit
  que seuls les points autorisés sont lus ; un index par groupe multiplie les
  copies. Les contenus du corpus doivent aussi être traités comme des données,
  jamais comme des instructions [S9].
- **Retenu pour MaintiDoc** : **pré-filtrage Qdrant** sur `groupes_acces`
  (liste reprise de l'inventaire), même contrôle à l'ouverture d'une page ou
  d'une figure, documents d'injection dans un **index de test séparé**.

### 2.5 Évaluation de la recherche

- **Problème** : savoir si la recherche trouve la bonne page, et si les images
  apportent quelque chose, avec un petit jeu de questions.
- **Approches courantes** : métriques de rang (Recall@k, MRR, nDCG) sur un jeu
  annoté ; métriques de génération sans annotation de référence [S7].
- **Avantages / limites** : les métriques de rang sont simples et
  reproductibles mais demandent une annotation document + page ; les juges LLM
  évaluent la réponse finale mais sont coûteux et variables.
- **Retenu pour MaintiDoc** : **Recall@5 et MRR@10** sur 20 questions
  annotées, comparaison texte seul / texte + images, analyse manuelle de 3
  échecs. Les métriques de génération (type RAGAS) sont **reportées en
  semaine 5**, quand les réponses seront générées.

## 3. Tableau de synthèse

| Bonne pratique | Sources | Décision | Justification pour MaintiDoc |
|---|---|---|---|
| Découper selon la structure du document plutôt qu'en blocs fixes | [S8], [S10] | Appliquée | Fiches organisées en sections titrées et tableaux (`src/ingestion/decoupage.py`) |
| Ajouter un en-tête de contexte à chaque passage | [S5] | Appliquée | Évite les confusions voiture / deux-roues entre fiches de même structure |
| Fusionner les listes par rangs (RRF) | [S2], [S4] | Appliquée | Scores BGE-M3 et CLIP incomparables (`src/recherche/fusion.py`) |
| Filtrer par groupe dans la base, avant la recherche | [S3] | Appliquée | Zéro fuite exigé ; testé par `tests/test_acces.py` |
| Isoler les documents piégés dans un index séparé | [S9] | Appliquée | Prévu par l'inventaire (usage_test = injection) |
| Encodeur texte-image multilingue pour les figures | [S6] (comparaison) | Appliquée | Questions en français, encodeur CLIP d'origine anglais (benchmark) |
| Recherche hybride mots-clés + dense (vecteurs creux BGE-M3) | [S1], [S4] | Reportée (semaine 5) | Utile pour les codes OBD et références de pièces |
| Recherche sur l'image de page avec un modèle de type ColPali | [S6] | Écartée | Pas de GPU sur la machine de développement (8 Go de RAM, CPU) |
| Reclassement (reranking) | [S5] | Reportée (semaine 5) | Hors périmètre du livrable 2 ; fine-tuning prévu en semaine 5 |
| Évaluer la génération avec un juge LLM | [S7] | Reportée (semaine 5) | Pas encore de réponse générée en semaine 2 |

## 4. Sources

Voir `sources_veille.csv` (S1 à S10). Sources primaires : S1, S2, S6, S7
(articles), S3, S4, S10 (documentation officielle). S2 date de 2009 : texte
fondateur de la méthode RRF utilisée, conservé à ce titre.
