"""Encodeur TF-IDF appris sur le corpus (mode « tfidf », aucun téléchargement).

Étapes appliquées à chaque texte (passage indexé ou question) :

1. Normalisation : minuscules, suppression des accents (« témoin » = « temoin »).
2. Tokenisation : mots de 2 caractères ou plus, codes compris (« p0300 », « ytz8v »),
   mots vides français retirés (« le », « de », « est »…).
3. Vectorisation TF-IDF : un vecteur par texte, une dimension par terme du
   vocabulaire (mots seuls et paires de mots consécutifs) :
       tf-idf(t, d) = (1 + log tf(t, d)) x idf(t)
   où idf(t) = log((1 + N) / (1 + df(t))) + 1 pénalise les termes présents dans
   beaucoup de documents (« fiche », « manuel ») et valorise les termes rares
   (« hstc », « tpms »), puis normalisation L2.
4. Similarité : cosinus entre le vecteur de la question et ceux des passages
   (calculé par Qdrant, distance COSINE).

Le vocabulaire et les poids idf sont appris pendant l'ingestion (`ajuster`) et
sauvegardés dans data/encodeurs/tfidf.joblib, puis rechargés par l'API.
Les images sont décrites par le descripteur visuel classique (couleurs,
contours) ; la recherche « question -> figure » passe par la légende des figures.
"""
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.indexation.encodeurs import descripteur_visuel
from src.indexation.encodeurs.base import Encodeurs, normaliser_l2

FICHIER = "encodeurs/tfidf.joblib"
MAX_TERMES = 6000  # taille maximale du vocabulaire (dimension des vecteurs)

# Mots vides français (sans accents, après normalisation)
MOTS_VIDES = set("""
a au aux avec ce ces cet cette dans de des du elle en est et etre il ils je la le les leur
lui ma mais me mes meme mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur
ta te tes ton tu un une vos votre vous y d l s n c j m t qu quel quelle quels quelles faut
faire peut sont ete ont avoir fait si plus tres
""".split())


def normaliser(texte: str) -> str:
    """Minuscules et sans accents (« Témoin ABS » -> « temoin abs »)."""
    sans_accents = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    return sans_accents.lower()


def tokeniser(texte: str) -> list[str]:
    """Tokens utiles d'un texte : mots et codes alphanumériques, sans mots vides."""
    return [t for t in re.findall(r"[a-z0-9]{2,}", normaliser(texte)) if t not in MOTS_VIDES]


class EncodeursTfidf(Encodeurs):
    """TF-IDF (texte) + descripteur visuel classique (images)."""

    nom = "tfidf"
    dim_image = descripteur_visuel.DIMENSION
    texte_vers_image = False  # la question cherche les figures par leur légende
    seuil_abstention = 0.10   # observé : hors corpus ou interdit <= 0,07 ; utile >= 0,2

    def __init__(self):
        self.vectoriseur: TfidfVectorizer | None = None
        chemin = config.data_dir() / FICHIER
        if chemin.exists():
            self.vectoriseur = joblib.load(chemin)

    @property
    def dim_texte(self) -> int:
        self._verifier()
        return len(self.vectoriseur.vocabulary_)

    def _verifier(self):
        if self.vectoriseur is None:
            raise RuntimeError("Vocabulaire TF-IDF absent : lancez d'abord scripts/ingest.py.")

    def ajuster(self, textes: list[str], dossier: Path) -> None:
        """Apprend vocabulaire et idf sur les textes du corpus, puis les sauvegarde."""
        self.vectoriseur = TfidfVectorizer(
            tokenizer=tokeniser, lowercase=False, token_pattern=None,
            ngram_range=(1, 2),      # mots seuls + paires (« liquide frein »)
            min_df=1, max_features=MAX_TERMES, sublinear_tf=True,
        )
        self.vectoriseur.fit(textes)
        (Path(dossier) / "encodeurs").mkdir(parents=True, exist_ok=True)
        joblib.dump(self.vectoriseur, Path(dossier) / FICHIER)

    def tokeniser(self, texte: str) -> list[str]:
        return tokeniser(texte)

    def textes(self, textes: list[str]) -> np.ndarray:
        self._verifier()
        return normaliser_l2(self.vectoriseur.transform(textes).toarray())

    def images(self, images: list[Image.Image]) -> np.ndarray:
        return normaliser_l2(np.stack([descripteur_visuel.decrire(im) for im in images]))

    def description(self) -> dict:
        termes = len(self.vectoriseur.vocabulary_) if self.vectoriseur else 0
        return {"texte": {"modele": "TF-IDF (scikit-learn), unigrammes + bigrammes",
                          "vocabulaire": termes},
                "image": {"modele": "descripteur visuel TSV + contours + vignette (256 d)"},
                "texte_vers_image": {"modele": "légende des figures (TF-IDF)"}}
