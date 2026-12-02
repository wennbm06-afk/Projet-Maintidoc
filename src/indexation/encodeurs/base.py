"""Interface commune à tous les encodeurs (texte et images -> vecteurs).

Un « encodeur » de MaintiDoc regroupe ce dont le RAG a besoin pour passer
d'une donnée brute à un vecteur comparable dans Qdrant :

- `tokeniser(texte)`       : découpe une question en unités (tokens) ; sert à
                             montrer et contrôler l'étape de tokenisation ;
- `textes(liste)`          : vecteurs des passages et des questions (index texte) ;
- `images(liste)`          : vecteurs des figures, des pages et de la photo ;
- `textes_vers_images()`   : vecteurs d'une question dans l'ESPACE DES IMAGES
                             (seulement si `texte_vers_image` est vrai, ex. CLIP) ;
- `ajuster(textes, dossier)` : apprentissage sur le corpus pendant l'ingestion
                             (utile au TF-IDF ; sans effet pour les modèles pré-entraînés).

Trois implémentations, choisies par la variable MAINTIDOC_ENCODEURS :
`reels` (BGE-M3 + CLIP), `tfidf` (sans téléchargement) et `hachage` (tests).
"""
from pathlib import Path

import numpy as np
from PIL import Image


def normaliser_l2(v: np.ndarray) -> np.ndarray:
    """Normalisation L2 ligne par ligne : le cosinus devient un produit scalaire."""
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1, n)


class Encodeurs:
    """Classe de base : documente le contrat, à spécialiser."""

    nom = "base"
    dim_texte: int = 0
    dim_image: int = 0
    texte_vers_image: bool = False  # vrai si la question peut être projetée sur les images
    seuil_abstention: float = 0.0   # cosinus minimal du meilleur passage pour répondre

    def ajuster(self, textes: list[str], dossier: Path) -> None:
        """Apprend sur le corpus (ingestion). Par défaut : rien à apprendre."""

    def tokeniser(self, texte: str) -> list[str]:
        raise NotImplementedError

    def textes(self, textes: list[str]) -> np.ndarray:
        raise NotImplementedError

    def images(self, images: list[Image.Image]) -> np.ndarray:
        raise NotImplementedError

    def textes_vers_images(self, textes: list[str]) -> np.ndarray:
        raise NotImplementedError(f"{self.nom} ne projette pas le texte sur les images")

    def description(self) -> dict:
        """Modèles et versions exactes (écrits dans data/index_info.json)."""
        return {"encodeurs": self.nom}
