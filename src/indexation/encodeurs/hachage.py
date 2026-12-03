"""Encodeurs factices et déterministes, réservés aux tests automatiques.

Sac de mots haché (texte) et vignette 16 x 16 (images) : aucun modèle, aucun
apprentissage, aucun réseau. Le contrôle d'accès doit tenir quels que soient
les vecteurs : on le vérifie donc avec ces encodeurs rapides.
"""
import hashlib

import numpy as np
from PIL import Image

from src.indexation.encodeurs.base import Encodeurs, normaliser_l2
from src.indexation.encodeurs.tfidf import tokeniser


class EncodeursHachage(Encodeurs):
    nom = "hachage"
    dim_texte = 512
    dim_image = 256
    texte_vers_image = True

    def _sac_de_mots(self, textes: list[str], dim: int) -> np.ndarray:
        v = np.zeros((len(textes), dim), dtype=np.float32)
        for i, t in enumerate(textes):
            for jeton in tokeniser(t):
                v[i, int(hashlib.md5(jeton.encode()).hexdigest(), 16) % dim] += 1.0
        return normaliser_l2(v)

    def tokeniser(self, texte: str) -> list[str]:
        return tokeniser(texte)

    def textes(self, textes: list[str]) -> np.ndarray:
        return self._sac_de_mots(textes, self.dim_texte)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        v = np.stack([np.asarray(im.convert("L").resize((16, 16)), dtype=np.float32).ravel()
                      for im in images])
        return normaliser_l2(v - v.mean(axis=1, keepdims=True))

    def textes_vers_images(self, textes: list[str]) -> np.ndarray:
        return self._sac_de_mots(textes, self.dim_image)

    def description(self) -> dict:
        return {"texte": {"modele": "hachage"}, "image": {"modele": "hachage"},
                "texte_vers_image": {"modele": "hachage"}}
