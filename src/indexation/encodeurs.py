"""Encodeurs : transforment textes et images en vecteurs.

Deux familles d'encodeurs, choisies par la variable MAINTIDOC_ENCODEURS :

- "reels" (défaut) :
    * texte  -> BGE-M3 (BAAI/bge-m3), embeddings denses 1024 d, multilingue ;
    * images -> CLIP ViT-B/32 (encodeur d'images, 512 d) ;
    * texte vers images -> clip-ViT-B-32-multilingual-v1 : encodeur de texte
      multilingue aligné sur l'espace de CLIP, pour qu'une question EN FRANÇAIS
      retrouve une figure (le CLIP d'origine ne comprend que l'anglais).
- "hachage" : encodeurs déterministes sans modèle ni téléchargement
  (sac de mots haché, vignette 16x16). Ils servent aux tests automatiques :
  le contrôle d'accès se vérifie sans GPU, sans réseau et en quelques secondes.
"""
import hashlib
import os
import re
import unicodedata
from functools import lru_cache

import numpy as np
from PIL import Image

from src import config


def _normaliser(v: np.ndarray) -> np.ndarray:
    """Normalisation L2 ligne par ligne (cosinus = produit scalaire)."""
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def _revision(nom_modele: str) -> str:
    """Révision (commit Hugging Face) du modèle en cache, pour la traçabilité."""
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        depot = nom_modele if "/" in nom_modele else f"sentence-transformers/{nom_modele}"
        chemin = snapshot_download(depot, local_files_only=True)
        return os.path.basename(chemin)
    except Exception:  # noqa: BLE001 - information facultative
        return "inconnue"


class EncodeursReels:
    """BGE-M3 pour le texte, CLIP (multilingue côté texte) pour les images."""

    nom = "reels"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 - import lourd

        self.modele_texte = SentenceTransformer(config.MODELE_TEXTE, device="cpu")
        # 512 tokens suffisent : nos passages font au plus ~300 tokens
        self.modele_texte.max_seq_length = 512
        self.modele_image = SentenceTransformer(config.MODELE_IMAGE, device="cpu")
        if config.MODELE_TEXTE_IMAGE == config.MODELE_IMAGE:
            self.modele_texte_image = self.modele_image  # CLIP d'origine (anglais)
        else:
            self.modele_texte_image = SentenceTransformer(config.MODELE_TEXTE_IMAGE, device="cpu")
        self.dim_texte = self.modele_texte.get_sentence_embedding_dimension()
        self.dim_image = 512  # dimension de l'espace CLIP ViT-B/32

    def textes(self, textes: list[str]) -> np.ndarray:
        """Vecteurs BGE-M3 de passages ou de questions (index texte)."""
        return self.modele_texte.encode(textes, batch_size=8, normalize_embeddings=True,
                                        show_progress_bar=False)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        """Vecteurs CLIP d'images (figures, pages, photo de l'utilisateur)."""
        return self.modele_image.encode([im.convert("RGB") for im in images], batch_size=8,
                                        normalize_embeddings=True, show_progress_bar=False)

    def textes_vers_images(self, textes: list[str]) -> np.ndarray:
        """Vecteurs CLIP d'une question, comparables aux vecteurs d'images."""
        return self.modele_texte_image.encode(textes, normalize_embeddings=True,
                                              show_progress_bar=False)

    def description(self) -> dict:
        """Modèles et révisions exactes, écrits dans data/index_info.json."""
        return {
            "texte": {"modele": config.MODELE_TEXTE, "revision": _revision(config.MODELE_TEXTE)},
            "image": {"modele": config.MODELE_IMAGE, "revision": _revision(config.MODELE_IMAGE)},
            "texte_vers_image": {"modele": config.MODELE_TEXTE_IMAGE,
                                 "revision": _revision(config.MODELE_TEXTE_IMAGE)},
        }


class EncodeursHachage:
    """Encodeurs factices et déterministes, pour les tests (aucun modèle)."""

    nom = "hachage"
    dim_texte = 512
    dim_image = 256

    @staticmethod
    def _jetons(texte: str) -> list[str]:
        """Mots en minuscules et sans accents."""
        sans_accents = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
        return re.findall(r"[a-z0-9]+", sans_accents.lower())

    def _sac_de_mots(self, textes: list[str], dim: int) -> np.ndarray:
        v = np.zeros((len(textes), dim), dtype=np.float32)
        for i, t in enumerate(textes):
            for jeton in self._jetons(t):
                v[i, int(hashlib.md5(jeton.encode()).hexdigest(), 16) % dim] += 1.0
        return _normaliser(v)

    def textes(self, textes: list[str]) -> np.ndarray:
        return self._sac_de_mots(textes, self.dim_texte)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        # Vignette 16x16 en niveaux de gris, centrée : proche pour des images proches
        v = np.stack([np.asarray(im.convert("L").resize((16, 16)), dtype=np.float32).ravel()
                      for im in images])
        return _normaliser(v - v.mean(axis=1, keepdims=True))

    def textes_vers_images(self, textes: list[str]) -> np.ndarray:
        return self._sac_de_mots(textes, self.dim_image)

    def description(self) -> dict:
        return {"texte": {"modele": "hachage"}, "image": {"modele": "hachage"},
                "texte_vers_image": {"modele": "hachage"}}


@lru_cache(maxsize=None)
def obtenir_encodeurs(nom: str | None = None):
    """Encodeurs partagés par le processus (chargés une seule fois)."""
    nom = nom or os.getenv("MAINTIDOC_ENCODEURS", "reels")
    if nom == "hachage":
        return EncodeursHachage()
    if nom == "reels":
        return EncodeursReels()
    raise ValueError(f"MAINTIDOC_ENCODEURS inconnu : {nom}")
