"""Encodeurs du cahier des charges : BGE-M3 (texte) et CLIP (images).

- texte  -> BAAI/bge-m3 : embeddings denses de 1024 dimensions, multilingues ;
            sa tokenisation est celle de XLM-RoBERTa (sous-mots SentencePiece) ;
- images -> clip-ViT-B-32 : encodeur d'images CLIP (512 dimensions) ;
- texte vers images -> clip-ViT-B-32-multilingual-v1 : encodeur de texte
            multilingue aligné sur l'espace de CLIP, pour qu'une question EN
            FRANÇAIS retrouve une figure (le CLIP d'origine ne lit que l'anglais).

Les modèles (~3,4 Go) sont téléchargés depuis Hugging Face au premier lancement.
"""
import os
from functools import cached_property

import numpy as np
from PIL import Image

from src import config
from src.indexation.encodeurs.base import Encodeurs


def _revision(nom_modele: str) -> str:
    """Révision (commit Hugging Face) du modèle en cache, pour la traçabilité."""
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        depot = nom_modele if "/" in nom_modele else f"sentence-transformers/{nom_modele}"
        return os.path.basename(snapshot_download(depot, local_files_only=True))
    except Exception:  # noqa: BLE001 - information facultative
        return "inconnue"


class EncodeursReels(Encodeurs):
    """BGE-M3 pour le texte, CLIP (multilingue côté texte) pour les images."""

    nom = "reels"
    texte_vers_image = True
    dim_image = 512  # espace CLIP ViT-B/32
    seuil_abstention = 0.52  # observé : utile >= 0,567 ; hors corpus ou interdit <= 0,477

    dim_texte = 1024  # BGE-M3, vecteur dense

    # Modèles chargés à la première utilisation seulement (poste à 8 Go de RAM)
    @cached_property
    def modele_texte(self):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415 - import lourd

        modele = SentenceTransformer(config.MODELE_TEXTE, device="cpu")
        modele.max_seq_length = 512  # nos passages font au plus ~300 tokens
        return modele

    @cached_property
    def modele_image(self):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        return SentenceTransformer(config.MODELE_IMAGE, device="cpu")

    @cached_property
    def modele_texte_image(self):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        if config.MODELE_TEXTE_IMAGE == config.MODELE_IMAGE:
            return self.modele_image
        return SentenceTransformer(config.MODELE_TEXTE_IMAGE, device="cpu")

    def tokeniser(self, texte: str) -> list[str]:
        """Sous-mots du tokeniseur de BGE-M3 (ex. « ▁témoin », « ▁AB », « S »)."""
        return self.modele_texte.tokenizer.tokenize(texte)

    def textes(self, textes: list[str]) -> np.ndarray:
        return self.modele_texte.encode(textes, batch_size=8, normalize_embeddings=True,
                                        show_progress_bar=False)

    def images(self, images: list[Image.Image]) -> np.ndarray:
        return self.modele_image.encode([im.convert("RGB") for im in images], batch_size=8,
                                        normalize_embeddings=True, show_progress_bar=False)

    def textes_vers_images(self, textes: list[str]) -> np.ndarray:
        return self.modele_texte_image.encode(textes, normalize_embeddings=True,
                                              show_progress_bar=False)

    def description(self) -> dict:
        return {
            "texte": {"modele": config.MODELE_TEXTE, "revision": _revision(config.MODELE_TEXTE)},
            "image": {"modele": config.MODELE_IMAGE, "revision": _revision(config.MODELE_IMAGE)},
            "texte_vers_image": {"modele": config.MODELE_TEXTE_IMAGE,
                                 "revision": _revision(config.MODELE_TEXTE_IMAGE)},
        }
