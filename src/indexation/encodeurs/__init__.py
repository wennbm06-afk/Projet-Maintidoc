"""Choix des encodeurs (variable d'environnement MAINTIDOC_ENCODEURS).

| Valeur    | Texte                  | Images                     | Usage                         |
|-----------|------------------------|----------------------------|-------------------------------|
| `reels`   | BGE-M3 (1024 d)        | CLIP ViT-B/32 (512 d)      | cahier des charges            |
| `tfidf`   | TF-IDF appris (corpus) | descripteur visuel (256 d) | poste sans GPU ni réseau rapide |
| `hachage` | sac de mots haché      | vignette 16 x 16           | tests automatiques            |
"""
import os
from functools import lru_cache

from src.indexation.encodeurs.base import Encodeurs


@lru_cache(maxsize=None)
def obtenir_encodeurs(nom: str | None = None) -> Encodeurs:
    """Encodeurs partagés par le processus (chargés une seule fois)."""
    nom = nom or os.getenv("MAINTIDOC_ENCODEURS", "reels")
    if nom == "reels":
        from src.indexation.encodeurs.reels import EncodeursReels  # noqa: PLC0415 - lourd

        return EncodeursReels()
    if nom == "tfidf":
        from src.indexation.encodeurs.tfidf import EncodeursTfidf  # noqa: PLC0415

        return EncodeursTfidf()
    if nom == "hachage":
        from src.indexation.encodeurs.hachage import EncodeursHachage  # noqa: PLC0415

        return EncodeursHachage()
    raise ValueError(f"MAINTIDOC_ENCODEURS inconnu : {nom} (reels, tfidf ou hachage)")


__all__ = ["Encodeurs", "obtenir_encodeurs"]
