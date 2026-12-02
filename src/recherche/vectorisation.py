"""Étape 3 du RAG : vectorisation de la requête.

Chaque « source » de recherche reçoit son propre vecteur, dans l'espace de la
collection et du vecteur Qdrant qu'elle interroge :

| Source        | Entrée   | Encodeur                         | Collection / vecteur       |
|---------------|----------|----------------------------------|----------------------------|
| `texte`       | question | encodeur texte (BGE-M3, TF-IDF)  | <index>_texte              |
| `legende`     | question | encodeur texte                   | <index>_images / legende   |
| `image_texte` | question | CLIP multilingue (si disponible) | <index>_images / image     |
| `photo`       | photo    | encodeur d'images                | <index>_images / image     |

En configuration « texte_seul », seule la source `texte` est produite.
"""
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from src.indexation.stockage import VECTEUR_IMAGE, VECTEUR_LEGENDE
from src.recherche.requete import RequeteRAG


@dataclass
class VecteurRequete:
    """Un vecteur de la requête et l'endroit où il doit être cherché."""
    source: str
    modalite: str           # « texte » ou « images » (collection interrogée)
    vecteur_qdrant: str | None  # nom du vecteur nommé, None pour la collection texte
    valeurs: np.ndarray

    def trace(self) -> dict:
        return {"dimension": int(self.valeurs.shape[0]),
                "collection": self.modalite, "vecteur": self.vecteur_qdrant or "défaut",
                "apercu": [round(float(x), 4) for x in self.valeurs[:6]]}


def vectoriser(requete: RequeteRAG, encodeurs) -> dict[str, VecteurRequete]:
    """Renvoie les vecteurs de la requête, par source."""
    vecteur_texte = encodeurs.textes([requete.question])[0]
    vecteurs = {"texte": VecteurRequete("texte", "texte", None, vecteur_texte)}
    if requete.configuration == "texte_seul":
        return vecteurs

    # Figures et pages retrouvées par le texte qui les accompagne
    vecteurs["legende"] = VecteurRequete("legende", "images", VECTEUR_LEGENDE, vecteur_texte)
    # Figures et pages retrouvées par leur contenu visuel (question -> espace CLIP)
    if encodeurs.texte_vers_image:
        vecteurs["image_texte"] = VecteurRequete(
            "image_texte", "images", VECTEUR_IMAGE,
            encodeurs.textes_vers_images([requete.question])[0])
    # Photo du technicien -> figures visuellement proches
    if requete.avec_photo:
        image = Image.open(io.BytesIO(requete.photo))
        vecteurs["photo"] = VecteurRequete("photo", "images", VECTEUR_IMAGE,
                                           encodeurs.images([image])[0])
    return vecteurs
