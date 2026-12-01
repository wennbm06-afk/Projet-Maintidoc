"""Indexation des éléments extraits dans Qdrant (texte et images).

- passages et tableaux -> vecteur BGE-M3 du texte indexé (avec en-tête de
  contexte) -> collection <index>_texte ;
- figures et pages    -> vecteur CLIP de l'image -> collection <index>_images.

Les éléments de l'index "test" (documents d'injection) sont écrits dans des
collections séparées : la recherche de démonstration ne les voit jamais.
"""
import time
from pathlib import Path

from PIL import Image

from src.indexation.stockage import TYPES_IMAGE, TYPES_TEXTE, creer_collections, ecrire, nom_collection

TAILLE_LOT = 16  # éléments encodés à la fois (compromis mémoire / vitesse sur CPU)


def _par_lots(liste: list, taille: int):
    for i in range(0, len(liste), taille):
        yield liste[i:i + taille]


def indexer(elements: list[dict], encodeurs, client, dossier_donnees: str | Path) -> dict:
    """Encode et écrit tous les éléments ; renvoie des statistiques et durées."""
    dossier_donnees = Path(dossier_donnees)
    stats = {}
    for index in ("principal", "test"):
        du_index = [e for e in elements if e["index"] == index]
        if not du_index:
            continue
        creer_collections(client, index, encodeurs.dim_texte, encodeurs.dim_image)

        # Texte : BGE-M3
        textes = [e for e in du_index if e["type_element"] in TYPES_TEXTE]
        debut = time.perf_counter()
        for lot in _par_lots(textes, TAILLE_LOT):
            vecteurs = encodeurs.textes([e["texte_indexe"] for e in lot])
            ecrire(client, nom_collection(index, "texte"), lot, vecteurs)
        duree_texte = time.perf_counter() - debut

        # Images : CLIP
        images = [e for e in du_index if e["type_element"] in TYPES_IMAGE]
        debut = time.perf_counter()
        for lot in _par_lots(images, TAILLE_LOT):
            pil = [Image.open(dossier_donnees / e["chemin_image"]) for e in lot]
            vecteurs = encodeurs.images(pil)
            ecrire(client, nom_collection(index, "images"), lot, vecteurs)
        duree_images = time.perf_counter() - debut

        stats[index] = {
            "elements_texte": len(textes), "elements_images": len(images),
            "duree_texte_s": round(duree_texte, 1), "duree_images_s": round(duree_images, 1),
        }
    return stats
