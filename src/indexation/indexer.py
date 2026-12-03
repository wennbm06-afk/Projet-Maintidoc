"""Indexation des éléments extraits dans Qdrant (texte et images).

1. Apprentissage éventuel de l'encodeur sur le corpus (vocabulaire TF-IDF) ;
2. passages et tableaux -> vecteur du texte indexé (avec en-tête de contexte)
   -> collection <index>_texte ;
3. figures et pages -> vecteur « image » (contenu visuel) + vecteur
   « legende » (texte associé) -> collection <index>_images.

Les éléments de l'index "test" (documents d'injection) sont écrits dans des
collections séparées : la recherche de démonstration ne les voit jamais.
"""
import time
from pathlib import Path

from PIL import Image

from src.indexation.stockage import (TYPES_IMAGE, TYPES_TEXTE, VECTEUR_IMAGE, VECTEUR_LEGENDE,
                                     creer_collections, ecrire, nom_collection)

TAILLE_LOT = 16  # éléments encodés à la fois (compromis mémoire / vitesse sur CPU)


def _par_lots(liste: list, taille: int):
    for i in range(0, len(liste), taille):
        yield liste[i:i + taille]


def indexer(elements: list[dict], encodeurs, client, dossier_donnees: str | Path) -> dict:
    """Encode et écrit tous les éléments ; renvoie des statistiques et durées."""
    dossier_donnees = Path(dossier_donnees)

    # 1) Apprentissage sur les textes de l'index principal uniquement : les
    #    documents piégés ne doivent pas influencer le vocabulaire de démonstration
    debut = time.perf_counter()
    encodeurs.ajuster([e["texte_indexe"] for e in elements if e["index"] == "principal"],
                      dossier_donnees)
    stats = {"duree_apprentissage_s": round(time.perf_counter() - debut, 1)}

    for index in ("principal", "test"):
        du_index = [e for e in elements if e["index"] == index]
        if not du_index:
            continue
        creer_collections(client, index, encodeurs.dim_texte, encodeurs.dim_image)

        # 2) Texte
        textes = [e for e in du_index if e["type_element"] in TYPES_TEXTE]
        debut = time.perf_counter()
        for lot in _par_lots(textes, TAILLE_LOT):
            ecrire(client, nom_collection(index, "texte"), lot,
                   encodeurs.textes([e["texte_indexe"] for e in lot]))
        duree_texte = time.perf_counter() - debut

        # 3) Images : vecteur visuel + vecteur de légende
        images = [e for e in du_index if e["type_element"] in TYPES_IMAGE]
        debut = time.perf_counter()
        for lot in _par_lots(images, TAILLE_LOT):
            pil = [Image.open(dossier_donnees / e["chemin_image"]) for e in lot]
            ecrire(client, nom_collection(index, "images"), lot, {
                VECTEUR_IMAGE: encodeurs.images(pil),
                VECTEUR_LEGENDE: encodeurs.textes([e["texte_indexe"] for e in lot]),
            })
        duree_images = time.perf_counter() - debut

        stats[index] = {
            "elements_texte": len(textes), "elements_images": len(images),
            "duree_texte_s": round(duree_texte, 1), "duree_images_s": round(duree_images, 1),
        }
    return stats
