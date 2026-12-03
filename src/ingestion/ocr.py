"""OCR local des pages scannées (format = pdf_scanne dans l'inventaire).

Deux moteurs sont disponibles derrière la même fonction `ocr_image`, pour
pouvoir les comparer (benchmark exigé, voir scripts/benchmark_outils.py) :

- "easyocr"  : EasyOCR (Apache-2.0), modèle latin avec le français ;
- "rapidocr" : RapidOCR / PaddleOCR exporté en ONNX (Apache-2.0).

Le moteur retenu se choisit avec la variable d'environnement OCR_MOTEUR
(valeur par défaut : MOTEUR_PAR_DEFAUT ci-dessous, fixée d'après le benchmark).
Les modèles sont chargés une seule fois (cache) car leur chargement est lent.
"""
import os
from functools import lru_cache

import numpy as np
from PIL import Image

MOTEUR_PAR_DEFAUT = "easyocr"


@lru_cache(maxsize=None)
def _lecteur(moteur: str):
    """Charge le moteur OCR demandé (import paresseux : lourd)."""
    if moteur == "easyocr":
        import easyocr  # noqa: PLC0415

        # gpu=False : la machine de développement n'a pas de GPU
        return easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
    if moteur == "rapidocr":
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

        return RapidOCR()
    raise ValueError(f"Moteur OCR inconnu : {moteur}")


def ocr_image(image: Image.Image, moteur: str | None = None) -> str:
    """Renvoie le texte lu dans l'image, ligne par ligne, de haut en bas."""
    moteur = moteur or os.getenv("OCR_MOTEUR", MOTEUR_PAR_DEFAUT)
    tableau = np.array(image.convert("RGB"))
    lecteur = _lecteur(moteur)

    if moteur == "easyocr":
        # detail=1 -> (boîte, texte, confiance) ; on trie par position verticale
        lignes = lecteur.readtext(tableau, detail=1, paragraph=False)
        lignes.sort(key=lambda r: (round(r[0][0][1] / 10), r[0][0][0]))
        return "\n".join(texte for _, texte, _ in lignes)

    # RapidOCR renvoie (résultats, durées) ; résultats = [boîte, texte, score]
    resultats, _ = lecteur(tableau)
    resultats = resultats or []
    resultats.sort(key=lambda r: (round(r[0][0][1] / 10), r[0][0][0]))
    return "\n".join(texte for _, texte, _ in resultats)
