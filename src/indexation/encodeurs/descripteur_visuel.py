"""Descripteur visuel « classique » (sans réseau de neurones).

Utilisé quand CLIP n'est pas disponible (mode tfidf). Il permet de retrouver
une figure du corpus à partir d'une photo de la même figure, même recadrée,
légèrement tournée, floutée ou plus sombre. Il ne comprend pas le CONTENU
de l'image (ce que fait CLIP) : il compare couleurs, structure et contours.

Vecteur final (256 valeurs, normalisé) = concaténation de :
1. histogramme de couleurs TSV (8 teintes x 4 saturations x 4 valeurs = 128),
   insensible au recadrage et à la rotation ;
2. histogramme d'orientation des contours sur une grille 2 x 2 (4 x 8 = 32),
   qui décrit la forme générale (lignes d'un tableau de bord, d'un moteur…) ;
3. vignette 8 x 12 en niveaux de gris, centrée-réduite (96), pour la mise en page.
Chaque bloc est normalisé séparément pour peser autant que les autres.
"""
import numpy as np
from PIL import Image, ImageOps

DIMENSION = 256


def _bloc(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n else v


def decrire(image: Image.Image) -> np.ndarray:
    """Vecteur de 256 valeurs décrivant l'image."""
    image = ImageOps.autocontrast(image.convert("RGB"))
    petite = image.resize((128, 128))

    # 1) Histogramme de couleurs TSV
    tsv = np.asarray(petite.convert("HSV"), dtype=np.int32)
    h, s, v = tsv[..., 0] * 8 // 256, tsv[..., 1] * 4 // 256, tsv[..., 2] * 4 // 256
    couleurs = np.bincount((h * 16 + s * 4 + v).ravel(), minlength=128).astype(np.float32)

    # 2) Orientation des contours (gradient), grille 2 x 2, 8 orientations
    gris = np.asarray(petite.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(gris)
    force = np.hypot(gx, gy)
    angle = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    contours = []
    for ligne in (slice(0, 64), slice(64, 128)):
        for col in (slice(0, 64), slice(64, 128)):
            contours.append(np.bincount(angle[ligne, col].ravel(),
                                        weights=force[ligne, col].ravel(), minlength=8))
    contours = np.concatenate(contours).astype(np.float32)

    # 3) Vignette en niveaux de gris, centrée-réduite
    vignette = np.asarray(image.convert("L").resize((12, 8)), dtype=np.float32).ravel()
    vignette = (vignette - vignette.mean()) / (vignette.std() + 1e-6)

    return np.concatenate([_bloc(couleurs), _bloc(contours), _bloc(vignette)])
