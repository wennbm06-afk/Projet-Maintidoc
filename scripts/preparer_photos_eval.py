"""Prépare les photos des questions d'évaluation (eval/photos/qXX.jpg).

En attendant les photos prises par l'équipe sur les véhicules (prévues au
livrable 1), chaque photo est SIMULÉE à partir de la figure du corpus :
recadrage, légère rotation, luminosité, flou et compression JPEG, comme une
photo prise au téléphone d'une page ou d'un écran. Ce n'est donc pas la même
image que celle indexée, mais le test reste plus facile qu'une vraie photo
terrain : à signaler dans l'analyse des résultats.

Usage : python scripts/preparer_photos_eval.py --corpus corpus/
"""
import argparse
import random
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))
from src import config  # noqa: E402

# question_id -> image source du corpus (corpus/images/<document_id>.jpg)
SOURCES = {
    "q08": "jl_temoin_moteur_mil",
    "q09": "jl_niveau_liquide_frein",
    "q10": "jl_usure_pneus",
    "q16": "sh150_smart_key_pile_faible",
    "q17": "sh150_niveau_huile_bas",
    "q18": "sh150_surchauffe_moteur",
}


def simuler_photo(image: Image.Image, graine: int) -> Image.Image:
    """Dégradations déterministes (graine fixe) qui imitent une photo."""
    hasard = random.Random(graine)
    image = image.convert("RGB")
    l, h = image.size
    # Recadrage de 80 à 92 % de l'image, décalé au hasard
    f = hasard.uniform(0.80, 0.92)
    cl, ch = int(l * f), int(h * f)
    x, y = hasard.randint(0, l - cl), hasard.randint(0, h - ch)
    image = image.crop((x, y, x + cl, y + ch))
    image = image.rotate(hasard.uniform(-6, 6), expand=True, fillcolor=(235, 235, 230))
    image = ImageEnhance.Brightness(image).enhance(hasard.uniform(0.8, 1.1))
    image = ImageEnhance.Contrast(image).enhance(hasard.uniform(0.85, 1.1))
    image = image.filter(ImageFilter.GaussianBlur(hasard.uniform(0.6, 1.4)))
    image.thumbnail((640, 640))
    return image


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default=str(config.corpus_dir()))
    args = p.parse_args()
    sortie = RACINE / "eval" / "photos"
    sortie.mkdir(parents=True, exist_ok=True)
    for i, (qid, doc_id) in enumerate(sorted(SOURCES.items())):
        source = Path(args.corpus) / "images" / f"{doc_id}.jpg"
        photo = simuler_photo(Image.open(source), graine=1000 + i)
        photo.save(sortie / f"{qid}.jpg", quality=70)
        print(f"{qid}.jpg <- {source.name}")


if __name__ == "__main__":
    main()
