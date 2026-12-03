"""Relance toute l'ingestion depuis le dossier du corpus.

Usage (depuis la racine du projet, .venv activé) :
    python scripts/ingest.py --corpus corpus/

Étapes : lecture de inventaire.csv, extraction PyMuPDF (texte, tableaux,
figures, rendus de pages), OCR des scans, embeddings BGE-M3 et CLIP, écriture
dans Qdrant. L'index est entièrement recréé à chaque exécution.

Qdrant : serveur si QDRANT_URL est défini (docker compose up -d), sinon mode
local dans data/qdrant_local (arrêter l'API avant de lancer ce script).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # rend « src » importable

from src import config  # noqa: E402
from src.indexation.encodeurs import obtenir_encodeurs  # noqa: E402
from src.indexation.stockage import obtenir_client  # noqa: E402
from src.ingestion.pipeline import ingerer  # noqa: E402


def main():
    p = argparse.ArgumentParser(description="Ingestion du corpus MaintiDoc")
    p.add_argument("--corpus", default=str(config.corpus_dir()), help="dossier du corpus")
    p.add_argument("--donnees", default=str(config.data_dir()), help="dossier de sortie")
    p.add_argument("--ocr", choices=["easyocr", "rapidocr"], default=None,
                   help="moteur OCR (défaut : OCR_MOTEUR ou easyocr)")
    p.add_argument("--documents", nargs="*", help="document_id à ingérer (défaut : tous)")
    p.add_argument("--encodeurs", choices=["reels", "hachage"], default=None,
                   help="reels = BGE-M3 + CLIP ; hachage = test rapide sans modèle")
    args = p.parse_args()
    if args.encodeurs:
        os.environ["MAINTIDOC_ENCODEURS"] = args.encodeurs

    debut = time.perf_counter()
    print("Chargement des modèles…")
    encodeurs = obtenir_encodeurs()
    print(f"Ingestion de {args.corpus}")
    resume = ingerer(args.corpus, args.donnees, obtenir_client(), encodeurs,
                     documents=args.documents, moteur_ocr=args.ocr)
    resume["duree_totale_s"] = round(time.perf_counter() - debut, 1)
    with open(Path(args.donnees) / "index_info.json", "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)
    print(json.dumps(resume, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
