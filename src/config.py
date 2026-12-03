"""Paramètres centralisés, lus dans les variables d'environnement (.env).

Aucune valeur secrète ici : seulement des chemins et des noms de modèles.
Voir .env.example pour la liste complète des variables.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

RACINE = Path(__file__).resolve().parents[1]
load_dotenv(RACINE / ".env")  # sans effet si le fichier .env n'existe pas


def _chemin(variable: str, defaut: str) -> Path:
    """Chemin lu dans l'environnement, relatif à la racine du projet sinon."""
    valeur = Path(os.getenv(variable, defaut))
    return valeur if valeur.is_absolute() else RACINE / valeur


def corpus_dir() -> Path:
    """Dossier du corpus (contient inventaire.csv et documents/)."""
    return _chemin("CORPUS_DIR", "corpus")


def data_dir() -> Path:
    """Dossier des données générées : figures, rendus de pages, index local."""
    return _chemin("DATA_DIR", "data")


# Modèles (versions exactes notées dans data/index_info.json après ingestion)
MODELE_TEXTE = os.getenv("MODELE_TEXTE", "BAAI/bge-m3")
MODELE_IMAGE = os.getenv("MODELE_IMAGE", "clip-ViT-B-32")
MODELE_TEXTE_IMAGE = os.getenv("MODELE_TEXTE_IMAGE", "sentence-transformers/clip-ViT-B-32-multilingual-v1")

# Recherche
K_CANDIDATS = int(os.getenv("K_CANDIDATS", "20"))  # résultats lus par liste avant fusion
K_RRF = int(os.getenv("K_RRF", "60"))              # constante k de Reciprocal Rank Fusion
