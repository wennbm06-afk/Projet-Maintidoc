"""Chargement des utilisateurs fictifs depuis config/utilisateurs.yaml.

Le fichier est relu à chaque appel : une modification de la configuration est
prise en compte sans redémarrer l'API (le fichier est minuscule).
"""
from pathlib import Path

import yaml

# Chemin du fichier de configuration, à partir de la racine du projet
CONFIG = Path(__file__).resolve().parents[2] / "config" / "utilisateurs.yaml"


def charger_utilisateurs() -> dict:
    """Renvoie {identifiant: {"nom": ..., "famille": ..., "groupes": [...]}}."""
    with open(CONFIG, encoding="utf-8") as f:
        return yaml.safe_load(f)["utilisateurs"]


def obtenir_utilisateur(identifiant: str) -> dict | None:
    """Renvoie l'utilisateur, ou None s'il est inconnu."""
    return charger_utilisateurs().get(identifiant)
