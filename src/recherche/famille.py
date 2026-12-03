"""Détection du véhicule visé par la question.

Problème corrigé : un technicien voiture qui pose une question sur le scooter
Honda ne voit (à juste titre) aucune fiche Honda. Mais la recherche lui
renvoyait alors la fiche Jeep la plus proche (« voyant PGM-FI » -> témoin
moteur Jeep), ce qui est trompeur en atelier.

Règle : si la question nomme clairement une famille d'équipement et qu'aucun
document trouvé n'appartient à cette famille, l'assistant ne répond pas avec
une fiche d'un autre véhicule. Il le dit, sans rien révéler des documents
interdits (il ne dit pas s'ils existent).

Les termes ambigus (ABS, frein, batterie…) ne sont pas des indices : ils
existent sur les deux véhicules.
"""
import re
import unicodedata

INDICES = {
    "deux_roues": ["honda", "sh150", "sh150i", "sh150ad", "scooter", "scooters", "moto", "motos",
                   "deux roues", "deux-roues", "2 roues", "pgm fi", "pgm-fi", "hstc",
                   "smart key", "idling stop", "bequille"],
    "voiture": ["jeep", "wrangler", "voiture", "voitures", "4x4", "boite de transfert"],
}
NOMS = {"deux_roues": "le deux-roues (Honda SH150i)", "voiture": "la voiture (Jeep Wrangler)"}


def _normaliser(texte: str) -> str:
    texte = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode().lower()
    return f" {re.sub(r'[^a-z0-9-]+', ' ', texte)} "


def familles_citees(question: str) -> set[str]:
    """Familles nommées explicitement dans la question (souvent aucune)."""
    texte = _normaliser(question)
    return {famille for famille, mots in INDICES.items()
            if any(f" {mot} " in texte for mot in mots)}


def famille_hors_resultats(question: str, resultats: list[dict]) -> str | None:
    """Famille citée par la question mais absente de TOUS les résultats, sinon None."""
    citees = familles_citees(question)
    if len(citees) != 1:
        return None  # aucune famille nommée, ou les deux : pas de conclusion
    trouvees = {f for r in resultats for f in (r.get("famille") or [])}
    famille = citees.pop()
    return None if famille in trouvees else famille
