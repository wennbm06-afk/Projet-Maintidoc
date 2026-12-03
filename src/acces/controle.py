"""Contrôle d'accès par groupe.

Principe (consigne 2.4) :
1. Le filtrage s'applique AVANT la recherche : le filtre Qdrant construit ici
   est passé à chaque requête vectorielle, donc un élément d'un document
   interdit n'est jamais lu, jamais classé, jamais renvoyé.
2. L'ouverture d'une page ou d'une image est contrôlée elle aussi
   (fonction `peut_consulter`, appelée par les routes /pages et /figures).

Un utilisateur voit un élément si au moins un de ses groupes figure dans la
liste `groupes_acces` de l'élément (reprise de la colonne groupe_acces de
l'inventaire).
"""
from qdrant_client import models

from src.acces.utilisateurs import obtenir_utilisateur


class AccesRefuse(Exception):
    """Levée quand un utilisateur est inconnu ou n'a pas le droit d'accéder."""


def groupes_de(utilisateur: str) -> list[str]:
    """Renvoie les groupes de l'utilisateur ; lève AccesRefuse s'il est inconnu."""
    user = obtenir_utilisateur(utilisateur)
    if user is None:
        raise AccesRefuse("Utilisateur inconnu.")
    groupes = list(user.get("groupes") or [])
    if not groupes:
        # Un utilisateur sans groupe ne doit rien voir : on refuse tout de suite
        raise AccesRefuse("Utilisateur sans groupe d'accès.")
    return groupes


def filtre_qdrant(groupes: list[str]) -> models.Filter:
    """Filtre Qdrant « groupes_acces contient au moins un de ces groupes ».

    Il est appliqué par Qdrant pendant la recherche (pré-filtrage), pas sur la
    liste des résultats après coup.
    """
    return models.Filter(
        must=[
            models.FieldCondition(
                key="groupes_acces",
                match=models.MatchAny(any=groupes),
            )
        ]
    )


def peut_consulter(groupes_utilisateur: list[str], groupes_element: list[str]) -> bool:
    """Vrai si l'utilisateur partage au moins un groupe avec l'élément."""
    return bool(set(groupes_utilisateur) & set(groupes_element))
