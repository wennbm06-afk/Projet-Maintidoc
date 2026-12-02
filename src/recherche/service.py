"""Point d'entrée du RAG pour l'API, l'évaluation et les tests.

`rechercher()` construit la requête (étape 1), récupère les ressources
partagées (client Qdrant, encodeurs) puis délègue à `pipeline.executer_rag`,
qui enchaîne : droits -> tokenisation -> vectorisation -> consultation de
Qdrant -> fusion RRF -> réponse citée. Voir pipeline.py pour le détail.
"""
from src.indexation.encodeurs import obtenir_encodeurs
from src.indexation.stockage import obtenir_client
from src.recherche.pipeline import executer_rag
from src.recherche.requete import CONFIGURATIONS, construire_requete

__all__ = ["CONFIGURATIONS", "rechercher"]


def rechercher(question: str, utilisateur: str, photo: bytes | None = None,
               config_recherche: str = "texte_image", k: int = 5, index: str = "principal",
               client=None, encodeurs=None) -> dict:
    """Répond à `question` pour `utilisateur`, à partir des seuls documents autorisés.

    Renvoie un dictionnaire : statut ("ok" ou "refuse"), reponse (texte),
    citations, avertissements, resultats (k meilleurs éléments sourcés) et
    etapes (trace de chaque étape du RAG). Lève ValueError si la requête est
    invalide (question vide, configuration inconnue, k hors limites).
    """
    requete = construire_requete(question, utilisateur, photo, config_recherche, k)
    return executer_rag(requete, client or obtenir_client(), encodeurs or obtenir_encodeurs(),
                        index=index)
