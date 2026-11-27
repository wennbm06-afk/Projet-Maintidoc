"""Service de recherche (version prototype).

But actuel : vérifier que la chaîne interface -> API -> service fonctionne.
La vraie recherche RAG (Qdrant, texte + image, fusion RRF, filtre par groupe)
et la génération finale viendront ensuite.
"""
from src.acces.utilisateurs import obtenir_utilisateur


def generer_reponse(question: str, utilisateur: dict, photo: bytes | None = None) -> str:
    """Moteur de réponse : SEUL endroit à modifier pour changer de moteur.

    Mode actuel : « écho » (aucun modèle, aucun appel réseau).
    Plus tard, on remplacera le corps de cette fonction par un appel
    à Ollama ou à l'API Claude, sans toucher au reste du code.
    """
    reponse = f"Bonjour {utilisateur['nom']}, tu as demandé : « {question} »."
    if photo:
        reponse += f" (photo reçue : {len(photo)} octets)"
    return reponse


def rechercher(question: str, utilisateur: str, photo: bytes | None = None) -> dict:
    """Point d'entrée appelé par l'API.

    Renvoie un dictionnaire avec le statut ("ok" ou "refuse") et la réponse.
    """
    # Contrôle d'accès : l'utilisateur doit exister dans config/utilisateurs.yaml
    user = obtenir_utilisateur(utilisateur)
    if user is None:
        return {"statut": "refuse", "reponse": "Utilisateur inconnu.", "resultats": []}

    return {
        "statut": "ok",
        "reponse": generer_reponse(question, user, photo),
        "question": question,
        "groupes": user["groupes"],  # servira au filtrage des documents
        "resultats": [],             # documents trouvés (vide pour l'instant)
    }
