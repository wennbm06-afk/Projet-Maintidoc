"""Étape 4 du RAG : consultation de la base vectorielle (Qdrant).

Pour chaque vecteur de la requête, on interroge Qdrant AVEC le filtre
d'accès de l'utilisateur. Le filtre est évalué par Qdrant pendant la
recherche (pré-filtrage) : un élément d'un document interdit n'est jamais lu,
jamais classé, jamais renvoyé, même s'il est le plus proche de la question.

Chaque source renvoie au plus K_CANDIDATS éléments, triés par similarité
cosinus décroissante ; la fusion (étape 5) les combine ensuite.
"""
from qdrant_client import models

from src.indexation.stockage import nom_collection
from src.recherche.vectorisation import VecteurRequete


def _chercher(client, collection: str, vecteur, filtre: models.Filter, limite: int,
              vecteur_qdrant: str | None = None) -> list[dict]:
    """Une requête vectorielle Qdrant filtrée ; renvoie les charges utiles."""
    if not client.collection_exists(collection):
        return []
    reponse = client.query_points(collection, query=[float(x) for x in vecteur],
                                  using=vecteur_qdrant, query_filter=filtre,
                                  limit=limite, with_payload=True)
    return [{**p.payload, "score_brut": round(p.score, 4)} for p in reponse.points]


def consulter_index(client, vecteurs: dict[str, VecteurRequete], filtre: models.Filter,
                    index: str, limite: int) -> dict[str, list[dict]]:
    """Lance une recherche filtrée par source ; renvoie {source: résultats}."""
    return {
        source: _chercher(client, nom_collection(index, v.modalite), v.valeurs, filtre,
                          limite, v.vecteur_qdrant)
        for source, v in vecteurs.items()
    }
