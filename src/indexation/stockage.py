"""Accès à la base vectorielle Qdrant.

Deux modes, choisis par l'environnement :
- QDRANT_URL défini (ex. http://localhost:6333) : serveur Qdrant lancé par
  docker-compose (mode prévu par le cahier des charges) ;
- sinon : Qdrant « local » embarqué (même moteur, mêmes filtres), stocké dans
  QDRANT_PATH (défaut : data/qdrant_local). Utile quand Docker n'est pas
  disponible. Limite : un seul processus à la fois peut ouvrir ce dossier
  (arrêter l'API pendant l'ingestion). QDRANT_PATH=":memory:" pour les tests.

Organisation :
- 2 collections par index : `<index>_texte` (BGE-M3) et `<index>_images` (CLIP) ;
- index "principal" (démonstration) et "test" (documents d'injection, jamais
  mélangés avec l'index principal, comme prévu dans l'inventaire) ;
- chaque point porte en charge utile (payload) toutes les métadonnées de
  l'élément, dont `groupes_acces`, sur lequel porte le filtre d'accès.
"""
import os
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from src import config

ESPACE_UUID = uuid.UUID("6f1c2d3e-4b5a-4c7d-8e9f-0a1b2c3d4e5f")  # identifiants stables
TYPES_TEXTE = ("passage", "tableau")   # éléments indexés dans <index>_texte
TYPES_IMAGE = ("figure", "page")       # éléments indexés dans <index>_images


def nom_collection(index: str, modalite: str) -> str:
    """Ex. nom_collection("principal", "texte") -> "maintidoc_principal_texte"."""
    return f"maintidoc_{index}_{modalite}"


def point_id(element_id: str) -> str:
    """Qdrant n'accepte que des entiers ou des UUID : UUID déterministe."""
    return str(uuid.uuid5(ESPACE_UUID, element_id))


@lru_cache(maxsize=None)
def obtenir_client() -> QdrantClient:
    """Client Qdrant partagé par le processus (voir les deux modes ci-dessus)."""
    url = os.getenv("QDRANT_URL", "").strip()
    if url:
        return QdrantClient(url=url)
    chemin = os.getenv("QDRANT_PATH", "").strip()
    if chemin == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(path=chemin or str(config.data_dir() / "qdrant_local"))


def creer_collections(client: QdrantClient, index: str, dim_texte: int, dim_image: int) -> None:
    """(Re)crée les deux collections d'un index, vides, en distance cosinus."""
    for modalite, dim in (("texte", dim_texte), ("images", dim_image)):
        nom = nom_collection(index, modalite)
        if client.collection_exists(nom):
            client.delete_collection(nom)
        client.create_collection(nom, vectors_config=models.VectorParams(
            size=dim, distance=models.Distance.COSINE))
        try:
            # Index de charge utile : accélère le filtre par groupe (mode serveur)
            client.create_payload_index(nom, "groupes_acces", models.PayloadSchemaType.KEYWORD)
        except Exception:  # noqa: BLE001 - sans objet en mode local
            pass


def ecrire(client: QdrantClient, collection: str, elements: list[dict], vecteurs) -> None:
    """Insère des éléments et leurs vecteurs ; la charge utile = métadonnées."""
    points = []
    for element, vecteur in zip(elements, vecteurs):
        charge = {k: v for k, v in element.items() if k != "texte_indexe"}
        points.append(models.PointStruct(id=point_id(element["element_id"]),
                                         vector=[float(x) for x in vecteur], payload=charge))
    client.upsert(collection, points=points)


def lire_element(client: QdrantClient, element_id: str, index: str = "principal") -> dict | None:
    """Métadonnées d'un élément (cherché dans les deux collections), ou None."""
    for modalite in ("images", "texte"):
        nom = nom_collection(index, modalite)
        if not client.collection_exists(nom):
            continue
        trouves = client.retrieve(nom, ids=[point_id(element_id)], with_payload=True)
        if trouves:
            return trouves[0].payload
    return None
