"""Métadonnées des éléments dans PostgreSQL (cahier des charges).

Actif si POSTGRES_HOST est défini. Sinon `obtenir_depot()` renvoie None et les
métadonnées sont lues dans la charge utile Qdrant (poste sans Docker).
Une connexion courte par opération : pas d'état partagé entre les fils de l'API.
"""
import os

import psycopg
from psycopg.types.json import Jsonb

_TABLE = """
CREATE TABLE IF NOT EXISTS elements (
    element_id    TEXT PRIMARY KEY,
    document_id   TEXT NOT NULL,
    version       TEXT,
    page          INTEGER NOT NULL,
    type_element  TEXT NOT NULL,
    equipement_id TEXT[] NOT NULL,
    famille       TEXT[] NOT NULL,
    groupes_acces TEXT[] NOT NULL CHECK (cardinality(groupes_acces) > 0),
    index_cible   TEXT NOT NULL,
    chemin_image  TEXT,
    details       JSONB NOT NULL
)"""


class DepotPostgres:
    def _connexion(self):
        return psycopg.connect(
            host=os.environ["POSTGRES_HOST"], port=os.getenv("POSTGRES_PORT", "5433"),
            user=os.getenv("POSTGRES_USER", "maintidoc"),
            password=os.environ["POSTGRES_PASSWORD"],
            dbname=os.getenv("POSTGRES_DB", "maintidoc"), connect_timeout=5)

    def remplacer(self, elements: list[dict]) -> None:
        """Remplace toutes les métadonnées, en une transaction (tout ou rien)."""
        with self._connexion() as cnx, cnx.cursor() as cur:
            cur.execute(_TABLE)
            cur.execute("DELETE FROM elements")
            cur.executemany(
                "INSERT INTO elements VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                [(e["element_id"], e["document_id"], e["version"], e["page"],
                  e["type_element"], e["equipement_id"], e["famille"], e["groupes_acces"],
                  e["index"], e.get("chemin_image"), Jsonb(e)) for e in elements])

    def lire(self, element_id: str, index: str = "principal") -> dict | None:
        """Élément de l'index demandé ; les documents piégés (« test ») sont exclus."""
        with self._connexion() as cnx:
            ligne = cnx.execute(
                "SELECT details, groupes_acces, chemin_image FROM elements "
                "WHERE element_id = %s AND index_cible = %s", (element_id, index)).fetchone()
        if ligne is None:
            return None
        return {**ligne[0], "groupes_acces": ligne[1], "chemin_image": ligne[2]}

    def compter(self) -> int:
        with self._connexion() as cnx:
            return cnx.execute("SELECT count(*) FROM elements").fetchone()[0]


def obtenir_depot() -> DepotPostgres | None:
    """Dépôt PostgreSQL, ou None s'il n'est pas configuré."""
    return DepotPostgres() if os.getenv("POSTGRES_HOST", "").strip() else None
