"""Images des figures et des pages dans MinIO (cahier des charges).

Actif si MINIO_ENDPOINT est défini. Sinon `obtenir_fichiers()` renvoie None et
les images sont lues dans DATA_DIR. Le bucket est privé : seule l'API y accède,
après avoir vérifié les droits (aucun lien public n'est jamais créé).
"""
import os
from pathlib import Path

from minio import Minio
from minio.error import S3Error


class StockageMinio:
    def __init__(self):
        self.bucket = os.getenv("MINIO_BUCKET", "maintidoc")
        self.client = Minio(os.environ["MINIO_ENDPOINT"], secure=False,
                            access_key=os.getenv("MINIO_ACCESS_KEY", "maintidoc"),
                            secret_key=os.environ["MINIO_SECRET_KEY"])

    def envoyer(self, elements: list[dict], dossier: Path) -> int:
        """Envoie les images des éléments ; renvoie leur nombre."""
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)
        images = [e["chemin_image"] for e in elements if e.get("chemin_image")]
        for cle in images:
            self.client.fput_object(self.bucket, cle, str(dossier / cle),
                                    content_type="image/png")
        return len(images)

    def lire(self, cle: str) -> bytes | None:
        """Contenu d'une image, ou None si elle n'existe pas."""
        try:
            reponse = self.client.get_object(self.bucket, cle)
        except S3Error as e:
            if e.code == "NoSuchKey":
                return None
            raise
        try:
            return reponse.read()
        finally:
            reponse.close()
            reponse.release_conn()


def obtenir_fichiers() -> StockageMinio | None:
    """Stockage MinIO, ou None s'il n'est pas configuré."""
    return StockageMinio() if os.getenv("MINIO_ENDPOINT", "").strip() else None
