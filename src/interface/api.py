"""API FastAPI de MaintiDoc.

Lancement : uvicorn src.interface.api:app --reload    (doc : http://127.0.0.1:8000/docs)

Routes :
- POST /search                      : RAG complet (tokenisation, vectorisation,
                                      consultation Qdrant filtrée, fusion, réponse citée) ;
- GET  /pages/{document_id}/{page}  : image d'une page, si l'utilisateur y a droit ;
- GET  /figures/{element_id}        : image d'une figure (ou d'une page), idem ;
- GET  /health                      : l'API répond.

Identification : pour ce prototype, l'utilisateur est désigné par son
identifiant (config/utilisateurs.yaml). Une vraie authentification (jeton)
remplacera ce champ plus tard ; le contrôle des droits, lui, est déjà fait
côté serveur à chaque appel, y compris pour l'ouverture des pages et images.
"""
import base64
import binascii
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from src import config
from src.acces.controle import AccesRefuse, groupes_de, peut_consulter
from src.indexation.stockage import lire_element, obtenir_client
from src.recherche.service import rechercher
from src.stockage.fichiers import obtenir_fichiers
from src.stockage.metadonnees import obtenir_depot

app = FastAPI(title="MaintiDoc", version="0.2-L2")
TAILLE_MAX_PHOTO = 8 * 1024 * 1024  # 8 Mo : limite de taille d'image (budget du projet)


class Requete(BaseModel):
    """Corps attendu par POST /search."""
    question: str = Field(min_length=1, max_length=1000)   # question vide -> 422
    utilisateur: str
    photo_base64: str | None = None          # photo facultative, encodée en base64
    configuration: Literal["texte_image", "texte_seul"] = "texte_image"
    k: int = Field(default=5, ge=1, le=10)   # nombre de résultats renvoyés


@app.get("/health")
def health():
    """Vérifie simplement que l'API répond."""
    return {"ok": True}


@app.post("/search")
def search(req: Requete):
    """Recherche dans les seuls documents autorisés pour l'utilisateur."""
    photo = None
    if req.photo_base64:
        try:
            photo = base64.b64decode(req.photo_base64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=422, detail="photo_base64 invalide.") from None
        if len(photo) > TAILLE_MAX_PHOTO:
            raise HTTPException(status_code=413, detail="Photo trop lourde (8 Mo maximum).")

    try:
        res = rechercher(req.question, req.utilisateur, photo=photo,
                         config_recherche=req.configuration, k=req.k)
    except ValueError as e:  # requête invalide (ex. question faite seulement d'espaces)
        raise HTTPException(status_code=422, detail=str(e)) from None
    if res["statut"] == "refuse":
        # Utilisateur inconnu -> accès refusé, aucune recherche n'a été lancée
        raise HTTPException(status_code=403, detail=res["reponse"])
    return res


def _servir_image(element_id: str, utilisateur: str) -> Response:
    """Renvoie l'image d'un élément après vérification des droits."""
    try:
        groupes = groupes_de(utilisateur)
    except AccesRefuse as e:
        raise HTTPException(status_code=403, detail=str(e)) from None
    # Métadonnées : PostgreSQL s'il est configuré, sinon charge utile Qdrant
    depot = obtenir_depot()
    element = depot.lire(element_id) if depot else lire_element(obtenir_client(), element_id)
    if element is None or not element.get("chemin_image"):
        raise HTTPException(status_code=404, detail="Élément introuvable.")
    if not peut_consulter(groupes, element["groupes_acces"]):
        raise HTTPException(status_code=403, detail="Accès refusé à ce document.")
    # Image : MinIO s'il est configuré, sinon dossier de données
    fichiers = obtenir_fichiers()
    if fichiers:
        contenu = fichiers.lire(element["chemin_image"])
    else:
        chemin = config.data_dir() / element["chemin_image"]
        contenu = chemin.read_bytes() if chemin.exists() else None
    if contenu is None:
        raise HTTPException(status_code=404, detail="Image introuvable.")
    return Response(contenu, media_type="image/png")


@app.get("/figures/{element_id}")
def figure(element_id: str, utilisateur: str = Query(...)):
    """Image d'une figure ou d'une page (miniature des résultats)."""
    return _servir_image(element_id, utilisateur)


@app.get("/pages/{document_id}/{page}")
def page(document_id: str, page: int, utilisateur: str = Query(...)):
    """Image d'une page entière d'un document (citation vérifiable)."""
    return _servir_image(f"{document_id}_p{page}_page0", utilisateur)
