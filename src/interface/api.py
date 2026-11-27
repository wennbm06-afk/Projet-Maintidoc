"""API FastAPI : POST /search.

Lancement : uvicorn src.interface.api:app --reload
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.recherche.service import rechercher

app = FastAPI(title="MaintiDoc")


class Requete(BaseModel):
    """Corps attendu par POST /search."""
    question: str = Field(min_length=1)  # question vide refusée (erreur 422)
    utilisateur: str


@app.get("/health")
def health():
    """Vérifie simplement que l'API répond."""
    return {"ok": True}


@app.post("/search")
def search(req: Requete):
    """Transmet la question au service et renvoie sa réponse."""
    res = rechercher(req.question, req.utilisateur)
    # Utilisateur inconnu -> accès refusé (HTTP 403)
    if res["statut"] == "refuse":
        raise HTTPException(status_code=403, detail=res["reponse"])
    return res
