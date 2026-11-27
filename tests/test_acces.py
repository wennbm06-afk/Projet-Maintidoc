"""Tests de POST /search (mode écho : aucun appel réseau).

Les tests de contrôle d'accès sur les documents (un utilisateur ne voit pas
les documents d'un autre groupe) seront ajoutés quand l'index Qdrant existera.
"""
from fastapi.testclient import TestClient

from src.interface.api import app

client = TestClient(app)


def test_reponse_non_vide():
    r = client.post("/search", json={"question": "Comment changer une bougie ?", "utilisateur": "tech_voiture"})
    assert r.status_code == 200
    data = r.json()
    assert data["statut"] == "ok"
    assert data["reponse"].strip() != ""


def test_reponse_pour_les_deux_utilisateurs():
    for utilisateur, nom in [("tech_voiture", "Wenn"), ("tech_moto", "Yahya")]:
        r = client.post("/search", json={"question": "bonjour", "utilisateur": utilisateur})
        assert r.status_code == 200
        assert nom in r.json()["reponse"]


def test_utilisateur_inconnu_refuse():
    r = client.post("/search", json={"question": "bonjour", "utilisateur": "inconnu"})
    assert r.status_code == 403
    assert "reponse" not in r.json()  # aucune réponse renvoyée


def test_question_vide_refusee():
    r = client.post("/search", json={"question": "", "utilisateur": "tech_voiture"})
    assert r.status_code == 422
