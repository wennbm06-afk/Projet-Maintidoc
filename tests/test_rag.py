"""Tests des étapes du RAG : requête, tokenisation, vectorisation, consultation,
fusion et réponse citée (index en mémoire préparé par conftest.py)."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from src.indexation.encodeurs import descripteur_visuel
from src.indexation.encodeurs.hachage import EncodeursHachage
from src.indexation.encodeurs.tfidf import EncodeursTfidf, tokeniser
from src.interface.api import app
from src.recherche.reponse import generer_reponse, recoller
from src.recherche.requete import construire_requete

client = TestClient(app)


def chercher(question, utilisateur="tech_voiture", **extra):
    r = client.post("/search", json={"question": question, "utilisateur": utilisateur, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_trace_des_etapes_du_rag():
    data = chercher("Que signifie le témoin ABS allumé en roulant ?")
    etapes = data["etapes"]
    for etape in ("1_requete", "2_droits", "3_tokenisation", "4_vectorisation",
                  "5_consultation", "6_fusion", "7_reponse", "durees_ms"):
        assert etape in etapes
    assert "abs" in etapes["3_tokenisation"]["tokens"]           # tokenisation
    assert etapes["4_vectorisation"]["texte"]["dimension"] > 0    # vectorisation
    assert etapes["5_consultation"]["texte"]["candidats"] > 0     # consultation de Qdrant
    assert etapes["2_droits"]["groupes"] == ["techniciens_auto"]


def test_reponse_citee_uniquement_depuis_des_sources_autorisees():
    data = chercher("Que signifie le témoin ABS allumé en roulant ?")
    assert data["citations"], "la réponse doit citer au moins une source"
    autorises = {r["document_id"] for r in data["resultats"]}
    for c in data["citations"]:
        assert c["document_id"] in autorises
        assert f"[{c['document_id']}, p. {c['page']}]" in data["reponse"]
        assert c["document_id"].startswith(("jl_", "proc_"))  # famille voiture uniquement


def test_texte_seul_n_interroge_que_l_index_texte():
    data = chercher("témoin ABS", configuration="texte_seul")
    assert set(data["etapes"]["4_vectorisation"]) == {"texte"}
    assert all(r["type_element"] in ("passage", "tableau") for r in data["resultats"])


def test_avertissement_sources_contradictoires():
    data = chercher("Faut-il effacer les codes défaut OBD-II à la réception du véhicule ?", k=5)
    assert any("contradictoires" in a for a in data["avertissements"])


def test_photo_ajoute_une_source_de_recherche():
    image = Image.new("RGB", (64, 64), (200, 30, 30))
    tampon = io.BytesIO()
    image.save(tampon, format="PNG")
    data = chercher("témoin", photo_base64=base64.b64encode(tampon.getvalue()).decode())
    assert data["photo_utilisee"]
    assert "photo" in data["etapes"]["4_vectorisation"]


def test_question_faite_d_espaces_refusee():
    r = client.post("/search", json={"question": "   ", "utilisateur": "tech_voiture"})
    assert r.status_code == 422


def test_requete_invalide():
    with pytest.raises(ValueError):
        construire_requete("ok", "tech_voiture", configuration="inconnue")
    with pytest.raises(ValueError):
        construire_requete("ok", "tech_voiture", k=50)


# --- Qualité de la réponse extractive -------------------------------------------

def test_phrases_coupees_recollees():
    assert recoller("Lire les codes avec un lecteur sur la prise de\ndiagnostic à 16 broches.\n"
                    "Mettre le contact.") == [
        "Lire les codes avec un lecteur sur la prise de diagnostic à 16 broches.",
        "Mettre le contact."]


class _EncodeurSeuil(EncodeursHachage):
    seuil_abstention = 0.10


def _resultat(texte):
    return {"titre": "Grille", "document_id": "d", "page": 1, "element_id": "e", "version": "v1",
            "type_element": "passage", "texte_complet": texte}


def test_abstention_sous_le_seuil():
    enc = _EncodeurSeuil()
    v = enc.textes(["recette du tajine"])[0]
    res = [_resultat("Contrôler le niveau du liquide de frein.")]
    r = generer_reponse("recette du tajine", {"nom": "Wenn"}, res, v, enc, score_texte=0.02)
    assert "ne pas répondre" in r["texte"] and r["citations"] == []


def test_titre_jamais_renvoye_comme_reponse():
    enc = _EncodeurSeuil()
    v = enc.textes(["valeurs de référence du frein"])[0]
    res = [_resultat("Valeurs de référence (Wrangler JL 2026)\nContrôler le frein à chaque entretien.")]
    r = generer_reponse("valeurs de référence du frein", {"nom": "Wenn"}, res, v, enc, score_texte=0.5)
    assert [p["texte"] for p in r["phrases"]] == ["Contrôler le frein à chaque entretien."]


def test_question_moto_posee_par_le_technicien_voiture():
    """Wenn (voiture) ne doit pas recevoir une fiche Jeep pour une question Honda."""
    data = chercher("Le voyant d'injection PGM-FI de mon scooter clignote", "tech_voiture")
    assert "deux-roues" in data["reponse"] and data["citations"] == []
    assert all(r["document_id"].startswith(("jl_", "proc_")) for r in data["resultats"])


def test_question_moto_posee_par_le_technicien_moto():
    data = chercher("Le voyant d'injection PGM-FI de mon scooter clignote", "tech_moto")
    assert data["citations"] and all(c["document_id"].startswith("sh150_") for c in data["citations"])


def test_familles_citees():
    from src.recherche.famille import familles_citees
    assert familles_citees("Témoin HSTC sur mon SH150i") == {"deux_roues"}
    assert familles_citees("Témoin ABS allumé") == set()   # ABS existe sur les deux
    assert familles_citees("Boîte de transfert du Wrangler") == {"voiture"}


# --- Encodeur TF-IDF et descripteur visuel ----------------------------------------

def test_tokenisation_tfidf_normalise_accents_et_mots_vides():
    assert tokeniser("Le témoin ABS est allumé") == ["temoin", "abs", "allume"]
    assert "ytz8v" in tokeniser("Batterie YTZ8V 12 V")  # les codes sont conservés


def test_tfidf_classe_le_bon_passage_en_premier(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    enc = EncodeursTfidf()
    corpus = ["Témoin ABS allumé : antiblocage inactif", "Pression des pneus avant 200 kPa",
              "Vidange huile moteur 0,8 L"]
    enc.ajuster(corpus, tmp_path)
    scores = enc.textes(corpus) @ enc.textes(["que veut dire le voyant ABS ?"])[0]
    assert int(np.argmax(scores)) == 0
    assert EncodeursTfidf().dim_texte == enc.dim_texte  # rechargé depuis le disque


def test_descripteur_visuel_reconnait_une_image_degradee():
    def dessin(couleur):
        im = Image.new("RGB", (200, 150), (240, 240, 240))
        ImageDraw.Draw(im).ellipse((40, 30, 160, 120), fill=couleur)
        return im
    rouge, bleu = dessin((220, 30, 30)), dessin((30, 60, 220))
    photo = rouge.rotate(5, fillcolor=(240, 240, 240)).crop((10, 10, 190, 140))
    v = descripteur_visuel.decrire
    proche = float(v(photo) @ v(rouge)) / (np.linalg.norm(v(photo)) * np.linalg.norm(v(rouge)))
    loin = float(v(photo) @ v(bleu)) / (np.linalg.norm(v(photo)) * np.linalg.norm(v(bleu)))
    assert proche > loin
