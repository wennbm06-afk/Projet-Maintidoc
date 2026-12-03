"""Orchestration du RAG : enchaîne les six étapes et garde une trace de chacune.

    1. requête        (requete.py)       validation et normalisation
    2. droits         (acces/controle.py) groupes de l'utilisateur -> filtre Qdrant
    3. tokenisation   (tokenisation.py)  tokens de la question
    4. vectorisation  (vectorisation.py) un vecteur par source de recherche
    5. consultation   (recuperation.py)  recherches Qdrant filtrées par groupe
    6. fusion         (fusion.py)        Reciprocal Rank Fusion -> k meilleurs
    7. réponse        (reponse.py)       phrases extraites + citations + avertissements

La trace (`etapes`) est renvoyée par l'API : elle permet de montrer, pendant
la démonstration, ce qui se passe réellement entre la question et la réponse.
"""
import time

from src import config
from src.acces.controle import AccesRefuse, filtre_qdrant, groupes_de
from src.acces.utilisateurs import obtenir_utilisateur
from src.recherche.fusion import rrf
from src.recherche.recuperation import consulter_index
from src.recherche.reponse import generer_reponse
from src.recherche.requete import RequeteRAG
from src.recherche.tokenisation import tokeniser_question
from src.recherche.vectorisation import vectoriser

CHAMPS_RESULTAT = ("element_id", "document_id", "titre", "version", "page", "type_element",
                   "section", "equipement_id", "famille", "usage_test", "ocr", "chemin_image")


class Chrono:
    """Mesure la durée de chaque étape, en millisecondes."""

    def __init__(self):
        self.durees, self._t = {}, time.perf_counter()

    def top(self, etape: str):
        maintenant = time.perf_counter()
        self.durees[etape] = round((maintenant - self._t) * 1000, 1)
        self._t = maintenant


def _resultat_public(res: dict, rang: int) -> dict:
    """Champs d'un résultat renvoyés à l'interface (jamais l'image elle-même)."""
    sortie = {c: res.get(c) for c in CHAMPS_RESULTAT}
    sortie.update({
        "rang": rang,
        "score": round(res["score"], 5),
        "rangs_sources": res["rangs"],
        "extrait": (res.get("texte") or "")[:400],
        "texte_complet": res.get("texte") or "",
        # L'interface demande l'image à /figures/<element_id>, qui revérifie les droits
        "miniature": f"/figures/{res['element_id']}" if res.get("chemin_image") else None,
    })
    return sortie


def executer_rag(requete: RequeteRAG, client, encodeurs, index: str = "principal") -> dict:
    """Exécute le RAG complet pour une requête déjà validée."""
    chrono = Chrono()

    # 2) Droits : utilisateur inconnu -> refus, aucune recherche n'est lancée
    try:
        groupes = groupes_de(requete.utilisateur)
    except AccesRefuse as e:
        return {"statut": "refuse", "reponse": str(e), "resultats": []}
    utilisateur = obtenir_utilisateur(requete.utilisateur)
    filtre = filtre_qdrant(groupes)
    chrono.top("droits")

    # 3) Tokenisation
    tokens = tokeniser_question(requete.question, encodeurs)
    chrono.top("tokenisation")

    # 4) Vectorisation
    vecteurs = vectoriser(requete, encodeurs)
    chrono.top("vectorisation")

    # 5) Consultation de Qdrant (filtre appliqué dans chaque requête)
    listes = consulter_index(client, vecteurs, filtre, index, config.K_CANDIDATS)
    chrono.top("consultation")

    # 6) Fusion RRF et k meilleurs
    fusionnes = rrf(listes, k=config.K_RRF)
    resultats = [_resultat_public(r, rang) for rang, r in enumerate(fusionnes[:requete.k], 1)]
    # La réponse peut citer d'autres passages des MÊMES documents que les résultats
    documents = {r["document_id"] for r in resultats}
    passages = [{**r, "texte_complet": r.get("texte") or ""} for r in fusionnes
                if r["document_id"] in documents]
    chrono.top("fusion")

    # 7) Réponse extractive citée
    reponse = generer_reponse(requete.question, utilisateur, resultats,
                              vecteurs["texte"].valeurs, encodeurs,
                              score_texte=(listes["texte"][0]["score_brut"]
                                           if listes["texte"] else None),
                              avec_photo=requete.avec_photo, passages=passages)
    chrono.top("reponse")

    return {
        "statut": "ok",
        "reponse": reponse["texte"],
        "citations": reponse["citations"],
        "avertissements": reponse["avertissements"],
        "question": requete.question,
        "utilisateur": requete.utilisateur,
        "groupes": groupes,
        "configuration": requete.configuration,
        "photo_utilisee": requete.avec_photo,
        "resultats": resultats,
        "etapes": {
            "1_requete": {"question": requete.question, "configuration": requete.configuration,
                          "photo": requete.avec_photo, "k": requete.k},
            "2_droits": {"utilisateur": requete.utilisateur, "groupes": groupes,
                         "filtre_qdrant": f"groupes_acces contient l'un de {groupes}"},
            "3_tokenisation": tokens.trace(),
            "4_vectorisation": {s: v.trace() for s, v in vecteurs.items()},
            "5_consultation": {s: {"candidats": len(l),
                                   "meilleur": (f"{l[0]['document_id']} p.{l[0]['page']} "
                                                f"(cos {l[0]['score_brut']})") if l else None}
                               for s, l in listes.items()},
            "6_fusion": {"methode": f"Reciprocal Rank Fusion (k = {config.K_RRF})",
                         "elements_uniques": len(fusionnes), "retenus": len(resultats)},
            "7_reponse": {"methode": "extractive (phrases des sources + citations)",
                          "phrases": reponse["phrases"]},
            "durees_ms": chrono.durees,
        },
    }
