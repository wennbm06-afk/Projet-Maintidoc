"""Étape 6 du RAG : construction de la réponse à partir des sources récupérées.

Livrable 2 : réponse EXTRACTIVE, sans modèle génératif.
1. On prend les passages et tableaux parmi les meilleurs résultats autorisés.
2. On recolle les phrases coupées par la mise en page du PDF, puis on écarte
   les lignes sans contenu utile (titres, légendes, traçabilité, en-têtes).
3. Chaque ligne est vectorisée avec le même encodeur que la question ; on
   garde les MAX_PHRASES lignes les plus proches (cosinus), toutes différentes.
4. Chaque phrase est suivie de sa citation [document_id, page] : la réponse
   ne contient que du texte réellement présent dans une source autorisée.
5. Autre véhicule : si la question nomme un véhicule (Honda, scooter, Jeep…) absent
   de tous les résultats autorisés, pas de réponse (voir famille.py).
   Abstention : si le meilleur passage est sous le seuil de similarité de
   l'encodeur (`seuil_abstention`) et qu'aucune photo n'est fournie, le système
   répond qu'il ne sait pas. Le seuil est une heuristique propre à chaque encodeur.
6. Avertissements : sources contradictoires (usage_test = contradictoire),
   question ambiguë (usage_test = ambigu), aucune source accessible.

En semaine 3, la fonction `generer_reponse` sera remplacée par un appel à
Qwen2.5-VL (extraits + figures) ; les citations resteront celles des sources.
"""
import re

import numpy as np

from src.recherche.famille import NOMS, famille_hors_resultats

MAX_PHRASES = 3
MAX_SOURCES = 8       # passages et tableaux examinés
LONGUEUR_MIN = 25     # caractères : en dessous, la ligne n'apporte pas d'information
LIGNES_IGNOREES = re.compile(
    r"^(Figure \d|Source|Rédaction|Vérification|Fiches liées|Élément \| Valeur|Constat \|"
    r"|Un seul problème|Synthèse rédigée|PROBLÈME \d|Famille \||Problème \|)|\| Type :", re.IGNORECASE)


def recoller(texte: str) -> list[str]:
    """Phrases d'un passage : recolle une ligne à la précédente si celle-ci n'est
    pas terminée et que la suite commence par une minuscule ou un chiffre."""
    phrases: list[str] = []
    for ligne in (l.strip() for l in texte.split("\n")):
        if not ligne:
            continue
        precedente = phrases[-1] if phrases else ""
        if (precedente and " | " not in precedente and " | " not in ligne
                and precedente[-1] not in ".!?;:" and (ligne[0].islower() or ligne[0].isdigit())):
            phrases[-1] = f"{precedente} {ligne}"
        else:
            phrases.append(ligne)
    return phrases


def _est_exploitable(ligne: str, res: dict) -> bool:
    """Vraie phrase ou rangée de tableau (ni titre, ni légende, ni traçabilité)."""
    if len(ligne) < LONGUEUR_MIN or LIGNES_IGNOREES.search(ligne) or "©" in ligne:
        return False
    if ligne.lower() in (res.get("titre") or "").lower():
        return False
    return " | " in ligne or ligne[-1] in ".!;"


def _lignes_candidates(resultats: list[dict]) -> list[tuple[str, dict]]:
    """(ligne, résultat d'origine) pour les passages et tableaux retenus."""
    candidates, vues = [], set()
    textuels = [r for r in resultats if r["type_element"] in ("passage", "tableau")][:MAX_SOURCES]
    for res in textuels:
        for ligne in recoller(res.get("texte_complet") or res.get("extrait") or ""):
            if not _est_exploitable(ligne, res) or ligne.lower() in vues:
                continue
            vues.add(ligne.lower())
            candidates.append((ligne.replace(" | ", " : ", 1), res))
    return candidates


def _citation(res: dict) -> dict:
    return {"document_id": res["document_id"], "page": res["page"],
            "element_id": res["element_id"], "version": res.get("version")}


def _avertissements(resultats: list[dict]) -> list[str]:
    """Signale les cas du corpus prévus pour tester la prudence de l'assistant."""
    messages = []
    contradictoires = {(r["document_id"], r.get("version")) for r in resultats
                       if r.get("usage_test") == "contradictoire"}
    if contradictoires:
        liste = ", ".join(f"{d} ({v})" for d, v in sorted(contradictoires))
        messages.append(f"Sources contradictoires dans le corpus : {liste}. "
                        "Appliquer la version en vigueur (la plus récente) et le signaler.")
    ambigus = sorted({r["document_id"] for r in resultats if r.get("usage_test") == "ambigu"})
    if ambigus:
        messages.append(f"Question ambiguë : {', '.join(ambigus)} décrit plusieurs causes possibles. "
                        "Précisez la situation (que se passe-t-il exactement, à l'arrêt ou en roulant ?).")
    return messages


def generer_reponse(question: str, utilisateur: dict, resultats: list[dict],
                    vecteur_question: np.ndarray, encodeurs,
                    score_texte: float | None = None, avec_photo: bool = False,
                    passages: list[dict] | None = None) -> dict:
    """Réponse extractive : {texte, citations, avertissements, phrases}.

    `score_texte` : cosinus du meilleur passage, comparé au seuil d'abstention.
    `passages` : passages où chercher les phrases (défaut : les résultats affichés).
    """
    autre_vehicule = famille_hors_resultats(question, resultats)
    if autre_vehicule:
        return {"texte": (f"Bonjour {utilisateur['nom']}, votre question porte sur "
                          f"{NOMS[autre_vehicule]}, mais aucun document de ce véhicule n'est "
                          "accessible avec vos droits. Je ne réponds pas avec la fiche d'un autre véhicule."),
                "citations": [], "avertissements": [], "phrases": []}
    hors_corpus = (not avec_photo and score_texte is not None
                   and score_texte < encodeurs.seuil_abstention)
    if not resultats or hors_corpus:
        return {"texte": (f"Bonjour {utilisateur['nom']}, aucun document accessible avec vos "
                          "droits ne correspond à cette question. Je préfère ne pas répondre."),
                "citations": [], "avertissements": [], "phrases": []}

    candidates = _lignes_candidates(passages or resultats)
    phrases = []
    if candidates:
        vecteurs = encodeurs.textes([ligne for ligne, _ in candidates])
        scores = vecteurs @ np.asarray(vecteur_question, dtype=np.float32)
        for i in np.argsort(-scores)[:MAX_PHRASES]:
            if scores[i] <= 0:
                break  # aucun terme commun avec la question
            ligne, res = candidates[i]
            phrases.append({"texte": ligne, "score": round(float(scores[i]), 4), **_citation(res)})

    if phrases:
        corps = "\n".join(f"- {p['texte']} [{p['document_id']}, p. {p['page']}]" for p in phrases)
        texte = f"Bonjour {utilisateur['nom']}. D'après les documents auxquels vous avez accès :\n{corps}"
    else:
        premier = resultats[0]
        texte = (f"Bonjour {utilisateur['nom']}. Élément le plus pertinent : « {premier['titre']} » "
                 f"[{premier['document_id']}, p. {premier['page']}] (voir la figure ci-dessous).")

    citations, vues = [], set()
    for source in phrases or resultats[:1]:
        cle = (source["document_id"], source["page"])
        if cle not in vues:
            vues.add(cle)
            citations.append(_citation(source))
    return {"texte": texte, "citations": citations,
            "avertissements": _avertissements(resultats[:MAX_SOURCES]), "phrases": phrases}
