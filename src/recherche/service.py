"""Service de recherche multimodale filtrée par groupe (livrable 2, partie 2.3).

Déroulé de `rechercher(question, utilisateur, photo)` :

1. Droits : groupes de l'utilisateur (config/utilisateurs.yaml). Utilisateur
   inconnu -> statut "refuse", aucune recherche n'est lancée.
2. Filtre d'accès construit AVANT la recherche et passé à chaque requête
   Qdrant : un document d'un autre groupe ne peut pas être récupéré.
3. Trois listes candidates (K_CANDIDATS chacune) :
   - « texte »       : question -> BGE-M3 -> passages et tableaux ;
   - « image_texte » : question -> CLIP multilingue -> figures et pages ;
   - « photo »       : photo fournie -> CLIP image -> figures et pages.
   En configuration "texte_seul", seule la liste « texte » est utilisée
   (configuration de référence de l'évaluation 2.5).
4. Fusion RRF, puis les k meilleurs (5 par défaut) avec document, page, type
   d'élément, extrait ou lien de miniature, score.

La génération de la réponse par le modèle vision-langage est prévue en
semaine 3 : elle est isolée dans `generer_reponse`, seul endroit à changer.
"""
import io

from PIL import Image

from src import config
from src.acces.controle import AccesRefuse, filtre_qdrant, groupes_de
from src.acces.utilisateurs import obtenir_utilisateur
from src.indexation.encodeurs import obtenir_encodeurs
from src.indexation.stockage import nom_collection, obtenir_client
from src.recherche.fusion import rrf

CONFIGURATIONS = ("texte_image", "texte_seul")
CHAMPS_RESULTAT = ("element_id", "document_id", "titre", "version", "page", "type_element",
                   "section", "equipement_id", "usage_test", "ocr", "chemin_image")


def generer_reponse(question: str, utilisateur: dict, resultats: list[dict]) -> str:
    """Texte de réponse affiché à l'utilisateur.

    Version livrable 2 : simple résumé des sources trouvées (la consigne
    n'exige pas encore de génération). En semaine 3, le corps de cette
    fonction appellera Qwen2.5-VL avec les extraits et les figures.
    """
    if not resultats:
        return (f"Bonjour {utilisateur['nom']}, aucun document accessible avec vos droits "
                "ne correspond à cette question.")
    premier = resultats[0]
    return (f"Bonjour {utilisateur['nom']}, {len(resultats)} éléments trouvés. Le plus pertinent : "
            f"« {premier['titre']} » ({premier['document_id']}, page {premier['page']}). "
            "La réponse rédigée par le modèle vision-langage arrivera en semaine 3.")


def _chercher(client, collection: str, vecteur, filtre, limite: int) -> list[dict]:
    """Requête vectorielle Qdrant AVEC le filtre d'accès (pré-filtrage)."""
    if not client.collection_exists(collection):
        return []
    reponse = client.query_points(collection, query=[float(x) for x in vecteur],
                                  query_filter=filtre, limit=limite, with_payload=True)
    return [{**p.payload, "score_brut": round(p.score, 4)} for p in reponse.points]


def _resultat_public(res: dict, rang: int) -> dict:
    """Champs renvoyés à l'interface pour un résultat."""
    sortie = {c: res.get(c) for c in CHAMPS_RESULTAT}
    sortie.update({
        "rang": rang,
        "score": round(res["score"], 5),
        "rangs_sources": res["rangs"],
        "extrait": (res.get("texte") or "")[:400],
        # Les images ne sont pas envoyées ici : l'interface les demande à
        # /figures/<element_id>, qui revérifie les droits.
        "miniature": f"/figures/{res['element_id']}" if res.get("chemin_image") else None,
    })
    return sortie


def rechercher(question: str, utilisateur: str, photo: bytes | None = None,
               config_recherche: str = "texte_image", k: int = 5, index: str = "principal",
               client=None, encodeurs=None) -> dict:
    """Recherche les k éléments les plus pertinents parmi les documents autorisés."""
    if config_recherche not in CONFIGURATIONS:
        raise ValueError(f"Configuration inconnue : {config_recherche}")

    # 1) Droits de l'utilisateur
    try:
        groupes = groupes_de(utilisateur)
    except AccesRefuse as e:
        return {"statut": "refuse", "reponse": str(e), "resultats": []}
    user = obtenir_utilisateur(utilisateur)

    # 2) Filtre construit avant toute recherche
    filtre = filtre_qdrant(groupes)
    client = client or obtenir_client()
    encodeurs = encodeurs or obtenir_encodeurs()

    # 3) Listes candidates
    listes = {}
    vecteur_texte = encodeurs.textes([question])[0]
    listes["texte"] = _chercher(client, nom_collection(index, "texte"), vecteur_texte,
                                filtre, config.K_CANDIDATS)
    if config_recherche == "texte_image":
        vecteur_clip = encodeurs.textes_vers_images([question])[0]
        listes["image_texte"] = _chercher(client, nom_collection(index, "images"), vecteur_clip,
                                          filtre, config.K_CANDIDATS)
        if photo:
            image = Image.open(io.BytesIO(photo))
            vecteur_photo = encodeurs.images([image])[0]
            listes["photo"] = _chercher(client, nom_collection(index, "images"), vecteur_photo,
                                        filtre, config.K_CANDIDATS)

    # 4) Fusion RRF et k meilleurs
    fusionnes = rrf(listes, k=config.K_RRF)[:k]
    resultats = [_resultat_public(r, rang) for rang, r in enumerate(fusionnes, start=1)]
    return {
        "statut": "ok",
        "reponse": generer_reponse(question, user, resultats),
        "question": question,
        "utilisateur": utilisateur,
        "groupes": groupes,
        "configuration": config_recherche,
        "photo_utilisee": bool(photo) and config_recherche == "texte_image",
        "resultats": resultats,
    }
