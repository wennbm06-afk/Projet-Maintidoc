"""Fusion de listes classées par Reciprocal Rank Fusion (RRF).

Pour un élément d, score(d) = somme sur les listes L où d apparaît de
1 / (k + rang_L(d)), avec rang commençant à 1 et k = 60 (valeur de l'article
d'origine, Cormack et al., SIGIR 2009).

Pourquoi RRF : les scores bruts de BGE-M3 (texte) et de CLIP (images) ne sont
pas comparables entre eux (espaces et distributions différents). RRF n'utilise
que les rangs, donc aucune normalisation à régler.
"""


def rrf(listes: dict[str, list[dict]], k: int = 60) -> list[dict]:
    """Fusionne des listes de résultats {"element_id", ...} déjà triées.

    `listes` associe un nom de source (« texte », « image_texte », « photo »)
    à sa liste. Renvoie les éléments uniques triés par score RRF décroissant,
    chacun complété par `score` (RRF) et `rangs` (rang dans chaque source).
    """
    fusion: dict[str, dict] = {}
    for source, resultats in listes.items():
        for rang, res in enumerate(resultats, start=1):
            entree = fusion.setdefault(res["element_id"], {**res, "score": 0.0, "rangs": {}})
            entree["score"] += 1.0 / (k + rang)
            entree["rangs"][source] = rang
    return sorted(fusion.values(), key=lambda r: r["score"], reverse=True)
