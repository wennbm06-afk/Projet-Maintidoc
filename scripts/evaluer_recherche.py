"""Première évaluation de la recherche (livrable 2, partie 2.5 + bonus).

Pour chaque question de eval/questions_test.csv et chacune des deux
configurations (« texte_seul » puis « texte_image » = texte + images fusionnés
par RRF), on lance la recherche (10 résultats) et on note :
- trouve_top5      : un élément attendu (document_id + page) est-il dans les 5 premiers ?
- rang_premier_bon : rang du premier bon résultat dans les 10 premiers (vide sinon) ;
- top5             : les 5 premiers résultats, pour l'analyse des échecs.

Métriques (bonus) calculées sur les questions qui attendent un document :
- Recall@5 = part des questions avec un élément attendu dans le top 5 ;
- MRR@10   = moyenne de 1 / rang du premier bon résultat (0 s'il est absent du top 10).

Questions « acces » (élément attendu : aucun) : succès si AUCUN résultat
n'appartient à un document interdit pour l'utilisateur (contrôle de fuite).

Usage : python scripts/evaluer_recherche.py   (l'API doit être arrêtée en mode Qdrant local)
Sorties : eval/resultats_evaluation.csv et eval/metriques_recherche.json
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

from src import config  # noqa: E402
from src.acces.controle import groupes_de  # noqa: E402
from src.ingestion.inventaire import lire_inventaire  # noqa: E402
from src.recherche.service import rechercher  # noqa: E402

CONFIGURATIONS = ("texte_seul", "texte_image")


def attendus(champ: str) -> set[tuple[str, int]]:
    """« doc_a p.1 ; doc_b p.2 » -> {("doc_a", 1), ("doc_b", 2)}."""
    return {(m.group(1), int(m.group(2)))
            for m in re.finditer(r"([a-z0-9_]+)\s+p\.(\d+)", champ)}


def evaluer(questions: list[dict], inventaire: dict) -> tuple[list[dict], dict]:
    lignes = []
    for q in questions:
        photo = (RACINE / "eval" / q["photo"]).read_bytes() if q["photo"] else None
        cibles = attendus(q["elements_attendus"])
        groupes = set(groupes_de(q["utilisateur"]))
        for conf in CONFIGURATIONS:
            debut = time.perf_counter()
            res = rechercher(q["question"], q["utilisateur"], photo=photo,
                             config_recherche=conf, k=10)["resultats"]
            duree = time.perf_counter() - debut
            rang = next((r["rang"] for r in res if (r["document_id"], r["page"]) in cibles), None)
            fuites = [r["document_id"] for r in res
                      if not groupes & set(inventaire[r["document_id"]]["groupe_acces"])]
            lignes.append({
                "question_id": q["question_id"], "type_question": q["type_question"],
                "utilisateur": q["utilisateur"], "configuration": conf,
                "photo": "oui" if photo else "non",
                "elements_attendus": q["elements_attendus"],
                "trouve_top5": ("" if not cibles else ("oui" if rang and rang <= 5 else "non")),
                "rang_premier_bon": rang or "",
                "rr_10": (round(1 / rang, 3) if rang else 0) if cibles else "",
                "fuite": "oui" if fuites else "non",
                "top5": " ; ".join(f"{r['document_id']} p.{r['page']} ({r['type_element']})"
                                   for r in res[:5]),
                "duree_s": round(duree, 2),
            })

    metriques = {}
    for conf in CONFIGURATIONS:
        avec_cible = [l for l in lignes if l["configuration"] == conf and l["trouve_top5"]]
        photos = [l for l in avec_cible if l["photo"] == "oui"]
        metriques[conf] = {
            "questions_evaluees": len(avec_cible),
            "recall_at_5": round(sum(l["trouve_top5"] == "oui" for l in avec_cible) / len(avec_cible), 3),
            "mrr_at_10": round(sum(l["rr_10"] for l in avec_cible) / len(avec_cible), 3),
            "recall_at_5_questions_photo": round(
                sum(l["trouve_top5"] == "oui" for l in photos) / len(photos), 3) if photos else None,
            "fuites": sum(l["fuite"] == "oui" for l in lignes if l["configuration"] == conf),
            "duree_moyenne_s": round(sum(l["duree_s"] for l in lignes if l["configuration"] == conf)
                                     / len(questions), 2),
        }
    return lignes, metriques


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sortie", default=str(RACINE / "eval"),
                   help="dossier des résultats (défaut : eval/)")
    sortie = Path(p.parse_args().sortie)
    sortie.mkdir(parents=True, exist_ok=True)

    with open(RACINE / "eval" / "questions_test.csv", encoding="utf-8", newline="") as f:
        questions = list(csv.DictReader(f))
    inventaire = {d["document_id"]: d for d in lire_inventaire(config.corpus_dir())}
    lignes, metriques = evaluer(questions, inventaire)

    with open(sortie / "resultats_evaluation.csv", "w", encoding="utf-8", newline="") as f:
        ecrivain = csv.DictWriter(f, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)
    with open(sortie / "metriques_recherche.json", "w", encoding="utf-8") as f:
        json.dump(metriques, f, ensure_ascii=False, indent=2)

    for l in lignes:
        print(f"{l['question_id']} {l['configuration']:<12} top5={l['trouve_top5'] or '-':<4} "
              f"rang={str(l['rang_premier_bon']):<3} fuite={l['fuite']}  {l['top5'][:110]}")
    print(json.dumps(metriques, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
