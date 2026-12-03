"""Lecture de corpus/inventaire.csv (livrable 1).

Les métadonnées de chaque élément indexé viennent de l'inventaire
(consigne 2.1). Certaines colonnes contiennent plusieurs valeurs séparées par
« ; » (ex. groupe_acces = "techniciens_auto ; responsables") : on les
transforme en listes pour pouvoir filtrer dessus dans Qdrant.
"""
import csv
from pathlib import Path

# Colonnes à plusieurs valeurs, séparées par « ; »
COLONNES_LISTES = ("groupe_acces", "equipement_id", "famille_equipement")


def _liste(valeur: str) -> list[str]:
    """« a ; b » -> ["a", "b"] (valeurs vides retirées)."""
    return [v.strip() for v in (valeur or "").split(";") if v.strip()]


def lire_inventaire(corpus_dir: str | Path) -> list[dict]:
    """Renvoie une liste de dictionnaires, un par document de l'inventaire.

    Vérifie au passage que chaque fichier cité existe : un inventaire
    incohérent doit arrêter l'ingestion plutôt que produire un index incomplet.
    """
    corpus_dir = Path(corpus_dir)
    chemin = corpus_dir / "inventaire.csv"
    if not chemin.exists():
        raise FileNotFoundError(
            f"Inventaire introuvable : {chemin}. Le corpus du livrable 1 doit être "
            "copié dans corpus/ (ou indiquez --corpus / CORPUS_DIR)."
        )

    documents = []
    with open(chemin, encoding="utf-8", newline="") as f:
        for ligne in csv.DictReader(f):
            doc = {cle: (val or "").strip() for cle, val in ligne.items()}
            for col in COLONNES_LISTES:
                doc[col] = _liste(doc.get(col, ""))
            doc["chemin_pdf"] = corpus_dir / doc["fichier"]
            if not doc["chemin_pdf"].exists():
                raise FileNotFoundError(f"Fichier absent du corpus : {doc['chemin_pdf']}")
            if not doc["groupe_acces"]:
                # Sans groupe, le document serait invisible ou, pire, mal filtré
                raise ValueError(f"groupe_acces vide pour {doc['document_id']}")
            documents.append(doc)
    return documents
