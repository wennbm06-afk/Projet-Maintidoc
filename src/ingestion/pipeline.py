"""Chaîne d'ingestion complète : inventaire -> extraction -> indexation.

Utilisée par scripts/ingest.py (corpus entier) et par les tests (sous-ensemble
de documents, encodeurs de hachage, Qdrant en mémoire).
"""
import json
import time
from datetime import datetime
from pathlib import Path

from src.indexation.indexer import indexer
from src.ingestion.extraction import extraire_document
from src.ingestion.inventaire import lire_inventaire
from src.stockage.fichiers import obtenir_fichiers
from src.stockage.metadonnees import obtenir_depot


def ingerer(corpus_dir: str | Path, dossier_donnees: str | Path, client, encodeurs,
            documents: list[str] | None = None, moteur_ocr: str | None = None,
            journal=print) -> dict:
    """Ingère le corpus (ou les `documents` listés) et renvoie un résumé.

    Écrit aussi, dans dossier_donnees :
    - elements.jsonl  : un élément par ligne (inspection, rapport) ;
    - index_info.json : modèles, révisions, nombres d'éléments, durées.
    """
    dossier_donnees = Path(dossier_donnees)
    dossier_donnees.mkdir(parents=True, exist_ok=True)

    inventaire = lire_inventaire(corpus_dir)
    if documents:
        inconnus = set(documents) - {d["document_id"] for d in inventaire}
        if inconnus:
            raise ValueError(f"document_id absents de l'inventaire : {sorted(inconnus)}")
        inventaire = [d for d in inventaire if d["document_id"] in documents]

    # 1) Extraction (PyMuPDF + OCR des scans)
    debut = time.perf_counter()
    elements = []
    for doc in inventaire:
        extraits = extraire_document(doc, dossier_donnees, moteur_ocr)
        elements.extend(extraits)
        journal(f"  {doc['document_id']:<40} {len(extraits):3d} éléments"
                f"{'  [index de test]' if doc['usage_test'] == 'injection' else ''}")
    duree_extraction = time.perf_counter() - debut

    # 2) Indexation (BGE-M3 + CLIP -> Qdrant)
    stats = indexer(elements, encodeurs, client, dossier_donnees)

    # 3) Métadonnées dans PostgreSQL et images dans MinIO, s'ils sont configurés
    depot, fichiers = obtenir_depot(), obtenir_fichiers()
    if depot:
        depot.remplacer(elements)
        stats["postgres_lignes"] = depot.compter()
    if fichiers:
        stats["minio_images"] = fichiers.envoyer(elements, dossier_donnees)

    with open(dossier_donnees / "elements.jsonl", "w", encoding="utf-8") as f:
        for e in elements:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    resume = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "corpus": str(corpus_dir),
        "documents": len(inventaire),
        "elements": len(elements),
        "par_type": {t: sum(e["type_element"] == t for e in elements)
                     for t in ("passage", "tableau", "figure", "page")},
        "encodeurs": encodeurs.nom,
        "modeles": encodeurs.description(),
        "duree_extraction_s": round(duree_extraction, 1),
        "indexation": stats,
    }
    with open(dossier_donnees / "index_info.json", "w", encoding="utf-8") as f:
        json.dump(resume, f, ensure_ascii=False, indent=2)
    return resume
