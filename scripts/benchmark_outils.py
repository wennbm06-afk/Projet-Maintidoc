"""Benchmarking des outils non fixés par le cahier des charges (consigne 2).

Mêmes données, même machine, quatre critères (qualité, temps, mémoire, licence).

1. OCR local - EasyOCR contre RapidOCR
   - données : la page scannée du corpus (bulletin_technique_piege_scan,
     transcription de référence dans eval/ocr_reference/) + 4 pages à couche
     texte rendues en image (référence = texte natif du PDF) ;
   - qualité : CER (taux d'erreur caractère = distance d'édition / longueur),
     plus bas = meilleur, sur la page scannée et en moyenne sur les 5 pages.

2. Recherche de figures - familles d'encodeurs (src/indexation/encodeurs/)
   - `reels`   : CLIP ViT-B/32 + encodeur de texte multilingue (si installé) ;
   - `tfidf`   : légende TF-IDF (question) + descripteur visuel (photo) ;
   - `hachage` : sac de mots haché + vignette 16 x 16 (référence basse) ;
   - données : les 40 figures du corpus (index principal) ;
   - tâche A, question -> figure : requête = description française de la
     figure tirée de sa légende (« témoin ABS (jaune) », « bouton Start »…) ;
   - tâche B, photo -> figure : chaque figure dégradée comme une photo
     (recadrage, rotation, flou, scripts/preparer_photos_eval.py) ;
   - qualité : figures attendues retrouvées dans le top 5 (sur 40).

Chaque option tourne dans un sous-processus pour mesurer sa mémoire (RSS
maximale) sans être faussée par les autres. Une option impossible à lancer
sur ce poste (modèle non téléchargé) est notée « non mesurée », jamais inventée.

Prérequis : scripts/ingest.py déjà lancé (figures et vocabulaire dans data/).
Usage : python scripts/benchmark_outils.py   -> eval/benchmark_outils.csv
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))

PAGES_OCR_NATIVES = [("jl_temoin_abs", 2), ("sh150_pression_pneus_basse", 2),
                     ("interne_grille_tarifaire", 1), ("proc_lecture_obd_v2", 1)]
LICENCES = {
    "easyocr": "Apache-2.0", "rapidocr": "Apache-2.0",
    "reels": "MIT (CLIP) + Apache-2.0 (encodeur texte multilingue)",
    "tfidf": "BSD-3 (scikit-learn), code de l'équipe", "hachage": "code de l'équipe",
}


# --- Outils de mesure --------------------------------------------------------

class MemoireMax:
    """Échantillonne la RSS du processus courant pour garder le maximum."""

    def __init__(self):
        import psutil  # noqa: PLC0415

        self.proc, self.max, self._fin = psutil.Process(), 0, False

    def __enter__(self):
        def boucle():
            while not self._fin:
                self.max = max(self.max, self.proc.memory_info().rss)
                time.sleep(0.05)
        self._t = threading.Thread(target=boucle, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *_):
        self._fin = True
        self._t.join()


def normaliser(t: str) -> str:
    """Minuscules, espaces simplifiés : on compare le contenu, pas la mise en page."""
    t = unicodedata.normalize("NFC", t).lower()
    return re.sub(r"\s+", " ", t).strip()


def cer(reference: str, hypothese: str) -> float:
    """Taux d'erreur caractère = distance de Levenshtein / longueur de la référence."""
    r, h = normaliser(reference), normaliser(hypothese)
    precedente = list(range(len(h) + 1))
    for i, cr in enumerate(r, 1):
        courante = [i]
        for j, ch in enumerate(h, 1):
            courante.append(min(precedente[j] + 1, courante[j - 1] + 1,
                                precedente[j - 1] + (cr != ch)))
        precedente = courante
    return precedente[-1] / max(len(r), 1)


# --- Une option, exécutée dans un sous-processus ----------------------------

def executer_ocr(moteur: str, corpus: Path) -> dict:
    import fitz  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from src.ingestion.ocr import ocr_image  # noqa: PLC0415

    def rendu(doc_id, num):
        chemin = next((corpus / "documents").rglob(f"{doc_id}.pdf"))
        page = fitz.open(chemin)[num - 1]
        pix = page.get_pixmap(dpi=200)
        return page, Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    jeux = []
    _, image = rendu("bulletin_technique_piege_scan", 1)
    jeux.append(("bulletin_technique_piege_scan p.1 (scan)", image,
                 (RACINE / "eval/ocr_reference/bulletin_technique_piege_scan_p1.txt").read_text("utf-8")))
    for doc_id, num in PAGES_OCR_NATIVES:
        page, image = rendu(doc_id, num)
        jeux.append((f"{doc_id} p.{num}", image, page.get_text()))

    with MemoireMax() as mem:
        debut = time.perf_counter()
        ocr_image(jeux[0][1], moteur)  # 1er appel : charge le modèle (compté dans le temps)
        details = []
        for nom, image, reference in jeux:
            t0 = time.perf_counter()
            texte = ocr_image(image, moteur)
            details.append({"page": nom, "cer": round(cer(reference, texte), 3),
                            "duree_s": round(time.perf_counter() - t0, 1),
                            "debut_lu": texte[:120]})
        total = time.perf_counter() - debut
    return {"details": details, "duree_totale_s": round(total, 1),
            "cer_scan": details[0]["cer"],
            "cer_moyen": round(sum(d["cer"] for d in details) / len(details), 3),
            "memoire_max_go": round(mem.max / 1024**3, 2)}


def executer_vision(famille: str, donnees: Path) -> dict:
    """Tâches A (question -> figure) et B (photo -> figure) pour une famille d'encodeurs."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    os.environ["DATA_DIR"] = str(donnees)  # le TF-IDF relit son vocabulaire ici
    os.environ["HF_HUB_OFFLINE"] = "1"     # CLIP : cache local seulement, jamais de téléchargement
    from scripts.preparer_photos_eval import simuler_photo  # noqa: PLC0415
    from src.indexation.encodeurs import obtenir_encodeurs  # noqa: PLC0415

    figures = [json.loads(l) for l in open(donnees / "elements.jsonl", encoding="utf-8")]
    figures = [e for e in figures if e["type_element"] == "figure" and e["index"] == "principal"]
    requetes = []
    for e in figures:
        # « Figure 1 : photo réelle : témoin ABS (jaune) (Jeep Wrangler…) » -> « témoin ABS (jaune) »
        m = re.search(r"photo réelle\s*:\s*(.+?)\s*\((?:Jeep|Honda)", e["texte"])
        requetes.append(m.group(1) if m else e["titre"])
    images = [Image.open(donnees / e["chemin_image"]).convert("RGB") for e in figures]
    photos = [simuler_photo(im, graine=2000 + i) for i, im in enumerate(images)]

    def top5(matrice):
        rangs = [int(np.where(np.argsort(-matrice[i]) == i)[0][0]) + 1 for i in range(len(figures))]
        return sum(r <= 5 for r in rangs), sum(r == 1 for r in rangs)

    with MemoireMax() as mem:
        debut = time.perf_counter()
        enc = obtenir_encodeurs(famille)
        v_images = enc.images(images)
        if enc.texte_vers_image:  # CLIP : la question est projetée dans l'espace des images
            matrice_a = enc.textes_vers_images(requetes) @ v_images.T
        else:                     # sinon : la question est comparée aux légendes
            legendes = [e["texte_indexe"] if "texte_indexe" in e else e["texte"] for e in figures]
            matrice_a = enc.textes(requetes) @ enc.textes(legendes).T
        matrice_b = enc.images(photos) @ v_images.T
        duree = time.perf_counter() - debut
    a5, a1 = top5(matrice_a)
    b5, b1 = top5(matrice_b)
    return {"figures": len(figures), "question_top5": a5, "question_top1": a1,
            "photo_top5": b5, "photo_top1": b1, "duree_totale_s": round(duree, 1),
            "memoire_max_go": round(mem.max / 1024**3, 2), "exemples": requetes[:5]}


# --- Orchestration ------------------------------------------------------------

def lancer(composant: str, option: str, args) -> dict | None:
    """Relance ce script en sous-processus pour une seule option (None si échec)."""
    sortie = subprocess.run([sys.executable, __file__, "--un", composant, option,
                             "--corpus", args.corpus, "--donnees", args.donnees],
                            capture_output=True, text=True, encoding="utf-8")
    if sortie.returncode != 0:
        print(f"[{composant}/{option}] non mesuré : {sortie.stderr.strip().splitlines()[-1]}")
        return None
    return json.loads(sortie.stdout.strip().splitlines()[-1])


def main():
    from src import config  # noqa: PLC0415

    p = argparse.ArgumentParser()
    p.add_argument("--un", nargs=2, metavar=("COMPOSANT", "OPTION"), help=argparse.SUPPRESS)
    p.add_argument("--corpus", default=str(config.corpus_dir()))
    p.add_argument("--donnees", default=str(config.data_dir()))
    p.add_argument("--vision", nargs="*", default=["reels", "tfidf", "hachage"],
                   help="familles d'encodeurs comparées pour les figures")
    args = p.parse_args()

    if args.un:  # exécution d'une seule option (sous-processus)
        composant, option = args.un
        res = executer_ocr(option, Path(args.corpus)) if composant == "ocr" \
            else executer_vision(option, Path(args.donnees))
        print(json.dumps(res, ensure_ascii=False))
        return

    lignes, bruts = [], {}
    for option in ("easyocr", "rapidocr"):
        r = bruts[f"ocr/{option}"] = lancer("ocr", option, args)
        lignes.append({"composant": "OCR", "option": option, "licence": LICENCES[option],
                       **({"qualite": f"CER scan {r['cer_scan']:.1%} ; CER moyen 5 pages {r['cer_moyen']:.1%}",
                           "temps": f"{r['duree_totale_s']} s pour 5 pages (chargement compris)",
                           "memoire": f"{r['memoire_max_go']} Go"} if r else
                          {"qualite": "non mesuré", "temps": "", "memoire": ""})})
    for option in args.vision:
        r = bruts[f"vision/{option}"] = lancer("vision", option, args)
        lignes.append({"composant": "Recherche de figures", "option": option,
                       "licence": LICENCES[option],
                       **({"qualite": f"question -> figure : {r['question_top5']}/{r['figures']} top 5 "
                                      f"({r['question_top1']} au rang 1) ; photo -> figure : "
                                      f"{r['photo_top5']}/{r['figures']} top 5 ({r['photo_top1']} au rang 1)",
                           "temps": f"{r['duree_totale_s']} s (chargement + {r['figures']} figures)",
                           "memoire": f"{r['memoire_max_go']} Go"} if r else
                          {"qualite": "non mesuré sur ce poste (modèles non téléchargés)",
                           "temps": "", "memoire": ""})})

    # Décision : meilleure qualité mesurée (CER le plus bas ; plus de figures retrouvées)
    ocr = {o: bruts[f"ocr/{o}"] for o in ("easyocr", "rapidocr") if bruts[f"ocr/{o}"]}
    vision = {o: bruts[f"vision/{o}"] for o in args.vision if bruts[f"vision/{o}"]}
    meilleur_ocr = min(ocr, key=lambda o: ocr[o]["cer_moyen"]) if ocr else None
    meilleur_vision = max(vision, key=lambda o: vision[o]["question_top5"] + vision[o]["photo_top5"]) \
        if vision else None
    for l in lignes:
        if l["qualite"].startswith("non mesuré"):
            l["decision"] = "Non évalué (à relancer)"
        else:
            l["decision"] = "Retenu" if l["option"] in (meilleur_ocr, meilleur_vision) else "Écarté"

    with open(RACINE / "eval" / "benchmark_outils.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["composant", "option", "qualite", "temps", "memoire",
                                          "licence", "decision"])
        w.writeheader()
        w.writerows(lignes)
    with open(RACINE / "eval" / "benchmark_details.json", "w", encoding="utf-8") as f:
        json.dump(bruts, f, ensure_ascii=False, indent=2)
    for l in lignes:
        print(l)


if __name__ == "__main__":
    main()
