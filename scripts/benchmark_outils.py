"""Benchmarking des outils non fixés par le cahier des charges (consigne 2).

Deux composants, au moins deux options chacun, mêmes données, même machine,
quatre critères (qualité, temps, mémoire, licence) :

1. OCR local
   - options : EasyOCR, RapidOCR ;
   - données : la page scannée du corpus (bulletin_technique_piege_scan,
     transcription de référence dans eval/ocr_reference/) + 4 pages à couche
     texte rendues en image (référence = texte natif du PDF) ;
   - qualité : CER (taux d'erreur caractère, distance d'édition / longueur),
     plus bas = meilleur.
2. Encodeur texte-image (recherche d'une figure par une question en français)
   - options : CLIP ViT-B/32 avec encodeur de texte multilingue
     (clip-ViT-B-32-multilingual-v1) ; CLIP ViT-B/32 d'origine (texte anglais) ;
   - données : les 40 figures du corpus ; requête = description française de
     la figure tirée de sa légende (« témoin ABS (jaune) », « bouton Start »…) ;
   - qualité : nombre de figures attendues retrouvées dans le top 5 sur 40.

Chaque option tourne dans un sous-processus séparé pour mesurer sa mémoire
(RSS maximale) sans être faussée par les modèles déjà chargés.

Usage : python scripts/benchmark_outils.py     -> eval/benchmark_outils.csv
"""
import argparse
import csv
import json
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
OPTIONS = {
    "ocr": {"easyocr": "Apache-2.0", "rapidocr": "Apache-2.0"},
    "clip": {
        "clip-ViT-B-32-multilingual-v1": "MIT (CLIP) + Apache-2.0 (encodeur texte)",
        "clip-ViT-B-32": "MIT",
    },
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
    """Minuscules, espaces simplifiés (on compare le contenu, pas la mise en page)."""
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
    page, image = rendu("bulletin_technique_piege_scan", 1)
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
                            "duree_s": round(time.perf_counter() - t0, 1)})
        total = time.perf_counter() - debut
    return {"details": details, "duree_totale_s": round(total, 1),
            "cer_scan": details[0]["cer"],
            "cer_moyen": round(sum(d["cer"] for d in details) / len(details), 3),
            "memoire_max_go": round(mem.max / 1024**3, 2)}


def executer_clip(modele_texte: str, donnees: Path) -> dict:
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from sentence_transformers import SentenceTransformer  # noqa: PLC0415

    figures = [json.loads(l) for l in open(donnees / "elements.jsonl", encoding="utf-8")]
    figures = [e for e in figures if e["type_element"] == "figure" and e["index"] == "principal"]
    requetes = []
    for e in figures:
        # « Figure 1 : photo réelle : témoin ABS (jaune) (Jeep Wrangler…) » -> « témoin ABS (jaune) »
        m = re.search(r"photo réelle\s*:\s*(.+?)\s*\((?:Jeep|Honda)", e["texte"])
        requetes.append(m.group(1) if m else e["titre"])

    with MemoireMax() as mem:
        debut = time.perf_counter()
        modele_image = SentenceTransformer("clip-ViT-B-32", device="cpu")
        modele_txt = modele_image if modele_texte == "clip-ViT-B-32" else \
            SentenceTransformer(f"sentence-transformers/{modele_texte}", device="cpu")
        v_img = modele_image.encode([Image.open(donnees / e["chemin_image"]).convert("RGB")
                                     for e in figures], normalize_embeddings=True)
        v_txt = modele_txt.encode(requetes, normalize_embeddings=True)
        duree = time.perf_counter() - debut
    rangs = []
    for i in range(len(figures)):
        ordre = np.argsort(-(v_img @ v_txt[i]))
        rangs.append(int(np.where(ordre == i)[0][0]) + 1)
    return {"figures": len(figures), "top5": sum(r <= 5 for r in rangs),
            "top1": sum(r == 1 for r in rangs), "duree_totale_s": round(duree, 1),
            "memoire_max_go": round(mem.max / 1024**3, 2),
            "exemples": list(zip(requetes[:5], rangs[:5]))}


# --- Orchestration ------------------------------------------------------------

def lancer(composant: str, option: str, args) -> dict:
    """Relance ce script en sous-processus pour une seule option."""
    sortie = subprocess.run([sys.executable, __file__, "--un", composant, option,
                             "--corpus", args.corpus, "--donnees", args.donnees],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(sortie.stdout.strip().splitlines()[-1])


def main():
    from src import config  # noqa: PLC0415

    p = argparse.ArgumentParser()
    p.add_argument("--un", nargs=2, metavar=("COMPOSANT", "OPTION"), help=argparse.SUPPRESS)
    p.add_argument("--corpus", default=str(config.corpus_dir()))
    p.add_argument("--donnees", default=str(config.data_dir()))
    args = p.parse_args()

    if args.un:  # exécution d'une seule option (sous-processus)
        composant, option = args.un
        res = executer_ocr(option, Path(args.corpus)) if composant == "ocr" \
            else executer_clip(option, Path(args.donnees))
        print(json.dumps(res, ensure_ascii=False))
        return

    lignes, bruts = [], {}
    for option in OPTIONS["ocr"]:
        r = lancer("ocr", option, args)
        bruts[f"ocr/{option}"] = r
        lignes.append({"composant": "OCR", "option": option,
                       "qualite": f"CER scan {r['cer_scan']:.1%} ; CER moyen 5 pages {r['cer_moyen']:.1%}",
                       "temps": f"{r['duree_totale_s']} s pour 5 pages (chargement compris)",
                       "memoire": f"{r['memoire_max_go']} Go", "licence": OPTIONS["ocr"][option]})
    for option in OPTIONS["clip"]:
        r = lancer("clip", option, args)
        bruts[f"clip/{option}"] = r
        lignes.append({"composant": "Encodeur texte-image", "option": option,
                       "qualite": f"{r['top5']} figures attendues retrouvées sur {r['figures']} (top 5) ; "
                                  f"{r['top1']} au rang 1",
                       "temps": f"{r['duree_totale_s']} s pour {r['figures']} figures + requêtes",
                       "memoire": f"{r['memoire_max_go']} Go", "licence": OPTIONS["clip"][option]})

    # Décision : meilleure qualité (CER le plus bas / plus de figures retrouvées)
    meilleur_ocr = min(OPTIONS["ocr"], key=lambda o: bruts[f"ocr/{o}"]["cer_moyen"])
    meilleur_clip = max(OPTIONS["clip"], key=lambda o: bruts[f"clip/{o}"]["top5"])
    for l in lignes:
        l["decision"] = "Retenu" if l["option"] in (meilleur_ocr, meilleur_clip) else "Écarté"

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
