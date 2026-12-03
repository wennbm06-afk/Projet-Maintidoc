"""Construit le ZIP à déposer sur Classroom (consigne, section 3).

    python scripts/construire_rendu.py --github https://github.com/<compte>/<depot>

1. Convertit docs/rapport/rapport_L2.md et docs/veille/veille_rag.md en PDF
   (Markdown -> HTML -> PDF avec Chrome ou Edge sans interface).
2. Assemble L2_MaintiDoc_<EQUIPE>/ : rapport, veille, lien GitHub, README et
   dossier Résultats (questions, résultats, inventaire, sources, benchmark, captures).
3. Écrit L2_MaintiDoc_<EQUIPE>.zip à côté du dépôt (jamais dans le dépôt).
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import markdown

RACINE = Path(__file__).resolve().parents[1]
EQUIPE = "BAID-RAOUI-WENN"
NAVIGATEURS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
               r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
               "google-chrome", "chromium"]
STYLE = """<style>
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1d1d1f; }
h1 { font-size: 19pt; color: #1f3b63; margin: 0 0 6pt; }
h2 { font-size: 14pt; color: #1f3b63; border-bottom: 1px solid #c9d3e0; padding-bottom: 2pt; margin-top: 16pt; }
h3 { font-size: 11.5pt; color: #1f3b63; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-size: 9pt; page-break-inside: avoid; }
th, td { border: 1px solid #c9d3e0; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #eef2f7; }
code, pre { font-family: Consolas, monospace; font-size: 8.5pt; }
pre { background: #f5f7fa; border: 1px solid #e1e6ee; padding: 6pt; white-space: pre-wrap; }
blockquote { border-left: 3px solid #c9d3e0; margin: 6pt 0; padding: 2pt 8pt; color: #555; }
img { max-width: 100%; max-height: 235mm; display: block; margin: 8pt auto; border: 1px solid #ddd;
      page-break-inside: avoid; }
</style>"""


def navigateur() -> str:
    for nom in NAVIGATEURS:
        if Path(nom).exists() or shutil.which(nom):
            return nom
    sys.exit("Chrome ou Edge introuvable : impossible de produire les PDF.")


def md_vers_pdf(source: Path, pdf: Path, ressources: Path) -> None:
    """Le HTML est écrit à côté des images citées (chemins relatifs)."""
    html = markdown.markdown(source.read_text(encoding="utf-8"), extensions=["tables", "fenced_code"])
    page = ressources / f"_{pdf.stem}.html"
    page.write_text(f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'>{STYLE}</head>"
                    f"<body>{html}</body></html>", encoding="utf-8")
    profil = tempfile.mkdtemp()
    subprocess.run([navigateur(), "--headless=new", "--disable-gpu", f"--user-data-dir={profil}",
                    "--no-pdf-header-footer", f"--print-to-pdf={pdf}", page.as_uri()],
                   check=True, capture_output=True, timeout=180)
    page.unlink()
    shutil.rmtree(profil, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--github", default="", help="URL du dépôt GitHub (ligne 1 du fichier de lien)")
    p.add_argument("--tag", default="v0.2-L2")
    args = p.parse_args()

    nom = f"L2_MaintiDoc_{EQUIPE}"
    travail = Path(tempfile.mkdtemp())
    dossier = travail / nom
    resultats = dossier / f"{nom}_Resultats"
    (resultats / "captures").mkdir(parents=True)

    # Le rapport cite captures/… : on le convertit depuis le dossier Résultats
    for png in (RACINE / "eval" / "captures").glob("*.png"):
        shutil.copy(png, resultats / "captures" / png.name)
    md_vers_pdf(RACINE / "docs/rapport/rapport_L2.md", dossier / f"{nom}_Rapport.pdf", resultats)
    md_vers_pdf(RACINE / "docs/veille/veille_rag.md", dossier / f"{nom}_Veille.pdf", resultats)

    lien = args.github or "URL DU DEPOT A COMPLETER"
    (dossier / f"{nom}_LienGitHub.txt").write_text(f"{lien}\n{args.tag}\n", encoding="utf-8")
    shutil.copy(RACINE / "README.md", dossier / "README.md")
    for source in ("eval/questions_test.csv", "eval/resultats_evaluation.csv",
                   "corpus/inventaire.csv", "docs/veille/sources_veille.csv",
                   "eval/benchmark_outils.csv"):
        shutil.copy(RACINE / source, resultats / Path(source).name)

    archive = RACINE.parent / f"{nom}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dossier.rglob("*")):
            z.write(f, f.relative_to(travail))
    shutil.rmtree(travail)
    print(archive)
    if not args.github:
        print("Attention : URL GitHub absente, ligne 1 du fichier de lien à compléter.")


if __name__ == "__main__":
    main()
