"""Extraction d'un PDF du corpus en éléments recherchables (PyMuPDF).

Pour chaque page, on produit quatre types d'éléments (champ `type_element`) :

- "passage" : texte d'une section (voir decoupage.py) ; pour une page scannée,
              texte lu par OCR (champ `ocr` = True) ;
- "tableau" : tableau détecté par PyMuPDF, converti en texte « a | b | c » ;
- "figure"  : image matricielle intégrée au PDF (photo du manuel), enregistrée
              en PNG avec un lien vers sa page d'origine (pour le VLM en S3) ;
- "page"    : rendu de la page entière en image. Il sert à la recherche
              visuelle des schémas vectoriels (dessinés, donc absents des
              images intégrées) et à l'affichage contrôlé d'une page.

Chaque élément reçoit les métadonnées de l'inventaire (document_id, version,
page, element_id, type_element, equipement_id, famille, groupes d'accès…),
un champ `texte` (affiché à l'utilisateur) et un champ `texte_indexe` (texte
vectorisé : en-tête de contexte + contenu ; pour une figure, sa légende ;
pour une page, son texte ou son OCR).
"""
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from src.ingestion.decoupage import Ligne, couper, en_sections, est_titre
from src.ingestion.ocr import ocr_image

MARGE_HAUT = 35      # pt : zone d'en-tête répétée sur chaque page (ignorée)
MARGE_BAS = 45       # pt : zone de pied de page répétée (ignorée)
DPI_PAGE = 100       # résolution des rendus de page (affichage + CLIP)
DPI_OCR = 200        # résolution utilisée pour l'OCR (plus fine = meilleure lecture)
TAILLE_MIN_FIGURE = 80   # px : en dessous, l'image est une icône, pas une figure


def metadonnees_document(doc: dict) -> dict:
    """Métadonnées reprises de l'inventaire, communes à tous les éléments."""
    return {
        "document_id": doc["document_id"],
        "titre": doc["titre"],
        "version": doc["version"],
        "fichier": doc["fichier"],
        "equipement_id": doc["equipement_id"],
        "famille": doc["famille_equipement"],
        "groupes_acces": doc["groupe_acces"],
        "usage_test": doc["usage_test"],
        "format": doc["format"],
        "langue": doc["langue"],
        "verifie_par": doc["verifie_par"],
        # Les documents piégés vont dans un index de test séparé (inventaire)
        "index": "test" if doc["usage_test"] == "injection" else "principal",
    }


def _entete_contexte(doc: dict) -> str:
    """En-tête ajouté devant chaque texte indexé (titre + équipement)."""
    return f"{doc['titre']} ({', '.join(doc['equipement_id'])})"


def _lignes_de_page(page: fitz.Page, zones_exclues: list[fitz.Rect]) -> list[Ligne]:
    """Lignes de texte utiles : sans en-tête/pied de page ni texte des tableaux."""
    hauteur = page.rect.height
    lignes = []
    for bloc in page.get_text("dict", sort=True)["blocks"]:
        if bloc["type"] != 0:  # 0 = texte, 1 = image
            continue
        for l in bloc["lines"]:
            texte = "".join(s["text"] for s in l["spans"]).strip()
            x0, y0, x1, y1 = l["bbox"]
            if y0 < MARGE_HAUT or y1 > hauteur - MARGE_BAS:
                continue  # en-tête ou pied de page répété
            if len(texte) < 4:
                continue  # étiquettes de schéma (« km/h », « 1 », « ! »)
            centre = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2)
            if any(z.contains(centre) for z in zones_exclues):
                continue  # déjà indexé comme tableau
            span = l["spans"][0]
            lignes.append(Ligne(texte, span["size"], bool(span["flags"] & 16), y0))
    return lignes


def _tableau_en_texte(tableau) -> str:
    """Convertit un tableau PyMuPDF en lignes « cellule | cellule | … ».

    Renvoie "" si ce n'est pas un vrai tableau : PyMuPDF prend aussi pour des
    tableaux les cadres qui entourent les schémas (une seule cellule remplie
    d'étiquettes). On exige au moins 2 rangées d'au moins 2 cellules remplies.
    """
    lignes, rangees_pleines = [], 0
    for rangee in tableau.extract():
        cellules = [(c or "").replace("\n", " ").strip() for c in rangee]
        remplies = [c for c in cellules if c]
        if len(remplies) >= 2:
            rangees_pleines += 1
        if remplies:
            lignes.append(" | ".join(remplies))
    return "\n".join(lignes) if rangees_pleines >= 2 else ""


def _legende_sous(lignes: list[Ligne], y_bas: float) -> str:
    """Première ligne « Figure N … » située sous une image (sa légende)."""
    candidates = [l for l in lignes if l.texte.startswith("Figure") and l.y >= y_bas - 2]
    return min(candidates, key=lambda l: l.y).texte if candidates else ""


def extraire_document(doc: dict, dossier_sortie: str | Path, moteur_ocr: str | None = None) -> list[dict]:
    """Extrait tous les éléments d'un document de l'inventaire.

    Les images (figures, rendus de page) sont écrites dans dossier_sortie ;
    les éléments renvoyés contiennent le chemin relatif vers ces images.
    """
    dossier_sortie = Path(dossier_sortie)
    (dossier_sortie / "figures").mkdir(parents=True, exist_ok=True)
    (dossier_sortie / "pages").mkdir(parents=True, exist_ok=True)

    meta = metadonnees_document(doc)
    entete = _entete_contexte(doc)
    elements: list[dict] = []
    doc_id = doc["document_id"]

    def ajouter(type_element: str, page: int, numero: int, **champs):
        element_id = f"{doc_id}_p{page}_{type_element}{numero}"
        elements.append({**meta, "element_id": element_id, "type_element": type_element,
                         "page": page, **champs})

    pdf = fitz.open(doc["chemin_pdf"])
    for index_page, page in enumerate(pdf):
        num = index_page + 1

        scannee = doc["format"] == "pdf_scanne" or not page.get_text().strip()
        texte_ocr = ""
        if scannee:
            # Page scannée : pas de couche texte -> OCR du rendu haute résolution
            pix = page.get_pixmap(dpi=DPI_OCR)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            texte_ocr = ocr_image(image, moteur_ocr)

        # 1) Rendu de la page entière (recherche visuelle + affichage contrôlé).
        #    Son vecteur « légende » est calculé sur le texte de la page (ou l'OCR).
        chemin_page = f"pages/{doc_id}_p{num}.png"
        page.get_pixmap(dpi=DPI_PAGE).save(dossier_sortie / chemin_page)
        texte_page = texte_ocr or page.get_text()
        ajouter("page", num, 0, chemin_image=chemin_page,
                texte=f"Page {num} de « {doc['titre']} »",
                texte_indexe=f"{entete}\n{texte_page[:1500]}", ocr=scannee)

        if scannee:
            # 2a) Passages issus de l'OCR
            for k, morceau in enumerate(couper(texte_ocr)):
                ajouter("passage", num, k, section="Texte OCR", texte=morceau,
                        texte_indexe=f"{entete}\n{morceau}", ocr=True)
            continue  # l'image unique d'un scan est la page elle-même

        # 2b) Tableaux : un élément par tableau, titré par la section qui le précède
        lignes_toutes = _lignes_de_page(page, [])
        tableaux = []  # vrais tableaux seulement (les cadres de schéma sont ignorés)
        for tab in page.find_tables().tables:
            contenu = _tableau_en_texte(tab)
            if contenu:
                tableaux.append((tab, contenu))
        for k, (tab, contenu) in enumerate(tableaux):
            titres_avant = [l.texte for l in lignes_toutes if est_titre(l) and l.y < tab.bbox[1]]
            section = titres_avant[-1] if titres_avant else doc["titre"]
            ajouter("tableau", num, k, section=section, texte=f"{section}\n{contenu}",
                    texte_indexe=f"{entete}\n{section}\n{contenu}", ocr=False)

        # 2c) Passages : texte hors tableaux, découpé par sections
        lignes = _lignes_de_page(page, [fitz.Rect(t.bbox) for t, _ in tableaux])
        k = 0
        for section in en_sections(lignes, doc["titre"]):
            for morceau in couper(section.corps):
                texte = f"{section.titre}\n{morceau}"
                ajouter("passage", num, k, section=section.titre, texte=texte,
                        texte_indexe=f"{entete}\n{texte}", ocr=False)
                k += 1

        # 2d) Figures : images intégrées (photos du manuel), conservées en PNG
        surface_page = page.rect.width * page.rect.height
        for k, info in enumerate(page.get_images(full=True)):
            xref = info[0]
            pix = fitz.Pixmap(pdf, xref)
            if min(pix.width, pix.height) < TAILLE_MIN_FIGURE:
                continue
            if pix.n - pix.alpha >= 4 or pix.alpha:  # CMJN ou transparence -> RVB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            rects = page.get_image_rects(xref)
            rect = rects[0] if rects else page.rect
            if rect.width * rect.height > 0.8 * surface_page:
                continue  # image pleine page : couverte par l'élément "page"
            chemin_fig = f"figures/{doc_id}_p{num}_figure{k}.png"
            pix.save(dossier_sortie / chemin_fig)
            legende = _legende_sous(lignes_toutes, rect.y1) or f"Figure de « {doc['titre']} »"
            ajouter("figure", num, k, chemin_image=chemin_fig, texte=legende,
                    texte_indexe=f"{entete}\n{legende}",
                    bbox=[round(v, 1) for v in rect], ocr=False)
    pdf.close()
    return elements
