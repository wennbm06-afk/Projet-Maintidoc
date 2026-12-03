"""Découpage du texte d'une page en passages recherchables.

Choix (justifié dans le README et le rapport) : découpage SELON LA STRUCTURE
du document plutôt qu'en blocs de taille fixe.

- Les fiches du corpus sont organisées en sections titrées (« Symptôme
  signalé », « Procédure », « Valeurs de référence »…). Une section = une idée
  = un passage : la réponse à une question tient en général dans une section.
- Un titre de section est repéré par la police : gras et taille ≥ 7,5 pt.
- Une section trop courte (< TAILLE_MIN caractères, ex. « PROBLÈME 08 ») est
  fusionnée avec la suivante, pour ne pas indexer de passage vide de sens.
- Une section trop longue (> TAILLE_MAX caractères, ~300 tokens) est coupée
  aux fins de ligne, avec une ligne de chevauchement pour garder le contexte.
- Chaque passage commence par un « en-tête de contexte » (titre du document,
  équipement) : un passage « Procédure » isolé ne dirait pas de quel véhicule
  il parle, ce qui provoquerait des confusions voiture / deux-roues.
"""
from dataclasses import dataclass, field

TAILLE_MIN = 120    # caractères : en dessous, on fusionne avec la section suivante
TAILLE_MAX = 1200   # caractères : au-dessus, on coupe (≈ 300 tokens)
TAILLE_TITRE = 7.5  # pt : taille minimale d'un titre de section (en gras)


@dataclass
class Ligne:
    """Une ligne de texte de la page, avec sa mise en forme."""
    texte: str
    taille: float
    gras: bool
    y: float


@dataclass
class Section:
    """Un titre de section et les lignes qui le suivent."""
    titre: str
    lignes: list[str] = field(default_factory=list)

    @property
    def corps(self) -> str:
        return "\n".join(self.lignes)


def est_titre(ligne: Ligne) -> bool:
    """Heuristique de titre : gras, assez grand, court, pas une légende."""
    t = ligne.texte.strip()
    return (
        ligne.gras
        and ligne.taille >= TAILLE_TITRE
        and len(t) <= 70
        and not t.startswith("Figure")
    )


def en_sections(lignes: list[Ligne], titre_initial: str) -> list[Section]:
    """Regroupe les lignes en sections, d'après les titres repérés."""
    sections = [Section(titre_initial)]
    for ligne in lignes:
        if est_titre(ligne):
            sections.append(Section(ligne.texte.strip()))
        else:
            sections[-1].lignes.append(ligne.texte.strip())

    # Fusion des sections trop courtes avec la suivante
    fusionnees: list[Section] = []
    tampon: Section | None = None
    for s in sections:
        if tampon is not None:
            # La section courte précédente devient le début de celle-ci :
            # on garde son titre, puis le titre courant passe dans le corps
            s = Section(tampon.titre, tampon.lignes + [s.titre] + s.lignes)
            tampon = None
        if len(s.corps) < TAILLE_MIN:
            tampon = s
        else:
            fusionnees.append(s)
    if tampon is not None:
        # Dernière section courte : on la rattache à la précédente si possible
        if fusionnees:
            fusionnees[-1].lignes += [tampon.titre] + tampon.lignes
        elif tampon.corps.strip():
            fusionnees.append(tampon)
    return fusionnees


def couper(texte: str, taille_max: int = TAILLE_MAX) -> list[str]:
    """Coupe un texte trop long aux fins de ligne, avec 1 ligne de chevauchement."""
    if len(texte) <= taille_max:
        return [texte]
    morceaux, courant = [], []
    for ligne in texte.split("\n"):
        if courant and len("\n".join(courant + [ligne])) > taille_max:
            morceaux.append("\n".join(courant))
            courant = [courant[-1]]  # chevauchement : on reprend la dernière ligne
        courant.append(ligne)
    if courant:
        morceaux.append("\n".join(courant))
    return morceaux
