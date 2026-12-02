"""Étape 1 du RAG : la requête de l'utilisateur.

Une requête = qui demande (identifiant), quoi (question en français), avec
quoi (photo facultative), et comment chercher (configuration, nombre de
résultats). On la valide et on la normalise ici, une seule fois, avant toute
autre étape.
"""
import re
from dataclasses import dataclass

CONFIGURATIONS = ("texte_image", "texte_seul")
LONGUEUR_MAX = 1000  # caractères : au-delà, la question est refusée


@dataclass(frozen=True)
class RequeteRAG:
    """Requête validée, transmise aux étapes suivantes."""
    question: str
    utilisateur: str
    photo: bytes | None = None
    configuration: str = "texte_image"
    k: int = 5

    @property
    def avec_photo(self) -> bool:
        """La photo n'est utilisée que dans la configuration multimodale."""
        return bool(self.photo) and self.configuration == "texte_image"


def normaliser_question(question: str) -> str:
    """Espaces superflus retirés ; le sens et les accents sont conservés."""
    return re.sub(r"\s+", " ", question or "").strip()


def construire_requete(question: str, utilisateur: str, photo: bytes | None = None,
                       configuration: str = "texte_image", k: int = 5) -> RequeteRAG:
    """Valide les paramètres et renvoie une RequeteRAG (ValueError sinon)."""
    question = normaliser_question(question)
    if not question:
        raise ValueError("La question est vide.")
    if len(question) > LONGUEUR_MAX:
        raise ValueError(f"Question trop longue ({LONGUEUR_MAX} caractères maximum).")
    if configuration not in CONFIGURATIONS:
        raise ValueError(f"Configuration inconnue : {configuration} ({', '.join(CONFIGURATIONS)}).")
    if not 1 <= k <= 10:
        raise ValueError("k doit être compris entre 1 et 10.")
    return RequeteRAG(question, utilisateur, photo, configuration, k)
