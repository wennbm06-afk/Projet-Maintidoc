"""Étape 2 du RAG : tokenisation de la question.

La question est découpée en tokens par le tokeniseur de l'encodeur actif :
- mode `tfidf`  : mots normalisés (minuscules, sans accents, sans mots vides),
                  exactement les unités qui deviennent des dimensions TF-IDF ;
- mode `reels`  : sous-mots SentencePiece de BGE-M3 (ex. « ▁témoin », « ▁ABS ») ;
- mode `hachage`: mêmes mots que tfidf.

Cette étape est rendue visible (trace de l'API, page Streamlit) pour montrer
ce que « voit » réellement le modèle. La vectorisation (étape 3) refait la
tokenisation en interne : on n'y passe pas cette liste, ce qui garantit que
les vecteurs de la question et ceux des passages sont produits de la même façon.
"""
from dataclasses import dataclass

APERCU_MAX = 40  # tokens affichés au plus dans la trace


@dataclass
class ResultatTokenisation:
    tokeniseur: str
    tokens: list[str]

    @property
    def nombre(self) -> int:
        return len(self.tokens)

    def trace(self) -> dict:
        return {"tokeniseur": self.tokeniseur, "nb_tokens": self.nombre,
                "tokens": self.tokens[:APERCU_MAX]}


def tokeniser_question(question: str, encodeurs) -> ResultatTokenisation:
    """Tokens de la question selon l'encodeur actif."""
    return ResultatTokenisation(encodeurs.nom, encodeurs.tokeniser(question))
