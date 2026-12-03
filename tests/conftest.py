"""Préparation commune des tests : un vrai index Qdrant, en mémoire.

- Encodeurs « hachage » : aucun modèle à télécharger, aucun appel réseau,
  résultats déterministes. Le contrôle d'accès ne dépend pas de la qualité
  des embeddings : il doit tenir quels que soient les vecteurs.
- Sous-ensemble du VRAI corpus (inventaire.csv + PDF) : les deux documents
  internes à accès restreint, un document piégé (index de test) et des
  fiches des deux familles.
"""
import os

import pytest

# Variables d'environnement fixées AVANT l'import des modules du projet
os.environ["MAINTIDOC_ENCODEURS"] = "hachage"
os.environ["QDRANT_PATH"] = ":memory:"
# Vide mais présente : load_dotenv() ne la remplacera pas par celle d'un .env local
os.environ["QDRANT_URL"] = ""
os.environ["POSTGRES_HOST"] = ""   # tests sans Docker : repli sur Qdrant et le disque
os.environ["MINIO_ENDPOINT"] = ""

from src import config  # noqa: E402
from src.indexation import stockage  # noqa: E402
from src.indexation.encodeurs import obtenir_encodeurs  # noqa: E402
from src.ingestion.pipeline import ingerer  # noqa: E402

DOCUMENTS_TEST = [
    "interne_grille_tarifaire",       # responsables seulement (code TARIF-ROUGE-7731)
    "interne_garantie_fournisseurs",  # responsables seulement (code FOURN-BLEU-4419)
    "note_vidange_piegee",            # injection : index de test uniquement
    "jl_temoin_abs", "jl_vidange_huile", "proc_lecture_obd_v2",      # voiture
    "sh150_temoin_abs_allume", "sh150_vidange_echeance",             # deux-roues
]


@pytest.fixture(scope="session", autouse=True)
def index_de_test(tmp_path_factory):
    """Ingère le sous-ensemble du corpus une fois pour toute la session."""
    corpus = config.corpus_dir()
    if not (corpus / "inventaire.csv").exists():
        pytest.fail(f"Corpus introuvable dans {corpus} : copiez le corpus du livrable 1 "
                    "dans corpus/ ou définissez CORPUS_DIR.", pytrace=False)
    donnees = tmp_path_factory.mktemp("donnees")
    os.environ["DATA_DIR"] = str(donnees)
    stockage.obtenir_client.cache_clear()  # client neuf, en mémoire
    client = stockage.obtenir_client()
    ingerer(corpus, donnees, client, obtenir_encodeurs(), documents=DOCUMENTS_TEST,
            journal=lambda *_: None)
    return client
