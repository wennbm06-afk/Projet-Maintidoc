"""Page de test Streamlit de MaintiDoc.

Lancement (l'API doit tourner) : python -m streamlit run src/interface/app.py

La page n'accède jamais directement à l'index ni aux fichiers : elle passe
toujours par l'API (POST /search, GET /figures, GET /pages), qui vérifie les
droits de l'utilisateur à chaque appel.
"""
import base64
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# Permet d'importer le paquet « src » quel que soit le dossier de lancement
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.acces.utilisateurs import charger_utilisateurs  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TYPES = {"passage": "Passage", "tableau": "Tableau", "figure": "Figure", "page": "Page"}

st.set_page_config(page_title="MaintiDoc", page_icon="🔧", layout="wide")
st.title("MaintiDoc - recherche documentaire (livrable 2)")

# --- Barre latérale : qui cherche, et comment -------------------------------
utilisateurs = charger_utilisateurs()
with st.sidebar:
    utilisateur = st.selectbox(
        "Utilisateur", list(utilisateurs),
        format_func=lambda u: f"{u} ({utilisateurs[u]['nom']}, {', '.join(utilisateurs[u]['groupes'])})",
    )
    configuration = st.radio("Configuration", ["texte_image", "texte_seul"],
                             format_func={"texte_image": "Texte + images (RRF)",
                                          "texte_seul": "Texte seul"}.get)
    k = st.slider("Nombre de résultats", 1, 10, 5)


def appeler(methode: str, chemin: str, **kwargs) -> httpx.Response | None:
    """Appel à l'API ; affiche une erreur lisible si elle ne répond pas."""
    try:
        return httpx.request(methode, f"{API_URL}{chemin}", timeout=120, **kwargs)
    except httpx.HTTPError:
        st.error(f"API injoignable sur {API_URL}. Lancez d'abord : uvicorn src.interface.api:app")
        return None


# --- Formulaire --------------------------------------------------------------
question = st.text_input("Votre question", placeholder="Ex. Que signifie le témoin ABS allumé en roulant ?")
photo = st.file_uploader("Photo (facultatif)", type=["jpg", "jpeg", "png"])
if photo:
    st.image(photo, width=220, caption="Photo envoyée avec la question")

if st.button("Rechercher", type="primary") and question:
    corps = {"question": question, "utilisateur": utilisateur, "configuration": configuration, "k": k}
    if photo:
        corps["photo_base64"] = base64.b64encode(photo.getvalue()).decode()
    with st.spinner("Recherche…"):
        r = appeler("POST", "/search", json=corps)
    if r is not None:
        if r.status_code != 200:
            st.error(f"Accès refusé ou erreur ({r.status_code}) : {r.json().get('detail')}")
        else:
            res = r.json()
            # Réponse extractive : phrases des sources, chacune avec sa citation
            st.subheader("Réponse")
            st.success(res["reponse"])
            for avertissement in res.get("avertissements", []):
                st.warning(avertissement)
            st.caption(f"Groupes appliqués au filtre : {', '.join(res['groupes'])} · "
                       f"configuration : {res['configuration']}"
                       f"{' · photo utilisée' if res['photo_utilisee'] else ''}")

            # Les étapes du RAG, telles que l'API les a exécutées
            etapes = res.get("etapes", {})
            with st.expander("Comment le RAG a répondu (étapes)"):
                tok = etapes.get("3_tokenisation", {})
                st.markdown(f"**1. Requête** : « {res['question']} »")
                st.markdown(f"**2. Droits** : groupes {etapes.get('2_droits', {}).get('groupes')} "
                            f"→ filtre Qdrant `{etapes.get('2_droits', {}).get('filtre_qdrant')}`")
                st.markdown(f"**3. Tokenisation** ({tok.get('tokeniseur')}, {tok.get('nb_tokens')} tokens) : "
                            f"`{' | '.join(tok.get('tokens', []))}`")
                st.markdown("**4. Vectorisation** (un vecteur par source)")
                st.table([{"source": s, **v} for s, v in etapes.get("4_vectorisation", {}).items()])
                st.markdown("**5. Consultation de Qdrant** (recherches filtrées)")
                st.table([{"source": s, **v} for s, v in etapes.get("5_consultation", {}).items()])
                fusion = etapes.get("6_fusion", {})
                st.markdown(f"**6. Fusion** : {fusion.get('methode')} — {fusion.get('elements_uniques')} "
                            f"éléments uniques, {fusion.get('retenus')} retenus")
                st.markdown("**7. Réponse** : phrases extraites des sources (score cosinus)")
                st.table(etapes.get("7_reponse", {}).get("phrases", []))
                st.caption(f"Durées (ms) : {etapes.get('durees_ms')}")

            st.subheader("Sources (5 meilleurs éléments)")
            for item in res["resultats"]:
                with st.container(border=True):
                    gauche, droite = st.columns([1, 3])
                    with gauche:
                        if item["miniature"]:
                            img = appeler("GET", item["miniature"], params={"utilisateur": utilisateur})
                            if img is not None and img.status_code == 200:
                                st.image(img.content, use_container_width=True)
                    with droite:
                        st.markdown(f"**{item['rang']}. {item['titre']}**")
                        st.markdown(f"`{item['document_id']}` · page {item['page']} · "
                                    f"{TYPES.get(item['type_element'], item['type_element'])} · "
                                    f"score RRF {item['score']:.4f} · rangs {item['rangs_sources']}")
                        if item["type_element"] in ("passage", "tableau"):
                            st.text(item["extrait"])
                        else:
                            st.caption(item["extrait"])
            with st.expander("Réponse brute de l'API"):
                st.json(res)

# --- Ouverture d'une page (contrôlée par l'API) ------------------------------
with st.expander("Ouvrir une page d'un document"):
    doc_id = st.text_input("document_id", placeholder="jl_temoin_abs")
    num = st.number_input("page", min_value=1, value=1)
    if st.button("Afficher la page") and doc_id:
        r = appeler("GET", f"/pages/{doc_id}/{int(num)}", params={"utilisateur": utilisateur})
        if r is not None:
            if r.status_code == 200:
                st.image(r.content)
            else:
                st.error(f"{r.status_code} : {r.json().get('detail')}")
