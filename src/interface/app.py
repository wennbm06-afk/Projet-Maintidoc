"""Page de test Streamlit.

Lancement (l'API doit tourner) : python -m streamlit run src/interface/app.py
La page appelle l'API (POST /search) pour tester toute la chaîne
interface -> API -> service.
"""
import os
import sys
from pathlib import Path

import httpx
import streamlit as st

# Permet d'importer le paquet « src » quel que soit le dossier de lancement
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.acces.utilisateurs import charger_utilisateurs  # noqa: E402

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.title("MaintiDoc - prototype")

# Liste des utilisateurs fictifs, affichés sous la forme « id (nom) »
utilisateurs = charger_utilisateurs()
utilisateur = st.selectbox(
    "Utilisateur",
    list(utilisateurs.keys()),
    format_func=lambda u: f"{u} ({utilisateurs[u]['nom']})",
)
question = st.text_input("Votre question")
photo = st.file_uploader("Photo (optionnel)", type=["jpg", "jpeg", "png"])
if photo:
    st.image(photo, width=250)
    st.caption("La photo n'est pas encore envoyée à l'API (recherche par image à venir).")

if st.button("Envoyer") and question:
    try:
        r = httpx.post(
            f"{API_URL}/search",
            json={"question": question, "utilisateur": utilisateur},
            timeout=30,
        )
    except httpx.HTTPError:
        st.error(f"API injoignable sur {API_URL}. Lancez d'abord : uvicorn src.interface.api:app")
    else:
        if r.status_code == 200:
            st.success(r.json()["reponse"])
            with st.expander("Détails"):
                st.json(r.json())
        else:
            st.error(f"Erreur {r.status_code} : {r.json().get('detail')}")
