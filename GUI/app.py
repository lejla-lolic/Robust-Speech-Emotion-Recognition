"""Glavni fajl aplikacije. Pokretanje: streamlit run app.py"""
import base64
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from predict import AppError, predict_emotions

st.set_page_config(page_title="Emotion recognition", page_icon="🎙️", layout="wide")

# Sakrij Streamlit dijelove, tako da se vidi samo nas dizajn preko cijelog ekrana.
st.markdown(
    """
    <style>
      .stApp { background: #B875E1; }
      header, footer, [data-testid="stToolbar"], [data-testid="stStatusWidget"],
      [data-testid="stDecoration"] { display: none !important; }
      .block-container { padding: 0 !important; max-width: 100% !important; }
      [data-stale="true"] { opacity: 1 !important; }
      iframe { display: block; width: 100% !important; height: 100dvh !important; border: 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Dizajn (krug, valovi, dugmad) je u folderu "ui".
emotion_ui = components.declare_component(
    "emotion_ui", path=str(Path(__file__).parent / "ui")
)

st.session_state.setdefault("result", None)

# clip je zvuk koji je korisnik snimio ili ucitao; result je ono sto krug prikazuje.
clip = emotion_ui(result=st.session_state.result, key="emotion_ui", default=None)

already_done = st.session_state.result and clip and st.session_state.result["id"] == clip["id"]
if clip and not already_done:
    try:
        emotions = predict_emotions(base64.b64decode(clip["data"]))
        st.session_state.result = {"id": clip["id"], "emotions": emotions}
    except AppError as error:
        st.session_state.result = {"id": clip["id"], "error": str(error)}
    except Exception as error:  # detalji idu u terminal, korisnik vidi kratku poruku
        print(f"Analysis failed: {error!r}")
        st.session_state.result = {"id": clip["id"], "error": "Something went wrong during the analysis."}
    st.rerun()
