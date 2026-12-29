"""Ucitava model sa Colaba i racuna postotak za svaku emociju."""
import os
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import soundfile as sf
import streamlit as st
from sklearn.metrics.pairwise import rbf_kernel

from features import extract_features

MODEL_PATH = Path(__file__).parent / "svm_demo.joblib"
MIN_SECONDS = 0.5
MIN_SIMILARITY = 0.05  # snimci iz treninga su medjusobno oko 0.6 do 0.9


class AppError(Exception):
    """Greska cija se poruka prikazuje u krugu."""


@st.cache_resource
def load_model():
    saved = joblib.load(MODEL_PATH)
    return saved["model"], list(saved["feat_cols"])


def similarity_to_training(model, row):
    """0 do 1. Blizu 0 SVM vise ne gleda zvuk, nego uvijek vraca iste postotke."""
    svm = model.named_steps["svm"]
    return rbf_kernel(model[:-1].transform(row), svm.support_vectors_, gamma=svm.gamma).max()


def predict_emotions(wav_bytes):
    """Vraca listu [{"name": "happy", "percent": 62.1}, ...], od najvece do najmanje."""
    if not MODEL_PATH.exists():
        raise AppError("Model file svm_demo.joblib is missing.")
    model, feat_cols = load_model()

    handle, path = tempfile.mkstemp(suffix=".wav")
    os.close(handle)
    try:
        Path(path).write_bytes(wav_bytes)
        try:
            duration = sf.info(path).duration
        except sf.LibsndfileError:
            raise AppError("This audio file can't be read.")
        if duration < MIN_SECONDS:
            raise AppError("The recording is too short.")
        features = extract_features(path)
    finally:
        os.remove(path)

    missing = [c for c in feat_cols if c not in features]
    if missing:
        print("Features missing from features.py:", missing)
        raise AppError("features.py does not match the trained model.")

    # Iste kolone i isti redoslijed kao kod treniranja.
    row = pd.DataFrame([features])[feat_cols]
    if similarity_to_training(model, row) < MIN_SIMILARITY:
        raise AppError("This sound is too different from the training recordings.")
    probabilities = model.predict_proba(row)[0]
    result = [
        {"name": str(name), "percent": float(p) * 100}
        for name, p in zip(model.classes_, probabilities)
    ]
    return sorted(result, key=lambda e: e["percent"], reverse=True)
