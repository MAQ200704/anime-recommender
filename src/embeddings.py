"""Sentence-embedding features (semantic alternative to TF-IDF)."""
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "embeddings.npy"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_embeddings(df: pd.DataFrame, use_cache: bool = True) -> np.ndarray:
    """One 384-number, length-1 vector per anime. Cached, since encoding takes minutes."""
    if use_cache and CACHE.exists():
        E = np.load(CACHE)
        if len(E) == len(df):
            return E
    from sentence_transformers import SentenceTransformer  # slow import, only if needed

    texts = ("Genres: " + df["Genres"].fillna("unknown") + ". " + df["synopsis"]).tolist()
    model = SentenceTransformer(MODEL)
    E = model.encode(texts, batch_size=64, show_progress_bar=True,
                     normalize_embeddings=True)
    np.save(CACHE, E)
    return E