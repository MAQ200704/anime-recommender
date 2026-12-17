"""Turn anime metadata into TF-IDF vectors."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
from scipy.sparse import hstack
from sklearn.preprocessing import normalize


def _genre_tokens(genres) -> str:
    """'Slice of Life, Sci-Fi' -> 'slice_of_life sci_fi' (each genre = one token)."""
    if pd.isna(genres):
        return ""
    return " ".join(
        g.strip().lower().replace(" ", "_").replace("-", "_") for g in genres.split(",")
    )


def build_text(df: pd.DataFrame) -> pd.Series:
    """One text blob per anime: genre tokens + synopsis."""
    return (df["Genres"].map(_genre_tokens) + " " + df["synopsis"]).str.strip()


def build_tfidf(texts: pd.Series):
    """Fit TF-IDF; returns (vectorizer, sparse matrix of shape n_anime x n_terms)."""
    vec = TfidfVectorizer(
        stop_words="english",   # drop 'the', 'and', ...
        ngram_range=(1, 2),     # single words and word pairs
        min_df=2,               # ignore words that appear in only one anime
        max_df=0.8,             # ignore words in >80% of anime
        sublinear_tf=True,      # dampen repeated words: 1 + log(tf)
    )
    return vec, vec.fit_transform(texts)
def build_features(df: pd.DataFrame, genre_weight: float = 0.4):
    """Genre TF-IDF and synopsis TF-IDF, blended: cos = w*genre_cos + (1-w)*text_cos."""
    G = TfidfVectorizer(token_pattern=r"\S+").fit_transform(df["Genres"].map(_genre_tokens))
    S = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2,
                        max_df=0.8, sublinear_tf=True).fit_transform(df["synopsis"])
    X = hstack([np.sqrt(genre_weight) * G, np.sqrt(1 - genre_weight) * S]).tocsr()
    return normalize(X)