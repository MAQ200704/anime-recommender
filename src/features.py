"""Turn anime metadata into TF-IDF vectors."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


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