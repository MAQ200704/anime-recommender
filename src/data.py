"""Data loading and cleaning for the anime recommender."""
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def is_adult(df: pd.DataFrame) -> pd.Series:
    """True for rows flagged as adult by genre OR by content rating."""
    by_genre = df["Genres"].str.contains("Hentai", na=False)
    by_rating = df["Rating"].eq("Rx - Hentai")
    return by_genre | by_rating


def load_anime() -> pd.DataFrame:
    """Load anime.csv and remove adult titles."""
    df = pd.read_csv(DATA_DIR / "anime.csv")
    n_before = len(df)
    df = df[~is_adult(df)].reset_index(drop=True)
    print(f"Removed {n_before - len(df)} adult titles; {len(df)} remain.")
    return df