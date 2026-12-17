"""Data loading and cleaning for the anime recommender."""
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NO_SYNOPSIS = "No synopsis information has been added to this title"


def is_adult(df: pd.DataFrame) -> pd.Series:
    """True for rows flagged as adult by genre OR by content rating."""
    by_genre = df["Genres"].str.contains("Hentai", na=False)
    by_rating = df["Rating"].eq("Rx - Hentai")
    return by_genre | by_rating


def _clean_synopsis(text) -> str:
    """Remove placeholder text and MAL boilerplate; missing -> empty string."""
    if pd.isna(text) or text.startswith(NO_SYNOPSIS):
        return ""
    text = re.sub(r"\(Source:[^)]*\)", " ", text)
    text = re.sub(r"\[Written by[^\]]*\]", " ", text)
    return text.strip()


def load_anime() -> pd.DataFrame:
    """Load anime.csv, attach synopses, drop adult titles."""
    df = pd.read_csv(DATA_DIR / "anime.csv", na_values=["Unknown"])
    syn = (
        pd.read_csv(DATA_DIR / "anime_with_synopsis.csv", usecols=["MAL_ID", "sypnopsis"])
        .rename(columns={"sypnopsis": "synopsis"})  # dataset's column is misspelled
        .drop_duplicates("MAL_ID")
    )
    df = df.merge(syn, on="MAL_ID", how="left")

    n_before = len(df)
    df = df[~is_adult(df)].reset_index(drop=True)
    df["synopsis"] = df["synopsis"].map(_clean_synopsis)

    print(f"Removed {n_before - len(df)} adult titles; {len(df)} remain.")
    print(f"{(df['synopsis'] == '').sum()} titles have no synopsis.")
    return df