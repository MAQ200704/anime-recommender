"""Content-based recommender: TF-IDF vectors + cosine similarity."""
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_TYPES = ("TV", "Movie", "ONA")


def _words(title) -> list[str]:
    """'Steins;Gate' -> ['steins', 'gate']; leading 'the' dropped."""
    w = re.sub(r"[^a-z0-9]+", " ", str(title).lower()).split()
    return w[1:] if w[:1] == ["the"] else w

def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()

def _same_franchise(a: list[str], b: list[str]) -> bool:
    """Heuristic: same first 3 words, or same distinctive (6+ letter) first word."""
    if not a or not b:
        return False
    n = min(3, len(a), len(b))
    return a[:n] == b[:n] or (a[0] == b[0] and len(a[0]) >= 6)


class ContentRecommender:
    def __init__(self, df: pd.DataFrame, X):
        self.df = df.reset_index(drop=True)
        self.X = X  # sparse matrix, row i <-> self.df.iloc[i]
        self._name = self.df["Name"].map(_norm)
        self._english = self.df["English name"].fillna("").map(_norm)
        self._titles = [
            (_words(n), _words(e))
            for n, e in zip(self.df["Name"], self.df["English name"].fillna(""))
        ]

    def find(self, query: str) -> list[int]:
        """Row positions matching a title (exact first, then substring)."""
        q = _norm(query)
        mask = (self._name == q) | (self._english == q)
        if not mask.any():
            mask = self._name.str.contains(q, regex=False) | self._english.str.contains(q, regex=False)
        return self.df.index[mask].tolist()

    def recommend(self, query: str, n: int = 10, types=DEFAULT_TYPES,
                  exclude_franchise: bool = True, min_members: int=3000) -> pd.DataFrame:
        matches = self.find(query)
        if not matches:
            raise ValueError(f"No anime found for {query!r}")
        i = matches[0]
        sims = cosine_similarity(self.X[i], self.X).ravel()

        # candidates we are allowed to recommend
        if types:
            keep = self.df["Type"].isin(types).to_numpy(copy=True)
        else:
            keep = np.ones(len(sims), dtype=bool)
        keep=keep&(self.df["Members"].to_numpy()>=min_members)
        if exclude_franchise:
            q = [t for t in self._titles[i] if t]
            same = np.array([any(_same_franchise(a, b) for a in q for b in t)
                             for t in self._titles])
            keep = keep & ~same
        keep[i] = False

        sims[~keep] = -1
        top = np.argsort(sims)[::-1][:n]
        top = top[sims[top] >= 0]
        out = self.df.loc[top, ["Name", "Genres", "Type", "Score"]].copy()
        out["similarity"] = sims[top].round(3)
        return out