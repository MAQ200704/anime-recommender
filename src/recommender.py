"""Content-based recommender: vectors + cosine similarity."""
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_TYPES = ("TV", "Movie", "ONA")


def _words(title) -> list[str]:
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
        self.X = X  # row i <-> self.df.iloc[i]; sparse or dense
        self._name = self.df["Name"].map(_norm)
        self._english = self.df["English name"].fillna("").map(_norm)
        self._titles = [
            (_words(n), _words(e))
            for n, e in zip(self.df["Name"], self.df["English name"].fillna(""))
        ]
        m = np.log1p(self.df["Members"].to_numpy(dtype=float))
        self._pop = m / m.max()  # popularity in [0, 1]

    def find(self, query: str) -> list[int]:
        q = _norm(query)
        mask = (self._name == q) | (self._english == q)
        if not mask.any():
            mask = self._name.str.contains(q, regex=False) | self._english.str.contains(q, regex=False)
        return self.df.index[mask].tolist()

    def _related(self, a: int, b: int) -> bool:
        return any(_same_franchise(x, y) for x in self._titles[a] if x for y in self._titles[b])

    def _similarity(self, i: int, **kwargs) -> np.ndarray:
        return cosine_similarity(self.X[i:i + 1], self.X).ravel()

    def recommend(self, query: str, n: int = 10, types=DEFAULT_TYPES,
                  exclude_franchise: bool = True, one_per_franchise: bool = True,
                  min_members: int = 3000, min_score: float=0.0, popularity_weight: float = 0.1,**sim_kwargs) -> pd.DataFrame:
        matches = self.find(query)
        if not matches:
            raise ValueError(f"No anime found for {query!r}")
        i = matches[0]
        sims = self._similarity(i,**sim_kwargs)

        # who may be recommended
        if types:
            keep = self.df["Type"].isin(types).to_numpy(copy=True)
        else:
            keep = np.ones(len(sims), dtype=bool)
        keep = keep & (self.df["Members"].to_numpy() >= min_members)
        if min_score:
            sc = self.df["Score"].to_numpy(dtype=float)
            keep = keep & (np.isnan(sc) | (sc >= min_score))
        if exclude_franchise:
            keep = keep & ~np.array([self._related(i, j) for j in range(len(sims))])
        keep[i] = False

        # rank by similarity + small popularity bonus, one title per franchise
        score = sims + popularity_weight * self._pop
        score[~keep] = -np.inf
        chosen = []
        for j in np.argsort(score)[::-1]:
            if len(chosen) == n or score[j] == -np.inf:
                break
            if one_per_franchise and any(self._related(j, c) for c in chosen):
                continue
            chosen.append(j)

        out = self.df.loc[chosen, ["Name", "Genres", "Type", "Score"]].copy()
        out["similarity"] = sims[chosen].round(3)
        return out