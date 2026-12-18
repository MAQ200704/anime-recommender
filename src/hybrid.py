"""Blend collaborative-filtering and embedding similarities."""
from src.recommender import DEFAULT_TYPES
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity

from .recommender import ContentRecommender


def build_hybrid(X_cf, E, alpha=0.5):
    return hstack([np.sqrt(alpha) * X_cf,
                   csr_matrix(np.sqrt(1 - alpha) * E)]).tocsr()


def _z(s):
    s = np.asarray(s, dtype=float)
    return (s - s.mean()) / (s.std() + 1e-9)


class HybridRecommender(ContentRecommender):
    """Blend of collaborative filtering (X_cf) and embeddings (E), done on scores.

    neighbors=True: X_cf is an anime x anime matrix of top-k CF similarities
    (small enough to ship); otherwise X_cf holds item vectors.
    """

    def __init__(self, df, X_cf, E, neighbors=False):
        super().__init__(df, X_cf)
        self.E = E
        self.neighbors = neighbors
        self._popz = _z(self._pop)
        self._cache = {}

    def _similarity(self, i, alpha=0.5, pop_penalty=1.5):
        if i not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            if self.neighbors:
                cf = self.X[i].toarray().ravel()
            else:
                cf = cosine_similarity(self.X[i:i + 1], self.X).ravel()
            self._cache[i] = (_z(cf), _z(self.E @ self.E[i]))
        cf, em = self._cache[i]
        return alpha * cf + (1 - alpha) * em - pop_penalty * self._popz
    def recommend_many(self, queries, n=10, types=DEFAULT_TYPES,
                       one_per_franchise=True, min_members=3000,
                       min_score=0.0, **sim_kwargs):
        seeds = []
        for q in queries:
            m = self.find(q)
            if not m:
                raise ValueError(f"No anime found for {q!r}")
            seeds.append(m[0])
        # average the seeds' blended scores into one taste profile
        sims = np.mean([self._similarity(i, **sim_kwargs) for i in seeds], axis=0)

        keep = (self.df["Type"].isin(types).to_numpy(copy=True) if types
                else np.ones(len(sims), dtype=bool))
        keep &= self.df["Members"].to_numpy() >= min_members
        if min_score:
            sc = self.df["Score"].to_numpy(dtype=float)
            keep &= np.isnan(sc) | (sc >= min_score)
        # drop the seeds and their franchises
        keep &= ~np.array([any(self._related(s, j) for s in seeds)
                           for j in range(len(sims))])
        sims = np.where(keep, sims, -np.inf)

        chosen = []
        for j in np.argsort(sims)[::-1]:
            if len(chosen) == n or sims[j] == -np.inf:
                break
            if one_per_franchise and any(self._related(j, c) for c in chosen):
                continue
            chosen.append(j)
        out = self.df.loc[chosen, ["Name", "Genres", "Type", "Score"]].copy()
        out["similarity"] = sims[chosen].round(3)
        return out