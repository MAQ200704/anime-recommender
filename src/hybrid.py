"""Blend collaborative-filtering and embedding similarities."""
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics.pairwise import cosine_similarity

from .recommender import ContentRecommender

def build_hybrid(X_cf, E, alpha=0.5):
    """alpha = weight of collaborative filtering (0 = embeddings only, 1 = CF only)."""
    return hstack([np.sqrt(alpha) * X_cf,
                   csr_matrix(np.sqrt(1 - alpha) * E)]).tocsr()

def _z(s):
    s = np.asarray(s, dtype=float)
    return (s - s.mean()) / (s.std() + 1e-9)


class HybridRecommender(ContentRecommender):
    """Blend of collaborative filtering (X_cf) and embeddings (E), done on scores."""

    def __init__(self, df, X_cf, E):
        super().__init__(df, X_cf)
        self.E = E
        self._cache = {}

    def _similarity(self, i, alpha=0.6):
        if i not in self._cache:
            if len(self._cache) > 200:
                self._cache.clear()
            cf = cosine_similarity(self.X[i:i + 1], self.X).ravel()
            self._cache[i] = (_z(cf), _z(self.E @ self.E[i]))
        cf, em = self._cache[i]
        return alpha * cf + (1 - alpha) * em