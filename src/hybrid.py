"""Blend collaborative-filtering and embedding similarities."""
import numpy as np
from scipy.sparse import csr_matrix, hstack


def build_hybrid(X_cf, E, alpha=0.5):
    """alpha = weight of collaborative filtering (0 = embeddings only, 1 = CF only)."""
    return hstack([np.sqrt(alpha) * X_cf,
                   csr_matrix(np.sqrt(1 - alpha) * E)]).tocsr()