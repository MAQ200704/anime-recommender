"""Load user ratings and build a sparse user x anime matrix."""
import numpy as np
from sklearn.preprocessing import normalize
import pandas as pd
from scipy.sparse import csr_matrix, load_npz, save_npz

from .data import DATA_DIR

CACHE = DATA_DIR / "ratings_matrix.npz"


def build_matrix(df, min_user_ratings=20, use_cache=True):
    """Rows = users, columns = rows of `df` (same order as the embeddings)."""
    if use_cache and CACHE.exists():
        R = load_npz(CACHE)
        if R.shape[1] == len(df):
            return R

    r = pd.read_csv(
        DATA_DIR / "rating_complete.csv",
        dtype={"user_id": "int32", "anime_id": "int32", "rating": "int8"},
    )
    pos = pd.Series(range(len(df)), index=df["MAL_ID"])       # anime_id -> column
    r["col"] = r["anime_id"].map(pos)
    r = r.dropna(subset=["col"])                              # drops adult anime
    r = r[r.groupby("user_id")["rating"].transform("size") >= min_user_ratings]

    rows, users = pd.factorize(r["user_id"])
    R = csr_matrix(
        (r["rating"].to_numpy("float32"), (rows, r["col"].to_numpy("int32"))),
        shape=(len(users), len(df)),
    )
    save_npz(CACHE, R)
    return R
def item_vectors(R):
    """Turn the users x anime matrix into L2-normalised anime vectors (anime x users)."""
    R = R.copy()
    counts = np.diff(R.indptr)                                   # ratings per user
    means = np.asarray(R.sum(axis=1)).ravel() / np.maximum(counts, 1)
    R.data -= np.repeat(means, counts).astype("float32")         # subtract each user's average
    return normalize(R.T.tocsr())                                # one row per anime