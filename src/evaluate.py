"""Hold-out evaluation: hide some liked anime and see if a model brings them back."""
import numpy as np
import pandas as pd


def make_split(R, n_test=1000, like=8, min_liked=8, n_hold=3, max_seeds=20, seed=42):
    rng = np.random.default_rng(seed)
    cases = []
    for u in rng.permutation(R.shape[0]):
        s, e = R.indptr[u], R.indptr[u + 1]
        items, vals = R.indices[s:e], R.data[s:e]
        liked = items[vals >= like]
        if len(liked) < min_liked:
            continue
        liked = rng.permutation(liked)
        cases.append((u, liked[n_hold:n_hold + max_seeds], liked[:n_hold], items))
        if len(cases) == n_test:
            break
    return cases


def scores(X, seeds, nn=False):
    """Sum of similarities between every anime and the seed anime."""
    if nn:                                   # X is a neighbour matrix (anime x anime)
        return np.asarray(X[seeds].sum(axis=0)).ravel()
    p = np.asarray(X[seeds].sum(axis=0)).ravel()
    return np.asarray(X @ p).ravel()


def z(s):
    """Standardise scores (mean 0, std 1) so models can be blended fairly."""
    s = np.asarray(s, dtype=float)
    return (s - s.mean()) / (s.std() + 1e-9)


def recall_at(s, seen, hold, pop, ks=(10, 50)):
    s = s.astype(float).copy()
    s[seen] = -np.inf
    top = np.argpartition(-s, max(ks))[:max(ks)]
    top = top[np.argsort(-s[top])]
    rec = [np.isin(top[:k], hold).sum() / len(hold) for k in ks]
    return rec + [np.median(pop[top[:10]])]


def run(cases, X_cf, E, X_tf, pop, alphas=(0.5, 0.6, 0.7, 0.8, 0.9),
        popz=None, pens=(0.5, 1.0), elig=None, cf_nn=False):
    res = {}

    def add(name, s, seen, hold):
        if elig is not None:
            s = np.where(elig, s, -np.inf)    # only anime the app may recommend
        res.setdefault(name, []).append(recall_at(s, seen, hold, pop))

    for _, seeds, hold, items in cases:
        seen = np.setdiff1d(items, hold)
        cf, em, tf = scores(X_cf, seeds, nn=cf_nn), scores(E, seeds), scores(X_tf, seeds)
        add("popularity", pop, seen, hold)
        add("tfidf", tf, seen, hold)
        add("embeddings", em, seen, hold)
        add("cf", cf, seen, hold)
        for a in alphas:
            add(f"hybrid a={a}", a * z(cf) + (1 - a) * z(em), seen, hold)
        if popz is not None:
            for p in pens:
                add(f"hybrid a=0.5 pen={p}", 0.5 * z(cf) + 0.5 * z(em) - p * popz, seen, hold)
    return pd.DataFrame({k: np.mean(v, axis=0) for k, v in res.items()},
                        index=["recall@10", "recall@50", "median_ratings_top10"]).T