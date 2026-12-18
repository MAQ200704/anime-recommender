"""Build the small files the deployed app needs. Run once, locally:
    python scripts/export_demo.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import numpy as np
from src.data import load_anime
from src.embeddings import build_embeddings
from src.ratings import build_matrix, item_vectors, item_neighbors

OUT = ROOT / "demo"
OUT.mkdir(exist_ok=True)
K = 300

df = load_anime()
df[["MAL_ID", "Name", "English name", "Genres", "Type", "Score", "Members"]].to_csv(
    OUT / "meta.csv.gz", index=False)
np.save(OUT / "emb.npy", build_embeddings(df).astype("float16"))

S = item_neighbors(item_vectors(build_matrix(df)), k=K)
assert (np.diff(S.indptr) == K).all()
np.save(OUT / "nn_idx.npy", S.indices.reshape(-1, K).astype("uint16"))
np.save(OUT / "nn_val.npy", S.data.reshape(-1, K).astype("float16"))

for p in sorted(OUT.iterdir()):
    print(p.name, f"{p.stat().st_size / 1e6:.1f} MB")