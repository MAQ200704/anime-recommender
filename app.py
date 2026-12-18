"""Streamlit demo: pick an anime, get similar ones (hybrid CF + embeddings)."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix

from src.hybrid import HybridRecommender

st.set_page_config(page_title="Anime Recommender", page_icon="🎌", layout="wide")
DEMO = Path(__file__).resolve().parent / "demo"


@st.cache_resource(show_spinner="Loading models...")
def load_model():
    df = pd.read_csv(DEMO / "meta.csv.gz")
    E = np.load(DEMO / "emb.npy").astype("float32")
    idx = np.load(DEMO / "nn_idx.npy").astype("int32")
    val = np.load(DEMO / "nn_val.npy").astype("float32")
    n, k = idx.shape
    S = csr_matrix((val.ravel(), idx.ravel(), np.arange(0, n * k + 1, k)), shape=(n, n))
    return df, HybridRecommender(df, S, E, neighbors=True)


df, rec = load_model()
titles = df.sort_values("Members", ascending=False)["Name"].tolist()

st.title("🎌 Anime Recommender")
st.caption("Hybrid model: what similar users liked (collaborative filtering) "
           "blended with what the story is about (sentence embeddings).")

query = st.selectbox("Pick an anime (type to search)", titles, index=None,
                     placeholder="e.g. Mushishi")
alpha = st.slider("Hidden gems  ↔  Fan favourites", 0.3, 0.9, 0.5, 0.05,
                  help="Low = more weight on story similarity (niche picks). "
                       "High = more weight on what other fans liked (popular picks).")
with st.sidebar:
    st.header("Options")
    n = st.slider("Number of results", 5, 20, 10)
    types = st.multiselect("Types", ["TV", "Movie", "ONA", "OVA", "Special", "Music"],
                           default=["TV", "Movie", "ONA"])
    one_per = st.checkbox("One title per franchise", value=True)
    pen = st.slider("Avoid very popular picks", 0.0, 2.5, 1.5, 0.25,
                    help="0 = most accurate. Higher = fewer famous titles, more variety.")

if query:
    res = rec.recommend(query, n=n, types=tuple(types), one_per_franchise=one_per,
                        popularity_weight=0, alpha=alpha, pop_penalty=pen)
    st.subheader(f"Because you picked: {query}")
    st.dataframe(
        res.rename(columns={"similarity": "Match score"}),
        hide_index=True,
        column_config={
            "Match score": st.column_config.NumberColumn(format="%.2f"),
            "Score": st.column_config.NumberColumn("MAL score", format="%.2f"),
        },
    )