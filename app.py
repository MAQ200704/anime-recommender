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

queries = st.multiselect("Pick anime you like (1 to 5)", titles, max_selections=5,
                     placeholder="e.g. Mushishi")

gems = st.slider("Fan favourites  ↔  Hidden gems", 0.0, 1.0, 0.7, 0.05,
                 help="Left: popular, most accurate picks. "
                      "Right: more niche, story-driven picks.")
alpha = 0.9 - 0.6 * gems      # weight of collaborative filtering
pen = 2.0 * gems              # penalty on very popular titles

with st.expander("Advanced"):
    manual = st.checkbox("Set the two values manually (overrides the slider above)")
    a_man = st.slider("Weight of fan ratings vs. story similarity", 0.3, 0.9, 0.5, 0.05,
                      disabled=not manual,
                      help="Low = more weight on story similarity. High = more on what fans liked.")
    p_man = st.slider("Penalty for very popular titles", 0.0, 2.0, 1.5, 0.25,
                      disabled=not manual,
                      help="0 = most accurate. Higher = fewer famous titles, more variety.")
    if manual:
        alpha, pen = a_man, p_man
    st.caption(f"Currently using: fan-rating weight = {alpha:.2f}, popularity penalty = {pen:.2f}")

with st.sidebar:
    st.header("Options")
    n = st.slider("Number of results", 5, 20, 10)
    types = st.multiselect("Types", ["TV", "Movie", "ONA", "OVA", "Special", "Music"],
                           default=["TV", "Movie", "ONA"])
    one_per = st.checkbox("One title per franchise", value=True)
    min_score = st.slider("Minimum MAL score", 0.0, 8.0, 6.0, 0.5,
                          help="Hides low-rated titles. Titles without a score are kept.")

if queries:
    res = rec.recommend_many(queries, n=n, types=tuple(types),
                             one_per_franchise=one_per, min_score=min_score,
                             alpha=alpha, pop_penalty=pen)
    st.subheader("Because you picked: " + ", ".join(queries))
    st.dataframe(
        res.rename(columns={"similarity": "Match score"}),
        hide_index=True,
        column_config={
            "Match score": st.column_config.NumberColumn(format="%.2f"),
            "Score": st.column_config.NumberColumn("MAL score", format="%.2f"),
        },
    )