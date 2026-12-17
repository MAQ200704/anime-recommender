"""Streamlit demo: pick an anime, get similar ones."""
import streamlit as st

from src.data import load_anime
from src.embeddings import build_embeddings
from src.recommender import ContentRecommender

st.set_page_config(page_title="Anime Recommender", page_icon="🎌")


@st.cache_resource(show_spinner="Loading data and embeddings...")
def load_model():
    df = load_anime()
    return df, ContentRecommender(df, build_embeddings(df))


df, rec = load_model()
titles = df.sort_values("Members", ascending=False)["Name"].tolist()

st.title("🎌 Anime Recommender")
st.caption("Content-based: sentence embeddings of genres + synopsis, cosine similarity.")

query = st.selectbox("Pick an anime (type to search)", titles, index=None,
                     placeholder="e.g. Steins;Gate")
with st.sidebar:
    st.header("Options")
    n = st.slider("Number of results", 5, 20, 10)
    types = st.multiselect("Types", ["TV", "Movie", "ONA", "OVA", "Special", "Music"],
                           default=["TV", "Movie", "ONA"])
    one_per = st.checkbox("One title per franchise", value=True)

if query:
    res = rec.recommend(query, n=n, types=tuple(types), one_per_franchise=one_per)
    st.subheader(f"Because you picked: {query}")
    st.dataframe(
        res, hide_index=True, use_container_width=True,
        column_config={
            "similarity": st.column_config.ProgressColumn(
                "Similarity", min_value=0, max_value=1, format="%.2f"),
            "Score": st.column_config.NumberColumn(format="%.2f"),
        },
    )