# 🎌 Anime Recommender

A hybrid anime recommender built on the MyAnimeList data. Pick an anime and get similar ones, with a slider that moves between **hidden gems** and **fan favourites**.

![App screenshot](docs/app.png)

**[Live demo →](https://anime-recommender-3laahwnr86ycrsxyehszna.streamlit.app/)**

## Using the app

1. Pick an anime (type to search).
2. Move the **Fan Favourites <-> Hidden gems** slider.
3. Use the sidebar to filter by type , hide other seasons of same franchise , and set a minimum MAL Score.

## How it works

Three signals, compared and then blended:

| Model | Idea | Library |
|---|---|---|
| **TF-IDF** (baseline) | Similar genres and synopsis words | scikit-learn |
| **Sentence embeddings** | Similar *meaning* of the synopsis | `all-MiniLM-L6-v2` |
| **Item-item collaborative filtering** | Rated similarly by the same users (adjusted cosine on 56M ratings) | scipy sparse |

The **hybrid** blends embeddings and CF at score level (z-scored, so the blend weight means what it says), with an optional penalty for very popular titles. All models use cosine similarity.

## Evaluation

Hold-out test: for 1,000 users, hide 3 anime they rated ≥ 8, use up to 20 other liked anime as the query, and check how many hidden ones appear in the top *k*. CF is built without the test users. Only titles the app may recommend (≥ 3,000 members) are eligible. Error bars are roughly ±0.01.

| Model | Recall@10 | Recall@50 | Median ratings of top 10 (lower = more niche) |
|---|---|---|---|
| Most popular (baseline) | 0.100 | 0.251 | 119,546 |
| TF-IDF | 0.069 | 0.147 | 7,480 |
| Sentence embeddings | 0.005 | 0.029 | 7,699 |
| Collaborative filtering (full) | **0.165** | **0.329** | 66,063 |
| CF, top-300 neighbours (deployed) | 0.149 | 0.308 | 71,921 |
| Hybrid, α = 0.5 | 0.147 | 0.306 | 66,627 |
| Hybrid + popularity penalty 1.0 | 0.136 | 0.279 | 52,072 |
| Hybrid + popularity penalty 1.5 (app default) | 0.127 | 0.254 | 44,346 |
| Hybrid + popularity penalty 2.0 | 0.110 | 0.209 | 35,608 |

The hybrid rows use the deployed (top-300 neighbours) CF model.

**Takeaways**
- CF is the most accurate model. The hybrid does **not** beat it on accuracy.
- The hybrid and the popularity penalty trade some accuracy for variety: less mainstream picks and coverage of titles CF has little data on. The app exposes both as sliders.
- Content-only models (TF-IDF, embeddings) are very niche but poor at predicting what people actually watch.
- The deployed app keeps only each anime's top-300 CF neighbours (~20 MB) instead of the full model, losing about 0.015 recall. A low-rank SVD compression was tested and rejected (recall roughly halved).

## Limitations

- **Popularity bias.** CF keeps recommending the same famous shows for famous seeds (e.g. Attack on Titan).
- **Cold start.** About 7k of 16k anime have fewer than 100 ratings, so CF knows little about them.
- **The test favours popular picks**, because users mostly rate popular anime. It measures "predict what they liked", not "find something new".
- The franchise filter is a title-matching heuristic and misses some (e.g. *Evangelion: 1.0* vs *Neon Genesis Evangelion*).
- Data is a 2020 snapshot. Recent anime are missing.
- Queries are a single anime, not a full user profile.

## Data

[Anime Recommendation Database 2020](https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020) (Kaggle). Download it and put these files in `data/` (not committed, ~3 GB):
`anime.csv`, `anime_with_synopsis.csv`, `rating_complete.csv`.

Cleaning: 1,348 adult titles (genre *Hentai* or rating *Rx*) are removed from both the anime and ratings data. 717 titles have no synopsis (genre-only features for those). Users with fewer than 20 ratings are dropped.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements-dev.txt     #The app itself only needs requirements.txt and the small demo/ folder
streamlit run app.py
```

The first run downloads a ~90 MB model and builds the embeddings and ratings matrix (a few minutes). They are cached in `data/`.

## Project structure

```
app.py              Streamlit app
src/data.py         loading, cleaning, adult filter
src/features.py     TF-IDF features
src/embeddings.py   sentence embeddings (cached)
src/ratings.py      sparse user-item matrix, CF item vectors
src/recommender.py  base recommender, filters, franchise de-duplication
src/hybrid.py       CF + embeddings hybrid
src/evaluate.py     hold-out evaluation
notebooks/          exploration and experiments
```

## Ideas for next steps

- Recommend from several liked anime (a user profile) instead of one.
- Matrix factorisation (e.g. ALS) as a stronger CF model.
- Better franchise grouping from the "related anime" data.