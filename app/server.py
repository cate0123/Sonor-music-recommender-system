"""Web front-end API for the music recommender.

Run from the project root:   python app/server.py
Then open http://127.0.0.1:5000

Serves a static single-page UI (app/static) and a small JSON API that wraps
the project's recommenders (TF-IDF metadata similarity, learned NCF embeddings,
and a popularity baseline). TensorFlow is NOT needed: the trained embeddings are
read from models/embeddings.joblib.
"""
import os
import sys

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
from src.utils import load_processed  # noqa: E402

STATIC = os.path.join(os.path.dirname(__file__), "static")
app = Flask(__name__, static_folder=STATIC, static_url_path="")


# --------------------------------------------------------------------------- #
# Load data + build indexes once at start-up
# --------------------------------------------------------------------------- #
def _load():
    _, _, _, full = load_processed()
    full = full.drop_duplicates("id").reset_index(drop=True)

    # processed CSVs store popularity min-max scaled; show the real 0-100 value
    raw = pd.read_csv(os.path.join(ROOT, "data", "spotify_tracks.csv"))[["id", "popularity"]]
    raw = raw.rename(columns={"popularity": "pop"}).drop_duplicates("id")
    full = full.merge(raw, on="id", how="left")
    full["pop"] = full["pop"].fillna((full["popularity"] * 100).round()).astype(int)
    full["explicit"] = full["explicit"].astype(int)
    for c in ("name", "artists", "album", "genre"):
        full[c] = full[c].fillna("").astype(str)
    full["search"] = (full["name"] + " " + full["artists"] + " " + full["album"] + " " + full["genre"]).str.lower()
    return full


DF = _load()
ID2IDX = {tid: i for i, tid in enumerate(DF["id"])}

# TF-IDF over metadata (same recipe as src/CF.py, but over the whole catalogue so
# every track can be used as a seed). Similarity rows are computed on demand.
_meta = DF["genre"] + " " + DF["artists"] + " " + DF["album"] + " " + DF["name"]
TFIDF = TfidfVectorizer(min_df=1, ngram_range=(1, 2)).fit_transform(_meta)

# Learned embeddings from the NCF model (same vector recipe as app/dashboard.py).
EMB = None
_emb_path = os.path.join(ROOT, "models", "embeddings.joblib")
if os.path.exists(_emb_path):
    m = joblib.load(_emb_path)
    if all(k in m for k in ("emb_genre", "emb_artists", "emb_album")):
        EMB = np.hstack([
            m["emb_genre"][DF["genre_id"].astype(int).values],
            m["emb_artists"][DF["artists_id"].astype(int).values],
            m["emb_album"][DF["album_id"].astype(int).values],
            DF[["duration_s", "explicit"]].astype(float).values,
        ])

METHODS = {
    "metadata": "Metadata similarity",
    "embedding": "Neural embeddings",
    "blend": "Blend of both",
    "popular": "Popularity",
}
if EMB is None:
    METHODS.pop("embedding"); METHODS.pop("blend")


def track_json(i, score=None):
    r = DF.iloc[i]
    out = {
        "id": r["id"], "name": r["name"], "artists": r["artists"], "album": r["album"],
        "genre": r["genre"], "popularity": int(r["pop"]),
        "duration": int(round(r["duration_ms"] / 1000)), "explicit": bool(r["explicit"]),
    }
    if score is not None:
        out["score"] = round(float(score), 4)
    return out


def scores_for(idx, method):
    if method == "metadata":
        return cosine_similarity(TFIDF[idx], TFIDF).ravel()
    if method == "embedding":
        return cosine_similarity(EMB[idx:idx + 1], EMB).ravel()
    if method == "blend":
        return (scores_for(idx, "metadata") + scores_for(idx, "embedding")) / 2
    raise ValueError(method)


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/")
def index():
    return send_from_directory(STATIC, "index.html")


@app.get("/api/meta")
def meta():
    genres = DF["genre"].value_counts().sort_index()
    return jsonify({
        "tracks": len(DF),
        "artists": int(DF["artists"].nunique()),
        "genres": [{"name": g, "count": int(c)} for g, c in genres.items()],
        "methods": [{"id": k, "label": v} for k, v in METHODS.items()],
    })


@app.get("/api/search")
def search():
    q = request.args.get("q", "").strip().lower()
    genre = request.args.get("genre", "").strip().lower()
    limit = min(int(request.args.get("limit", 24)), 100)
    d = DF
    if genre:
        d = d[d["genre"].str.lower() == genre]
    if q:
        terms = q.split()
        mask = np.ones(len(d), dtype=bool)
        for t in terms:
            mask &= d["search"].str.contains(t, regex=False).values
        d = d[mask]
        # rank: title match > artist match > rest, then popularity
        rank = (d["name"].str.lower().str.contains(q, regex=False) * 2 +
                d["artists"].str.lower().str.contains(q, regex=False))
        d = d.assign(_r=rank).sort_values(["_r", "pop"], ascending=False)
    else:
        d = d.sort_values("pop", ascending=False)
    idxs = [ID2IDX[t] for t in d["id"].head(limit)]
    return jsonify({"total": int(len(d)), "results": [track_json(i) for i in idxs]})


@app.get("/api/random")
def random_tracks():
    n = min(int(request.args.get("n", 8)), 30)
    pool = DF[DF["pop"] >= 40]
    idxs = pool.sample(min(n, len(pool))).index
    return jsonify({"results": [track_json(i) for i in idxs]})


@app.get("/api/recommend")
def recommend():
    tid = request.args.get("id", "")
    method = request.args.get("method", "metadata")
    k = max(1, min(int(request.args.get("k", 10)), 30))
    if tid not in ID2IDX:
        return jsonify({"error": "unknown track id"}), 404
    if method not in METHODS:
        return jsonify({"error": f"unknown method '{method}'"}), 400
    idx = ID2IDX[tid]
    seed = track_json(idx)

    if method == "popular":
        order = DF["pop"].values.argsort()[::-1]
        order = [i for i in order if i != idx][:k]
        recs = [track_json(i, DF["pop"].iloc[i] / 100) for i in order]
    else:
        s = scores_for(idx, method)
        s[idx] = -np.inf
        top = np.argpartition(-s, k)[:k]
        top = top[np.argsort(-s[top])]
        recs = [track_json(i, s[i]) for i in top]

    for r in recs:  # human-readable reasons
        why = []
        if r["genre"] == seed["genre"]:
            why.append("same genre")
        if set(a.strip() for a in r["artists"].split(",")) & set(a.strip() for a in seed["artists"].split(",")):
            why.append("same artist")
        if r["album"] == seed["album"]:
            why.append("same album")
        r["why"] = why
    return jsonify({"seed": seed, "method": method, "results": recs})


if __name__ == "__main__":
    print(f"Loaded {len(DF)} tracks | embeddings: {'yes' if EMB is not None else 'no'}")
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
