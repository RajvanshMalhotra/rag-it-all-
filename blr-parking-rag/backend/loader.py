"""
Cached data loading utilities for the FastAPI backend.
All loaders cache on first call (functools.lru_cache).
"""
import json
import pickle
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

BASE = Path(__file__).parent.parent / "outputs" / "pipeline"
SNAPSHOTS_DIR = BASE / "snapshots"
PATHS_DIR     = BASE / "paths"
EVENTS_CSV    = BASE / "events.csv"
FIXED_MODEL   = BASE / "fixed_model.pkl"
LTR_MODEL     = BASE / "ltr_model.pkl"
QDRANT_DIR    = BASE / "qdrant_index"   # legacy path kept for tfidf.pkl fallback
TFIDF_PKL     = BASE / "tfidf.pkl"

CLUSTER_TIMEBUCKETS = Path(__file__).parent.parent / "outputs" / "cluster_timebuckets.csv"

WEEKDAY_NAMES = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]


@lru_cache(maxsize=1)
def get_kmeans():
    with open(FIXED_MODEL, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def get_ltr_model():
    with open(LTR_MODEL, "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=200)
def get_snapshot(weekday: int, hour: int) -> list[dict]:
    p = SNAPSHOTS_DIR / f"w{weekday}_h{hour:02d}.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    return df.to_dict(orient="records")


@lru_cache(maxsize=1)
def get_all_snapshots() -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in sorted(SNAPSHOTS_DIR.glob("*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


@lru_cache(maxsize=1)
def get_events() -> pd.DataFrame:
    return pd.read_csv(EVENTS_CSV) if EVENTS_CSV.exists() else pd.DataFrame()


@lru_cache(maxsize=200)
def get_paths(weekday: int, hour: int) -> list[dict]:
    p = PATHS_DIR / f"w{weekday}_h{hour:02d}.json"
    if not p.exists():
        return []
    with open(p) as f:
        return json.load(f)


@lru_cache(maxsize=1)
def get_cluster_centers() -> list[dict]:
    km = get_kmeans()
    centers = km.cluster_centers_
    return [
        {"cluster_id": i, "lat": float(centers[i, 0]), "lon": float(centers[i, 1])}
        for i in range(len(centers))
    ]


def rank_clusters(rows: list[dict]) -> list[dict]:
    """Apply LTR model to score + sort clusters descending."""
    if not rows:
        return []
    ltr = get_ltr_model()
    features = ["violation_count", "centroid_lat", "centroid_lon",
                "growth_rate", "cascade_pressure", "historical_volatility",
                "merge_diverge_flag", "bucket_hour"]
    X = np.array([[r.get(f, 0.0) for f in features] for r in rows], dtype=np.float32)
    scores = ltr.predict(X)
    for i, r in enumerate(rows):
        r["ltr_score"] = float(scores[i])
    return sorted(rows, key=lambda r: r["ltr_score"], reverse=True)


@lru_cache(maxsize=1)
def _load_cluster_timebuckets() -> pd.DataFrame:
    return pd.read_csv(CLUSTER_TIMEBUCKETS) if CLUSTER_TIMEBUCKETS.exists() else pd.DataFrame()


def get_all_cluster_timebuckets() -> pd.DataFrame:
    return _load_cluster_timebuckets()


@lru_cache(maxsize=200)
def get_cluster_snapshot(weekday: int, hour: int) -> list[dict]:
    df = _load_cluster_timebuckets()
    if df.empty:
        return []
    rows = df[(df["bucket_weekday"] == weekday) & (df["bucket_hour"] == hour)].copy()
    # Replace NaN / ±inf so FastAPI JSON serialisation never throws
    rows = rows.fillna(0).replace([float("inf"), float("-inf")], 0)
    return rows.to_dict(orient="records")
