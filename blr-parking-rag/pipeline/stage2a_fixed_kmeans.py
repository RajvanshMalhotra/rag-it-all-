import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans

MODEL_PATH = Path("outputs/pipeline/fixed_model.pkl")
BUCKETS_DIR = Path("outputs/pipeline/buckets")


def train_fixed_kmeans(
    buckets_dir: Path = BUCKETS_DIR,
    model_path: Path = MODEL_PATH,
    k: int = 100,
    seed: int = 42,
) -> KMeans:
    buckets_dir = Path(buckets_dir)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    frames = [pd.read_parquet(p) for p in sorted(buckets_dir.glob("*.parquet"))]
    all_df = pd.concat(frames, ignore_index=True)
    coords = all_df[["latitude", "longitude"]].values

    km = KMeans(n_clusters=k, n_init=5, max_iter=300, random_state=seed)
    km.fit(coords)

    with open(model_path, "wb") as f:
        pickle.dump(km, f)

    return km


def load_fixed_kmeans(model_path: Path = MODEL_PATH) -> KMeans:
    with open(Path(model_path), "rb") as f:
        return pickle.load(f)


def assign_clusters(coords: np.ndarray, km: KMeans) -> np.ndarray:
    return km.predict(coords)
