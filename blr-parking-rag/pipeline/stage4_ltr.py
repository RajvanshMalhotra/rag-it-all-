import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

SNAPSHOTS_DIR = Path("outputs/pipeline/snapshots")
MODEL_PATH = Path("outputs/pipeline/ltr_model.pkl")

FEATURE_COLS = [
    "violation_count",
    "growth_rate",
    "cascade_pressure",
    "historical_volatility",
    "merge_diverge_flag",
    "junction_score",
    "bucket_hour",
    "bucket_weekday",
]


def build_feature_matrix(
    snapshots_dir: Path = SNAPSHOTS_DIR,
) -> tuple:
    snapshots_dir = Path(snapshots_dir)
    frames = [pd.read_csv(p) for p in sorted(snapshots_dir.glob("*.csv"))]
    df = pd.concat(frames, ignore_index=True)

    if "junction_score" not in df.columns:
        df["junction_score"] = 0.0
    if "merge_diverge_flag" not in df.columns:
        df["merge_diverge_flag"] = 0

    df = df.sort_values(["bucket_weekday", "bucket_hour", "cluster_id"]).reset_index(drop=True)

    def _safe_qcut(x: pd.Series) -> pd.Series:
        try:
            return pd.qcut(x, q=4, labels=[0, 1, 2, 3], duplicates="drop")
        except ValueError:
            return pd.Series(0, index=x.index)

    # Primary signal: growth_rate quartile (spec intent).
    # Fallback: violation_count quartile when growth_rate is degenerate
    # (e.g., static CSV with no multi-week recurrence, so baseline == count).
    gr_labels = (
        df.groupby(["bucket_weekday", "bucket_hour"])["growth_rate"]
        .transform(_safe_qcut)
        .astype(float)
        .fillna(0)
        .astype(int)
    )
    if gr_labels.nunique() <= 1:
        gr_labels = (
            df.groupby(["bucket_weekday", "bucket_hour"])["violation_count"]
            .transform(_safe_qcut)
            .astype(float)
            .fillna(0)
            .astype(int)
        )
    df["label"] = gr_labels

    query_groups = df.groupby(["bucket_weekday", "bucket_hour"]).size().values
    features = df[FEATURE_COLS].fillna(0.0).values.astype(float)
    labels = df["label"].values

    return df, features, labels, query_groups


def train_ltr(
    features: np.ndarray,
    labels: np.ndarray,
    query_groups: np.ndarray,
    model_path: Path = MODEL_PATH,
) -> lgb.LGBMRanker:
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        ndcg_eval_at=[5, 10],
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1,
    )
    model.fit(features, labels, group=query_groups)

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    return model


def rank_clusters(
    bucket_weekday: int,
    bucket_hour: int,
    model: lgb.LGBMRanker,
    snapshots_dir: Path = SNAPSHOTS_DIR,
) -> pd.DataFrame:
    snapshots_dir = Path(snapshots_dir)
    fname = snapshots_dir / f"w{bucket_weekday:01d}_h{bucket_hour:02d}.csv"
    if not fname.exists():
        return pd.DataFrame(columns=FEATURE_COLS + ["urgency_score"])
    df = pd.read_csv(fname)

    if "junction_score" not in df.columns:
        df["junction_score"] = 0.0
    if "merge_diverge_flag" not in df.columns:
        df["merge_diverge_flag"] = 0

    features = df[FEATURE_COLS].fillna(0.0).values.astype(float)
    df["urgency_score"] = model.predict(features)
    return df.sort_values("urgency_score", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, features, labels, query_groups = build_feature_matrix(SNAPSHOTS_DIR)
    model = train_ltr(features, labels, query_groups, MODEL_PATH)
    print(f"Trained LTR model saved to {MODEL_PATH}")
    print(f"Feature matrix shape: {features.shape}")
    print(f"Query groups: {query_groups}")
