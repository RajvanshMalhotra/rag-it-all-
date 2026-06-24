import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

BUCKETS_DIR = Path("outputs/pipeline/buckets")
SNAPSHOTS_DIR = Path("outputs/pipeline/snapshots")
EVENTS_PATH = Path("outputs/pipeline/events.csv")
SPARSE_THRESHOLD = 200
HUNGARIAN_THRESHOLD_KM = 1.5
MIN_MIGRATION_KM = 0.5


def haversine_km(a: np.ndarray, b: np.ndarray) -> float:
    R = 6371.0
    lat1, lon1 = np.deg2rad(a[0]), np.deg2rad(a[1])
    lat2, lon2 = np.deg2rad(b[0]), np.deg2rad(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def _haversine_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    R = 6371.0
    lat_a = np.deg2rad(A[:, 0])[:, None]
    lon_a = np.deg2rad(A[:, 1])[:, None]
    lat_b = np.deg2rad(B[:, 0])[None, :]
    lon_b = np.deg2rad(B[:, 1])[None, :]
    dlat, dlon = lat_b - lat_a, lon_b - lon_a
    h = np.sin(dlat / 2) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def match_centroids(
    prev: np.ndarray,
    curr: np.ndarray,
    threshold_km: float = HUNGARIAN_THRESHOLD_KM,
) -> list[dict]:
    dist = _haversine_matrix(prev, curr)
    row_ind, col_ind = linear_sum_assignment(dist)

    events = []
    all_exceed = True
    for r, c in zip(row_ind, col_ind):
        shift = float(dist[r, c])
        if shift < threshold_km:
            all_exceed = False
            if shift > MIN_MIGRATION_KM:
                events.append({
                    "event_type": "migration",
                    "source_cluster_ids": [int(r)],
                    "target_cluster_ids": [int(c)],
                    "centroid_shift_km": round(shift, 4),
                })
        else:
            events.append({
                "event_type": "diverge",
                "source_cluster_ids": [int(r)],
                "target_cluster_ids": [int(c)],
                "centroid_shift_km": round(shift, 4),
            })

    if all_exceed:
        return [{
            "event_type": "full_diverge",
            "source_cluster_ids": row_ind.tolist(),
            "target_cluster_ids": col_ind.tolist(),
            "centroid_shift_km": float(dist.min()),
        }]
    return events


def compute_all_snapshots(
    km: KMeans,
    buckets_dir: Path = BUCKETS_DIR,
    snapshots_dir: Path = SNAPSHOTS_DIR,
    events_path: Path = EVENTS_PATH,
    threshold_km: float = HUNGARIAN_THRESHOLD_KM,
) -> pd.DataFrame:
    buckets_dir = Path(buckets_dir)
    snapshots_dir = Path(snapshots_dir)
    events_path = Path(events_path)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)

    centroids = km.cluster_centers_
    n_clusters = km.n_clusters
    parquet_files = sorted(buckets_dir.glob("*.parquet"))

    rows, all_events = [], []
    prev_centroids_by_weekday = {}

    for pq in parquet_files:
        stem = pq.stem          # w0_h08
        weekday = int(stem[1])
        hour = int(stem[4:6])

        df = pd.read_parquet(pq)
        coords = df[["latitude", "longitude"]].values

        if len(coords) < SPARSE_THRESHOLD:
            warnings.warn(f"Sparse bucket w{weekday}_h{hour:02d} ({len(coords)} rows) — skipping dynamic fit")
            merge_flag = 0
        else:
            # Dynamic k-means for this bucket
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dyn_km = KMeans(n_clusters=min(n_clusters, len(coords)),
                                n_init=3, max_iter=200, random_state=42)
                dyn_km.fit(coords)
            dyn_centroids = dyn_km.cluster_centers_

            prev_key = (weekday, hour - 1)  # will be absent for hour=0, handled by the dict miss
            if prev_key in prev_centroids_by_weekday:
                events = match_centroids(prev_centroids_by_weekday[prev_key], dyn_centroids, threshold_km)
                for e in events:
                    e.update({"bucket_weekday": weekday, "bucket_hour": hour})
                all_events.extend(events)
                merge_flag = int(any(e["event_type"] in ("migration", "full_diverge") for e in events))
            else:
                merge_flag = 0

            prev_centroids_by_weekday[(weekday, hour)] = dyn_centroids

        # Fixed-layer cluster assignments
        if len(coords) == 0:
            continue
        labels = km.predict(coords)

        for cid in range(n_clusters):
            mask = labels == cid
            rows.append({
                "cluster_id": cid,
                "bucket_weekday": weekday,
                "bucket_hour": hour,
                "violation_count": int(mask.sum()),
                "centroid_lat": float(centroids[cid, 0]),
                "centroid_lon": float(centroids[cid, 1]),
                "merge_diverge_flag": merge_flag,
            })

    snap_df = pd.DataFrame(rows)

    # growth_rate: % change vs mean of same (weekday, cluster) across all hours as baseline proxy
    baseline = snap_df.groupby(["cluster_id", "bucket_weekday", "bucket_hour"])["violation_count"].transform("mean")
    snap_df["growth_rate"] = (
        (snap_df["violation_count"] - baseline) / (baseline + 1e-6) * 100
    )

    # historical_volatility: std dev of count across same weekday hours
    snap_df["historical_volatility"] = snap_df.groupby(
        ["cluster_id", "bucket_weekday"]
    )["violation_count"].transform("std").fillna(0.0)

    # cascade_pressure: mean growth_rate of 5 nearest fixed-layer neighbors
    dist_matrix = _haversine_matrix(centroids, centroids)
    np.fill_diagonal(dist_matrix, np.inf)
    neighbor_idx = np.argsort(dist_matrix, axis=1)[:, :5]

    growth_lookup = snap_df.set_index(["cluster_id", "bucket_weekday", "bucket_hour"])["growth_rate"]

    cascade = []
    for _, row in snap_df.iterrows():
        nbrs = neighbor_idx[int(row["cluster_id"])]
        pressures = []
        for n in nbrs:
            key = (int(n), int(row["bucket_weekday"]), int(row["bucket_hour"]))
            if key in growth_lookup.index:
                pressures.append(float(growth_lookup.loc[key]))
        cascade.append(float(np.mean(pressures)) if pressures else 0.0)
    snap_df["cascade_pressure"] = cascade

    # Write per-bucket CSVs
    for (wd, hr), grp in snap_df.groupby(["bucket_weekday", "bucket_hour"]):
        fname = snapshots_dir / f"w{int(wd):01d}_h{int(hr):02d}.csv"
        grp.to_csv(fname, index=False)

    # Write event log
    events_df = pd.DataFrame(all_events) if all_events else pd.DataFrame(
        columns=["event_type", "source_cluster_ids", "target_cluster_ids",
                 "centroid_shift_km", "bucket_weekday", "bucket_hour"]
    )
    events_df.to_csv(events_path, index=False)

    return snap_df
