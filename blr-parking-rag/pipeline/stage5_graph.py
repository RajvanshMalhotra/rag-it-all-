import json
import numpy as np
import pandas as pd
import networkx as nx
from pathlib import Path

SNAPSHOTS_DIR = Path("outputs/pipeline/snapshots")
PATHS_DIR = Path("outputs/pipeline/paths")
ADJACENCY_RADIUS_KM = 3.0
K_PATHS = 3


def _haversine_km(a: np.ndarray, b: np.ndarray) -> float:
    R = 6371.0
    lat1, lon1 = np.deg2rad(a[0]), np.deg2rad(a[1])
    lat2, lon2 = np.deg2rad(b[0]), np.deg2rad(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def build_graph(
    centroids: np.ndarray,
    snap_df: pd.DataFrame,
    radius_km: float = ADJACENCY_RADIUS_KM,
) -> nx.DiGraph:
    n = len(centroids)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))

    cp_lookup = snap_df.set_index("cluster_id")["cascade_pressure"].to_dict()

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dist = _haversine_km(centroids[i], centroids[j])
            if dist <= radius_km:
                cp = cp_lookup.get(j, 1e-6)
                weight = 1.0 / max(abs(float(cp)), 1e-6)
                G.add_edge(i, j, weight=weight)

    return G


def compute_paths_for_bucket(
    weekday: int,
    hour: int,
    centroids: np.ndarray,
    snapshots_dir: Path = SNAPSHOTS_DIR,
    paths_dir: Path = PATHS_DIR,
    radius_km: float = ADJACENCY_RADIUS_KM,
    k: int = K_PATHS,
) -> list[dict]:
    paths_dir = Path(paths_dir)
    paths_dir.mkdir(parents=True, exist_ok=True)

    snap_path = Path(snapshots_dir) / f"w{weekday:01d}_h{hour:02d}.csv"
    if not snap_path.exists():
        return []

    snap_df = pd.read_csv(snap_path)
    G = build_graph(centroids, snap_df, radius_km)
    n = len(centroids)
    path_docs = []

    for src in range(n):
        for dst in range(n):
            if src == dst:
                continue
            try:
                gen = nx.shortest_simple_paths(G, src, dst, weight="weight")
                for rank, path in enumerate(gen, 1):
                    if rank > k:
                        break
                    total_weight = sum(
                        G[path[i]][path[i + 1]]["weight"]
                        for i in range(len(path) - 1)
                    )
                    path_docs.append({
                        "source_cluster_id": src,
                        "target_cluster_id": dst,
                        "bucket_weekday": weekday,
                        "bucket_hour": hour,
                        "path_rank": rank,
                        "cluster_sequence": path,
                        "total_weight": round(total_weight, 6),
                    })
            except (nx.NetworkXNoPath, nx.NodeNotFound, nx.NetworkXError):
                continue

    fname = paths_dir / f"w{weekday:01d}_h{hour:02d}.json"
    with open(fname, "w") as f:
        json.dump(path_docs, f)

    return path_docs
