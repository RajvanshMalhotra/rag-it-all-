import argparse
import os
import sys
from pathlib import Path

# Ensure the project root is on sys.path so `pipeline.*` imports work when
# this file is executed directly as `python pipeline/main_flow.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from prefect import flow, task

from pipeline.stage1_data_prep import load_and_partition, DATA_PATH
from pipeline.stage2a_fixed_kmeans import train_fixed_kmeans, load_fixed_kmeans
from pipeline.stage3_snapshots import compute_all_snapshots
from pipeline.stage4_ltr import build_feature_matrix, train_ltr
from pipeline.stage5_graph import compute_paths_for_bucket
from pipeline.stage6_rag import build_qdrant_index


# ---------------------------------------------------------------------------
# Prefect-decorated tasks
# ---------------------------------------------------------------------------

@task(retries=2, retry_delay_seconds=5, name="data-prep")
def task_data_prep(data_path: str, buckets_dir: Path) -> dict:
    return load_and_partition(data_path, buckets_dir)


@task(name="fixed-kmeans")
def task_fixed_kmeans(buckets_dir: Path, model_path: Path, k: int = 100) -> None:
    train_fixed_kmeans(buckets_dir, model_path, k=k)


@task(name="snapshots")
def task_snapshots(
    model_path: Path,
    buckets_dir: Path,
    snapshots_dir: Path,
    events_path: Path,
    threshold_km: float,
) -> None:
    km = load_fixed_kmeans(model_path)
    compute_all_snapshots(km, buckets_dir, snapshots_dir, events_path, threshold_km)


@task(name="ltr-training")
def task_ltr(snapshots_dir: Path, model_path: Path) -> None:
    _, features, labels, groups = build_feature_matrix(snapshots_dir)
    train_ltr(features, labels, groups, model_path)


@task(name="graph-paths", retries=1)
def task_graph(
    weekday: int, hour: int, model_path: Path, snapshots_dir: Path, paths_dir: Path
) -> None:
    km = load_fixed_kmeans(model_path)
    compute_paths_for_bucket(weekday, hour, km.cluster_centers_, snapshots_dir, paths_dir)


@task(retries=3, retry_delay_seconds=10, name="rag-build")
def task_rag_build(paths_dir: Path, qdrant_dir: Path, hf_token: str) -> None:
    build_qdrant_index(paths_dir=paths_dir, qdrant_dir=qdrant_dir, hf_token=hf_token)


# ---------------------------------------------------------------------------
# Prefect flow (for orchestrated runs via Prefect server / work pool)
# ---------------------------------------------------------------------------

@flow(name="Parking Intelligence Pipeline")
def main_pipeline(
    data_path: str = DATA_PATH,
    hf_token: str = "",
    dry_run: bool = False,
    skip_rag: bool = False,
    hungarian_threshold_km: float = 1.5,
    buckets_dir: Path = Path("outputs/pipeline/buckets"),
    snapshots_dir: Path = Path("outputs/pipeline/snapshots"),
    paths_dir: Path = Path("outputs/pipeline/paths"),
    qdrant_dir: Path = Path("outputs/pipeline/qdrant_index"),
    model_path: Path = Path("outputs/pipeline/fixed_model.pkl"),
    ltr_model_path: Path = Path("outputs/pipeline/ltr_model.pkl"),
    events_path: Path = Path("outputs/pipeline/events.csv"),
) -> None:
    bucket_counts = task_data_prep(data_path, buckets_dir)
    task_fixed_kmeans(buckets_dir, model_path)

    if dry_run:
        total = sum(bucket_counts.values())
        print(f"Dry run complete. Buckets: {len(bucket_counts)}, Total violations: {total:,}")
        return

    task_snapshots(model_path, buckets_dir, snapshots_dir, events_path, hungarian_threshold_km)
    task_ltr(snapshots_dir, ltr_model_path)

    for weekday in range(7):
        for hour in range(24):
            task_graph(weekday, hour, model_path, snapshots_dir, paths_dir)

    if skip_rag:
        print("Skipping RAG build (--skip-rag flag set). Run again with --hf-token to build RAG index.")
        return

    token = hf_token or os.environ.get("HF_TOKEN", "")
    task_rag_build(paths_dir, qdrant_dir, token)


def _run_local(
    data_path: str,
    hf_token: str,
    dry_run: bool,
    skip_rag: bool,
    buckets_dir: Path,
    model_path: Path,
    snapshots_dir: Path = Path("outputs/pipeline/snapshots"),
    paths_dir: Path = Path("outputs/pipeline/paths"),
    faiss_dir: Path = Path("outputs/pipeline/faiss_index"),
    ltr_model_path: Path = Path("outputs/pipeline/ltr_model.pkl"),
    events_path: Path = Path("outputs/pipeline/events.csv"),
    hungarian_threshold_km: float = 1.5,
) -> None:
    from pipeline.stage3_snapshots import compute_all_snapshots
    from pipeline.stage4_ltr import build_feature_matrix, train_ltr
    from pipeline.stage5_graph import compute_paths_for_bucket
    from pipeline.stage6_rag import build_qdrant_index as _build_qdrant
    import pickle

    print("Warning: Prefect server unavailable, running in local mode", file=sys.stderr)

    print("[1/5] Stage 1: data prep...")
    bucket_counts = load_and_partition(data_path, buckets_dir)
    total = sum(bucket_counts.values())
    print(f"      {len(bucket_counts)} buckets, {total:,} violations")

    print("[2/5] Stage 2a: fixed k-means...")
    train_fixed_kmeans(buckets_dir, model_path)
    print("      Model saved.")

    if dry_run:
        print(f"Dry run complete. Buckets: {len(bucket_counts)}, Total violations: {total:,}")
        return

    print("[3/5] Stage 3: cluster snapshots...")
    with open(model_path, "rb") as fh:
        km = pickle.load(fh)
    compute_all_snapshots(km, buckets_dir, snapshots_dir, events_path, hungarian_threshold_km)
    snap_count = len(list(snapshots_dir.glob("*.csv")))
    print(f"      {snap_count} snapshot files written.")

    print("[4/5] Stage 4: LTR training...")
    _, features, labels, groups = build_feature_matrix(snapshots_dir)
    train_ltr(features, labels, groups, ltr_model_path)
    print("      LTR model saved.")

    print("[5/5] Stage 5: graph + paths (168 buckets)...")
    for weekday in range(7):
        for hour in range(24):
            compute_paths_for_bucket(weekday, hour, km.cluster_centers_, snapshots_dir, paths_dir)
    path_count = len(list(paths_dir.glob("*.json")))
    print(f"      {path_count} path JSON files written.")

    if skip_rag:
        print("Skipping RAG build (--skip-rag flag set). Pipeline complete.")
        return

    print("[6/6] Stage 6: RAG build (Qdrant hybrid — dense + TF-IDF sparse + RRF)...")
    token = hf_token or os.environ.get("HF_TOKEN", "")
    qdrant_dir = Path("outputs/pipeline/qdrant_index")
    _build_qdrant(paths_dir=paths_dir, qdrant_dir=qdrant_dir, hf_token=token)
    print("      Qdrant index built.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parking Intelligence Pipeline")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-rag", action="store_true")
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--buckets-dir", default="outputs/pipeline/buckets")
    parser.add_argument("--model-path", default="outputs/pipeline/fixed_model.pkl")
    _args = parser.parse_args()
    try:
        main_pipeline(
            data_path=_args.data_path,
            dry_run=_args.dry_run,
            skip_rag=_args.skip_rag,
            buckets_dir=Path(_args.buckets_dir),
            model_path=Path(_args.model_path),
        )
    except RuntimeError as e:
        if "Failed to reach API" in str(e):
            _run_local(
                data_path=_args.data_path,
                hf_token=_args.hf_token,
                dry_run=_args.dry_run,
                skip_rag=_args.skip_rag,
                buckets_dir=Path(_args.buckets_dir),
                model_path=Path(_args.model_path),
            )
        else:
            raise
