"""
Stage 6 — Hybrid RAG with Pinecone
  Dense  : BAAI/bge-small-en-v1.5 (CLS pooling, dim=384)
  Sparse : TF-IDF (sklearn, 30k vocab) — BM25-style term weights
  Fusion : Pinecone hybrid dotproduct (dense + sparse)
  Filter : bucket_weekday + bucket_hour metadata filter
  Docs   : cluster profiles, junctions, police stations, time-bucket summaries
           (all generated from the original violation CSV — no corridor path docs)
"""
import ast
import json
import os
import pickle
import re
import time
import warnings
from collections import Counter
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from huggingface_hub import InferenceClient
# torch and transformers are imported lazily inside _get_embedder()
# to prevent OpenMP conflict with LightGBM at server startup

PATHS_DIR = Path("outputs/pipeline/paths")
SNAPSHOTS_DIR = Path("outputs/pipeline/snapshots")
EVENTS_FILE = Path("outputs/pipeline/events.csv")
FAISS_DIR = Path("outputs/pipeline/faiss_index")   # legacy source for pre-built embeddings
TFIDF_PATH = Path("outputs/pipeline/tfidf.pkl")
QDRANT_DIR = Path("outputs/pipeline/qdrant_index")
VIOLATIONS_CLUSTERED = Path("outputs/violations_clustered.csv")
CLUSTER_STATS = Path("outputs/cluster_stats.csv")
RAW_CSV = os.environ.get(
    "PARKING_CSV",
    "/Users/rajvanshmalhotra/Downloads/jan to may police violation_anonymized791b166.csv",
)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
GEN_MODEL   = os.environ.get("GEN_MODEL", "Qwen/Qwen3-8B")
AVAILABLE_MODELS = [
    "Qwen/Qwen3-8B",
]
PINECONE_INDEX_NAME = os.environ.get("PINECONE_INDEX", "blr-parking")
BATCH_SIZE = 256

WEEKDAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
RANK_SUFFIXES = ["1st", "2nd", "3rd"]

_tokenizer = None
_model = None


def _parse_violation_types(vt_str: str) -> list[str]:
    try:
        return ast.literal_eval(vt_str)
    except Exception:
        return []


def generate_csv_chunks(
    raw_csv: str = RAW_CSV,
    violations_clustered: Path = VIOLATIONS_CLUSTERED,
    cluster_stats: Path = CLUSTER_STATS,
    min_junction_count: int = 100,
) -> tuple[list[dict], list[str]]:
    """Build all RAG chunks from the original violation CSV.

    Produces four doc types:
      cluster_profile — one per cluster, all-time stats with junctions + violation types
      junction        — one per significant junction (>= min_junction_count violations)
      police_station  — one per jurisdiction
      timebucket      — one per (cluster, weekday, hour) with real violation breakdown
      summary         — one per (weekday, hour) with city-wide top-cluster rankings
    """
    print("  Loading and merging violation CSV...")
    raw_cols = ["id", "violation_type", "created_datetime", "vehicle_type",
                "junction_name", "police_station"]
    raw = pd.read_csv(raw_csv, usecols=raw_cols, low_memory=False)

    clustered = pd.read_csv(violations_clustered, usecols=["id", "cluster"])
    df = raw.merge(clustered, on="id", how="inner")

    # Parse timestamps → weekday / hour
    df["created_datetime"] = pd.to_datetime(df["created_datetime"], utc=True, errors="coerce")
    df = df.dropna(subset=["created_datetime"])
    ist = df["created_datetime"].dt.tz_convert("Asia/Kolkata")
    df["bucket_weekday"] = ist.dt.weekday.astype(int)
    df["bucket_hour"] = ist.dt.hour.astype(int)

    # Parse violation type JSON arrays
    df["vtype_list"] = df["violation_type"].apply(_parse_violation_types)

    # Normalise junctions
    df["junction_clean"] = df["junction_name"].fillna("No Junction").str.strip()
    df["has_junction"] = df["junction_clean"] != "No Junction"

    # Cluster stats for area names
    stats_df = pd.read_csv(cluster_stats)
    stats_lookup: dict[int, dict] = stats_df.set_index("cluster").to_dict("index")

    all_docs: list[dict] = []
    all_texts: list[str] = []

    def _vtype_summary(vtype_lists, n=3) -> str:
        c: Counter = Counter()
        for lst in vtype_lists:
            c.update(lst)
        return ", ".join(f"{t.title()}" for t, _ in c.most_common(n))

    # ── 1. Cluster profile chunks ─────────────────────────────────────────────
    print("  Building cluster profile chunks...")
    for cluster_id, grp in df[df["cluster"] != -1].groupby("cluster"):
        count = len(grp)
        stat = stats_lookup.get(int(cluster_id), {})
        top_station = stat.get("top_station", "Unknown")

        junc_counts = grp[grp["has_junction"]]["junction_clean"].value_counts().head(5)
        junc_str = (
            ", ".join(f"{j} ({c} violations)" for j, c in junc_counts.items())
            if len(junc_counts) else "no major junctions"
        )

        vtype_str = _vtype_summary(grp["vtype_list"], n=3)
        veh_str = ", ".join(grp["vehicle_type"].value_counts().head(2).index.tolist())
        station_str = ", ".join(grp["police_station"].value_counts().head(2).index.tolist())
        priority = "HIGH" if count > 10_000 else "MEDIUM" if count > 2_000 else "LOW"

        text = (
            f"Cluster {cluster_id} ({top_station} area): {count:,} total parking violations "
            f"recorded Jan-May 2024. Enforcement priority: {priority}. "
            f"Hotspot junctions: {junc_str}. "
            f"Common violations: {vtype_str}. "
            f"Vehicle types: {veh_str}. "
            f"Police jurisdiction: {station_str}."
        )
        all_docs.append({
            "doc_type": "cluster_profile",
            "cluster_id": int(cluster_id),
            "total_violations": count,
            "top_station": top_station,
            "text": text,
        })
        all_texts.append(text)

    # ── 2. Junction chunks ────────────────────────────────────────────────────
    print("  Building junction chunks...")
    for junc_name, jgrp in df[df["has_junction"]].groupby("junction_clean"):
        count = len(jgrp)
        if count < min_junction_count:
            continue
        cluster_str = ", ".join(
            f"cluster {c}" for c in jgrp["cluster"].value_counts().head(2).index if c != -1
        )
        top_station = jgrp["police_station"].value_counts().index[0] \
            if len(jgrp["police_station"].value_counts()) else "Unknown"
        vtype_str = _vtype_summary(jgrp["vtype_list"], n=2)

        text = (
            f"{junc_name}: {count:,} parking violations recorded. "
            f"Located in {cluster_str} ({top_station} jurisdiction). "
            f"Primary violations: {vtype_str}."
        )
        all_docs.append({
            "doc_type": "junction",
            "junction_name": junc_name,
            "total_violations": count,
            "top_station": top_station,
            "text": text,
        })
        all_texts.append(text)

    # ── 3. Police station chunks ──────────────────────────────────────────────
    print("  Building police station chunks...")
    for station, sgrp in df.groupby("police_station"):
        count = len(sgrp)
        cluster_str = ", ".join(
            f"cluster {c} ({cnt} violations)"
            for c, cnt in sgrp["cluster"].value_counts().head(3).items() if c != -1
        )
        junc_top = sgrp[sgrp["has_junction"]]["junction_clean"].value_counts().head(3).index.tolist()
        junc_str = ", ".join(junc_top) if junc_top else "no major junctions"
        vtype_str = _vtype_summary(sgrp["vtype_list"], n=2)

        text = (
            f"{station} police station jurisdiction: {count:,} total parking violations. "
            f"Main enforcement clusters: {cluster_str}. "
            f"Key junctions: {junc_str}. "
            f"Common violation types: {vtype_str}."
        )
        all_docs.append({
            "doc_type": "police_station",
            "police_station": station,
            "total_violations": count,
            "text": text,
        })
        all_texts.append(text)

    # ── 4. Time-bucket cluster chunks (replaces snapshot docs) ────────────────
    print("  Building time-bucket cluster chunks...")
    for (cluster_id, weekday, hour), bgrp in df[df["cluster"] != -1].groupby(
        ["cluster", "bucket_weekday", "bucket_hour"]
    ):
        count = len(bgrp)
        stat = stats_lookup.get(int(cluster_id), {})
        top_station = stat.get("top_station", "Unknown")
        weekday_name = WEEKDAY_NAMES[int(weekday)]

        junc_counts = bgrp[bgrp["has_junction"]]["junction_clean"].value_counts().head(2)
        junc_str = (
            ", ".join(f"{j} ({c})" for j, c in junc_counts.items())
            if len(junc_counts) else "no junction hotspots"
        )
        vtype_str = _vtype_summary(bgrp["vtype_list"], n=2)

        text = (
            f"On {weekday_name} at {int(hour):02d}:00, cluster {cluster_id} "
            f"({top_station} area) recorded {count} parking violations. "
            f"Active junctions: {junc_str}. "
            f"Violation types: {vtype_str}."
        )
        all_docs.append({
            "doc_type": "timebucket",
            "cluster_id": int(cluster_id),
            "bucket_weekday": int(weekday),
            "bucket_hour": int(hour),
            "violation_count": count,
            "top_station": top_station,
            "text": text,
        })
        all_texts.append(text)

    # ── 5. Time-bucket summary chunks (one per weekday/hour) ──────────────────
    print("  Building time-bucket summary chunks...")
    for (weekday, hour), bgrp in df.groupby(["bucket_weekday", "bucket_hour"]):
        total = len(bgrp)
        weekday_name = WEEKDAY_NAMES[int(weekday)]

        top5_parts = []
        for c, cnt in bgrp["cluster"].value_counts().head(6).items():
            if c == -1:
                continue
            stat = stats_lookup.get(int(c), {})
            area = stat.get("top_station", f"area {c}")
            top5_parts.append(f"cluster {c} ({area}, {cnt} violations)")
            if len(top5_parts) == 5:
                break

        top5_str = ", ".join(top5_parts)
        junc_top = bgrp[bgrp["has_junction"]]["junction_clean"].value_counts().head(3).index.tolist()
        junc_str = ", ".join(junc_top) if junc_top else "no major junctions"

        text = (
            f"On {weekday_name} at {int(hour):02d}:00, {total:,} total parking violations citywide. "
            f"Top clusters by violations: {top5_str}. "
            f"Busiest junctions: {junc_str}."
        )
        all_docs.append({
            "doc_type": "summary",
            "bucket_weekday": int(weekday),
            "bucket_hour": int(hour),
            "total_violations": total,
            "text": text,
        })
        all_texts.append(text)

    print(f"  Generated {len(all_docs):,} chunks total "
          f"({sum(1 for d in all_docs if d['doc_type']=='cluster_profile')} cluster profiles, "
          f"{sum(1 for d in all_docs if d['doc_type']=='junction')} junctions, "
          f"{sum(1 for d in all_docs if d['doc_type']=='police_station')} stations, "
          f"{sum(1 for d in all_docs if d['doc_type']=='timebucket')} timebuckets, "
          f"{sum(1 for d in all_docs if d['doc_type']=='summary')} summaries)")
    return all_docs, all_texts


def _get_embedder(hf_token: str | None = None):
    global _tokenizer, _model
    if _tokenizer is None:
        import torch as _torch
        from transformers import AutoTokenizer as _AutoTokenizer, AutoModel as _AutoModel
        _tokenizer = _AutoTokenizer.from_pretrained(EMBED_MODEL, token=hf_token)
        _model = _AutoModel.from_pretrained(EMBED_MODEL, token=hf_token)
        _model.eval()
    return _tokenizer, _model


def _embed(texts: list[str], hf_token: str | None = None) -> np.ndarray:
    import torch
    tokenizer, model = _get_embedder(hf_token)
    all_vecs = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        vecs = out.last_hidden_state[:, 0, :]
        vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
        all_vecs.append(vecs.cpu().numpy())
    return np.concatenate(all_vecs, axis=0).astype("float32")


def generate_path_text(doc: dict, station_lookup: dict = {}) -> str:
    weekday = WEEKDAY_NAMES[doc["bucket_weekday"]]
    hour = doc["bucket_hour"]
    src = doc["source_cluster_id"]
    dst = doc["target_cluster_id"]
    seq = doc["cluster_sequence"]
    rank_str = RANK_SUFFIXES[doc["path_rank"] - 1]

    src_name = station_lookup.get(src, f"cluster {src}")
    dst_name = station_lookup.get(dst, f"cluster {dst}")

    middle = seq[1:-1]
    middle_str = (
        f" through clusters {', '.join(str(c) for c in middle)}" if middle else " directly"
    )

    return (
        f"On {weekday} at {hour:02d}:00, congestion originating in cluster {src} "
        f"(near {src_name}) most likely propagates{middle_str} before reaching "
        f"cluster {dst} (near {dst_name}). "
        f"This is the {rank_str} most probable corridor based on historical cascade pressure."
    )


def generate_snapshot_text(row: dict) -> str:
    weekday = WEEKDAY_NAMES[int(row["bucket_weekday"])]
    hour = int(row["bucket_hour"])
    cluster_id = int(row["cluster_id"])
    violations = int(row["violation_count"])
    cascade = float(row["cascade_pressure"])
    volatility = float(row["historical_volatility"])
    growth = float(row["growth_rate"])
    md_flag = bool(int(row.get("merge_diverge_flag", 0)))

    parts = [
        f"On {weekday} at {hour:02d}:00, cluster {cluster_id} recorded {violations} parking violations.",
        f"Cascade pressure: {cascade:.3f}.",
        f"Historical volatility: {volatility:.2f}.",
        f"Growth rate: {growth:.3f}.",
    ]
    if md_flag:
        parts.append("This cluster is a merge/diverge junction.")
    return " ".join(parts)


def generate_event_text(row: dict) -> str:
    weekday = WEEKDAY_NAMES[int(row["bucket_weekday"])]
    hour = int(row["bucket_hour"])
    event_type = str(row["event_type"])
    src = str(row["source_cluster_ids"])
    dst = str(row["target_cluster_ids"])
    shift = float(row["centroid_shift_km"])

    return (
        f"On {weekday} at {hour:02d}:00, a spatial {event_type} event occurred: "
        f"congestion from cluster(s) {src} propagated to cluster(s) {dst} "
        f"with a centroid shift of {shift:.2f} km."
    )


def generate_summary_text(weekday: int, hour: int, df: pd.DataFrame) -> str:
    weekday_name = WEEKDAY_NAMES[weekday]
    total_violations = int(df["violation_count"].sum())
    top5 = df.nlargest(5, "violation_count")[["cluster_id", "violation_count"]]
    top5_str = ", ".join(
        f"cluster {int(r.cluster_id)} ({int(r.violation_count)} violations)"
        for _, r in top5.iterrows()
    )
    avg_cascade = df["cascade_pressure"].mean()
    return (
        f"On {weekday_name} at {hour:02d}:00, {len(df)} clusters were active "
        f"with {total_violations} total parking violations. "
        f"Top 5 clusters by violations: {top5_str}. "
        f"Average cascade pressure across all clusters: {avg_cascade:.3f}."
    )


def _load_snapshot_and_event_docs(
    snapshots_dir: Path = SNAPSHOTS_DIR,
    events_file: Path = EVENTS_FILE,
) -> tuple[list[dict], list[str]]:
    """Load cluster snapshot rows + spatial events and convert to (doc, text) pairs."""
    all_docs: list[dict] = []
    all_texts: list[str] = []

    # ── Cluster snapshots (one doc per cluster per time bucket) ──────────────
    snap_frames: list[pd.DataFrame] = []
    for csv_path in sorted(Path(snapshots_dir).glob("*.csv")):
        df = pd.read_csv(csv_path)
        snap_frames.append(df)

    # Per-cluster snapshot docs + per-bucket summary docs
    if snap_frames:
        for df in snap_frames:
            weekday = int(df["bucket_weekday"].iloc[0])
            hour = int(df["bucket_hour"].iloc[0])

            # One doc per cluster
            for _, row in df.iterrows():
                text = generate_snapshot_text(row.to_dict())
                all_docs.append({
                    "doc_type": "snapshot",
                    "cluster_id": int(row["cluster_id"]),
                    "bucket_weekday": weekday,
                    "bucket_hour": hour,
                    "violation_count": int(row["violation_count"]),
                    "cascade_pressure": float(row["cascade_pressure"]),
                    "text": text,
                })
                all_texts.append(text)

            # One aggregate summary doc per time bucket
            summary_text = generate_summary_text(weekday, hour, df)
            all_docs.append({
                "doc_type": "summary",
                "bucket_weekday": weekday,
                "bucket_hour": hour,
                "total_violations": int(df["violation_count"].sum()),
                "text": summary_text,
            })
            all_texts.append(summary_text)

    # ── Spatial events ────────────────────────────────────────────────────────
    if Path(events_file).exists():
        ev_df = pd.read_csv(events_file)
        for _, row in ev_df.iterrows():
            text = generate_event_text(row.to_dict())
            all_docs.append({
                "doc_type": "event",
                "event_type": str(row["event_type"]),
                "bucket_weekday": int(row["bucket_weekday"]),
                "bucket_hour": int(row["bucket_hour"]),
                "centroid_shift_km": float(row["centroid_shift_km"]),
                "text": text,
            })
            all_texts.append(text)

    return all_docs, all_texts


def _load_docs_and_texts(
    paths_dir: Path,
    primary_only: bool,
    bucket_set: set | None,
    station_lookup: dict,
) -> tuple[list[dict], list[str]]:
    all_docs: list[dict] = []
    for p in sorted(Path(paths_dir).glob("*.json")):
        with open(p) as f:
            docs = json.load(f)
        if primary_only:
            docs = [d for d in docs if d.get("path_rank", 1) == 1]
        if bucket_set and docs:
            key = (docs[0]["bucket_weekday"], docs[0]["bucket_hour"])
            if key not in bucket_set:
                continue
        all_docs.extend(docs)
    texts = [generate_path_text(doc, station_lookup) for doc in all_docs]
    return all_docs, texts


def _get_pinecone_index(api_key: str | None = None):
    """Return a Pinecone Index object, creating the index if necessary."""
    from pinecone import Pinecone, ServerlessSpec
    key = api_key or os.environ.get("PINECONE_API_KEY", "")
    if not key:
        raise RuntimeError("PINECONE_API_KEY is not set.")
    pc = Pinecone(api_key=key)
    existing = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME not in existing:
        print(f"  Creating Pinecone index '{PINECONE_INDEX_NAME}' (dim=384, metric=dotproduct)...")
        pc.create_index(
            name=PINECONE_INDEX_NAME,
            dimension=384,
            metric="dotproduct",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(PINECONE_INDEX_NAME).status.ready:
            time.sleep(1)
    return pc.Index(PINECONE_INDEX_NAME)


def build_pinecone_index(
    paths_dir: Path = PATHS_DIR,           # kept for call-site compat, unused
    qdrant_dir: Path = QDRANT_DIR,         # kept for call-site compat, unused
    faiss_dir: Path = FAISS_DIR,           # kept for call-site compat, unused
    station_lookup: dict | None = None,    # kept for call-site compat, unused
    hf_token: str | None = None,
    primary_only: bool = True,             # kept for call-site compat, unused
    bucket_filter: list[tuple[int, int]] | None = None,  # unused
    pinecone_api_key: str | None = None,
    raw_csv: str = RAW_CSV,
    # legacy compat — ignored
    openai_api_key: str | None = None,
) -> None:
    TFIDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    token = hf_token or os.environ.get("HF_TOKEN", "")
    pc_key = pinecone_api_key or os.environ.get("PINECONE_API_KEY", "")

    # ── Generate chunks from original violation CSV ───────────────────────────
    all_docs, texts = generate_csv_chunks(raw_csv=raw_csv)
    if not all_docs:
        warnings.warn("No chunks generated from CSV — check RAW_CSV path.")
        return

    # ── Dense embeddings ───────────────────────────────────────────────────────
    print(f"  Loading {EMBED_MODEL}...")
    _get_embedder(token or None)
    print(f"  Embedding {len(texts):,} documents...")
    dense_vecs = _embed(texts, token or None)

    # ── TF-IDF sparse vectors ─────────────────────────────────────────────────
    print("  Building TF-IDF sparse vectors (vocab=30k, sublinear_tf=True)...")
    tfidf = TfidfVectorizer(max_features=30_000, sublinear_tf=True, dtype=np.float32)
    sparse_matrix = tfidf.fit_transform(texts)

    with open(TFIDF_PATH, "wb") as fh:
        pickle.dump(tfidf, fh)
    print(f"  Saved TF-IDF vocab to {TFIDF_PATH}")

    # ── Save local FAISS index (used by backend _fast_retrieve) ───────────────
    print("  Saving local FAISS index for backend retrieval...")
    import faiss as _faiss
    faiss_dir_path = Path(FAISS_DIR)
    faiss_dir_path.mkdir(parents=True, exist_ok=True)
    dim = dense_vecs.shape[1]
    faiss_idx = _faiss.IndexFlatIP(dim)   # inner-product on L2-normalised vecs = cosine
    faiss_idx.add(dense_vecs)
    _faiss.write_index(faiss_idx, str(faiss_dir_path / "index.faiss"))
    with open(faiss_dir_path / "docstore.pkl", "wb") as fh:
        pickle.dump({"docs": all_docs, "texts": texts}, fh)
    print(f"  Saved FAISS index ({faiss_idx.ntotal:,} vectors) to {faiss_dir_path}")

    # ── Optionally upload to Pinecone (skipped if no API key) ────────────────
    if pc_key:
        print(f"  Connecting to Pinecone index '{PINECONE_INDEX_NAME}'...")
        pc_index = _get_pinecone_index(pc_key)
        try:
            pc_index.delete(delete_all=True)
            print("  Cleared existing vectors.")
        except Exception:
            print("  Index is empty, skipping clear.")

        UPSERT_BATCH = 200
        print(f"  Indexing {len(all_docs):,} documents into Pinecone (batch={UPSERT_BATCH})...")
        for i in range(0, len(all_docs), UPSERT_BATCH):
            batch_end = min(i + UPSERT_BATCH, len(all_docs))
            vectors = []
            for j in range(i, batch_end):
                doc = all_docs[j]
                svec_row = sparse_matrix[j].tocsr()
                idx = svec_row.indices.tolist()
                vals = svec_row.data.tolist()

                metadata: dict = {"doc_type": doc.get("doc_type", "unknown"), "text": texts[j]}
                for key in ("bucket_weekday", "bucket_hour", "cluster_id", "violation_count", "total_violations"):
                    if key in doc:
                        metadata[key] = int(doc[key])
                for key in ("top_station", "junction_name", "police_station"):
                    if key in doc:
                        metadata[key] = str(doc[key])

                vec: dict = {
                    "id": str(j),
                    "values": dense_vecs[j].tolist(),
                    "metadata": metadata,
                }
                if idx:
                    vec["sparse_values"] = {"indices": idx, "values": vals}
                vectors.append(vec)

            pc_index.upsert(vectors=vectors)
            if (i // UPSERT_BATCH) % 5 == 0:
                print(f"  Indexed {batch_end:,}/{len(all_docs):,}")

        print(f"  Pinecone index built: {len(all_docs):,} documents, dim={dense_vecs.shape[1]}, vocab=30k")
    else:
        print("  No PINECONE_API_KEY — skipping Pinecone upload (local FAISS index is ready).")

    print(f"  Index build complete: {len(all_docs):,} CSV-based chunks.")


def query_rag(
    query_text: str,
    k: int = 5,
    qdrant_dir: Path = QDRANT_DIR,    # legacy param, ignored
    hf_token: str | None = None,
    weekday_filter: int | None = None,
    hour_filter: int | None = None,
    pinecone_api_key: str | None = None,
    # legacy compat
    faiss_dir: Path | None = None,
    openai_api_key: str | None = None,
) -> list[dict]:
    """Hybrid retrieval: dense + TF-IDF sparse → Pinecone dotproduct + optional weekday/hour filter."""
    token = hf_token or os.environ.get("HF_TOKEN", "")
    pc_key = pinecone_api_key or os.environ.get("PINECONE_API_KEY", "")

    tfidf_path = TFIDF_PATH if TFIDF_PATH.exists() else Path(qdrant_dir) / "tfidf.pkl"
    with open(tfidf_path, "rb") as fh:
        tfidf: TfidfVectorizer = pickle.load(fh)

    # Dense query vector
    q_dense = _embed([query_text], token or None)[0].tolist()

    # Sparse query vector
    q_smat = tfidf.transform([query_text]).tocsr()
    q_idx = q_smat.indices.tolist()
    q_val = q_smat.data.tolist()
    sparse_vector = {"indices": q_idx, "values": q_val} if q_idx else None

    # Metadata filter (Pinecone uses MongoDB-style operators)
    pc_filter: dict = {}
    if weekday_filter is not None:
        pc_filter["bucket_weekday"] = {"$eq": int(weekday_filter)}
    if hour_filter is not None:
        pc_filter["bucket_hour"] = {"$eq": int(hour_filter)}

    pc_index = _get_pinecone_index(pc_key)
    kwargs: dict = {
        "vector": q_dense,
        "top_k": k,
        "include_metadata": True,
    }
    if sparse_vector:
        kwargs["sparse_vector"] = sparse_vector
    if pc_filter:
        kwargs["filter"] = pc_filter

    results = pc_index.query(**kwargs)
    return [m.metadata for m in results.matches]


def query_enforcement(
    query_text: str,
    hf_token: str | None = None,
    k: int = 5,
    qdrant_dir: Path = QDRANT_DIR,    # legacy param, ignored
    weekday_filter: int | None = None,
    hour_filter: int | None = None,
    # legacy compat
    faiss_dir: Path | None = None,
    openai_api_key: str | None = None,
) -> str:
    """Retrieve relevant docs then generate an enforcement recommendation via Qwen3-4B."""
    token = hf_token or os.environ.get("HF_TOKEN", "")

    retrieved = query_rag(
        query_text, k=k, hf_token=token,
        weekday_filter=weekday_filter, hour_filter=hour_filter,
    )
    if not retrieved:
        return "No relevant data found for the given query and filters."

    context = "\n".join(f"- {doc['text']}" for doc in retrieved)

    system_prompt = (
        "You are an AI assistant embedded in Bengaluru's traffic enforcement intelligence system. "
        "The knowledge base contains: (1) congestion corridor propagation paths between clusters, "
        "(2) cluster-level snapshots with violation counts, cascade pressure, and growth rates per time bucket, "
        "(3) spatial merge/diverge events, and (4) aggregate bucket summaries. "
        "Answer the user's query directly using the retrieved context. "
        "For ranking or comparison questions, state the answer clearly with numbers. "
        "For enforcement deployment questions, recommend specific cluster IDs with rationale. "
        "Be concise. Do not use markdown formatting, asterisks, or bold text. Do not count or report word count."
    )
    user_prompt = (
        f"/no_think\n"
        f"Query: {query_text}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Step 1 — Step back: What broader traffic or enforcement pattern does this query relate to? "
        "(one sentence)\n"
        "Step 2 — Answer: Using the retrieved context above, directly answer the query with specific "
        "cluster IDs, violation counts, or corridor paths as relevant. Be concise."
    )

    inference_client = InferenceClient(token=token)
    completion = inference_client.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=600,
        temperature=0.4,
    )
    raw = completion.choices[0].message.content or ""
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[-1]
    raw = raw.replace("*", "")
    raw = re.sub(r'\s*\(\d+\s+words?\)', '', raw)
    return raw.strip()


_STEPBACK_SYSTEM = (
    "You are an expert in urban traffic engineering and congestion network dynamics. "
    "When given a specific query, derive the abstract, high-level principles from traffic "
    "engineering that underlie it. Do not reference specific cluster IDs or data values. "
    "Focus on general network concepts: cascade propagation, source-sink dynamics, "
    "temporal load patterns, enforcement prioritisation theory. Be brief — 2-3 sentences."
)

_ANSWER_SYSTEM = (
    "You are an AI assistant embedded in Bengaluru's traffic enforcement intelligence system. "
    "You are given first-principles context derived from step-back reasoning, plus retrieved "
    "data from the knowledge base. Use the principles to correctly interpret the data, then "
    "give a specific, grounded answer. "
    "Be concise. Do not use markdown formatting, asterisks, or bold text. Do not count or report word count."
)


def stream_enforcement_response(
    query_text: str,
    retrieved: list,
    hf_token: str | None = None,
):
    """Generator: two-stage step-back RAG — abstract principles then grounded streaming answer."""
    if not retrieved:
        yield "No relevant data found for the given query and filters."
        return

    token = hf_token or os.environ.get("HF_TOKEN", "")
    context = "\n".join(f"- {doc['text']}" for doc in retrieved)
    ic = InferenceClient(token=token, provider="featherless-ai")

    # Stage 1 — step-back: derive abstract principles (thinking mode enabled — no /no_think)
    stage1_resp = ic.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": _STEPBACK_SYSTEM},
            {"role": "user", "content": (
                f"Specific query: \"{query_text}\"\n\n"
                "What are the abstract traffic-engineering principles and network-dynamics concepts "
                "most relevant to answering this query? Do not mention specific clusters or times."
            )},
        ],
        max_tokens=300,
        temperature=0.3,
        stream=False,
    )
    principles = stage1_resp.choices[0].message.content or ""
    if "</think>" in principles:
        principles = principles.split("</think>", 1)[-1]
    principles = principles.replace("*", "").strip()

    # Stage 2 — grounded answer using principles + data (streaming)
    user_prompt = (
        f"/no_think\n"
        f"First-principles context (from step-back reasoning):\n{principles}\n\n"
        f"Retrieved data from the knowledge base:\n{context}\n\n"
        f"Using the principles above to correctly interpret the data, "
        f"answer this specific query: {query_text}\n"
        "Be specific — cite cluster IDs, violation counts, or corridor paths from the data."
    )

    stream = ic.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": _ANSWER_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=500,
        temperature=0.3,
        stream=True,
    )

    in_think = False
    think_buf = ""
    for chunk in stream:
        delta = chunk.choices[0].delta.content or ""
        if not delta:
            continue
        if "<think>" in delta:
            in_think = True
        if in_think:
            think_buf += delta
            if "</think>" in think_buf:
                delta = think_buf.split("</think>", 1)[1]
                think_buf = ""
                in_think = False
            else:
                continue
        delta = delta.replace("*", "")
        delta = re.sub(r'\s*\(\d+\s+words?\)', '', delta)
        if delta:
            yield delta


# ── Legacy aliases so any existing callers continue to work ───────────────────
def build_qdrant_index(*args, **kwargs) -> None:
    """Backward-compat shim — delegates to build_pinecone_index."""
    build_pinecone_index(*args, **kwargs)


def build_faiss_index(
    paths_dir: Path = PATHS_DIR,
    faiss_dir: Path = FAISS_DIR,
    **kwargs,
) -> None:
    """Backward-compat shim — delegates to build_pinecone_index."""
    build_pinecone_index(paths_dir=paths_dir, faiss_dir=faiss_dir, **kwargs)
