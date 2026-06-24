import json
import logging
import os
import pickle
import re
import time
import threading
import urllib.request
import urllib.error
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from backend.middleware.auth import verify_api_key
from backend.middleware.rate_limit import limiter
from pydantic import BaseModel, Field
from typing import Literal
from pipeline.stage6_rag import TFIDF_PATH, QDRANT_DIR, FAISS_DIR, GEN_MODEL, AVAILABLE_MODELS
import backend.github_memory as _mem

_log = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/rag",
    tags=["rag"],
    dependencies=[Depends(verify_api_key)],
)

# ── Query-response cache ────────────────────────────────────────────────────────
_query_cache: dict[str, dict] = {}
_cache_lock   = threading.Lock()
_CACHE_TTL    = 3600   # 1 hour
_CACHE_MAX    = 100


def _ck(query: str, weekday: int | None, hour: int | None,
        k: int, has_token: bool) -> str:
    return f"{query.lower().strip()}|{weekday}|{hour}|{k}|{has_token}"


def _cache_get(key: str) -> dict | None:
    with _cache_lock:
        entry = _query_cache.get(key)
        if entry and time.time() - entry["ts"] < _CACHE_TTL:
            return entry
        if entry:
            del _query_cache[key]
    return None


def _cache_set(key: str, value: dict) -> None:
    with _cache_lock:
        if len(_query_cache) >= _CACHE_MAX:
            oldest = min(_query_cache, key=lambda k: _query_cache[k]["ts"])
            del _query_cache[oldest]
        _query_cache[key] = {**value, "ts": time.time()}


# ── Module-level FAISS/TF-IDF/Pinecone cache — loaded once per process ─────────
_faiss_index = None
_faiss_docs: list[dict] = []
_faiss_texts: list[str] = []
_tfidf         = None
_pinecone_index = None

# Lookup tables built once from the docstore for guaranteed relevant doc injection
_summary_lookup: dict[tuple, dict] = {}     # (weekday, hour) → summary doc
_profile_by_violations: list[dict] = []     # cluster_profile docs, sorted desc by total_violations
_min_waypoint_violations: int = 0           # 50th-pct of total_violations — set at load time
_min_pad_violations: int = 0               # 75th-pct of total_violations — set at load time

# ── LLM Jury — diverse models cross-check the generated answer ─────────────────
JURY_MODELS = [
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-1.7B",
    "microsoft/Phi-3.5-mini-instruct",
]

JURY_SYSTEM = (
    "You are a fact-checking juror for a traffic enforcement AI system. "
    "You receive: (1) the original query, (2) retrieved ground-truth context, (3) an AI-generated answer. "
    "Check ONLY factual consistency: Are cluster IDs cited in the answer present in the context? "
    "Are numeric values (violation counts, cascade pressure) consistent with the context? "
    "Does the answer make causal claims absent from the context? "
    "Respond with EXACTLY one line in this format — no preamble, no extra text:\n"
    "PASS: <one brief reason>\n"
    "WARN: <one brief reason>\n"
    "CRITICAL: <one brief reason>"
)


# ── OSRM patrol-route helpers ──────────────────────────────────────────────────

_ROUTING_KEYWORDS = frozenset([
    "route", "patrol", "navigate", "path", "deploy along", "directions",
    "drive through", "travel", "how to reach", "shortest", "best way",
    "cover the area", "sweep", "movement", "which way",
])

_cluster_centroids: dict[int, tuple[float, float]] = {}   # cluster_id → (lat, lon)
_centroids_loaded = False


def _load_centroids() -> dict[int, tuple[float, float]]:
    global _cluster_centroids, _centroids_loaded
    if _centroids_loaded:
        return _cluster_centroids
    import pandas as pd
    # Prefer cluster_stats.csv; fall back to cluster_timebuckets.csv (always committed)
    candidates = [
        ("outputs/cluster_stats.csv",       "cluster", "lat",         "lon"),
        ("outputs/cluster_timebuckets.csv", "cluster_id", "centroid_lat", "centroid_lon"),
    ]
    for fpath, id_col, lat_col, lon_col in candidates:
        p = Path(fpath)
        if not p.exists():
            continue
        try:
            df = pd.read_csv(p, usecols=[id_col, lat_col, lon_col]).drop_duplicates(id_col)
            _cluster_centroids = {
                int(r[id_col]): (float(r[lat_col]), float(r[lon_col]))
                for _, r in df.iterrows()
                if pd.notna(r[lat_col]) and pd.notna(r[lon_col])
            }
            if _cluster_centroids:
                break
        except Exception:
            continue
    _centroids_loaded = True
    return _cluster_centroids


_NAVIGATION_PATTERNS = [
    r'\bfrom\b.+\bto\b',        # "from X to Y", "route from X to Y"
    r'\bbetween\b.+\band\b',    # "between X and Y"
    r'\bget (?:from|to)\b',     # "how to get from", "get to"
    r'\bdirections? (?:from|to)\b',
]

import re as _re
_NAV_RE = _re.compile('|'.join(_NAVIGATION_PATTERNS), _re.IGNORECASE)


def _is_navigation_query(query: str) -> bool:
    """Point-to-point navigation query — suppress patrol map, let LLM answer instead."""
    return bool(_NAV_RE.search(query))


def _has_routing_intent(query: str) -> bool:
    lower = query.lower()
    return any(kw in lower for kw in _ROUTING_KEYWORDS) and not _is_navigation_query(query)


def _extract_waypoints(docs: list[dict],
                        weekday: int | None = None,
                        hour: int | None = None) -> list[dict]:
    """Pull up to 5 unique cluster centroids from retrieved docs, padded by top clusters.

    When weekday+hour are provided, padding uses that time slot's top clusters so
    the route reflects the actual hotspots for that time, not all-time totals.
    Thresholds are derived from the violation distribution at index load time.
    """
    from backend.loader import get_cluster_snapshot
    centroids = _load_centroids()
    seen: set[int] = set()
    waypoints: list[dict] = []

    def _add(cid: int, label: str, vcount: int) -> bool:
        if cid in seen or cid not in centroids:
            return False
        seen.add(cid)
        lat, lon = centroids[cid]
        waypoints.append({"cluster_id": cid, "lat": lat, "lon": lon,
                           "label": label, "violation_count": vcount})
        return True

    for doc in docs:
        cid = doc.get("cluster_id")
        if cid is None:
            continue
        vcount = int(doc.get("violation_count") or doc.get("total_violations") or 0)
        if vcount < _min_waypoint_violations:
            continue
        _add(int(cid), doc.get("top_station", f"Cluster {cid}"), vcount)
        if len(waypoints) >= 5:
            return waypoints

    # Pad using time-specific clusters when context is available, else all-time.
    if weekday is not None and hour is not None:
        time_rows = sorted(
            get_cluster_snapshot(weekday, hour),
            key=lambda r: r.get("violation_count", 0),
            reverse=True,
        )
        for row in time_rows:
            cid = row.get("cluster_id")
            if cid is None:
                continue
            vcount = int(row.get("violation_count", 0))
            if vcount < _min_pad_violations:
                break
            _add(int(cid), row.get("top_station", f"Cluster {cid}"), vcount)
            if len(waypoints) >= 5:
                return waypoints

    # Fall back to all-time top clusters if time slot didn't fill 5 stops.
    for prof in _profile_by_violations:
        cid = prof.get("cluster_id")
        if cid is None:
            continue
        vcount = int(prof.get("total_violations", 0))
        if vcount < _min_pad_violations:
            break
        _add(int(cid), prof.get("top_station", f"Cluster {cid}"), vcount)
        if len(waypoints) >= 5:
            break

    return waypoints


def _call_osrm(waypoints: list[dict]) -> list[list[float]] | None:
    """Call OSRM public API; return polyline as [[lat, lon], …] or None on error."""
    if len(waypoints) < 2:
        return None
    coord_str = ";".join(f"{w['lon']},{w['lat']}" for w in waypoints)
    url = (
        f"https://router.project-osrm.org/route/v1/driving/{coord_str}"
        "?overview=full&geometries=geojson"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "BLR-ParkingIntel/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
        if data.get("code") == "Ok" and data.get("routes"):
            raw_coords = data["routes"][0]["geometry"]["coordinates"]
            return [[lat, lon] for lon, lat in raw_coords]   # GeoJSON is [lon,lat] → flip
    except Exception:
        pass
    return None


def _build_route(docs: list[dict],
                  weekday: int | None = None,
                  hour: int | None = None) -> dict | None:
    """Extract waypoints + call OSRM; return route payload or None."""
    waypoints = _extract_waypoints(docs, weekday=weekday, hour=hour)
    if len(waypoints) < 2:
        return None
    polyline = _call_osrm(waypoints)
    if not polyline:
        return None
    return {"waypoints": waypoints, "polyline": polyline}


def _get_faiss():
    global _faiss_index, _faiss_docs, _faiss_texts, _summary_lookup, \
           _profile_by_violations, _min_waypoint_violations, _min_pad_violations
    if _faiss_index is None:
        import faiss
        idx_path   = FAISS_DIR / "index.faiss"
        store_path = FAISS_DIR / "docstore.pkl"
        if not idx_path.exists():
            raise RuntimeError(f"FAISS index not found at {idx_path}")
        _faiss_index = faiss.read_index(str(idx_path))
        with open(store_path, "rb") as f:
            store = pickle.load(f)
        _faiss_docs  = store.get("docs",  [])
        _faiss_texts = store.get("texts", [])

        # Build lookup tables for guaranteed injection
        profiles = []
        for doc in _faiss_docs:
            dt = doc.get("doc_type")
            if dt == "summary":
                key = (doc.get("bucket_weekday"), doc.get("bucket_hour"))
                _summary_lookup[key] = doc
            elif dt == "cluster_profile":
                profiles.append(doc)
        _profile_by_violations = sorted(profiles, key=lambda d: d.get("total_violations", 0), reverse=True)

        # Derive waypoint thresholds from the actual violation distribution so
        # they stay meaningful if the dataset is replaced or extended.
        if _profile_by_violations:
            vcounts = np.array([d.get("total_violations", 0) for d in _profile_by_violations], dtype=float)
            _min_waypoint_violations = int(np.percentile(vcounts, 50))   # above median
            _min_pad_violations      = int(np.percentile(vcounts, 75))   # top quartile only

    return _faiss_index, _faiss_docs, _faiss_texts


def _get_tfidf():
    global _tfidf
    if _tfidf is None:
        path = TFIDF_PATH if TFIDF_PATH.exists() else QDRANT_DIR / "tfidf.pkl"
        with open(path, "rb") as f:
            _tfidf = pickle.load(f)
    return _tfidf


def _fast_retrieve(query_text: str, k: int, hf_token: str | None,
                   weekday: int | None, hour: int | None) -> list[dict]:
    """Hybrid retrieval using local FAISS (dense) + TF-IDF (sparse)."""
    from pipeline.stage6_rag import _embed

    tfidf             = _get_tfidf()
    fi, docs, texts   = _get_faiss()

    # Dense query vector (normalised — matches how index was built)
    q_vec = _embed([query_text], hf_token or None).astype("float32")  # (1, dim)

    # Pull k * 10 candidates before filtering to give time-filters room to match
    n_cand = min(k * 10, fi.ntotal)
    dense_scores, idxs = fi.search(q_vec, n_cand)
    dense_scores = dense_scores[0].tolist()
    idxs         = idxs[0].tolist()

    # doc_type score multipliers — summary and cluster_profile docs answer
    # ranking/hotspot queries most directly; timebucket docs answer time-specific
    # questions; junction/police_station docs answer location queries.
    TYPE_BOOST = {
        "summary":         2.0,
        "cluster_profile": 1.8,
        "junction":        1.5,
        "police_station":  1.3,
        "timebucket":      1.2,
        # legacy types — kept so old indexes still work
        "snapshot":        1.5,
        "corridor":        0.6,
        "event":           1.0,
    }

    def _score(doc: dict, d_score: float) -> float:
        quality = _mem.get_chunk_quality(doc.get("text", ""))
        boost   = TYPE_BOOST.get(doc.get("doc_type", "timebucket"), 1.0)
        return float(d_score) * quality * boost

    # Doc types that carry time-bucket metadata and should be filtered by it
    TIME_SCOPED_TYPES = {"timebucket", "summary", "snapshot", "corridor", "event"}

    # Build scored candidates
    results: list[dict] = []
    for idx, d_score in zip(idxs, dense_scores):
        if idx < 0 or idx >= len(docs):
            continue
        doc = dict(docs[idx])
        doc.setdefault("text", texts[idx] if idx < len(texts) else "")

        # cluster_profile, junction, police_station are all-time docs — never filtered
        if doc.get("doc_type") in TIME_SCOPED_TYPES:
            if weekday is not None and doc.get("bucket_weekday") != int(weekday):
                continue
            if hour is not None and doc.get("bucket_hour") != int(hour):
                continue

        doc["_score"] = _score(doc, d_score)
        results.append(doc)

    # Fallback: no time-filtered results — search without filter
    if not results:
        for idx, d_score in zip(idxs, dense_scores):
            if idx < 0 or idx >= len(docs):
                continue
            doc = dict(docs[idx])
            doc.setdefault("text", texts[idx] if idx < len(texts) else "")
            doc["_score"] = _score(doc, d_score)
            results.append(doc)

    results.sort(key=lambda d: d["_score"], reverse=True)
    seen_texts: set[str] = {d.get("text", "") for d in results}

    # ── Guaranteed injection: docs the embedding model can't reliably surface ──
    guaranteed: list[dict] = []

    # 1. Exact time-bucket summary (answers "max violations at X time" directly)
    if weekday is not None and hour is not None:
        summary = _summary_lookup.get((int(weekday), int(hour)))
        if summary and summary.get("text", "") not in seen_texts:
            entry = dict(summary)
            entry["_score"] = 999.0   # pin to top
            guaranteed.append(entry)
            seen_texts.add(summary.get("text", ""))

    # 2. Top-2 cluster profiles by all-time violations (answers "which cluster" questions)
    for prof in _profile_by_violations[:2]:
        t = prof.get("text", "")
        if t not in seen_texts:
            entry = dict(prof)
            entry["_score"] = 998.0
            guaranteed.append(entry)
            seen_texts.add(t)

    return guaranteed + results[:k]


STEPBACK_SYSTEM = (
    "You are a traffic engineering expert. "
    "Given a question about Bengaluru parking enforcement, identify the underlying network "
    "principles that would help answer it — things like cascade propagation, peak-load timing, "
    "source vs sink clusters, enforcement leverage points. "
    "No specific data, no cluster IDs. Just the principles. Keep it to 2-3 sentences."
)

ANSWER_SYSTEM = (
    "You are a Bengaluru traffic enforcement assistant. "
    "Answer the question using only what the data explicitly states. "
    "The data contains cluster profiles, junction summaries, police station summaries, "
    "and time-bucket violation counts — all derived from real Jan-May 2024 enforcement records. "
    "Cite specific cluster IDs, junction names, police stations, and violation counts from the data. "
    "Do not invent rankings or numbers not present in the data. "
    "CRITICAL — data types: "
    "timebucket violation_count is the count for that specific weekday+hour slot only, not the cluster total. "
    "cluster_profile total_violations is the all-time Jan-May 2024 total for that cluster. "
    "Never report a time-bucket hourly count as if it represents overall or daily activity. "
    "Plain text only. No bullet points, no asterisks, no word counts."
)


def _strip_think(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    return text.replace("*", "").strip()


def _run_single_juror(model: str, query: str, context: str, answer: str, token: str) -> dict:
    """Call one jury model and parse its PASS/WARN/CRITICAL verdict."""
    from huggingface_hub import InferenceClient
    ic = InferenceClient(token=token, provider="featherless-ai")
    user_msg = (
        f"/no_think\n"
        f"Query: {query}\n\n"
        f"Retrieved context:\n{context}\n\n"
        f"AI answer:\n{answer}\n\n"
        "Your verdict (one line: PASS/WARN/CRITICAL: reason):"
    )
    try:
        resp = ic.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JURY_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            max_tokens=80,
            temperature=0.1,
            stream=False,
        )
        raw = _strip_think(resp.choices[0].message.content or "").strip()
        for label in ("CRITICAL", "WARN", "PASS"):
            if label in raw.upper():
                reason = raw.split(":", 1)[-1].strip() if ":" in raw else raw
                return {"model": model.split("/")[-1], "verdict": label, "reason": reason}
        return {"model": model.split("/")[-1], "verdict": "PASS", "reason": raw[:120]}
    except Exception as exc:
        return {"model": model.split("/")[-1], "verdict": "PASS", "reason": f"juror error: {str(exc)[:80]}"}


def _run_jury(query: str, context: str, answer: str, token: str) -> dict:
    """Run JURY_MODELS in parallel; aggregate by majority vote."""
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(JURY_MODELS)) as ex:
        futures = {
            ex.submit(_run_single_juror, m, query, context, answer, token): m
            for m in JURY_MODELS
        }
        for fut in as_completed(futures, timeout=20):
            try:
                results.append(fut.result())
            except Exception:
                pass

    verdicts = [r["verdict"] for r in results]
    pass_count = verdicts.count("PASS")
    final = "PASS" if pass_count >= 2 else (
        "CRITICAL" if verdicts.count("CRITICAL") >= 2 else "WARN"
    )

    return {
        "verdict": final,
        "jurors": results,
        "tally": f"{verdicts.count('PASS')}P · {verdicts.count('WARN')}W · {verdicts.count('CRITICAL')}C",
    }


def _stage1_abstraction(query: str, ic, model: str) -> str:
    """Stage 1: derive first principles via step-back reasoning."""
    resp = ic.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": STEPBACK_SYSTEM},
            {"role": "user", "content": f"Question: {query}"},
        ],
        max_tokens=300,
        temperature=0.3,
        stream=False,
    )
    raw = resp.choices[0].message.content or ""
    return _strip_think(raw)


def _stream_events(query: str, k: int, token: str | None,
                   weekday: int | None, hour: int | None, model: str = GEN_MODEL):
    from huggingface_hub import InferenceClient
    from pipeline.stage6_rag import GEN_MODEL

    # Qwen3 supports /no_think and emits <think> tags; Mistral does not
    is_qwen = "qwen" in model.lower()

    # ── Cache check ────────────────────────────────────────────────────────────
    cache_key = _ck(query, weekday, hour, k, bool(token))
    cached = _cache_get(cache_key)
    if cached:
        yield f"data: {json.dumps({'type': 'cache_hit'})}\n\n"
        yield f"data: {json.dumps({'type': 'corridors', 'data': cached['corridors']})}\n\n"
        if cached.get("route"):
            yield f"data: {json.dumps({'type': 'route', 'data': cached['route']})}\n\n"
        if cached.get("stepback"):
            yield f"data: {json.dumps({'type': 'stepback', 'data': cached['stepback']})}\n\n"
        if cached.get("answer"):
            yield f"data: {json.dumps({'type': 'token', 'data': cached['answer']})}\n\n"
        if cached.get("jury"):
            yield f"data: {json.dumps({'type': 'jury_verdict', 'data': cached['jury']})}\n\n"
        yield "data: [DONE]\n\n"
        return

    # Init InferenceClient early (fast — just object creation)
    if token:
        try:
            ic = InferenceClient(token=token, provider="featherless-ai")
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'data': f'InferenceClient init failed: {exc}'})}\n\n"
            yield "data: [DONE]\n\n"
            return
    else:
        ic = None

    # ── Stage 1: Retrieve + Step-back in PARALLEL ──────────────────────────────
    wants_route = _has_routing_intent(query)
    docs: list[dict] = []
    principles: str = ""

    with ThreadPoolExecutor(max_workers=2) as ex:
        futures: dict = {ex.submit(_fast_retrieve, query, k, token, weekday, hour): "retrieve"}
        if ic:
            futures[ex.submit(_stage1_abstraction, query, ic, model)] = "stepback"

        try:
            for fut in as_completed(futures, timeout=35):
                name = futures[fut]
                try:
                    result = fut.result()
                    if name == "retrieve":
                        docs = result
                        yield f"data: {json.dumps({'type': 'corridors', 'data': docs})}\n\n"
                    elif name == "stepback":
                        principles = result
                        yield f"data: {json.dumps({'type': 'stepback', 'data': principles})}\n\n"
                except Exception as exc:
                    if name == "retrieve":
                        yield f"data: {json.dumps({'type': 'error', 'data': str(exc)})}\n\n"
                        yield "data: [DONE]\n\n"
                        ex.shutdown(wait=False, cancel_futures=True)
                        return
                    if name == "stepback":
                        principles = ""
        except TimeoutError:
            if not docs:
                yield f"data: {json.dumps({'type': 'error', 'data': 'Retrieval timed out after 35s'})}\n\n"
                yield "data: [DONE]\n\n"
                return
            principles = ""

    # ── OSRM patrol route (after retrieval, before LLM — ~300ms, fine) ────────
    route_result: dict | None = None
    if wants_route and docs:
        try:
            route_result = _build_route(docs, weekday=weekday, hour=hour)
            if route_result:
                yield f"data: {json.dumps({'type': 'route', 'data': route_result})}\n\n"
        except Exception:
            pass

    if not ic:
        if docs:
            _cache_set(cache_key, {"corridors": docs, "stepback": "", "answer": "", "jury": None, "route": route_result})
        yield "data: [DONE]\n\n"
        return

    # ── Stage 2: Build adapted system prompt (gold + lessons) ─────────────────
    gold    = _mem.get_relevant_gold(query)
    lessons = _mem.get_lessons()

    adapted_system = ANSWER_SYSTEM
    if lessons:
        lesson_text = "\n".join(f"- {l}" for l in lessons)
        adapted_system += f"\n\nLearned rules from past feedback:\n{lesson_text}"
    if gold:
        adapted_system += (
            f"\n\nA similar question was answered well before:\n"
            f"Q: {gold['query']}\nA: {gold['response'][:300]}"
        )

    def _clean_chunk(text: str) -> str:
        # Remove redundant "(near cluster X)" labels that confuse the model
        return re.sub(r'\(near cluster \d+\)', '', text).strip()

    context = "\n".join(f"- {_clean_chunk(doc['text'])}" for doc in docs) if docs \
              else "No relevant data found."

    # ── Stage 3: Stream grounded answer ───────────────────────────────────────
    no_think_prefix = "/no_think\n" if is_qwen else ""
    user_prompt = (
        f"{no_think_prefix}"
        f"Background:\n{principles}\n\n"
        f"Data:\n{context}\n\n"
        f"Question: {query}"
    )

    yield f"data: {json.dumps({'type': 'model', 'data': model})}\n\n"

    stream = ic.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": adapted_system},
            {"role": "user",   "content": user_prompt},
        ],
        max_tokens=500, temperature=0.3, stream=True,
    )

    in_think   = False
    think_buf  = ""
    full_answer = ""
    try:
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue
            if is_qwen:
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
                full_answer += delta
                yield f"data: {json.dumps({'type': 'token', 'data': delta})}\n\n"
    except Exception as stream_err:
        _log.warning("stream error", extra={"error": str(stream_err)})

    # ── Stage 4: LLM Jury ─────────────────────────────────────────────────────
    jury_result: dict = {"verdict": "PASS", "jurors": [], "tally": "skipped"}
    try:
        yield f"data: {json.dumps({'type': 'jury_running'})}\n\n"
        jury_result = _run_jury(query, context, full_answer, token)
        yield f"data: {json.dumps({'type': 'jury_verdict', 'data': jury_result})}\n\n"
    except Exception as jury_err:
        jury_result = {"verdict": "PASS", "jurors": [], "tally": f"error: {str(jury_err)[:80]}"}
        yield f"data: {json.dumps({'type': 'jury_verdict', 'data': jury_result})}\n\n"

    # ── Populate cache ─────────────────────────────────────────────────────────
    if full_answer:
        _cache_set(cache_key, {
            "corridors": docs,
            "stepback": principles,
            "answer": full_answer,
            "jury": jury_result,
            "route": route_result,
        })

    yield "data: [DONE]\n\n"


# ── Models ─────────────────────────────────────────────────────────────────────

class RAGRequest(BaseModel):
    query: str
    weekday:  int | None = None
    hour:     int | None = None
    k:        int        = 5
    hf_token: str | None = None
    generate: bool       = True
    model:    str        = GEN_MODEL


class FeedbackRequest(BaseModel):
    query:    str = Field(max_length=2000)
    response: str = Field(max_length=5000)
    verdict:  Literal["accept", "reject"]
    reason:   str | None = Field(default=None, max_length=200)
    detail:   str | None = Field(default=None, max_length=1000)
    chunks:   list[dict] = Field(default=[], max_length=20)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@router.get("/models")
def list_models():
    return {"models": AVAILABLE_MODELS, "default": GEN_MODEL}


@router.post("/stream")
@limiter.limit("10/minute")
def rag_stream(request: Request, req: RAGRequest):
    """SSE stream: sends retrieved docs immediately, then LLM tokens as they arrive."""
    token = req.hf_token or os.environ.get("HF_TOKEN") or None
    model = req.model if req.model in AVAILABLE_MODELS else GEN_MODEL
    return StreamingResponse(
        _stream_events(req.query, req.k, token, req.weekday, req.hour, model),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/query")
@limiter.limit("10/minute")
def rag_query(request: Request, req: RAGRequest):
    """Non-streaming fallback — returns full response at once."""
    token = req.hf_token or os.environ.get("HF_TOKEN") or None
    docs = _fast_retrieve(req.query, req.k, token, req.weekday, req.hour)

    recommendation = None
    if req.generate and token:
        from pipeline.stage6_rag import query_enforcement
        recommendation = query_enforcement(
            req.query, hf_token=token, k=req.k,
            weekday_filter=req.weekday, hour_filter=req.hour,
        )

    return {"corridors": docs, "recommendation": recommendation}


@router.get("/cache-stats")
def cache_stats():
    now = time.time()
    with _cache_lock:
        live = {k: v for k, v in _query_cache.items() if now - v["ts"] < _CACHE_TTL}
        entries = [
            {"query": k.split("|")[0], "age_s": round(now - v["ts"]), "has_answer": bool(v.get("answer"))}
            for k, v in live.items()
        ]
    return {"count": len(entries), "max": _CACHE_MAX, "ttl_s": _CACHE_TTL, "entries": entries}


@router.post("/feedback")
@limiter.limit("30/minute")
def rag_feedback(request: Request, req: FeedbackRequest):
    """Log accept/reject signal — updates GitHub-backed RLHF memory and busts cache."""
    try:
        _mem.record_feedback(
            req.query, req.response, req.verdict,
            req.reason, req.detail, req.chunks,
        )
    except Exception as exc:
        _log.warning("feedback error", extra={"error": str(exc)})
    # Evict any cached entry for this query so next run picks up updated memory
    with _cache_lock:
        to_del = [k for k in _query_cache if k.startswith(req.query.lower().strip() + "|")]
        for k in to_del:
            del _query_cache[k]
    return {"status": "ok"}


