# backend/github_memory.py
import base64
import datetime
import hashlib
import json
import logging
import os
import threading
import time
from typing import Callable

import requests

_log = logging.getLogger(__name__)

REPO        = os.environ.get("GITHUB_REPO", "RajvanshMalhotra/unicorn")
MEMORY_PATH = "outputs/rag_memory.json"
API_BASE    = "https://api.github.com"
CACHE_TTL   = 30.0  # seconds

_memory_lock = threading.Lock()
_cache: dict = {}
_cache_time: float = 0


def _empty_memory() -> dict:
    return {"chunk_scores": {}, "gold_examples": [], "lessons": [], "feedback_log": []}


def _headers() -> dict:
    token = os.environ.get("GITHUB_TOKEN", "")
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _chunk_key(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:12]


def _jaccard(a: str, b: str) -> float:
    wa = set(a.lower().split())
    wb = set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _load_fresh() -> tuple[dict, str | None]:
    """Fetch memory from GitHub. Returns (mem, sha)."""
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        return _empty_memory(), None
    try:
        resp = requests.get(
            f"{API_BASE}/repos/{REPO}/contents/{MEMORY_PATH}",
            headers=_headers(), timeout=10,
        )
        if resp.status_code == 404:
            return _empty_memory(), None
        resp.raise_for_status()
        data = resp.json()
        mem = json.loads(base64.b64decode(data["content"]).decode("utf-8"))
        return mem, data["sha"]
    except Exception as exc:
        _log.warning("load failed", extra={"error": str(exc)})
        return _empty_memory(), None


def _save_raw(mem: dict, sha: str | None) -> bool:
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        _log.warning("GITHUB_TOKEN not set — skipping save")
        return False
    try:
        content = base64.b64encode(json.dumps(mem, indent=2).encode()).decode()
        body: dict = {"message": "rlhf: update rag_memory", "content": content}
        if sha:
            body["sha"] = sha
        resp = requests.put(
            f"{API_BASE}/repos/{REPO}/contents/{MEMORY_PATH}",
            headers=_headers(), json=body, timeout=15,
        )
        resp.raise_for_status()
        return True
    except Exception as exc:
        _log.warning("save failed", extra={"error": str(exc)})
        return False


def load_memory() -> dict:
    """Return memory, served from 30s in-process cache."""
    global _cache, _cache_time
    with _memory_lock:
        if time.time() - _cache_time < CACHE_TTL and _cache:
            return _cache
        mem, _ = _load_fresh()
        _cache = mem
        _cache_time = time.time()
        return mem


def get_chunk_quality(text: str) -> float:
    """Laplace-smoothed accept rate for this chunk."""
    scores = load_memory().get("chunk_scores", {}).get(_chunk_key(text), {})
    a = scores.get("accepts", 0)
    r = scores.get("rejects", 0)
    return (a + 1) / (a + r + 2)


def get_relevant_gold(query: str) -> dict | None:
    """Return the most similar accepted gold example (Jaccard > 0.65), or None."""
    best_score = 0.65
    best = None
    for ex in load_memory().get("gold_examples", []):
        score = _jaccard(query, ex.get("query", ""))
        if score > best_score:
            best_score = score
            best = ex
    return best


def get_lessons() -> list[str]:
    """Return up to 5 most recent distilled lessons."""
    return load_memory().get("lessons", [])[-5:]


def distill_lesson_async(recent_rejects: list[dict], hf_token: str) -> None:
    """Daemon thread: summarise rejections into one rule and save."""
    try:
        from huggingface_hub import InferenceClient
        ic = InferenceClient(token=hf_token, provider="featherless-ai")
        summaries = "\n".join(
            f"Query: {r['query']}\nReason: {r.get('reason', '')}\nDetail: {r.get('detail', '')}"
            for r in recent_rejects
        )
        resp = ic.chat.completions.create(
            model="Qwen/Qwen3-4B",
            messages=[
                {"role": "system", "content": "Extract one concise rule (under 20 words) to prevent future AI response failures."},
                {"role": "user", "content": f"/no_think\nRejected:\n{summaries}\n\nOne rule:"},
            ],
            max_tokens=40, temperature=0.1,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if "</think>" in raw:
            raw = raw.split("</think>", 1)[-1].strip()
        lesson = raw.lstrip("- ").strip()
        if not lesson or len(lesson) > 120:
            return

        def _add_lesson(mem: dict) -> None:
            mem.setdefault("lessons", []).append(lesson)
            mem["lessons"] = mem["lessons"][-20:]

        _write_memory(_add_lesson)
        _log.info("new lesson distilled", extra={"lesson": lesson})
    except Exception as exc:
        _log.warning("distill_lesson_async error", extra={"error": str(exc)})


def _write_memory(modifier: Callable[[dict], None]) -> None:
    """Thread-safe read-modify-write: fetch fresh, apply modifier, save."""
    global _cache, _cache_time
    with _memory_lock:
        mem, sha = _load_fresh()
        modifier(mem)
        if _save_raw(mem, sha):
            _cache = mem
            _cache_time = time.time()


def record_feedback(
    query: str, response: str, verdict: str,
    reason: str | None, detail: str | None,
    chunks: list[dict],
) -> None:
    """Log feedback, update chunk scores, store gold or trigger lesson distillation."""
    def _modify(mem: dict) -> None:
        # Append to log
        mem.setdefault("feedback_log", []).append({
            "query": query, "verdict": verdict,
            "reason": reason, "detail": detail,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        })
        mem["feedback_log"] = mem["feedback_log"][-500:]

        # Update chunk scores
        for chunk in chunks:
            text = chunk.get("text", "")
            if not text:
                continue
            key = _chunk_key(text)
            mem.setdefault("chunk_scores", {}).setdefault(key, {"accepts": 0, "rejects": 0})
            if verdict == "accept":
                mem["chunk_scores"][key]["accepts"] += 1
            else:
                mem["chunk_scores"][key]["rejects"] += 1

        # Store gold example on accept (deduplicate by query hash)
        if verdict == "accept":
            q_hash = _chunk_key(query)
            existing = {ex["query_hash"] for ex in mem.get("gold_examples", [])}
            if q_hash not in existing:
                ctx = " ".join(c.get("text", "")[:80] for c in chunks[:3])
                mem.setdefault("gold_examples", []).append({
                    "query": query, "query_hash": q_hash,
                    "context_summary": ctx, "response": response[:500],
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                })
                mem["gold_examples"] = mem["gold_examples"][-50:]

    _write_memory(_modify)

    # Trigger lesson distillation every 3rd rejection (background, non-blocking)
    if verdict == "reject":
        rejects = [f for f in load_memory().get("feedback_log", []) if f["verdict"] == "reject"]
        if len(rejects) >= 3 and len(rejects) % 3 == 0:
            hf_token = os.environ.get("HF_TOKEN", "")
            if hf_token:
                threading.Thread(
                    target=distill_lesson_async,
                    args=(rejects[-3:], hf_token),
                    daemon=True,
                ).start()
