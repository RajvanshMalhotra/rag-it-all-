# rag-it-all

A portfolio of production-grade RAG (Retrieval-Augmented Generation) projects.

Each project is a self-contained microservice with its own `requirements.txt`, `Dockerfile`, and `docker-compose.yml`.

---

## Projects

### [blr-parking-rag](./blr-parking-rag/)

**Bengaluru Parking Enforcement Intelligence**

Hybrid RAG system for answering questions about illegal parking hotspots and congestion patterns across Bengaluru. Uses a Pinecone index of ~50k violation-derived chunks (cluster profiles, junctions, police stations, time-bucket summaries) with dense + sparse retrieval, step-back reasoning, LLM jury fact-checking, and OSRM patrol route generation.

**Stack:** FastAPI · Pinecone (serverless) · BAAI/bge-small-en-v1.5 · Qwen3-8B (featherless-ai) · slowapi · Docker

**Quick start:**
```bash
cd blr-parking-rag
cp .env.example .env   # fill in PINECONE_API_KEY, RAG_API_KEY, HF_TOKEN
docker-compose up
# API docs: http://localhost:8000/docs
```

**Key endpoints:**
- `POST /api/rag/stream` — SSE stream: retrieval + step-back + LLM tokens + jury verdict
- `POST /api/rag/query` — non-streaming fallback
- `POST /api/rag/feedback` — RLHF accept/reject signal
- `GET  /api/rag/models` — available generation models
