import os
import sys
from pathlib import Path

# Ensure blr-parking-rag/ root is on sys.path for pipeline.* imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Auto-load .env if present
_env_file = Path(__file__).parent.parent / ".env"
if _env_file.exists():
    for _line in _env_file.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

# Startup validation — fail fast before importing anything else
_missing = [v for v in ("PINECONE_API_KEY", "RAG_API_KEY") if not os.environ.get(v)]
if _missing:
    raise RuntimeError(
        f"Required environment variable(s) not set: {', '.join(_missing)}. "
        "Copy .env.example to .env and fill in the values."
    )

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from backend.middleware.logging import RequestIdMiddleware, setup_logging
from backend.middleware.rate_limit import limiter
from backend.routers import rag

setup_logging(os.environ.get("LOG_LEVEL", "INFO"))

app = FastAPI(
    title="BLR Parking RAG API",
    version="1.0.0",
    docs_url="/docs",
)

_extra_origin = os.environ.get("FRONTEND_URL", "")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:3000",
        *([_extra_origin] if _extra_origin else []),
    ],
    allow_methods=["*"],
    allow_headers=["*", "X-API-Key"],
)
app.add_middleware(RequestIdMiddleware)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Directly extend app routes so that r.path is accessible for all routes
# (FastAPI 0.137+ wraps include_router in _IncludedRouter which lacks .path)
for _route in rag.router.routes:
    app.router.routes.append(_route)


@app.get("/api/health")
def health():
    return {"status": "ok"}
