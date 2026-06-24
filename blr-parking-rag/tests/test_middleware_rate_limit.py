import os
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from backend.middleware.rate_limit import limiter


def _make_app(limit: str = "2/minute") -> TestClient:
    app = FastAPI()
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.get("/limited")
    @limiter.limit(limit)
    def limited(request: Request):
        return {"ok": True}

    return TestClient(app, raise_server_exceptions=False)


def test_under_limit_passes():
    client = _make_app("3/minute")
    resp = client.get("/limited")
    assert resp.status_code == 200


def test_over_limit_returns_429():
    client = _make_app("1/minute")
    client.get("/limited")           # first request — should pass
    resp = client.get("/limited")    # second request — should be blocked
    assert resp.status_code == 429
