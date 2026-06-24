import os
import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from backend.middleware.auth import verify_api_key


def _make_app(api_key: str = "secret-key") -> TestClient:
    app = FastAPI()

    @app.get("/protected", dependencies=[Depends(verify_api_key)])
    def protected():
        return {"ok": True}

    os.environ["RAG_API_KEY"] = api_key
    return TestClient(app, raise_server_exceptions=False)


def test_missing_header_returns_422():
    client = _make_app()
    resp = client.get("/protected")
    assert resp.status_code == 422


def test_wrong_key_returns_403():
    client = _make_app()
    resp = client.get("/protected", headers={"X-API-Key": "wrong"})
    assert resp.status_code == 403


def test_correct_key_passes():
    client = _make_app()
    resp = client.get("/protected", headers={"X-API-Key": "secret-key"})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}
