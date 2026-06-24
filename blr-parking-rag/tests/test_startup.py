import os
import pytest


def test_missing_pinecone_key_raises(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    monkeypatch.setenv("RAG_API_KEY", "some-key")
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        import importlib
        import backend.main as m
        importlib.reload(m)


def test_missing_rag_api_key_raises(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "some-key")
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="RAG_API_KEY"):
        import importlib
        import backend.main as m
        importlib.reload(m)


def test_app_created_with_valid_env(monkeypatch):
    monkeypatch.setenv("PINECONE_API_KEY", "pk-test")
    monkeypatch.setenv("RAG_API_KEY", "secret")
    import importlib
    import backend.main as m
    importlib.reload(m)
    assert m.app is not None
    from fastapi.testclient import TestClient
    client = TestClient(m.app, raise_server_exceptions=False)
    # Route exists: returns 403 (wrong key), not 404
    resp = client.post("/api/rag/stream", json={"query": "test"}, headers={"X-API-Key": "wrong"})
    assert resp.status_code == 403
