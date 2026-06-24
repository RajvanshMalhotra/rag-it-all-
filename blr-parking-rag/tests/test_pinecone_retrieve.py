import os
import pickle
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from sklearn.feature_extraction.text import TfidfVectorizer


def _make_tfidf(path):
    """Write a tiny real TF-IDF pkl so the loader doesn't fail."""
    tfidf = TfidfVectorizer(max_features=100)
    tfidf.fit(["cluster 0 parking violations monday", "cluster 1 junction tuesday"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(tfidf, f)
    return tfidf


def _make_match(text: str, score: float, doc_type: str, cluster_id: int | None = None):
    m = MagicMock()
    meta = {"text": text, "doc_type": doc_type}
    if cluster_id is not None:
        meta["cluster_id"] = cluster_id
    m.metadata = meta
    m.score = score
    return m


def test_pinecone_retrieve_returns_list(tmp_path, monkeypatch):
    tfidf_path = tmp_path / "outputs" / "pipeline" / "tfidf.pkl"
    _make_tfidf(tfidf_path)

    monkeypatch.setenv("PINECONE_API_KEY", "fake-key")
    monkeypatch.setenv("PINECONE_INDEX", "test-index")

    mock_index = MagicMock()
    main_matches = [
        _make_match("Cluster 0 has 500 violations.", 0.9, "cluster_profile", cluster_id=0),
        _make_match("On Monday at 09:00, cluster 0 had 50 violations.", 0.8, "timebucket"),
    ]
    summary_match = _make_match("On Monday at 09:00, 200 total citywide.", 0.7, "summary")
    profile_match = _make_match("Cluster 1 has 300 violations.", 0.6, "cluster_profile", cluster_id=1)

    mock_index.query.side_effect = [
        MagicMock(matches=main_matches),       # main query
        MagicMock(matches=[summary_match]),    # guaranteed summary
        MagicMock(matches=[profile_match]),    # guaranteed profile
    ]

    import backend.routers.rag as rag_module
    monkeypatch.setattr(rag_module, "_pinecone_index", mock_index)
    monkeypatch.setattr(rag_module, "_tfidf", None)
    monkeypatch.setattr(rag_module, "TFIDF_PATH", tfidf_path)

    with patch("pipeline.stage6_rag._embed", return_value=np.ones((1, 384), dtype="float32")):
        results = rag_module._pinecone_retrieve("which cluster has most violations", 5, None, 0, 9)

    assert isinstance(results, list)
    assert len(results) >= 1
    # Guaranteed docs come first
    assert results[0]["doc_type"] == "summary"


def test_pinecone_retrieve_no_api_key_raises(monkeypatch):
    monkeypatch.delenv("PINECONE_API_KEY", raising=False)
    import backend.routers.rag as rag_module
    monkeypatch.setattr(rag_module, "_pinecone_index", None)
    with pytest.raises(RuntimeError, match="PINECONE_API_KEY"):
        rag_module._get_pinecone()


def test_get_waypoint_thresholds_no_csv(tmp_path, monkeypatch):
    import backend.routers.rag as rag_module
    monkeypatch.setattr(rag_module, "_waypoint_thresholds_cache", None)
    # Point to a path that doesn't exist — configure the full chained mock so
    # Path(__file__).parent.parent.parent / "outputs" / "cluster_stats.csv"
    # returns an object whose .exists() is False.
    with patch("backend.routers.rag.Path") as MockPath:
        nonexistent = MagicMock()
        nonexistent.exists.return_value = False
        # Any Path(x).parent... / ... chain should land on nonexistent
        MockPath.return_value.parent.parent.parent.__truediv__.return_value.__truediv__.return_value = nonexistent
        # Reset cache
        rag_module._waypoint_thresholds_cache = None
        result = rag_module._get_waypoint_thresholds()
    assert result == (0, 0)
