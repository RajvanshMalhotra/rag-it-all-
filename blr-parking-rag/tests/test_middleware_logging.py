import json
import logging
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend.middleware.logging import (
    RequestIdMiddleware,
    RequestIdFilter,
    JsonFormatter,
    request_id_var,
    setup_logging,
)


def test_request_id_set_in_context(caplog):
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)

    @app.get("/ping")
    def ping():
        return {"rid": request_id_var.get("")}

    client = TestClient(app)
    resp = client.get("/ping")
    assert resp.status_code == 200
    rid = resp.json()["rid"]
    assert len(rid) == 36          # UUID4 format
    assert resp.headers["x-request-id"] == rid


def test_request_id_in_log_record():
    filter_ = RequestIdFilter()
    record = logging.LogRecord(
        name="test", level=logging.INFO,
        pathname="", lineno=0, msg="hello", args=(), exc_info=None,
    )
    token = request_id_var.set("abc-123")
    try:
        filter_.filter(record)
        assert record.request_id == "abc-123"
    finally:
        request_id_var.reset(token)


def test_json_formatter_output():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="backend.test", level=logging.INFO,
        pathname="", lineno=0, msg="test message", args=(), exc_info=None,
    )
    record.request_id = "xyz-789"
    output = formatter.format(record)
    data = json.loads(output)
    assert data["level"] == "INFO"
    assert data["msg"] == "test message"
    assert data["request_id"] == "xyz-789"
    assert data["logger"] == "backend.test"
    assert "ts" in data


def test_setup_logging_configures_handler():
    setup_logging("DEBUG")
    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert any(isinstance(h, logging.StreamHandler) for h in root.handlers)
