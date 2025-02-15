from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from docv_behavior.main import app

FIXTURES = Path(__file__).parent / "fixtures"


def test_health() -> None:
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_score_stub_human_fixture() -> None:
    c = TestClient(app)
    payload = json.loads((FIXTURES / "human_session.json").read_text(encoding="utf-8"))
    r = c.post("/score", json=payload, headers={"X-Correlation-ID": "cid-123"})
    assert r.status_code == 200
    body = r.json()
    assert body["score"] == 0.5
    assert body["model_version"].startswith("stub/")


def test_score_validation_422() -> None:
    c = TestClient(app)
    r = c.post("/score", json={"session_id": "x"})
    assert r.status_code == 422
    detail = r.json().get("detail")
    assert isinstance(detail, list)
    assert len(detail) >= 1


