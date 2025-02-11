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


