from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from docv_behavior.schemas import DocVSessionPayload, InteractionEvent, InteractionTiming

FIXTURES = Path(__file__).parent / "fixtures"


def test_fixture_human_roundtrip() -> None:
    raw = json.loads((FIXTURES / "human_session.json").read_text(encoding="utf-8"))
    m = DocVSessionPayload.model_validate(raw)
    assert m.session_id == "fixture-human-001"
    assert m.labels is None


def test_fixture_bot_roundtrip() -> None:
    raw = json.loads((FIXTURES / "bot_session.json").read_text(encoding="utf-8"))
    m = DocVSessionPayload.model_validate(raw)
    assert m.motion.summary is not None
    assert m.motion.summary.path_straightness_ratio is not None
    assert m.motion.summary.path_straightness_ratio > 0.95


def test_events_must_be_non_decreasing() -> None:
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="non-decreasing"):
        InteractionTiming(
            session_start=t0,
            doc_capture_start=t0,
            submit_at=t0,
            time_on_page_sec=10.0,
            events=[
                InteractionEvent(event_type="a", ts=t0),
                InteractionEvent(event_type="b", ts=t0),
                InteractionEvent(event_type="c", ts=t0 - timedelta(seconds=1)),
            ],
        )
