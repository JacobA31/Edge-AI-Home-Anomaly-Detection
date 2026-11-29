import json
from pathlib import Path

import pytest

from db.migrate import MIGRATIONS_DIR
from validation import EventValidationError, validate_event

SAMPLE = Path(__file__).resolve().parents[2] / "shared" / "sample-event.json"


def sample() -> dict:
    return json.loads(SAMPLE.read_text())


def test_sample_event_is_valid():
    validate_event(sample())


def test_rejects_unknown_event_type():
    event = sample() | {"event_type": "party"}
    with pytest.raises(EventValidationError, match="event_type"):
        validate_event(event)


def test_rejects_extra_fields_such_as_audio():
    event = sample() | {"audio": "UklGRiQAAABXQVZF..."}
    with pytest.raises(EventValidationError):
        validate_event(event)


@pytest.mark.parametrize("details",[{"audio": "secret"},{"transcript": "private words"},
                                    {"value": [1,2,3]},{"kind": {"audio": "secret"}},
                                    {"label": "a" * 1000},{"value": float("nan")},
                                    {"value": float("inf")}])
def test_rejects_prohibited_and_unbounded_metadata(details):
    with pytest.raises(EventValidationError) as exc:
        validate_event(sample() | {"details": details})
    assert "private words" not in str(exc.value)


def test_existing_edge_summaries_remain_valid():
    validate_event(sample() | {"details": {"kind": "repeated_impacts","role": "alert","value": 4,
        "threshold": 3,"unit": "impacts","started_at": "2026-11-28T12:00:00Z",
        "window_s": 60,"period": "morning"}})
    validate_event(sample() | {"event_type": "heartbeat","details": {
        "audio_active": True,"frames_processed": 15,"dropped_samples": 0,"input_overflows": 0}})


def test_migrations_are_numbered():
    names = [p.stem for p in sorted(MIGRATIONS_DIR.glob("*.sql"))]
    assert names, "expected at least one migration"
    assert all(n[:3].isdigit() and n[3] == "_" for n in names), names
