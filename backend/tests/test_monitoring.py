from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from db.connection import get_connection
from db.devices import DeviceError
from db.events import save_event
from db.monitoring import check_connectivity, get_history, summary, uptime


def event(kind="heartbeat",details=None):
    return {"event_id": str(uuid4()),"device_id": "test-pi","room": "Test room","event_type": kind,
            "detected_at": datetime.now(UTC).isoformat(),"elapsed_seconds": 0,"details": details or {}}


def test_uptime_has_unknown_time_and_clips_window():
    start = datetime(2026,1,1,tzinfo=UTC)
    rows = [{"status": "online","changed_at": start + timedelta(seconds=10)},
            {"status": "offline","changed_at": start + timedelta(seconds=30)},
            {"status": "online","changed_at": start + timedelta(seconds=40)}]
    result = uptime(rows,start,start + timedelta(seconds=50))
    assert result["online_seconds"] == 30
    assert result["offline_seconds"] == 10
    assert result["unknown_seconds"] == 10
    assert result["uptime_percent"] == 75
    assert result["interruptions"] == 1
    assert uptime([],start,start)["uptime_percent"] is None


def test_connectivity_timer_reconnect_and_dedup(household):
    token = household["token"]
    msg = event(details={"monitoring_state": "muted"})
    assert save_event(msg,token)
    with get_connection() as conn:
        seen = conn.execute("SELECT last_seen_at FROM devices WHERE device_id = 'test-pi'").fetchone()[0]
    assert not save_event(msg,token)
    with get_connection() as conn:
        saved = conn.execute("SELECT last_seen_at FROM devices WHERE device_id = 'test-pi'").fetchone()[0]
        assert saved == seen
        conn.execute("UPDATE devices SET last_seen_at = now() - interval '10 minutes',"
                     "connection_changed_at = now() - interval '11 minutes' WHERE device_id = 'test-pi'")
    assert check_connectivity() == 1
    assert check_connectivity() == 0
    save_event(event(),token)
    history = get_history("test-pi",household["reader"]["account_id"],"connectivity",20,None)["items"]
    assert [r["status"] for r in history] == ["online","offline","online"]
    assert history[1]["source"] == "heartbeat_timeout"
    logs = get_history("test-pi",household["owner"]["account_id"],"logs",100,None)["items"]
    assert sum(r["code"] == "device_offline" for r in logs) == 1
    assert summary("test-pi",household["reader"]["account_id"],7)["basis"] == "heartbeat_estimate"


def test_gap_detected_on_reconnect_without_timer(household):
    save_event(event(),household["token"])
    with get_connection() as conn:
        conn.execute("UPDATE devices SET last_seen_at = now() - interval '10 minutes',"
                     "connection_changed_at = now() - interval '11 minutes'")
    save_event(event(),household["token"])
    rows = get_history("test-pi",household["owner"]["account_id"],"connectivity",2,None)
    assert [r["status"] for r in rows["items"]] == ["online","offline"]
    assert rows["next_cursor"] is not None
    older = get_history("test-pi",household["owner"]["account_id"],"connectivity",2,
                        int(rows["next_cursor"]))
    assert len(older["items"]) == 1


def test_history_requires_membership_and_initial_consent(household):
    with pytest.raises(DeviceError,match="unavailable"):
        get_history("test-pi",household["outsider"]["account_id"],"logs",10,None)
    with get_connection() as conn:
        conn.execute("UPDATE devices SET consent_first_granted_at = NULL")
    with pytest.raises(DeviceError):
        summary("test-pi",household["owner"]["account_id"],7)
