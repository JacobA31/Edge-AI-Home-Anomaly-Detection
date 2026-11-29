import pytest

from db.connection import get_connection
from db.migrate import apply_migrations


@pytest.mark.parametrize("database",["legacy"],indirect=True)
def test_upgrade_preserves_existing_devices_events_and_mute_history(database):
    with get_connection() as conn:
        conn.execute("INSERT INTO devices(device_id,room,monitoring_state) "
                     "VALUES ('old-pi','Test room','muted')")
        conn.execute("INSERT INTO events(event_id,device_id,event_type,room,detected_at,elapsed_seconds) "
                     "VALUES ('00000000-0000-4000-8000-000000000001','old-pi','device_muted',"
                     "'Test room',now(),0)")
    assert len(apply_migrations()) == 4
    assert apply_migrations() == []
    with get_connection() as conn:
        assert conn.execute("SELECT monitoring_state FROM devices").fetchone()[0] == "muted"
        assert conn.execute("SELECT count(*) FROM events").fetchone()[0] == 1
        assert conn.execute("SELECT state FROM monitoring_history").fetchone()[0] == "muted"
        assert conn.execute("SELECT status FROM device_status_history").fetchone()[0] == "unknown"
