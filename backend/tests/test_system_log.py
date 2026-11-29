import logging

from db.connection import get_connection
from system_log import app_log, record_log


def test_fixed_logs_are_deduplicated(household):
    with get_connection() as conn:
        record_log(conn,"test-pi","device_online","same-transition")
        record_log(conn,"test-pi","device_online","same-transition")
        rows = conn.execute("SELECT message FROM system_logs WHERE record_key = 'same-transition'").fetchall()
    assert rows == [("device communication received",)]


def test_application_insights_dimensions(caplog):
    with caplog.at_level(logging.INFO):
        app_log("connectivity_transitions",count=2)
    record = caplog.records[-1]
    assert record.message == "connectivity_transitions"
    assert record.custom_dimensions == {"code": "connectivity_transitions","count": 2}
