from uuid import uuid4

import pytest

from timing_evidence import evaluate
from verify_timing import timed_status


def evidence():
    return {"kind": "e3-timing-evidence","schema_version": 1,"environment": "local","samples": [
        {"event_id": str(uuid4()),"created_at": "2026-11-28T12:00:00Z",
         "dashboard_observed_at": "2026-11-28T12:00:05Z","foreground": True,"clock_consistent": True,
         "email_submitted_at": "2026-11-28T12:00:20Z","email_mode": "smtp","email_status": "sent",
         "connectivity_restored_at": "2026-11-28T12:00:01Z","cloud_received_at": "2026-11-28T12:00:03Z"}]}


def test_three_timing_targets_use_separate_evidence():
    result = evaluate(evidence())
    for name in ("dashboard_render","email_service_submission","queue_recovery"):
        assert result[name]["status"] == "PASS"
    run = evidence()
    run["samples"][0]["email_mode"] = "preview"
    assert evaluate(run)["email_service_submission"]["status"] == "NOT_MEASURED"
    run["samples"][0]["cloud_received_at"] = "2026-11-28T12:02:00Z"
    assert evaluate(run)["queue_recovery"]["status"] == "FAIL"


def test_timing_rejects_negative_missing_and_nonfinite_measurements():
    assert timed_status([1,None],10)["status"] == "FAIL"
    assert timed_status([-1],10)["status"] == "FAIL"
    assert timed_status([float("nan")],10)["status"] == "FAIL"
    run = evidence()
    run["samples"].append(run["samples"][0])
    with pytest.raises(ValueError):
        evaluate(run)
