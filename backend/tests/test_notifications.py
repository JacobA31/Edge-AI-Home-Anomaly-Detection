import pytest

from db.connection import get_connection
from db.events import save_event
from db.monitoring import get_history
from db.notifications import claim_next, process_claim, retry_notification
from notification_email import DeliveryError, SMTPSettings
from tests.test_monitoring import event


def test_preview_queue_dedup_and_history_visibility(household):
    msg = event("fall")
    save_event(msg,household["token"])
    save_event(msg,household["token"])
    assert process_claim(claim_next("preview"),"preview") == "previewed"
    assert process_claim(claim_next("preview"),"preview") == "previewed"
    assert claim_next("preview") is None
    owner = get_history("test-pi",household["owner"]["account_id"],"notifications",10,None)
    reader = get_history("test-pi",household["reader"]["account_id"],"notifications",10,None)
    assert len(owner["items"]) == 2
    assert len(reader["items"]) == 1
    assert len(reader["items"][0]["attempts"]) == 1


@pytest.mark.parametrize("retryable,uncertain,outcome",[(True,False,"pending"),(False,False,"failed"),
                                                       (False,True,"uncertain")])
def test_smtp_failures_and_manual_retry(household,monkeypatch,retryable,uncertain,outcome):
    monkeypatch.setenv("EMAIL_MODE","smtp")
    monkeypatch.setenv("DASHBOARD_URL","http://localhost:5173")
    save_event(event("fall"),household["token"])
    settings = SMTPSettings("example.invalid",587,"starttls","unused","unused","sender@example.invalid")

    def fail(*args):
        raise DeliveryError("submission failed",retryable=retryable,uncertain=uncertain)

    monkeypatch.setattr("db.notifications.submit_smtp",fail)
    claim = claim_next("smtp")
    assert process_claim(claim,"smtp",settings) == outcome
    if uncertain:
        with pytest.raises(ValueError):
            retry_notification(str(claim[0]),False)
    if outcome != "pending":
        assert retry_notification(str(claim[0]),True)
    with get_connection() as conn:
        conn.execute("UPDATE email_notifications SET next_attempt_at = now() - interval '1 second'")
    monkeypatch.setattr("db.notifications.submit_smtp",lambda *args: None)
    # each caregiver has a separate job, drain both
    while (claim := claim_next("smtp")) is not None:
        process_claim(claim,"smtp",settings)
    rows = get_history("test-pi",household["owner"]["account_id"],"notifications",10,None)["items"]
    assert all(row["status"] == "sent" for row in rows)
    assert any(len(row["attempts"]) == 2 for row in rows)


def test_revoked_access_cancels_pending_notification(household):
    save_event(event("fall"),household["token"])
    with get_connection() as conn:
        conn.execute("DELETE FROM device_memberships WHERE role = 'caregiver'")
    outcomes = [process_claim(claim_next("preview"),"preview") for _ in range(2)]
    assert sorted(outcomes) == ["cancelled","previewed"]


def test_worker_crash_requires_review_before_smtp_retry(household,monkeypatch):
    monkeypatch.setenv("EMAIL_MODE","smtp")
    save_event(event("fall"),household["token"])
    claim = claim_next("smtp")
    with get_connection() as conn:
        conn.execute("UPDATE email_notifications SET claimed_at = now() - interval '3 minutes' "
                     "WHERE notification_id = %s",(claim[0],))
    claim_next("smtp")
    with get_connection() as conn:
        assert conn.execute("SELECT status FROM email_notifications WHERE notification_id = %s",
                            (claim[0],)).fetchone()[0] == "uncertain"


def test_automatic_retries_stop_at_limit(household,monkeypatch):
    monkeypatch.setenv("EMAIL_MODE","smtp")
    save_event(event("fall"),household["token"])
    with get_connection() as conn:
        conn.execute("UPDATE email_notifications SET attempt_count = 5")
    settings = SMTPSettings("example.invalid",587,"starttls","unused","unused","sender@example.invalid")
    def fail(*args):
        raise DeliveryError("temporary failure",retryable=True)
    monkeypatch.setattr("db.notifications.submit_smtp",fail)
    claim = claim_next("smtp")
    assert process_claim(claim,"smtp",settings) == "failed"
