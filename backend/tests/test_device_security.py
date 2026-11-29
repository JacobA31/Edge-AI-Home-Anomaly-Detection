import pytest

from db import consent, device_commands, devices
from db.connection import get_connection
from db.devices import DeviceError
from db.events import save_event
from tests.test_monitoring import event


def test_credentials_are_scoped_and_legacy_cannot_bypass(household):
    with pytest.raises(DeviceError) as exc:
        save_event(event(),"a" * 43)
    assert exc.value.status == 401
    with pytest.raises(DeviceError):
        save_event(event())
    with pytest.raises(DeviceError):
        save_event(event() | {"device_id": "unknown-pi"},household["token"])
    assert save_event(event(),household["token"])


def test_readonly_cannot_control_and_physical_mute_blocks_resume(household):
    with pytest.raises(DeviceError):
        device_commands.request_command("test-pi",household["reader"]["account_id"],"mute")
    save_event(event(details={"monitoring_state": "muted","physical_muted": True}),household["token"])
    with pytest.raises(DeviceError,match="physical mute"):
        device_commands.request_command("test-pi",household["owner"]["account_id"],"resume")


def test_command_and_policy_ack_are_idempotent(household):
    token,owner = household["token"],household["owner"]["account_id"]
    device_commands.pick_up("test-pi",token)
    consent.acknowledge_policy("test-pi",token,1,"muted",0)
    command,created = device_commands.request_command("test-pi",owner,"resume")
    assert created
    assert device_commands.request_command("test-pi",owner,"resume")[1] is False
    assert device_commands.pick_up("test-pi",token)["command"]["status"] == "delivered"
    device_commands.acknowledge("test-pi",token,command["command_id"],True,0)
    device_commands.acknowledge("test-pi",token,command["command_id"],True,0)
    consent.acknowledge_policy("test-pi",token,1,"muted",0)
    with get_connection() as conn:
        assert conn.execute("SELECT monitoring_state FROM devices").fetchone()[0] == "active"
        count = conn.execute("SELECT count(*) FROM monitoring_history WHERE source = 'command'").fetchone()[0]
        assert count == 1
    save_event(event(details={"monitoring_state": "muted","physical_muted": True}),token)
    # a lost reply can be retried after a later local privacy stop
    assert device_commands.acknowledge("test-pi",token,command["command_id"],True,0)["status"] == "completed"
    with get_connection() as conn:
        assert conn.execute("SELECT monitoring_state FROM devices").fetchone()[0] == "muted"


def test_withdrawal_cancels_resume_and_blocks_new_collection(household):
    token,owner = household["token"],household["owner"]["account_id"]
    alert = event("fall")
    assert save_event(alert,token)
    command,_ = device_commands.request_command("test-pi",owner,"resume")
    device_commands.pick_up("test-pi",token)
    consent.change_consent(household["resident"],"withdraw",1)
    assert save_event(alert,token) is False
    with pytest.raises(DeviceError):
        save_event(event("fall"),token)
    with pytest.raises(DeviceError):
        device_commands.acknowledge("test-pi",token,command["command_id"],True,0)
    with pytest.raises(DeviceError):
        devices.invite_caregiver("test-pi",owner,"new@example.invalid")
    assert device_commands.pick_up("test-pi",token)["consent"]["device_confirmed"] is False
    consent.acknowledge_policy("test-pi",token,2,"muted",0)
    assert device_commands.pick_up("test-pi",token)["consent"]["device_confirmed"] is True
