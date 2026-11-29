import json
import secrets

import azure.functions as func
import pytest

from api.events import list_events, post_device_event, post_event
from api.health import health
from api.monitoring import device_history, device_monitoring
from db import accounts
from db.events import save_event
from tests.test_monitoring import event


def request(path="monitoring",params=None,body=None,token=None):
    headers = {"content-type": "application/json","origin": "http://localhost:5173"}
    if token:
        headers["authorization"] = "Bearer " + token
    return func.HttpRequest(method="POST" if body is not None else "GET",
                            url="http://localhost/api/" + path,headers=headers,params=params or {},
                            route_params={"device_id": "test-pi"},
                            body=json.dumps(body).encode() if body is not None else b"")


def session(req,user):
    token = accounts.create_session(user["account_id"],user["email"],"unused-test-hash")
    headers = dict(req.headers)
    headers["cookie"] = "e3_session=" + token
    return func.HttpRequest(method=req.method,url=req.url,headers=headers,params=req.params,
                            route_params=req.route_params,body=req.get_body())


@pytest.mark.parametrize("handler",[device_history,device_monitoring,list_events])
def test_read_endpoints_require_login(database,handler):
    assert handler(request()).status_code == 401


def test_history_endpoints_and_filters(household):
    token = household["token"]
    save_event(event("fall"),token)
    save_event(event("anomaly"),token)
    req = session(request(params={"kind": "notifications"}),household["reader"])
    result = json.loads(device_history(req).get_body())
    assert len(result["items"]) == 2
    assert "recipient_email" not in result["items"][0]
    assert device_monitoring(session(request(),household["outsider"])).status_code == 403
    assert device_monitoring(session(request(params={"days": "0"}),household["owner"])).status_code == 400
    req = session(request(params={"kind": "invalid"}),household["owner"])
    assert device_history(req).status_code == 400
    req = session(request(params={"event_type": "fall"}),household["owner"])
    result = json.loads(list_events(req).get_body())
    assert [r["event_type"] for r in result["events"]] == ["fall"]
    req = session(request(params={"since": "2026-01-02Z","until": "2026-01-01Z"}),household["owner"])
    assert list_events(req).status_code == 400


def test_event_http_authentication_validation_and_duplicates(household):
    msg = event()
    assert post_device_event(request(body=msg)).status_code == 401
    assert post_device_event(request(body=msg,token=secrets.token_urlsafe(32))).status_code == 401
    assert post_event(request(body=msg)).status_code == 401
    token = household["token"]
    assert post_device_event(request(body=msg | {"device_id": "other"},token=token)).status_code == 403
    prohibited = request(body=msg | {"details": {"audio": "secret"}},token=token)
    assert post_device_event(prohibited).status_code == 422
    assert post_device_event(request(body=msg,token=token)).status_code == 202
    assert post_device_event(request(body=msg,token=token)).status_code == 200
    assert post_device_event(request(body=msg | {"room": "x" * 9000},token=token)).status_code == 413


def test_health_is_database_ready(database):
    reply = health(request())
    assert reply.status_code == 200
    assert json.loads(reply.get_body())["database"] == "ok"


def test_health_failure_does_not_expose_connection_details(monkeypatch):
    def unavailable():
        raise RuntimeError("secret connection details")
    monkeypatch.setattr("api.health.get_connection",unavailable)
    reply = health(request())
    assert reply.status_code == 503
    assert b"secret" not in reply.get_body()


def test_function_app_indexes_all_bindings():
    from function_app import app
    names = {function.get_function_name() for function in app.get_functions()}
    assert {"monitor_connectivity","post_device_event","device_history","device_monitoring"} <= names
