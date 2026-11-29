"""GET /api/health – lets us (and the dashboard) check the backend is up."""

import json
import time

import azure.functions as func
from psycopg import Error

from db.connection import get_connection
from notification_email import email_mode
from security import _local_development
from system_log import app_log

bp = func.Blueprint()


@bp.route(route="health", methods=["GET"], auth_level=func.AuthLevel.ANONYMOUS)
def health(req: func.HttpRequest) -> func.HttpResponse:
    body = {"status": "ok","database": "ok"}
    status = 200
    start = time.monotonic()
    try:
        with get_connection() as conn:
            conn.execute("SELECT 1").fetchone()
            ready = conn.execute(
                "SELECT 1 FROM schema_migrations WHERE version = '011_notification_history'",
            ).fetchone()
            if ready is None:
                body["status"],body["database"],status = "unavailable","migration_required",503
    except (Error,RuntimeError):
        body["status"],body["database"],status = "unavailable","unavailable",503
        app_log("database_health_failed","error")
    body["database_check_ms"] = round((time.monotonic() - start) * 1000)
    if req.params.get("timing") == "1":
        if not _local_development(req):
            return func.HttpResponse(status_code=404)
        # Read-only safety preflight for the local timing helper. No credentials
        # or connection details are returned, and this is unavailable in Azure.
        body["email_mode"] = email_mode()
    return func.HttpResponse(json.dumps(body),status_code=status,mimetype="application/json",
                             headers={"Cache-Control": "no-store"})
