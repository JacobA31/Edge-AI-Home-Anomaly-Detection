"""Durably queued alert emails are submitted independently of Pi event ingestion."""

import azure.functions as func
from psycopg.errors import UndefinedTable

from notifications import process_pending
from system_log import app_log

bp = func.Blueprint()


@bp.timer_trigger(schedule="*/10 * * * * *", arg_name="timer", run_on_startup=False, use_monitor=False)
def deliver_alert_emails(timer: func.TimerRequest) -> None:
    try:
        result = process_pending()
        if result["processed"]:
            app_log("notification_batch",**result)
    except UndefinedTable:
        app_log("notification_migration_required","warning")
    except Exception:
        app_log("notification_worker_failed","error")
