import logging

MESSAGES = {
    "device_online": ("info","device communication received"),
    "device_offline": ("warning","connection inferred lost after missing check-ins"),
    "monitoring_report": ("info","device reported a monitoring state change"),
    "command_requested": ("info","remote monitoring change requested"),
    "command_completed": ("info","device confirmed remote monitoring change"),
    "command_failed": ("warning","device could not apply remote monitoring change"),
    "consent_changed": ("info","resident changed monitoring consent"),
    "consent_confirmed": ("info","device confirmed monitoring consent policy"),
    "notification_pending": ("warning","email submission failed and will retry"),
    "notification_failed": ("error","email submission failed"),
    "notification_uncertain": ("warning","email acceptance is uncertain and needs review"),
}


def app_log(code: str,level: str = "info",**values) -> None:
    # callers pass counts and fixed codes only, never request bodies or secrets
    logging.log(getattr(logging,level.upper()),code,extra={"custom_dimensions": {"code": code,**values}})


def record_log(conn,device_id: str,code: str,key: str | None = None) -> None:
    level,message = MESSAGES[code]
    conn.execute(
        "INSERT INTO system_logs(device_id,code,level,message,record_key) VALUES (%s,%s,%s,%s,%s) "
        "ON CONFLICT (record_key) DO NOTHING",(device_id,code,level,message,key),
    )


def monitoring_history(conn,device_id: str,state: str,source: str,reported_at,key: str,applied: bool) -> None:
    conn.execute(
        "INSERT INTO monitoring_history(device_id,state,source,reported_at,record_key,applied) "
        "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (record_key) DO NOTHING",
        (device_id,state,source,reported_at,key,applied),
    )
    record_log(conn,device_id,"monitoring_report","monitoring:" + key)
