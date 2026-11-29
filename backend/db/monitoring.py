from datetime import UTC, datetime, timedelta
from uuid import UUID

from psycopg.rows import dict_row

from db.connection import get_connection
from db.devices import DeviceError
from device_status import offline_after_seconds
from system_log import record_log


def transition(conn,device_id: str,status: str,source: str,at: datetime) -> None:
    row = conn.execute(
        "UPDATE devices SET connection_state = %s,connection_changed_at = %s "
        "WHERE device_id = %s AND connection_state <> %s RETURNING device_id",
        (status,at,device_id,status),
    ).fetchone()
    if row is not None:
        conn.execute(
            "INSERT INTO device_status_history(device_id,status,source,changed_at) VALUES (%s,%s,%s,%s)",
            (device_id,status,source,at),
        )
        record_log(conn,device_id,"device_" + status)


def mark_seen(conn,device_id: str,at: datetime | None = None) -> None:
    # the caller holds the device lock, shared with the connectivity timer
    state,last_seen,changed = conn.execute(
        "SELECT connection_state,last_seen_at,connection_changed_at FROM devices WHERE device_id = %s",
        (device_id,),
    ).fetchone()
    at = at or conn.execute("SELECT clock_timestamp()").fetchone()[0]
    if last_seen is not None and state != "offline":
        deadline = last_seen + timedelta(seconds=offline_after_seconds())
        if deadline <= at:
            transition(conn,device_id,"offline","heartbeat_timeout",max(deadline,changed))
    transition(conn,device_id,"online","message",at)
    conn.execute("UPDATE devices SET last_seen_at = %s WHERE device_id = %s",(at,device_id))


def check_connectivity(limit: int = 500) -> int:
    timeout = offline_after_seconds()
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT device_id,last_seen_at,connection_changed_at FROM devices "
            "WHERE connection_state <> 'offline' AND last_seen_at IS NOT NULL "
            "AND last_seen_at <= clock_timestamp() - %s * interval '1 second' "
            "ORDER BY last_seen_at LIMIT %s FOR UPDATE SKIP LOCKED",(timeout,limit),
        ).fetchall()
        for device_id,last_seen,changed in rows:
            transition(conn,device_id,"offline","heartbeat_timeout",
                       max(changed,last_seen + timedelta(seconds=timeout)))
    return len(rows)


def uptime(rows: list[dict],start: datetime,end: datetime) -> dict:
    totals = {"online": 0.0,"offline": 0.0,"unknown": 0.0}
    state,at,interruptions = "unknown",start,0
    for row in rows:
        change = row["changed_at"]
        if change > end:
            break
        if change >= start:
            totals[state] += max(0,(change - at).total_seconds())
            if row["status"] == "offline":
                interruptions += 1
            at = change
        state = row["status"]
    totals[state] += max(0,(end - at).total_seconds())
    known = totals["online"] + totals["offline"]
    return {"online_seconds": round(totals["online"],2),"offline_seconds": round(totals["offline"],2),
            "unknown_seconds": round(totals["unknown"],2),"interruptions": interruptions,
            "uptime_percent": round(100 * totals["online"] / known,2) if known else None,
            "window_start": start.isoformat(),"window_end": end.isoformat()}


def history_rows(conn,query: str,params: tuple) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(query,params)
        return cursor.fetchall()


def json_rows(rows: list[dict]) -> list[dict]:
    for row in rows:
        for key,value in row.items():
            if isinstance(value,datetime):
                row[key] = value.astimezone(UTC).isoformat()
            elif isinstance(value,UUID):
                row[key] = str(value)
    return rows


def require_viewer(conn,device_id: str,account_id: str) -> str:
    row = conn.execute(
        "SELECT m.role FROM device_memberships m JOIN devices d USING(device_id) "
        "WHERE m.device_id = %s AND m.account_id = %s "
        "AND d.consent_first_granted_at IS NOT NULL FOR SHARE OF m,d",(device_id,account_id),
    ).fetchone()
    if row is None:
        raise DeviceError("device history is unavailable or consent has not been recorded",403)
    return row[0]


def summary(device_id: str,account_id: str,days: int) -> dict:
    with get_connection() as conn:
        require_viewer(conn,device_id,account_id)
        device = history_rows(conn,"SELECT tracking_started_at,last_seen_at,connection_state,"
                              "connection_changed_at FROM devices WHERE device_id = %s",(device_id,))[0]
        end = conn.execute("SELECT clock_timestamp()").fetchone()[0]
        start = max(device["tracking_started_at"],end - timedelta(days=days))
        rows = history_rows(conn,"SELECT status,changed_at FROM device_status_history WHERE device_id = %s "
                            "AND changed_at < %s ORDER BY changed_at DESC,status_id DESC LIMIT 1",
                            (device_id,start))
        rows += history_rows(conn,"SELECT status,changed_at FROM device_status_history WHERE device_id = %s "
                             "AND changed_at >= %s ORDER BY changed_at,status_id",(device_id,start))
        if device["connection_state"] == "online" and device["last_seen_at"]:
            deadline = device["last_seen_at"] + timedelta(seconds=offline_after_seconds())
            if deadline <= end:
                rows.append({"status": "offline","changed_at": max(deadline,device["connection_changed_at"])})
        return {"stats": uptime(rows,start,end),
                "tracking_started_at": device["tracking_started_at"].isoformat(),
                "basis": "heartbeat_estimate","offline_after_seconds": offline_after_seconds()}


HISTORY = {
    "connectivity": ("device_status_history","status_id","status,source,changed_at,recorded_at"),
    "monitoring": ("monitoring_history","history_id","state,source,reported_at,recorded_at,applied"),
    "commands": ("device_commands","sequence",
                 "command_id,action,CASE WHEN status = 'pending' AND expires_at <= clock_timestamp() "
                 "THEN 'expired' ELSE status END AS status,requested_at,delivered_at,finished_at"),
    "logs": ("system_logs","log_id","code,level,message,recorded_at"),
}


def get_history(device_id: str,account_id: str,kind: str,limit: int,before: int | None) -> dict:
    with get_connection() as conn:
        role = require_viewer(conn,device_id,account_id)
        params = [device_id]
        if kind == "notifications":
            query = (
                "SELECT n.history_id AS id,n.queued_at,n.finished_at,n.status,n.delivery_mode,"
                "n.attempt_count,n.last_error,"
                "n.notification_id,n.event_id,e.event_type,n.queued_at AS recorded_at,"
                "(SELECT coalesce(json_agg(a ORDER BY a.attempt_id DESC),'[]') FROM "
                "(SELECT attempt_id,status,reason,recorded_at FROM notification_attempts "
                "WHERE notification_id = n.notification_id ORDER BY attempt_id DESC LIMIT 6) a) AS attempts "
                "FROM email_notifications n JOIN events e USING(event_id) WHERE e.device_id = %s"
            )
            if role != "trusted_caregiver":
                query += " AND n.account_id = %s"
                params.append(account_id)
            if before is not None:
                query += " AND n.history_id < %s"
                params.append(before)
            rows = history_rows(conn,query + " ORDER BY n.history_id DESC LIMIT %s",(*params,limit + 1))
            more = len(rows) > limit
            rows = rows[:limit]
            return {"items": json_rows(rows),"next_cursor": str(rows[-1]["id"]) if more else None}
        table,key,fields = HISTORY[kind]
        query = f"SELECT {key} AS id,{fields} FROM {table} WHERE device_id = %s"
        if before is not None:
            query += f" AND {key} < %s"
            params.append(before)
        rows = history_rows(conn,query + f" ORDER BY {key} DESC LIMIT %s",(*params,limit + 1))
        more = len(rows) > limit
        rows = rows[:limit]
        return {"items": json_rows(rows),"next_cursor": str(rows[-1]["id"]) if more else None}
