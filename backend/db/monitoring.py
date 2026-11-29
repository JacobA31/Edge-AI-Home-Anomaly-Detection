from datetime import UTC, datetime, timedelta

from psycopg.rows import dict_row

from db.connection import get_connection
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
    return rows
