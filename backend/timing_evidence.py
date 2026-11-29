import argparse
import json
from datetime import datetime
from pathlib import Path
from uuid import UUID

from verify_timing import timed_status


def timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z","+00:00"))
    if result.utcoffset() is None:
        raise ValueError("timing timestamps need a timezone")
    return result


def evaluate(evidence: dict) -> dict:
    if (evidence.get("kind") != "e3-timing-evidence" or evidence.get("schema_version") != 1
            or evidence.get("environment") not in {"local","azure"}):
        raise ValueError("unsupported timing evidence format")
    samples = evidence["samples"]
    ids = [str(UUID(row["event_id"])) for row in samples]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("provide unique measured event IDs")
    dashboard,email,recovery = [],[],[]
    for row in samples:
        created = timestamp(row["created_at"])
        observed = row.get("dashboard_observed_at")
        submitted = row.get("email_submitted_at")
        restored = row.get("connectivity_restored_at")
        dashboard.append((timestamp(observed) - created).total_seconds() if observed and
                         row.get("foreground") is True and row.get("clock_consistent") is True else None)
        email.append((timestamp(submitted) - created).total_seconds() if submitted and
                     row.get("email_mode") == "smtp" and row.get("email_status") == "sent" else None)
        if restored:
            received = row.get("cloud_received_at")
            recovery.append((timestamp(received) - timestamp(restored)).total_seconds() if received else None)
    def result(values,budget):
        if not values or all(value is None for value in values):
            return {"status": "NOT_MEASURED","budget_seconds": budget}
        return timed_status(values,budget)
    return {"environment": evidence["environment"],"scope": "Evaluation of supplied measurement evidence",
            "dashboard_render": result(dashboard,10),"email_service_submission": result(email,30),
            "queue_recovery": result(recovery,60),
            "note": "Requires synchronized clocks and actual browser, SMTP acceptance and recovery evidence"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate measured 10/30/60-second proposal timing evidence")
    parser.add_argument("evidence_file",type=Path)
    args = parser.parse_args()
    try:
        result = evaluate(json.loads(args.evidence_file.read_text()))
    except (OSError,ValueError,KeyError,TypeError):
        parser.exit(1,"Invalid timing evidence; check the documented format and timestamps\n")
    print(json.dumps(result,indent=2))
    if any(result[key]["status"] != "PASS" for key in
           ("dashboard_render","email_service_submission","queue_recovery")):
        parser.exit(1,"One or more targets failed or were not measured\n")


if __name__ == "__main__":
    main()
