import argparse
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check(base: str) -> None:
    with urlopen(base.rstrip("/") + "/api/health",timeout=15) as reply:
        body = json.load(reply)
        if reply.status != 200 or body.get("database") != "ok":
            raise RuntimeError("backend database is not ready")
    for path,method in (("/api/devices","GET"),("/api/events","GET"),
                        ("/api/devices/smoke/history","GET"),("/api/device-events/smoke","POST")):
        try:
            with urlopen(Request(base.rstrip("/") + path,method=method),timeout=15):
                raise RuntimeError("protected endpoint accepted an anonymous request")
        except HTTPError as exc:
            if exc.code != 401:
                raise RuntimeError("protected endpoint returned an unexpected status") from None


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only backend readiness and authentication smoke test")
    parser.add_argument("base_url")
    args = parser.parse_args()
    for attempt in range(6):
        try:
            check(args.base_url)
            print("Backend health, database readiness and authentication smoke checks passed")
            return
        except (OSError,URLError,ValueError,RuntimeError):
            if attempt == 5:
                parser.exit(1,"Backend smoke checks failed; inspect deployment readiness and configuration\n")
            time.sleep(10)


if __name__ == "__main__":
    main()
