#!/usr/bin/env bash
# Keep configuration parsing and process supervision in one portable entry point.
set -eu
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="$root/backend/.venv/bin/python"
if [ ! -x "$python" ]; then
    python="$(command -v python3 || true)"
fi
if [ -z "$python" ]; then
    printf '%s\n' 'Cannot start local development: install Python 3.11 and create backend/.venv.' >&2
    exit 1
fi
exec "$python" - "$root" "${1:-start}" <<'PY'
import glob
import json
import os
from pathlib import Path
import re
import selectors
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import ProxyHandler, build_opener

ROOT = Path(sys.argv[1])
BACKEND, FRONTEND = ROOT / "backend", ROOT / "frontend"
VENV = BACKEND / ".venv"
MODE = sys.argv[2]
if MODE not in {"start", "check"}:
    sys.exit("Usage: bash scripts/dev.sh [start|check]")


def capture(command, **kwargs):
    try:
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace", timeout=30, **kwargs)
        return result.returncode, result.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


def tool(name, pattern):
    candidates = [shutil.which(name)] + sorted(glob.glob(str(Path.home() / pattern)), reverse=True)
    for candidate in candidates:
        if candidate and os.access(candidate, os.X_OK):
            code, version = capture([candidate, "--version"])
            if code == 0 and (name != "func" or version.strip().startswith("4.")):
                return candidate
    return None


def listening(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.3):
            return True
    except OSError:
        return False


def postgres_bin():
    on_path = shutil.which("pg_ctl")
    candidates = ([Path(on_path).parent] if on_path else []) + [
        Path("/Applications/Postgres.app/Contents/Versions/16/bin"),
        Path("/opt/homebrew/opt/postgresql@16/bin"),
        Path("/usr/local/opt/postgresql@16/bin"),
        Path("/usr/lib/postgresql/16/bin"),
    ]
    for directory in candidates:
        code, version = capture([str(directory / "postgres"), "--version"])
        if code == 0 and re.search(r"PostgreSQL\) 16\.", version) and (directory / "pg_ctl").is_file():
            return directory
    return None


errors = []
if not (VENV / "bin/python").is_file():
    errors.append("Backend environment missing. Create backend/.venv with Python 3.11 and install backend/requirements-dev.txt.")
elif sys.version_info[:2] != (3, 11):
    errors.append("Backend environment must use Python 3.11. Recreate backend/.venv with that version.")
try:
    import azure.functions
    import jsonschema
    import psycopg
    from psycopg.conninfo import conninfo_to_dict
except ImportError:
    errors.append("Backend dependencies missing. Activate backend/.venv and run pip install -r requirements-dev.txt from backend/.")
    psycopg = None

node, npm = shutil.which("node"), shutil.which("npm")
code, version = capture([node, "--version"]) if node else (1, "")
match = re.match(r"v(\d+)\.(\d+)", version)
if code or not match or tuple(map(int, match.groups())) < (22, 12):
    errors.append("Node.js 22.12 or newer is required. Install Node.js, then run npm ci from frontend/.")
if not npm:
    errors.append("npm was not found. Install it with Node.js.")
elif capture([npm, "ls", "--depth=0"], cwd=FRONTEND)[0]:
    errors.append("Frontend dependencies are missing or out of date. Run npm ci from frontend/.")

func = tool("func", ".npm/_npx/*/node_modules/.bin/func") if node else None
azurite = tool("azurite", ".npm/_npx/*/node_modules/.bin/azurite") if node else None
if not func:
    errors.append("Azure Functions Core Tools v4 missing. Run npx --yes --package azure-functions-core-tools@4 func --version once.")
if not azurite:
    errors.append("Azurite missing. Run npx --yes --package azurite azurite --version once.")
pgbin = postgres_bin()
if not pgbin:
    errors.append("PostgreSQL 16.x not found. Install it using Postgres.app or Homebrew, or put its bin directory on PATH.")

values = {}
try:
    settings = json.loads((BACKEND / "local.settings.json").read_text())
    values = settings["Values"]
    if settings.get("IsEncrypted") or not isinstance(values, dict) or not all(isinstance(v, str) for v in values.values()):
        raise ValueError()
except (OSError, ValueError, KeyError, TypeError):
    errors.append("Backend local settings missing or invalid. Copy backend/local.settings.example.json to backend/local.settings.json and configure your local database.")
    values = {}
if not values.get("DATABASE_URL"):
    errors.append("Set DATABASE_URL for an existing local database in backend/local.settings.json.")
if values:
    if values.get("AzureWebJobsStorage") != "UseDevelopmentStorage=true":
        errors.append("Set AzureWebJobsStorage to UseDevelopmentStorage=true in backend/local.settings.json to use local Azurite.")
    if values.get("FUNCTIONS_WORKER_RUNTIME") != "python":
        errors.append("Set FUNCTIONS_WORKER_RUNTIME to python in backend/local.settings.json.")
    if values.get("EMAIL_MODE", "preview") not in {"preview", "disabled"}:
        errors.append("Use EMAIL_MODE=preview or disabled in backend/local.settings.json for local development.")

# Keep PostgreSQL environment defaults from redirecting a localhost connection.
for key in ("PGHOST", "PGHOSTADDR", "PGPORT", "PGDATABASE", "PGUSER", "PGPASSWORD", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS"):
    os.environ.pop(key, None)
database = values.get("DATABASE_URL", "")
dbparams = {}
if psycopg and values:
    try:
        dbparams = conninfo_to_dict(database)
        if (not database or dbparams.get("host") not in {"localhost", "127.0.0.1", "::1"}
                or dbparams.get("hostaddr", "127.0.0.1") not in {"127.0.0.1", "::1"}
                or "service" in dbparams):
            raise ValueError()
        dbport = int(dbparams.get("port", "5432"))
        if not 1 <= dbport <= 65535:
            raise ValueError()
    except (ValueError, psycopg.Error):
        errors.append("DATABASE_URL must specify a localhost PostgreSQL database and valid port. Cloud databases are not used by make dev.")
        dbparams = {}


def check_database():
    try:
        with psycopg.connect(database, connect_timeout=3) as conn:
            version = int(conn.execute("SHOW server_version_num").fetchone()[0])
            if not 160000 <= version < 170000:
                raise RuntimeError("The configured database server must be PostgreSQL 16.x.")
    except psycopg.Error:
        raise RuntimeError("Cannot connect to the local database. Check DATABASE_URL, your password, and that the database has been created.") from None


pgdata = None
database_running = False
if dbparams and pgbin:
    database_running = listening(dbparams["host"], dbport)
    if database_running:
        try:
            check_database()
        except RuntimeError as exc:
            errors.append(str(exc))
    else:
        candidates = [Path(os.environ["PGDATA"])] if os.environ.get("PGDATA") else [
            Path.home() / "Library/Application Support/E3/postgres-16",
            Path.home() / "Library/Application Support/Postgres/var-16",
            Path("/opt/homebrew/var/postgresql@16"), Path("/usr/local/var/postgresql@16"),
        ]
        for candidate in candidates:
            try:
                if (candidate / "PG_VERSION").read_text().strip() == "16":
                    pgdata = candidate
                    break
            except OSError:
                pass
        if pgdata is None:
            errors.append("Local PostgreSQL is stopped and its data folder was not found. Start your PostgreSQL 16 server, or set PGDATA to its initialized version-16 data folder.")
        elif capture([str(pgbin / "pg_ctl"), "-D", str(pgdata), "status"])[0] == 0:
            errors.append("The PostgreSQL data folder is already running on a different address/port. Correct DATABASE_URL or PGDATA; make dev will not restart it.")

for port, label in [(7071, "Backend"), (5173, "Frontend"), (10000, "Azurite blob"), (10001, "Azurite queue"), (10002, "Azurite table")]:
    if any(listening(host, port) for host in ("127.0.0.1", "::1")):
        errors.append(f"{label} port {port} is in use. Stop that existing service before running make dev.")
if errors:
    print("Cannot start local development:", file=sys.stderr)
    for error in errors:
        print("- " + error, file=sys.stderr)
    print("\nSee README.md and docs/monitoring-setup.md for the one-time setup.", file=sys.stderr)
    sys.exit(1)
print("[check] Python, Node.js, frontend dependencies, Core Tools v4, Azurite and PostgreSQL 16 are ready.", flush=True)
if not database_running:
    print("[check] PostgreSQL will be started; database credentials will be checked at startup.", flush=True)
if MODE == "check":
    sys.exit(0)

logs = Path(tempfile.mkdtemp(prefix="e3-dev-"))
selector = selectors.DefaultSelector()
processes = []
owned_database = False
stopping = False
env = os.environ.copy()
env.update(values)
env.update(VIRTUAL_ENV=str(VENV), PATH=str(VENV / "bin") + os.pathsep + env.get("PATH", ""),
           AZURE_FUNCTIONS_ENVIRONMENT="Development", PYTHONUNBUFFERED="1",
           AUTH_ALLOWED_ORIGINS="http://localhost:5173,http://127.0.0.1:5173",
           EMAIL_MODE=values.get("EMAIL_MODE", "preview"))


def request_stop(signum, frame):
    global stopping
    stopping = True


signal.signal(signal.SIGINT, request_stop)
signal.signal(signal.SIGTERM, request_stop)


def launch(label, command, cwd, child_env):
    process = subprocess.Popen(command, cwd=cwd, env=child_env, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    entry = {"name": label, "process": process, "buffer": b"", "log": (logs / (label + ".log")).open("wb")}
    processes.append(entry)
    selector.register(process.stdout, selectors.EVENT_READ, entry)


def pump():
    for key, _ in selector.select(timeout=0.1):
        entry = key.data
        chunk = os.read(key.fd, 65536)
        if not chunk:
            selector.unregister(key.fileobj)
            continue
        entry["log"].write(chunk)
        entry["log"].flush()
        lines = (entry["buffer"] + chunk).split(b"\n")
        entry["buffer"] = lines.pop()
        for line in lines:
            print(f"[{entry['name']}] {line.decode(errors='replace')}", flush=True)
    if stopping:
        raise InterruptedError()
    for entry in processes:
        code = entry["process"].poll()
        if code is not None:
            raise RuntimeError(f"{entry['name']} exited (status {code}). See {logs / (entry['name'] + '.log')}.")


def wait_for(predicate, label):
    deadline = time.monotonic() + 90
    while not predicate():
        pump()
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{label} did not become ready. See logs in {logs}.")


opener = build_opener(ProxyHandler({}))


def http_ready(url, backend=False):
    try:
        with opener.open(url, timeout=0.5) as response:
            return response.status == 200 and (not backend or json.load(response).get("database") == "ok")
    except (OSError, ValueError):
        return False


exit_code = 0
try:
    print(f"[dev] Logs: {logs}", flush=True)
    if not database_running:
        code, _ = capture([str(pgbin / "pg_ctl"), "-D", str(pgdata), "-l", str(logs / "postgres.log"),
                           "-o", f"-h {dbparams['host']} -p {dbport}", "-w", "start"])
        if code:
            raise RuntimeError(f"PostgreSQL could not start. Check PGDATA permissions and {logs / 'postgres.log'}.")
        owned_database = True
        check_database()
    if stopping:
        raise InterruptedError()
    shutil.copytree(ROOT / "shared", BACKEND / "shared", dirs_exist_ok=True)
    code, output = capture([str(VENV / "bin/python"), "-m", "db.migrate"], cwd=BACKEND, env=env)
    (logs / "migrations.log").write_text(output)
    if code:
        raise RuntimeError(f"Local database migrations failed. See {logs / 'migrations.log'}.")
    print("[postgres] Local database migrations are up to date.", flush=True)
    if stopping:
        raise InterruptedError()
    launch("azurite", [azurite, "--location", str(BACKEND / ".azurite"), "--silent"], BACKEND, env)
    wait_for(lambda: all(listening("127.0.0.1", p) for p in (10000, 10001, 10002)), "Azurite")
    launch("backend", [func, "start", "--port", "7071"], BACKEND, env)
    wait_for(lambda: http_ready("http://localhost:7071/api/health", backend=True), "Backend")
    frontend_env = os.environ.copy()
    frontend_env["VITE_API_BASE_URL"] = ""  # Always use Vite's local /api proxy.
    launch("frontend", [npm, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173", "--strictPort"], FRONTEND, frontend_env)
    wait_for(lambda: http_ready("http://127.0.0.1:5173"), "Frontend")
    print("\n[dev] Dashboard: http://localhost:5173\n[dev] Press Ctrl+C to stop local development.\n", flush=True)
    while True:
        pump()
except InterruptedError:
    print("\n[dev] Stopping local development...", flush=True)
except (OSError, RuntimeError) as exc:
    print("[dev] " + str(exc), file=sys.stderr)
    exit_code = 1
finally:
    # Only signal process groups created by this launcher, including grandchildren.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for entry in reversed(processes):
            try:
                os.killpg(entry["process"].pid, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 8
            for entry in processes:
                try:
                    entry["process"].wait(timeout=max(0.1, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass
    for entry in processes:
        entry["process"].wait()
        entry["process"].stdout.close()
        entry["log"].close()
    selector.close()
    if owned_database:
        code, _ = capture([str(pgbin / "pg_ctl"), "-D", str(pgdata), "-w", "stop", "-m", "fast"])
        if code:
            print("[dev] Could not stop the PostgreSQL instance started here; check pg_ctl status.", file=sys.stderr)
            exit_code = 1
    print(f"[dev] Services stopped. Logs remain in {logs}.", flush=True)
sys.exit(exit_code)
PY
