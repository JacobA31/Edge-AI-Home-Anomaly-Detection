import azure.functions as func

from db.monitoring import check_connectivity
from system_log import app_log

bp = func.Blueprint()


@bp.timer_trigger(schedule="0 * * * * *",arg_name="timer",run_on_startup=False,use_monitor=True)
def monitor_connectivity(timer: func.TimerRequest) -> None:
    try:
        changed = check_connectivity()
        if changed:
            app_log("connectivity_transitions",count=changed)
    except Exception:
        app_log("connectivity_check_failed","error")
