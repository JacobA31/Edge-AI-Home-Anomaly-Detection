import azure.functions as func

from api.auth import InvalidInput, response
from api.devices import device_endpoint
from db import monitoring

bp = func.Blueprint()


def number(req,name: str,default: int,maximum: int) -> int:
    try:
        value = int(req.params.get(name,str(default)))
    except ValueError as exc:
        raise InvalidInput(f"{name} must be a whole number") from exc
    if not 1 <= value <= maximum:
        raise InvalidInput(f"{name} must be between 1 and {maximum}")
    return value


@bp.route(route="devices/{device_id}/monitoring",methods=["GET"],auth_level=func.AuthLevel.ANONYMOUS)
@device_endpoint
def device_monitoring(req: func.HttpRequest,user: dict) -> func.HttpResponse:
    return response(monitoring.summary(req.route_params["device_id"],user["account_id"],
                                       number(req,"days",7,90)))


@bp.route(route="devices/{device_id}/history",methods=["GET"],auth_level=func.AuthLevel.ANONYMOUS)
@device_endpoint
def device_history(req: func.HttpRequest,user: dict) -> func.HttpResponse:
    kind = req.params.get("kind","connectivity")
    if kind not in {*monitoring.HISTORY,"notifications"}:
        raise InvalidInput("choose connectivity, monitoring, commands, logs or notifications")
    before = number(req,"before",1,9223372036854775807) if "before" in req.params else None
    return response(monitoring.get_history(req.route_params["device_id"],user["account_id"],kind,
                                           number(req,"limit",20,100),before))
