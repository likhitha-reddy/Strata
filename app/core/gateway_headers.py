from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.models import GatewayObservation, gateway_observation


class GatewayHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        observation = GatewayObservation()
        scope.setdefault("state", {})["strata_observation"] = observation
        token = gateway_observation.set(observation)

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.update(observation.headers())
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            gateway_observation.reset(token)
