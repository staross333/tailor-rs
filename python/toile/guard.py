"""Only the app's own page (and local tools such as curl) may talk to the server.

The server binds 127.0.0.1, but any web page open in the user's browser can still send requests there. Browsers mark
those with a foreign `Origin` (or a foreign `Host` with DNS rebinding): refused here, websockets included."""
from __future__ import annotations

from urllib.parse import urlsplit

HOSTS = {"127.0.0.1", "localhost", "::1"}


def allowed(host: str, origin: str | None) -> bool:
    try:
        if urlsplit("//" + host).hostname not in HOSTS:
            return False
    except ValueError:
        return False
    return origin is None or origin.lower() == "http://" + host.lower()


class LocalOnly:
    """ASGI middleware."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] in ("http", "websocket"):
            h = {k: v.decode("latin-1") for k, v in scope["headers"]}
            if not allowed(h.get(b"host", ""), h.get(b"origin")):
                if scope["type"] == "websocket":
                    await receive()
                    await send({"type": "websocket.close", "code": 1008})
                else:
                    await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"text/plain")]})
                    await send({"type": "http.response.body", "body": b"requests from other sites are refused"})
                return
        await self.app(scope, receive, send)
