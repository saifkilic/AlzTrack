"""Request-body size cap.

The upload endpoint enforces the same limit while streaming, but by then
Starlette has already spooled the multipart body to a temp file. This checks the
declared Content-Length first, so a 4 GB upload is refused before any of it is
read. `slack` covers the multipart boundary/header overhead.
"""
from __future__ import annotations

import json


class MaxBodySizeMiddleware:
    def __init__(self, app, max_bytes: int, slack: int = 64 * 1024) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.limit = max_bytes + slack

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http":
            declared = None
            for name, value in scope.get("headers") or []:
                if name.lower() == b"content-length":
                    try:
                        declared = int(value)
                    except ValueError:
                        declared = None
                    break
            if declared is not None and declared > self.limit:
                body = json.dumps({
                    "detail": f"request body is {declared} bytes; the limit is {self.max_bytes} bytes"
                }).encode()
                await send({"type": "http.response.start", "status": 413,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)
