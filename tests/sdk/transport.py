"""Transport that serves the Python SDK's ``httpx`` client from the test app."""

import httpx
from fastapi.testclient import TestClient


class AppTransport(httpx.BaseTransport):
    """Serve the SDK's ``httpx`` client from the ``TestClient``.

    Starlette builds its ``TestClient`` on ``httpx2`` when that is installed,
    so its transport speaks ``httpx2`` types and can't be handed to the
    ``httpx.Client`` the SDK uses. This forwards each request through the
    ``TestClient`` and rebuilds the response as an ``httpx`` one.
    """

    def __init__(self, client: TestClient) -> None:
        self._client: TestClient = client

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._client.request(
            request.method,
            str(request.url),
            content=request.read(),
            headers=request.headers.multi_items(),
            # Let the SDK's own client decide about redirects, as in production.
            follow_redirects=False,
        )
        return httpx.Response(
            response.status_code,
            headers=response.headers.multi_items(),
            content=response.content,
            request=request,
        )
