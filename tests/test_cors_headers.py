from fastapi.middleware.cors import CORSMiddleware

from src.main import EXPOSED_HEADERS, app


def test_cors_exposes_the_graph_headers():
    """A browser on another origin can read the graph's headers and Retry-After."""
    cors = next(m for m in app.user_middleware if m.cls is CORSMiddleware)

    assert cors.kwargs["expose_headers"] == EXPOSED_HEADERS
    assert {
        "ETag",
        "Graph-Conclusions",
        "Graph-Created-First",
        "Graph-Created-Last",
        "Retry-After",
    } <= set(EXPOSED_HEADERS)
