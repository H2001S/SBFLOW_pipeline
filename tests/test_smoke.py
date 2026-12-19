from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_healthcheck() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_routes_are_registered() -> None:
    """Assert against the OpenAPI schema rather than app.routes.

    Newer FastAPI wraps included routers in _IncludedRouter objects that carry
    no .path attribute, so walking app.routes is version-fragile. The schema is
    the public contract and is what the frontend generates its client from.
    """
    paths = app.openapi()["paths"].keys()
    for expected in (
        "/ingest",
        "/job/{job_id}/progress",
        "/query",
        "/query/stream",
        "/copilots",
        "/conversations",
    ):
        assert expected in paths, f"{expected} is not exposed in the OpenAPI schema"
