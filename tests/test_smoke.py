from fastapi.testclient import TestClient

from api.main import app


client = TestClient(app)


def test_healthcheck() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_routes_are_registered() -> None:
    paths = {route.path for route in app.routes}
    assert "/ingest" in paths
    assert "/job/{job_id}/progress" in paths

