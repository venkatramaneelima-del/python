from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_create_session_without_api_key():
    response = client.post("/sessions")

    assert response.status_code == 422


def test_create_session_with_invalid_api_key():
    response = client.post(
        "/sessions",
        headers={"X-API-Key": "wrong-key"}
    )

    assert response.status_code == 401