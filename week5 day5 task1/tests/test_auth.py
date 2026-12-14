from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200


def test_profile_without_api_key():
    response = client.get("/profile")

    assert response.status_code == 422