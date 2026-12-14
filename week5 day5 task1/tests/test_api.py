from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_home_endpoint():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "message": "Chat Application API is running"
    }


def test_profile_missing_api_key():
    response = client.get("/profile")

    assert response.status_code == 422


def test_chat_missing_api_key():
    response = client.post(
        "/sessions/1/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == 422