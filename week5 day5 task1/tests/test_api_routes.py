from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.main import app
from app.auth import get_current_user
from app.database import get_db


client = TestClient(app)


@pytest.fixture
def setup_api():
    fake_user = SimpleNamespace(id=1)
    fake_db = MagicMock()

    def override_user():
        return fake_user

    def override_db():
        yield fake_db

    app.dependency_overrides[get_current_user] = override_user
    app.dependency_overrides[get_db] = override_db

    yield fake_db

    app.dependency_overrides.clear()


def test_create_session_success(setup_api):
    db = setup_api

    def refresh_object(obj):
        obj.id = 10

    db.refresh.side_effect = refresh_object

    response = client.post("/sessions")

    assert response.status_code == 200
    assert response.json()["session_id"] == 10
    db.add.assert_called_once()
    db.commit.assert_called_once()


def test_chat_session_not_found(setup_api):
    db = setup_api
    db.query.return_value.filter.return_value.first.return_value = None

    response = client.post(
        "/sessions/999/chat",
        json={"message": "Hello"}
    )

    assert response.status_code == 404


def test_chat_rate_limit_exceeded(setup_api):
    db = setup_api

    db.query.return_value.filter.return_value.first.return_value = (
        SimpleNamespace(id=7, user_id=1)
    )

    with patch(
        "app.main.check_rate_limit",
        side_effect=HTTPException(
            status_code=429,
            detail="Rate limit exceeded"
        )
    ):
        response = client.post(
            "/sessions/7/chat",
            json={"message": "Hello"}
        )

    assert response.status_code == 429


def test_register_user_success():
    fake_db = MagicMock()

    def refresh_object(user):
        user.id = 25

    fake_db.refresh.side_effect = refresh_object

    with patch("app.main.SessionLocal", return_value=fake_db):
        with patch(
            "app.main.generate_api_key",
            return_value="test-api-key"
        ):
            response = client.post("/register")

    assert response.status_code == 200
    assert response.json() == {
        "message": "User registered successfully",
        "api_key": "test-api-key",
        "user_id": 25
    }

    fake_db.add.assert_called_once()
    fake_db.commit.assert_called_once()
    fake_db.close.assert_called_once()