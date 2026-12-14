from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.auth import get_current_user
from app.database import get_db


client = TestClient(app)


def test_streaming_chat_response():
    # Mock user
    fake_user = SimpleNamespace(id=1)

    # Mock conversation
    fake_conversation = SimpleNamespace(
        id=7,
        user_id=1
    )

    # Mock database
    fake_db = MagicMock()
    fake_db.query.return_value.filter.return_value.first.return_value = (
        fake_conversation
    )

    # Override authentication and database
    def override_user():
        return fake_user

    def override_db():
        yield fake_db

    app.dependency_overrides[get_current_user] = override_user
    app.dependency_overrides[get_db] = override_db

    try:
        with patch(
            "app.main.check_rate_limit"
        ), patch(
            "app.main.stream_response",
            return_value=iter(["Hello ", "Neelu!"])
        ):
            response = client.post(
                "/sessions/7/chat",
                json={"message": "Hello"},
            )

        assert response.status_code == 200
        assert response.text == "Hello Neelu!"

        # Confirm database save operations
        assert fake_db.add.call_count == 2
        assert fake_db.commit.call_count == 2

    finally:
        app.dependency_overrides.clear()