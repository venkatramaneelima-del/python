from unittest.mock import MagicMock
import pytest
from fastapi import HTTPException
from app.rate_limit import check_rate_limit


def create_mock_db(message_count):
    db = MagicMock()

    db.query.return_value.join.return_value.filter.return_value.scalar.return_value = (
        message_count
    )

    return db


def test_rate_limit_allows_user_under_limit():
    db = create_mock_db(5)

    result = check_rate_limit(db, user_id=1)

    assert result is True


def test_rate_limit_blocks_user_at_limit():
    db = create_mock_db(20)

    with pytest.raises(HTTPException) as exc:
        check_rate_limit(db, user_id=1)

    assert exc.value.status_code == 429
    assert exc.value.detail == "Rate limit exceeded"