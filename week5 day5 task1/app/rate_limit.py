from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi import HTTPException

from app.models import User, Conversation, Message


def check_rate_limit(db: Session, user_id: int):

    one_hour_ago = datetime.utcnow() - timedelta(hours=1)

    message_count = (
        db.query(func.count(Message.id))
        .join(Conversation)
        .filter(
            Conversation.user_id == user_id,
            Message.role == "user",
            Message.created_at >= one_hour_ago
        )
        .scalar()
    )

    if message_count >= 20:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded"
        )

    return True