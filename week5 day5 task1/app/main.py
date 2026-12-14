from fastapi import FastAPI, Depends
from app.auth import generate_api_key, get_current_user
from app.database import SessionLocal
from app.models import User
from fastapi.responses import StreamingResponse
from fastapi import HTTPException
import asyncio
from app.models import User, Conversation, Message
from app.schemas import ChatRequest
from app.llm import generate_response, stream_response
from app.rate_limit import check_rate_limit
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import SessionLocal, get_db

app = FastAPI(
    title="Chat Application API",
    version="1.0.0"
)


@app.get("/")
def home():
    return {"message": "Chat Application API is running"}


@app.post("/register")
def register_user():
    db = SessionLocal()

    try:
        api_key = generate_api_key()

        user = User(api_key=api_key)

        db.add(user)
        db.commit()
        db.refresh(user)

        return {
            "message": "User registered successfully",
            "api_key": api_key,
            "user_id": user.id
        }

    finally:
        db.close()


@app.get("/profile")
def get_profile(user=Depends(get_current_user)):
    return {
        "message": "Authentication successful",
        "user_id": user.id
    }
@app.post("/sessions")
def create_session(
    user=Depends(get_current_user),
    db: Session = Depends(get_db)
):
    conversation = Conversation(user_id=user.id)

    db.add(conversation)
    db.commit()
    db.refresh(conversation)

    return {
        "message": "Chat session created successfully",
        "session_id": conversation.id
    }
@app.post("/sessions/{session_id}/chat")
def chat(
    session_id: int,
    request: ChatRequest,
    user=Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # 1. Verify session belongs to logged-in user
    conversation = db.query(Conversation).filter(
        Conversation.id == session_id,
        Conversation.user_id == user.id
    ).first()

    if not conversation:
        raise HTTPException(
            status_code=404,
            detail="Chat session not found"
        )

    # 2. Check rate limit
    check_rate_limit(db, user.id)

    # 3. Save user message
    user_message = Message(
        conversation_id=session_id,
        role="user",
        content=request.message
    )

    db.add(user_message)
    db.commit()

    # 4. Stream Gemini response
    def generate():
        full_response = ""

        try:
            for chunk in stream_response(request.message):
                full_response += chunk
                yield chunk

        except Exception:
            yield "\nAI response generation failed."

        finally:
            if full_response:
                assistant_message = Message(
                    conversation_id=session_id,
                    role="assistant",
                    content=full_response
                )

                db.add(assistant_message)
                db.commit()

    return StreamingResponse(
        generate(),
        media_type="text/plain"
    )