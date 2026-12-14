from fastapi import FastAPI
from app.database import engine, Base
from app import models

app = FastAPI(title="Chat Application API")

Base.metadata.create_all(bind=engine)


@app.get("/")
def home():
    return {"message": "Chat Application API is running!"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}