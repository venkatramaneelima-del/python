AI Chat Application

Project Overview

An AI-powered chat application built using FastAPI, Gemini API, PostgreSQL, HTML, CSS, and JavaScript.

Features

- User API key authentication
- Create multiple chat sessions
- AI-powered responses using Gemini
- Streaming chat responses
- Stop response generation
- Store conversations and messages in PostgreSQL
- Frontend chat interface

Technologies Used

- Python
- FastAPI
- Google Gemini API
- PostgreSQL
- SQLAlchemy
- HTML
- CSS
- JavaScript

Project Structure

week5_day5_task1/
├── app/
│   ├── main.py
│   ├── auth.py
│   ├── database.py
│   ├── models.py
│   ├── schemas.py
│   ├── llm.py
│   └── rate_limit.py
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── .env
└── README.md

Setup Instructions

1. Create and activate a Python virtual environment.
2. Install the required packages from "requirements.txt".
3. Configure database credentials and Gemini API key in ".env".
4. Start the FastAPI server:

uvicorn app.main:app --reload

5. Open the frontend using VS Code Live Server.

API Documentation

Open "http://127.0.0.1:8000/docs".

Security

Never upload ".env" or API keys to GitHub. Add ".env" and virtual environment folders to ".gitignore".