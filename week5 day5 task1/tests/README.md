# AI Chat Application

A full-stack AI chat application built using FastAPI, PostgreSQL, Gemini API, HTML, CSS and JavaScript.

## Features

- API key authentication
- Create new chat sessions
- Session isolation
- Streaming AI responses
- Chat history storage
- Rate limiting (20 messages per hour)
- Stop generating button
- Responsive frontend

## Project Structure

```text
app/
    main.py
    auth.py
    database.py
    models.py
    schemas.py
    llm.py
    rate_limit.py

frontend/
    index.html
    style.css
    script.js

tests/
    test_auth.py
    test_sessions.py
    test_rate_limit.py
    test_streaming.py
    test_api_routes.py
    test_llm.py

.env.example
.gitignore
README.md
```

## Requirements

- Python 3.12
- PostgreSQL
- Gemini API key

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your `.env` file using `.env.example`.

## Run Backend

```bash
uvicorn app.main:app --reload
```

Open API documentation:

http://127.0.0.1:8000/docs

## Run Frontend

Open `frontend/index.html` using VS Code Live Server.

## Run Tests

```bash
pytest tests/ -v
```

## Coverage

```bash
pytest tests/ --cov=app --cov-report=term-missing
```

Current achieved coverage: 83%.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Home |
| POST | /register | Register user |
| GET | /profile | User profile |
| POST | /sessions | Create session |
| POST | /sessions/{session_id}/chat | Streaming chat |

## Security

- Keep API keys in environment variables.
- Never commit `.env` to GitHub.
- Use `.env.example` for configuration guidance.

## Author
Gangiredla Venkata Rama Neelima
