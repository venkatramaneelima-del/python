from app.llm import generate_response
from tenacity import RetryError

try:
    result = generate_response("Hello, how are you?")
    print("GEMINI SUCCESS!")
    print(result)

except RetryError as e:
    print("ACTUAL GEMINI ERROR:")
    print(repr(e.last_attempt.exception()))

except Exception as e:
    print("ERROR TYPE:", type(e).__name__)
    print("ERROR DETAILS:", repr(e))