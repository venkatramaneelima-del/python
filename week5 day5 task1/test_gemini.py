from app.llm import generate_response
from tenacity import RetryError

try:
    print("Testing Gemini API...")

    response = generate_response("Hello Gemini")

    print("SUCCESS!")
    print(response)

except RetryError as e:
    error = e.last_attempt.exception()

    print("\nACTUAL GEMINI ERROR:")
    print("Type:", type(error).__name__)
    print("Details:", str(error))
    print("Full error:", repr(error))

except Exception as e:
    print("\nERROR:")
    print(type(e).__name__)
    print(str(e))