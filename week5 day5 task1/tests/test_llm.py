from unittest.mock import MagicMock, patch

from app import llm


def test_generate_response_success():
    fake_response = MagicMock()
    fake_response.text = "Python is a programming language"

    with patch.object(
        llm.client.models,
        "generate_content",
        return_value=fake_response
    ) as mock_generate:

        result = llm.generate_response("Tell me about Python")

    assert result == "Python is a programming language"
    mock_generate.assert_called_once_with(
        model=llm.MODEL,
        contents="Tell me about Python"
    )


def test_stream_response_success():
    chunks = [
        MagicMock(text="Hello "),
        MagicMock(text=None),
        MagicMock(text="Neelu!")
    ]

    with patch.object(
        llm.client.models,
        "generate_content_stream",
        return_value=iter(chunks)
    ):

        result = list(llm.stream_response("Hello"))

    assert result == ["Hello ", "Neelu!"]


def test_generate_response_api_error():
    with patch.object(
        llm.client.models,
        "generate_content",
        side_effect=Exception("API unavailable")
    ):

        try:
            llm.generate_response("Hello")
            assert False, "Expected API error"
        except Exception as error:
            assert str(error) == "API unavailable"