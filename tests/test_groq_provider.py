import pytest
from unittest.mock import MagicMock, patch
from app.llm.groq_provider import GroqProvider
from app.prompts.builder import PromptBuilder
from app.core.exceptions import ConfigurationError, LLMProviderError


def test_groq_provider_missing_api_key():
    """Test that missing API key raises ConfigurationError upon client access."""
    provider = GroqProvider(api_key="")
    with pytest.raises(ConfigurationError):
        _ = provider.client


@patch("app.llm.groq_provider.Groq")
def test_groq_provider_generate_response_success(mock_groq_cls):
    """Test successful response generation using mocked Groq SDK client."""
    # Setup mock Groq response
    mock_client = MagicMock()
    mock_groq_cls.return_value = mock_client
    
    mock_choice = MagicMock()
    mock_choice.message.content = "Mocked Groq response."
    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_response

    provider = GroqProvider(api_key="mock_key", model_name="llama-3.3-70b-versatile")
    messages = [{"role": "user", "content": "Hello"}]
    
    result = provider.generate_response(messages=messages, temperature=0.3)

    assert result == "Mocked Groq response."
    mock_client.chat.completions.create.assert_called_once_with(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.3
    )


@patch("app.llm.groq_provider.Groq")
def test_groq_provider_api_error_handling(mock_groq_cls):
    """Test that Groq API exceptions are wrapped in LLMProviderError."""
    mock_client = MagicMock()
    mock_groq_cls.return_value = mock_client
    mock_client.chat.completions.create.side_effect = Exception("API rate limit")

    provider = GroqProvider(api_key="mock_key")
    with pytest.raises(LLMProviderError) as exc_info:
        provider.generate_response(messages=[{"role": "user", "content": "Hi"}])
    
    assert "API rate limit" in str(exc_info.value)
