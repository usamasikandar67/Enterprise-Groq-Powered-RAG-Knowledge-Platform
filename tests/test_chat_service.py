import pytest
from unittest.mock import MagicMock
from app.services.chat_service import ChatService
from app.prompts.builder import PromptBuilder, RAG_SYSTEM_PROMPT
from app.schemas.chat import ChatRequest, ChatMessage


def test_prompt_builder_structure():
    """Test PromptBuilder constructs standard system prompt and user message."""
    builder = PromptBuilder()
    messages = builder.build_messages(user_query="What is 2+2?")

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == RAG_SYSTEM_PROMPT
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "What is 2+2?"


def test_prompt_builder_rag_context_injection():
    """Test PromptBuilder injects RAG context properly."""
    builder = PromptBuilder()
    context = "Pyramid was built in Giza."
    messages = builder.build_messages(user_query="Where is Pyramid?", context=context)

    assert "Context Information:" in messages[-1]["content"]
    assert "Pyramid was built in Giza." in messages[-1]["content"]


def test_chat_service_decoupling():
    """Test ChatService delegates request handling to BaseLLMProvider without direct SDK coupling."""
    mock_provider = MagicMock()
    mock_provider.generate_response.return_value = "Test response from LLM"

    service = ChatService(provider=mock_provider)
    request = ChatRequest(message="Tell me a joke", temperature=0.5)

    response = service.process_chat(request)

    assert response.response == "Test response from LLM"
    assert response.model == "llama-3.3-70b-versatile"
    mock_provider.generate_response.assert_called_once()
