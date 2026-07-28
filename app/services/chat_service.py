from typing import Optional, List, Dict
from app.llm.base import BaseLLMProvider
from app.llm.groq_provider import GroqProvider
from app.prompts.builder import PromptBuilder
from app.schemas.chat import ChatRequest, ChatResponse
from app.config import settings


class ChatService:
    """
    Chat Service orchestrates user queries, prompt building, and LLM provider calls.
    Decouples FastAPI routes from direct Groq SDK usage.
    """

    def __init__(
        self,
        provider: Optional[BaseLLMProvider] = None,
        prompt_builder: Optional[PromptBuilder] = None,
    ):
        """
        Initialize ChatService with optional provider and prompt builder.
        Defaults to GroqProvider and standard PromptBuilder.
        """
        self.provider = provider or GroqProvider()
        self.prompt_builder = prompt_builder or PromptBuilder()

    def process_chat(self, request: ChatRequest) -> ChatResponse:
        """
        Process incoming chat request and return formatted response.

        Args:
            request: ChatRequest containing user message, history, and params.

        Returns:
            ChatResponse containing model output, model name, and citations.
        """
        # Convert history Pydantic objects to list of dicts if present
        history_dicts: Optional[List[Dict[str, str]]] = None
        if request.history:
            history_dicts = [
                {"role": item.role, "content": item.content} for item in request.history
            ]

        # 1. Build messages using PromptBuilder
        messages = self.prompt_builder.build_messages(
            user_query=request.message,
            history=history_dicts,
            context=None,  # Extension point for future RAG context injection
        )

        # 2. Invoke Groq Provider
        temperature = request.temperature if request.temperature is not None else 0.3
        raw_response = self.provider.generate_response(
            messages=messages,
            temperature=temperature
        )

        # 3. Format and return response schema
        return ChatResponse(
            response=raw_response,
            model=settings.MODEL_NAME,
            citations=[]  # Placeholder for future RAG source citations
        )
