import os
from typing import List, Dict, Any, Optional
from groq import Groq
from app.config import settings
from app.llm.base import BaseLLMProvider
from app.core.exceptions import LLMProviderError, ConfigurationError


class GroqProvider(BaseLLMProvider):
    """
    Groq LLM Provider implementation using the official Groq Python SDK.
    
    Dynamically loads GROQ_API_KEY and MODEL_NAME from application configuration.
    """

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        """
        Initialize the Groq client provider.
        """
        self._explicit_api_key = api_key
        self._explicit_model_name = model_name
        self._client: Optional[Groq] = None

    @property
    def api_key(self) -> str:
        if self._explicit_api_key is not None:
            return self._explicit_api_key
        return settings.GROQ_API_KEY or os.getenv("GROQ_API_KEY", "")

    @property
    def model_name(self) -> str:
        if self._explicit_model_name is not None:
            return self._explicit_model_name
        return settings.MODEL_NAME or os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")

    @property
    def client(self) -> Groq:
        """Lazy initialization of the official Groq client."""
        if self._client is None:
            current_key = self.api_key
            if not current_key:
                raise ConfigurationError("GROQ_API_KEY environment variable is not set.")
            self._client = Groq(api_key=current_key)
        return self._client

    def generate_response(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> str:
        """
        Generate a text response from the Groq API.

        Args:
            messages: List of message dictionaries [{'role': ..., 'content': ...}].
            temperature: Sampling temperature (default 0.3).
            max_tokens: Max tokens limit.
            **kwargs: Extra parameters to pass to client.chat.completions.create.

        Returns:
            Extracted text content from the Groq completion choice.
        """
        try:
            params: Dict[str, Any] = {
                "model": self.model_name,
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                params["max_tokens"] = max_tokens
                
            params.update(kwargs)

            response = self.client.chat.completions.create(**params)

            if not response.choices:
                raise LLMProviderError("No response choices returned from Groq API.")

            return response.choices[0].message.content or ""
        except ConfigurationError:
            raise
        except Exception as e:
            raise LLMProviderError(f"Error communicating with Groq API: {str(e)}") from e
