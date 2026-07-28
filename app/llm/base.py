from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseLLMProvider(ABC):
    """
    Abstract Base Class for LLM Providers.
    
    All LLM provider implementations must inherit from this class and
    implement the generate_response interface.
    """

    @abstractmethod
    def generate_response(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> str:
        """
        Generate a completion response for a given list of message objects.

        Args:
            messages: List of message dictionaries with 'role' and 'content' keys.
            temperature: Sampling temperature (default: 0.3).
            max_tokens: Optional maximum number of tokens to generate.
            **kwargs: Additional provider-specific parameters.

        Returns:
            The generated response string from the model.
        """
        pass
