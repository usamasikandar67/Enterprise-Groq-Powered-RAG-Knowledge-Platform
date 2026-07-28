from abc import ABC, abstractmethod
from typing import List


class BaseEmbedder(ABC):
    """
    [PLACEHOLDER] Embeddings Generation Module Interface.
    
    Future implementations will compute dense vector embeddings for document chunks
    and queries (e.g. HuggingFace, sentence-transformers, FastEmbed).
    """

    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate vector embeddings for a list of text strings."""
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Generate vector embedding for a single user query."""
        pass
