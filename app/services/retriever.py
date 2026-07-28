import time
from typing import List, Dict, Any, Optional
from app.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.core.logging_config import logger


class Retriever:
    """
    Semantic Retriever service combining EmbeddingService query encoding
    with VectorStoreService similarity search.
    """

    def __init__(
        self,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreService] = None
    ):
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStoreService()

    def retrieve(self, query: str, k: int = settings.TOP_K) -> List[Dict[str, Any]]:
        """
        Embed search query and retrieve top-K relevant document chunks.

        Args:
            query: User's prompt / search query string.
            k: Number of top chunks to retrieve (default: settings.TOP_K).

        Returns:
            List of matching chunk dicts with keys: text, score, page_number, document_id.
        """
        if not query or not query.strip():
            return []

        start_time = time.time()

        # 1. Generate query embedding
        query_vector = self.embedding_service.embed_query(query.strip())

        # 2. Similarity search in ChromaDB
        results = self.vector_store.search(query_embedding=query_vector, k=k)

        latency_ms = round((time.time() - start_time) * 1000, 2)
        logger.info(f"Retrieved {len(results)} chunks for query '{query[:30]}...' in {latency_ms}ms.")

        return results
