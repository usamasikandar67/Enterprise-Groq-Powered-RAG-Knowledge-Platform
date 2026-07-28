from typing import List, Dict
# pyrefly: ignore [missing-import]
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.core.exceptions import EmbeddingError
from app.core.logging_config import logger


class EmbeddingService:
    """
    Embedding Service utilizing SentenceTransformers with BAAI/bge model series.
    Provides batch embedding generation and in-memory caching for performance optimization.
    """

    _instance = None

    def __new__(cls, *args, **kwargs):
        """Singleton pattern to avoid reloading heavy embedding model weights into memory."""
        if cls._instance is None:
            cls._instance = super(EmbeddingService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        if self._initialized:
            return

        self.model_name = model_name
        self.cache: Dict[str, List[float]] = {}
        logger.info(f"Loading SentenceTransformers embedding model '{self.model_name}'...")

        try:
            self.model = SentenceTransformer(self.model_name)
            self._initialized = True
            logger.info("Embedding model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load embedding model '{self.model_name}': {str(e)}")
            raise EmbeddingError(f"Embedding model initialization failed: {str(e)}") from e

    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate vector embeddings for a list of text strings with caching and batch processing.

        Args:
            texts: List of text strings to embed.
            batch_size: Batch size for model encoding.

        Returns:
            List of float vector embeddings.
        """
        if not texts:
            return []

        embeddings: List[List[float]] = [[] for _ in range(len(texts))]
        uncached_indices: List[int] = []
        uncached_texts: List[str] = []

        # Check cache
        for idx, text in enumerate(texts):
            if text in self.cache:
                embeddings[idx] = self.cache[text]
            else:
                uncached_indices.append(idx)
                uncached_texts.append(text)

        # Generate embeddings for uncached texts
        if uncached_texts:
            try:
                encoded = self.model.encode(
                    uncached_texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    normalize_embeddings=True
                )

                # Standardize 2D list output structure
                if hasattr(encoded, "shape"):
                    if len(encoded.shape) == 1:
                        raw_encoded = [encoded.tolist()]
                    else:
                        raw_encoded = encoded.tolist()
                elif isinstance(encoded, list):
                    if encoded and isinstance(encoded[0], (int, float)):
                        raw_encoded = [encoded]
                    else:
                        raw_encoded = encoded
                else:
                    raw_encoded = [list(encoded)]

                for idx_in_uncached, item in enumerate(raw_encoded):
                    if hasattr(item, "tolist"):
                        float_vec = [float(x) for x in item.tolist()]
                    elif isinstance(item, (list, tuple)):
                        float_vec = [float(x) for x in item]
                    else:
                        float_vec = [float(item)]

                    original_idx = uncached_indices[idx_in_uncached]
                    text = uncached_texts[idx_in_uncached]

                    self.cache[text] = float_vec
                    embeddings[original_idx] = float_vec
            except Exception as e:
                logger.error(f"Embedding generation error: {str(e)}")
                raise EmbeddingError(f"Error encoding texts to vector embeddings: {str(e)}") from e

        return embeddings

    def embed_query(self, query: str) -> List[float]:
        """Generate embedding vector for a single search query."""
        results = self.embed_texts([query])
        return results[0] if results else []
