from unittest.mock import MagicMock, patch
import pytest
from app.services.embedding_service import EmbeddingService


@pytest.fixture(autouse=True)
def reset_embedding_service_singleton():
    """Reset singleton state between tests."""
    EmbeddingService._instance = None


@patch("app.services.embedding_service.SentenceTransformer")
def test_embedding_service_generation(mock_st):
    """Test EmbeddingService generates vector embeddings and uses caching."""
    mock_model = MagicMock()
    mock_st.return_value = mock_model
    mock_model.encode.return_value = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    service = EmbeddingService(model_name="BAAI/bge-small-en-v1.5")
    texts = ["Sample text 1", "Sample text 2"]

    embeddings = service.embed_texts(texts)

    assert len(embeddings) == 2
    assert len(embeddings[0]) == 3
    assert len(embeddings[1]) == 3


@patch("app.services.embedding_service.SentenceTransformer")
def test_embedding_service_cache_hit(mock_st):
    """Test EmbeddingService retrieves cached embeddings for duplicate inputs."""
    mock_model = MagicMock()
    mock_st.return_value = mock_model
    mock_model.encode.return_value = [[0.1, 0.2, 0.3]]

    service = EmbeddingService(model_name="BAAI/bge-small-en-v1.5")

    _ = service.embed_texts(["Duplicate query"])
    initial_call_count = mock_model.encode.call_count

    # Second call for same query should hit cache
    _ = service.embed_texts(["Duplicate query"])
    assert mock_model.encode.call_count == initial_call_count
