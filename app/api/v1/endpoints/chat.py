from fastapi import APIRouter, Depends, HTTPException, status
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.rag_pipeline import RAGPipeline
from app.core.exceptions import LLMProviderError, ConfigurationError, VectorDBError, EmbeddingError
from app.core.logging_config import logger

router = APIRouter()


def get_rag_pipeline() -> RAGPipeline:
    """Dependency injector for RAGPipeline."""
    return RAGPipeline()


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="RAG Chat Query",
    description="Retrieves top-K semantic context chunks from ChromaDB, constructs RAG prompt, and queries Groq Llama model with page citations."
)
async def chat_endpoint(
    request: ChatRequest,
    rag_pipeline: RAGPipeline = Depends(get_rag_pipeline)
) -> ChatResponse:
    """
    POST /api/v1/chat route handler executing the complete RAG flow.
    """
    try:
        return rag_pipeline.chat_query(request)
    except ConfigurationError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Configuration error: {e.message}"
        )
    except VectorDBError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Vector Database Error: {e.message}"
        )
    except EmbeddingError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Embedding Generation Error: {e.message}"
        )
    except LLMProviderError as e:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Groq LLM Provider Error: {e.message}"
        )
    except Exception as e:
        logger.error(f"Unexpected exception in /chat endpoint: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error: {str(e)}"
        )
