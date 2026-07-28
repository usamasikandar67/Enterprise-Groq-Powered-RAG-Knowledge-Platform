from fastapi import HTTPException, status, Request
from fastapi.responses import JSONResponse


class BaseRAGException(Exception):
    """Base exception for application errors."""
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)


class LLMProviderError(BaseRAGException):
    """Raised when an error occurs while communicating with the LLM Provider."""
    pass


class ConfigurationError(BaseRAGException):
    """Raised when mandatory application settings/config are missing or invalid."""
    pass


class PDFProcessingError(BaseRAGException):
    """Raised when PDF parsing, reading, or extraction fails."""
    pass


class EmbeddingError(BaseRAGException):
    """Raised when vector embedding generation fails."""
    pass


class VectorDBError(BaseRAGException):
    """Raised when vector database operations fail."""
    pass


class DocumentNotFoundError(BaseRAGException):
    """Raised when requested document ID is not found."""
    pass


class FileValidationError(BaseRAGException):
    """Raised when uploaded file fails type or size validation."""
    pass


def llm_provider_exception_handler(request: Request, exc: LLMProviderError):
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": f"LLM Provider Error: {exc.message}"}
    )


def pdf_processing_exception_handler(request: Request, exc: PDFProcessingError):
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": f"PDF Processing Error: {exc.message}"}
    )


def document_not_found_exception_handler(request: Request, exc: DocumentNotFoundError):
    return JSONResponse(
        status_code=status.HTTP_404_NOT_FOUND,
        content={"detail": exc.message}
    )


def file_validation_exception_handler(request: Request, exc: FileValidationError):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": exc.message}
    )
