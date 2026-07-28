import os
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.config import settings
from app.api.v1.router import api_v1_router
from app.api.v1.endpoints import upload, documents, chat, health
from app.core.exceptions import (
    LLMProviderError,
    PDFProcessingError,
    DocumentNotFoundError,
    FileValidationError,
    llm_provider_exception_handler,
    pdf_processing_exception_handler,
    document_not_found_exception_handler,
    file_validation_exception_handler,
)

app = FastAPI(
    title="Production Groq RAG API",
    description="Enterprise Retrieval-Augmented Generation API powered by Groq LLMs, PyMuPDF, SentenceTransformers, and ChromaDB.",
    version="0.2.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Exception Handlers
app.add_exception_handler(LLMProviderError, llm_provider_exception_handler)
app.add_exception_handler(PDFProcessingError, pdf_processing_exception_handler)
app.add_exception_handler(DocumentNotFoundError, document_not_found_exception_handler)
app.add_exception_handler(FileValidationError, file_validation_exception_handler)

# Include v1 API router under /api/v1
app.include_router(api_v1_router, prefix="/api")

# Also mount root endpoints directly (/upload, /documents, /chat) for convenience
app.include_router(upload.router, tags=["PDF Upload"])
app.include_router(documents.router, tags=["Document Management"])
app.include_router(chat.router, tags=["Chat"])
app.include_router(health.router, tags=["Health"])

# Serve static web chat UI if available
static_dir = os.path.join(os.path.dirname(__file__), "app", "static")
if os.path.exists(static_dir):
    app.mount("/chat-ui", StaticFiles(directory=static_dir, html=True), name="static")


@app.get("/", summary="Root Endpoint")
async def root():
    return {
        "message": "Welcome to the Production Groq RAG API Platform",
        "chat_ui": "/chat-ui/",
        "docs": "/docs",
        "endpoints": {
            "upload_pdf": "/upload",
            "list_documents": "/documents",
            "chat_rag": "/chat",
            "health_check": "/api/v1/health"
        }
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
