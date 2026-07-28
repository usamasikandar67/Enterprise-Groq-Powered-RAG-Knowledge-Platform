import os
from typing import List
from fastapi import APIRouter, HTTPException, status
from app.schemas.document import DocumentDetailResponse, DocumentListResponse
from app.api.v1.endpoints.upload import load_metadata_registry, save_metadata_registry
from app.services.vector_store import VectorStoreService
from app.core.logging_config import logger

router = APIRouter()
vector_store = VectorStoreService()


@router.get(
    "/documents",
    response_model=DocumentListResponse,
    summary="List All Indexed Documents",
    description="Returns metadata list of all indexed PDF documents in the system."
)
async def list_documents() -> DocumentListResponse:
    """
    GET /documents handler.
    """
    registry = load_metadata_registry()
    doc_list: List[DocumentDetailResponse] = []

    for doc_id, data in registry.items():
        doc_list.append(
            DocumentDetailResponse(
                document_id=data["document_id"],
                filename=data["filename"],
                pages=data.get("pages", 0),
                chunk_count=data.get("chunk_count", 0),
                upload_date=data.get("upload_date", ""),
                status=data.get("status", "indexed")
            )
        )

    return DocumentListResponse(
        total=len(doc_list),
        documents=doc_list
    )


@router.get(
    "/documents/{document_id}",
    response_model=DocumentDetailResponse,
    summary="Get Document Metadata by ID",
    description="Retrieve detailed metadata for a specific indexed document."
)
async def get_document(document_id: str) -> DocumentDetailResponse:
    """
    GET /documents/{document_id} handler.
    """
    registry = load_metadata_registry()
    if document_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found."
        )

    data = registry[document_id]
    return DocumentDetailResponse(
        document_id=data["document_id"],
        filename=data["filename"],
        pages=data.get("pages", 0),
        chunk_count=data.get("chunk_count", 0),
        upload_date=data.get("upload_date", ""),
        status=data.get("status", "indexed")
    )


@router.delete(
    "/documents/{document_id}",
    status_code=status.HTTP_200_OK,
    summary="Delete Document",
    description="Deletes document file from disk and purges all its vector embeddings from ChromaDB."
)
async def delete_document(document_id: str):
    """
    DELETE /documents/{document_id} handler.
    """
    registry = load_metadata_registry()
    if document_id not in registry:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document with ID '{document_id}' not found."
        )

    doc_data = registry[document_id]
    saved_path = doc_data.get("file_path")

    # 1. Remove file from disk
    if saved_path and os.path.exists(saved_path):
        try:
            os.remove(saved_path)
            logger.info(f"Deleted file '{saved_path}' from disk.")
        except Exception as e:
            logger.error(f"Error removing file '{saved_path}': {str(e)}")

    # 2. Delete vectors from ChromaDB
    deleted_chunks = vector_store.delete_document(document_id=document_id)

    # 3. Remove from registry
    del registry[document_id]
    save_metadata_registry(registry)

    logger.info(f"Successfully deleted document '{document_id}' ({deleted_chunks} chunks purged).")

    return {
        "message": f"Document '{document_id}' successfully deleted.",
        "purged_chunks": deleted_chunks
    }
