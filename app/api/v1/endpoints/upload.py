import os
import uuid
import datetime
import json
from typing import List
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from app.config import settings
from app.schemas.document import UploadResponse
from app.services.rag_pipeline import RAGPipeline
from app.core.exceptions import FileValidationError, PDFProcessingError
from app.core.logging_config import logger

router = APIRouter()
rag_pipeline = RAGPipeline()

# Registry file for document metadata persistence
METADATA_FILE = os.path.join(settings.UPLOAD_FOLDER, "metadata.json")


def load_metadata_registry() -> dict:
    if os.path.exists(METADATA_FILE):
        try:
            with open(METADATA_FILE, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_metadata_registry(registry: dict):
    os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
    with open(METADATA_FILE, "w") as f:
        json.dump(registry, f, indent=2)


@router.post(
    "/upload",
    response_model=List[UploadResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Upload PDF Documents",
    description="Accepts PDF files, validates size/type, extracts text, chunks, embeds, and indexes into ChromaDB."
)
async def upload_documents(
    files: List[UploadFile] = File(..., description="PDF files to upload and index")
) -> List[UploadResponse]:
    """
    POST /upload handler for single or multiple PDF file upload and RAG indexing.
    """
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No files provided for upload."
        )

    os.makedirs(settings.UPLOAD_FOLDER, exist_ok=True)
    results: List[UploadResponse] = []
    registry = load_metadata_registry()

    for file in files:
        # 1. Validate File Type
        if not file.filename.lower().endswith(".pdf"):
            logger.error(f"File validation failed: '{file.filename}' is not a PDF.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid file type for '{file.filename}'. Only PDF files are supported."
            )

        # 2. Save file & Validate File Size
        document_id = str(uuid.uuid4())
        safe_filename = f"{document_id}_{file.filename}"
        saved_file_path = os.path.join(settings.UPLOAD_FOLDER, safe_filename)

        try:
            content = await file.read()
            if len(content) > settings.MAX_FILE_SIZE:
                logger.error(f"File '{file.filename}' exceeds max size of {settings.MAX_FILE_SIZE} bytes.")
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"File '{file.filename}' exceeds maximum allowed size of {settings.MAX_FILE_SIZE // (1024*1024)}MB."
                )

            with open(saved_file_path, "wb") as f:
                f.write(content)
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error saving uploaded file '{file.filename}': {str(e)}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to save file '{file.filename}': {str(e)}"
            )

        # 3. RAG Ingestion Pipeline (PDF Extract -> Chunk -> Embed -> ChromaDB Index)
        try:
            index_metadata = rag_pipeline.process_and_index_pdf(
                file_path=saved_file_path,
                document_id=document_id
            )

            upload_date = datetime.datetime.now(datetime.timezone.utc).isoformat()

            # Record metadata in registry
            registry[document_id] = {
                "document_id": document_id,
                "filename": file.filename,
                "saved_filename": safe_filename,
                "file_path": saved_file_path,
                "pages": index_metadata["pages"],
                "chunk_count": index_metadata["chunk_count"],
                "upload_date": upload_date,
                "status": "indexed"
            }

            save_metadata_registry(registry)

            results.append(
                UploadResponse(
                    document_id=document_id,
                    filename=file.filename,
                    pages=index_metadata["pages"],
                    chunk_count=index_metadata["chunk_count"],
                    status="indexed"
                )
            )
        except PDFProcessingError as pdf_err:
            if os.path.exists(saved_file_path):
                os.remove(saved_file_path)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Failed to process PDF '{file.filename}': {pdf_err.message}"
            )
        except Exception as err:
            if os.path.exists(saved_file_path):
                os.remove(saved_file_path)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error indexing PDF '{file.filename}': {str(err)}"
            )

    return results
