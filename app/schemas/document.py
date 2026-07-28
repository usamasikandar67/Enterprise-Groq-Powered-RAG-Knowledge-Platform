from typing import List, Optional
from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response returned by POST /upload endpoint."""
    document_id: str = Field(..., description="Unique document ID assigned")
    filename: str = Field(..., description="Original filename of uploaded PDF")
    pages: int = Field(..., description="Number of pages extracted")
    chunk_count: Optional[int] = Field(None, description="Number of chunks created and indexed")
    status: str = Field("indexed", description="Indexing status ('indexed', 'failed', 'processing')")


class DocumentDetailResponse(BaseModel):
    """Detailed metadata for an indexed document."""
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Filename of the uploaded document")
    pages: int = Field(..., description="Total pages in PDF")
    chunk_count: int = Field(..., description="Total indexed text chunks")
    upload_date: str = Field(..., description="Timestamp of document upload")
    status: str = Field("indexed", description="Indexing status")


class DocumentListResponse(BaseModel):
    """Response containing list of all indexed documents."""
    total: int = Field(..., description="Total document count")
    documents: List[DocumentDetailResponse] = Field(..., description="List of document metadata items")
