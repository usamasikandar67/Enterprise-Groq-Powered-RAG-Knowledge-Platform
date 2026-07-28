from typing import List, Optional
from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    """Represents a single message in a conversation thread."""
    role: str = Field(..., description="Role of the message author: 'system', 'user', or 'assistant'")
    content: str = Field(..., description="Content text of the message")


class Citation(BaseModel):
    """Schema for source citations in RAG responses."""
    document_id: Optional[str] = Field(None, description="Identifier of source document")
    source_name: Optional[str] = Field(None, description="File name or URI of source document")
    page_number: Optional[int] = Field(None, description="Page number of source document")
    content: str = Field(..., description="Excerpt content from source document")
    score: Optional[float] = Field(None, description="Relevance score of chunk")


class ChatRequest(BaseModel):
    """Payload for POST /api/v1/chat request."""
    message: str = Field(..., description="The user query or prompt")
    history: Optional[List[ChatMessage]] = Field(default=None, description="Optional conversation history")
    temperature: Optional[float] = Field(default=0.3, ge=0.0, le=2.0, description="Sampling temperature")


class ChatResponse(BaseModel):
    """Response returned by POST /api/v1/chat endpoint."""
    response: str = Field(..., description="Generated message response from LLM")
    model: str = Field(..., description="Name of the model used to generate response")
    citations: List[Citation] = Field(default_factory=list, description="Source citations for RAG responses")
