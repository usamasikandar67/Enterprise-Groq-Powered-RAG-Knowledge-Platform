import time
from typing import List, Dict, Any, Optional
from app.services.pdf_processor import PDFProcessor
from app.services.chunker import TextChunker
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStoreService
from app.services.retriever import Retriever
from app.prompts.builder import PromptBuilder
from app.llm.groq_provider import GroqProvider
from app.schemas.chat import ChatRequest, ChatResponse, Citation
from app.config import settings
from app.core.logging_config import logger


class RAGPipeline:
    """
    Complete RAG Pipeline orchestrator uniting document processing,
    embedding indexing, semantic retrieval, and Groq LLM inference.
    """

    def __init__(
        self,
        pdf_processor: Optional[PDFProcessor] = None,
        chunker: Optional[TextChunker] = None,
        embedding_service: Optional[EmbeddingService] = None,
        vector_store: Optional[VectorStoreService] = None,
        retriever: Optional[Retriever] = None,
        prompt_builder: Optional[PromptBuilder] = None,
        groq_provider: Optional[GroqProvider] = None,
    ):
        self.pdf_processor = pdf_processor or PDFProcessor()
        self.chunker = chunker or TextChunker()
        self.embedding_service = embedding_service or EmbeddingService()
        self.vector_store = vector_store or VectorStoreService()
        self.retriever = retriever or Retriever(
            embedding_service=self.embedding_service,
            vector_store=self.vector_store
        )
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.groq_provider = groq_provider or GroqProvider()

    def process_and_index_pdf(self, file_path: str, document_id: str) -> Dict[str, Any]:
        """
        Process a PDF document and index its chunks into ChromaDB.

        Args:
            file_path: Saved file path on disk.
            document_id: Unique document identifier.

        Returns:
            Dict metadata containing document_id, filename, total_pages, and chunk_count.
        """
        start_time = time.time()
        logger.info(f"Starting PDF processing and indexing for document_id={document_id}...")

        # 1. Extract text and metadata from PDF
        pdf_result = self.pdf_processor.process_pdf(file_path)
        pages = pdf_result["pages"]
        total_pages = pdf_result["total_pages"]

        # 2. Chunk extracted text
        chunks = self.chunker.create_chunks(pages=pages, document_id=document_id)
        if not chunks:
            logger.warning(f"No text extracted or chunked for document_id={document_id}.")
            return {
                "document_id": document_id,
                "filename": pdf_result["filename"],
                "pages": total_pages,
                "chunk_count": 0,
                "status": "indexed"
            }

        # 3. Generate embeddings for chunks
        chunk_texts = [c["text"] for c in chunks]
        embeddings = self.embedding_service.embed_texts(chunk_texts)

        # 4. Insert into ChromaDB
        self.vector_store.add_documents(chunks=chunks, embeddings=embeddings)

        elapsed = round(time.time() - start_time, 2)
        logger.info(f"Indexed document_id={document_id} ({total_pages} pages, {len(chunks)} chunks) in {elapsed}s.")

        return {
            "document_id": document_id,
            "filename": pdf_result["filename"],
            "pages": total_pages,
            "chunk_count": len(chunks),
            "status": "indexed"
        }

    def chat_query(self, request: ChatRequest) -> ChatResponse:
        """
        Execute full RAG chat query: Retrieve context -> Build RAG prompt -> Call Groq -> Return citations.

        Args:
            request: ChatRequest containing user prompt, history, temperature.

        Returns:
            ChatResponse containing model response, model name, and source citations.
        """
        start_time = time.time()
        query = request.message

        # 1. Semantic Retrieval
        retrieved_chunks = self.retriever.retrieve(query, k=settings.TOP_K)

        # 2. Format history if present
        history_dicts = None
        if request.history:
            history_dicts = [{"role": h.role, "content": h.content} for h in request.history]

        # 3. Construct RAG prompt messages
        messages = self.prompt_builder.build_rag_messages(
            user_query=query,
            retrieved_chunks=retrieved_chunks,
            history=history_dicts
        )

        # 4. Invoke Groq LLM Provider
        temperature = request.temperature if request.temperature is not None else 0.3
        llm_start = time.time()
        llm_response = self.groq_provider.generate_response(messages=messages, temperature=temperature)
        llm_latency_ms = round((time.time() - llm_start) * 1000, 2)

        # 5. Extract Source Citations
        citations: List[Citation] = []
        seen_citations = set()

        for chunk in retrieved_chunks:
            doc_id = chunk.get("document_id")
            page_num = chunk.get("page_number")
            key = (doc_id, page_num)
            if key not in seen_citations:
                seen_citations.add(key)
                citations.append(
                    Citation(
                        document_id=doc_id,
                        source_name=f"Document {doc_id[:8]}...",
                        content=chunk.get("text", "")[:150] + "...",
                        score=chunk.get("score"),
                        page_number=page_num
                    )
                )

        total_latency_ms = round((time.time() - start_time) * 1000, 2)
        logger.info(f"RAG Chat query processed in {total_latency_ms}ms (LLM: {llm_latency_ms}ms, Chunks: {len(retrieved_chunks)}).")

        return ChatResponse(
            response=llm_response,
            model=settings.MODEL_NAME,
            citations=citations
        )
