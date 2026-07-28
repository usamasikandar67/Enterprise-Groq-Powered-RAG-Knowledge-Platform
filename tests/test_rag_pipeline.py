import fitz
from unittest.mock import MagicMock
from app.services.rag_pipeline import RAGPipeline
from app.schemas.chat import ChatRequest


def test_rag_pipeline_end_to_end(tmp_path):
    """
    End-to-end integration test for full RAG workflow:
    1. Create sample PDF
    2. Process and index PDF into vector database
    3. Execute RAG chat query with mock Groq provider
    4. Verify response and page citations
    """
    # 1. Create PDF
    pdf_path = str(tmp_path / "sample_manual.pdf")
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "The warranty policy covers hardware defects for up to 2 years from purchase date.")
    doc.save(pdf_path)
    doc.close()

    # 2. Setup RAG Pipeline with mock Groq LLM Provider
    mock_groq = MagicMock()
    mock_groq.generate_response.return_value = "The warranty policy covers hardware defects for up to 2 years."

    pipeline = RAGPipeline(groq_provider=mock_groq)

    # 3. Index Document
    doc_id = "test_doc_001"
    index_res = pipeline.process_and_index_pdf(pdf_path, document_id=doc_id)

    assert index_res["status"] == "indexed"
    assert index_res["chunk_count"] > 0
    assert index_res["pages"] == 1

    # 4. Query RAG Pipeline
    request = ChatRequest(message="What does the warranty policy cover?", temperature=0.3)
    chat_res = pipeline.chat_query(request)

    assert chat_res.response == "The warranty policy covers hardware defects for up to 2 years."
    assert len(chat_res.citations) > 0
    assert chat_res.citations[0].document_id == doc_id
    assert chat_res.citations[0].page_number == 1
