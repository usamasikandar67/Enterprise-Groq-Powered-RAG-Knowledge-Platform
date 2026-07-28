from app.services.chunker import TextChunker


def test_text_chunker_basic():
    """Test TextChunker creates chunks respecting size limit and preserving metadata."""
    chunker = TextChunker(chunk_size=100, chunk_overlap=20)
    pages = [
        {"page_number": 1, "text": "This is page one text. " * 10},
        {"page_number": 2, "text": "This is page two text. " * 10}
    ]

    chunks = chunker.create_chunks(pages, document_id="doc123")

    assert len(chunks) > 0
    for chunk in chunks:
        assert chunk["document_id"] == "doc123"
        assert chunk["page_number"] in [1, 2]
        assert "chunk_id" in chunk
        assert len(chunk["text"]) <= 120  # Allows slight separator margin


def test_text_chunker_empty_pages():
    """Test TextChunker handles empty pages gracefully."""
    chunker = TextChunker()
    pages = [{"page_number": 1, "text": ""}, {"page_number": 2, "text": "   "}]
    chunks = chunker.create_chunks(pages, document_id="doc_empty")

    assert len(chunks) == 0
