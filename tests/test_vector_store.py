import shutil
from app.services.vector_store import VectorStoreService


def test_vector_store_crud(tmp_path):
    """Test VectorStoreService insert, search, list, and delete operations."""
    db_dir = str(tmp_path / "chroma_test")
    store = VectorStoreService(db_path=db_dir, collection_name="test_collection")

    chunks = [
        {
            "chunk_id": "doc1_c1",
            "document_id": "doc1",
            "page_number": 1,
            "text": "Artificial Intelligence is transforming business operations."
        },
        {
            "chunk_id": "doc1_c2",
            "document_id": "doc1",
            "page_number": 2,
            "text": "Machine Learning algorithms find patterns in high dimensional data."
        }
    ]
    embeddings = [
        [0.1] * 384,
        [0.9] * 384
    ]

    # 1. Add Documents
    store.add_documents(chunks, embeddings)

    # 2. Search
    results = store.search(query_embedding=[0.1] * 384, k=2)
    assert len(results) == 2
    assert results[0]["chunk_id"] == "doc1_c1"

    # 3. List
    docs_list = store.list_documents()
    assert len(docs_list) == 1
    assert docs_list[0]["document_id"] == "doc1"
    assert docs_list[0]["chunk_count"] == 2

    # 4. Delete
    deleted = store.delete_document("doc1")
    assert deleted == 2

    post_delete_list = store.list_documents()
    assert len(post_delete_list) == 0
