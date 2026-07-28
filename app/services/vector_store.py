import os
# pyrefly: ignore [missing-import]
import chromadb
from typing import List, Dict, Any, Optional
from app.config import settings
from app.core.exceptions import VectorDBError
from app.core.logging_config import logger


class VectorStoreService:
    """
    ChromaDB Vector Store implementation for persistent local vector indexing,
    similarity search, and document management.
    """

    def __init__(self, db_path: str = settings.VECTOR_DB_PATH, collection_name: str = "documents"):
        self.db_path = db_path
        self.collection_name = collection_name
        os.makedirs(self.db_path, exist_ok=True)

        try:
            self.client = chromadb.PersistentClient(path=self.db_path)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Initialized ChromaDB persistent client at '{self.db_path}' (collection: '{self.collection_name}').")
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {str(e)}")
            raise VectorDBError(f"Vector DB initialization error: {str(e)}") from e

    def add_documents(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]) -> None:
        """
        Add text chunks and corresponding vector embeddings to ChromaDB.

        Args:
            chunks: List of chunk dicts containing chunk_id, document_id, page_number, text.
            embeddings: List of embedding vectors matching chunks.
        """
        if not chunks or not embeddings:
            return

        if len(chunks) != len(embeddings):
            raise VectorDBError("Mismatch between chunk count and embedding count.")

        ids = [chunk["chunk_id"] for chunk in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [
            {
                "document_id": chunk["document_id"],
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"]
            }
            for chunk in chunks
        ]

        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            logger.info(f"Successfully inserted {len(chunks)} chunks into ChromaDB.")
        except Exception as e:
            logger.error(f"Error inserting chunks into ChromaDB: {str(e)}")
            raise VectorDBError(f"ChromaDB insert failed: {str(e)}") from e

    def search(self, query_embedding: List[float], k: int = settings.TOP_K) -> List[Dict[str, Any]]:
        """
        Execute cosine similarity search on ChromaDB.

        Args:
            query_embedding: Query embedding vector.
            k: Top-K matches to retrieve.

        Returns:
            List of matching records with text, score, page_number, document_id.
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"]
            )

            matches: List[Dict[str, Any]] = []

            if results and results.get("documents") and results["documents"][0]:
                docs = results["documents"][0]
                metas = results["metadatas"][0]
                distances = results["distances"][0]

                for i in range(len(docs)):
                    # Convert cosine distance to similarity score
                    dist = distances[i]
                    score = round(1.0 - dist, 4) if dist is not None else 0.0

                    matches.append({
                        "text": docs[i],
                        "score": score,
                        "page_number": metas[i].get("page_number"),
                        "document_id": metas[i].get("document_id"),
                        "chunk_id": metas[i].get("chunk_id")
                    })

            # Sort by relevance score descending
            matches.sort(key=lambda x: x["score"], reverse=True)
            return matches

        except Exception as e:
            logger.error(f"ChromaDB similarity search error: {str(e)}")
            raise VectorDBError(f"ChromaDB search failed: {str(e)}") from e

    def delete_document(self, document_id: str) -> int:
        """
        Delete all chunks associated with a document_id from ChromaDB.

        Returns:
            Count of chunks deleted.
        """
        try:
            # Find matching IDs
            get_res = self.collection.get(
                where={"document_id": document_id},
                include=["metadatas"]
            )

            ids_to_delete = get_res.get("ids", [])
            if ids_to_delete:
                self.collection.delete(ids=ids_to_delete)
                logger.info(f"Deleted {len(ids_to_delete)} chunks for document_id={document_id} from ChromaDB.")

            return len(ids_to_delete)
        except Exception as e:
            logger.error(f"Failed to delete document {document_id} from ChromaDB: {str(e)}")
            raise VectorDBError(f"ChromaDB delete failed: {str(e)}") from e

    def list_documents(self) -> List[Dict[str, Any]]:
        """
        Retrieve summary list of document_ids indexed in ChromaDB with chunk counts.
        """
        try:
            get_res = self.collection.get(include=["metadatas"])
            metas = get_res.get("metadatas", [])

            doc_counts: Dict[str, int] = {}
            for meta in metas:
                if meta and "document_id" in meta:
                    doc_id = meta["document_id"]
                    doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1

            return [
                {"document_id": doc_id, "chunk_count": count}
                for doc_id, count in doc_counts.items()
            ]
        except Exception as e:
            logger.error(f"Failed to list documents in ChromaDB: {str(e)}")
            raise VectorDBError(f"ChromaDB listing failed: {str(e)}") from e
