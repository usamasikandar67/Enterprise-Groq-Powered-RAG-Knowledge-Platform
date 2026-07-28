import uuid
from typing import List, Dict, Any
from app.config import settings
from app.core.logging_config import logger


class TextChunker:
    """
    Recursive Text Splitter service for chunking extracted PDF text into
    overlapping windows while preserving document and page references.
    """

    def __init__(self, chunk_size: int = settings.CHUNK_SIZE, chunk_overlap: int = settings.CHUNK_OVERLAP):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text_recursively(self, text: str) -> List[str]:
        """Recursive text splitting logic matching chunk_size and chunk_overlap."""
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        # Find best separator
        selected_sep = ""
        for sep in self.separators:
            if sep in text:
                selected_sep = sep
                break

        if not selected_sep:
            # Fallback to hard character slicing
            chunks = []
            start = 0
            while start < len(text):
                end = min(start + self.chunk_size, len(text))
                chunks.append(text[start:end])
                start += self.chunk_size - self.chunk_overlap
            return chunks

        splits = text.split(selected_sep)
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_len = 0

        for split in splits:
            split_len = len(split) + len(selected_sep)
            if current_len + split_len > self.chunk_size and current_chunk:
                joined_chunk = selected_sep.join(current_chunk).strip()
                if joined_chunk:
                    chunks.append(joined_chunk)

                # Maintain overlap
                overlap_len = 0
                new_current = []
                for prev in reversed(current_chunk):
                    if overlap_len + len(prev) <= self.chunk_overlap:
                        new_current.insert(0, prev)
                        overlap_len += len(prev)
                    else:
                        break
                current_chunk = new_current
                current_len = sum(len(x) + len(selected_sep) for x in current_chunk)

            current_chunk.append(split)
            current_len += split_len

        if current_chunk:
            final_chunk = selected_sep.join(current_chunk).strip()
            if final_chunk:
                chunks.append(final_chunk)

        return chunks

    def create_chunks(self, pages: List[Dict[str, Any]], document_id: str) -> List[Dict[str, Any]]:
        """
        Convert extracted page text data into structured chunks.

        Args:
            pages: List of page dictionaries [{'page_number': int, 'text': str}].
            document_id: Unique string identifier for the document.

        Returns:
            List of chunk dictionaries:
            [{
                'chunk_id': str,
                'document_id': str,
                'page_number': int,
                'text': str
            }]
        """
        all_chunks: List[Dict[str, Any]] = []
        chunk_counter = 0

        for page in pages:
            page_number = page.get("page_number", 1)
            text = page.get("text", "")

            if not text:
                continue

            raw_chunks = self._split_text_recursively(text)
            for raw_text in raw_chunks:
                if not raw_text.strip():
                    continue

                chunk_counter += 1
                chunk_id = f"{document_id}_c{chunk_counter}"
                all_chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "page_number": page_number,
                    "text": raw_text.strip()
                })

        logger.info(f"Created {len(all_chunks)} text chunks for document_id={document_id}.")
        return all_chunks
