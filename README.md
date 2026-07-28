# Enterprise Groq-Powered RAG Platform

A production-ready, modular Retrieval-Augmented Generation (RAG) backend architecture built with **FastAPI**, **Groq SDK**, **PyMuPDF**, **SentenceTransformers**, and **ChromaDB**.

The platform enables high-speed, cost-effective document search and conversational AI with strict source citations and zero vendor lock-in.

---

## 🌟 Key Features

- **Exclusive Groq SDK Integration**: Pure Groq Python SDK integration (`GroqProvider`) with zero-code model switching via environment variables (`MODEL_NAME=llama-3.3-70b-versatile`).
- **PDF Document Processing**: Fast page-by-page extraction using PyMuPDF (`fitz`), handling encrypted, scanned, empty, or multi-page PDF documents.
- **Recursive Character Chunking**: Context-preserving text splitter maintaining `chunk_id`, `document_id`, `page_number`, and text (1000 size, 200 overlap).
- **Free Local Embedding Generation**: Dense vector embeddings computed using `SentenceTransformers` (`BAAI/bge-small-en-v1.5`) with batch processing and memory caching.
- **Persistent Vector Database**: Persistent local ChromaDB vector store for cosine similarity indexing.
- **Semantic Retrieval**: Top-K retriever with similarity score ranking.
- **Ground Truth RAG Prompting**: System prompt enforcing answers based strictly on retrieved context, returning verifiable page-level citations.
- **Complete Document Management APIs**: PDF file upload (`POST /upload`), listing (`GET /documents`), metadata inspection (`GET /documents/{id}`), and document deletion (`DELETE /documents/{id}`).
- **Interactive Dark-Mode UI**: Built-in glassmorphism web chat and PDF upload interface accessible at `/chat-ui/`.

---

## 🏗 System Architecture & Flow

```text
[User PDF Upload] ──> [PyMuPDF Page Extractor] ──> [Recursive Text Splitter (1000/200)]
                                                                │
                                                                ▼
                                                 [SentenceTransformers (BGE Embeddings)]
                                                                │
                                                                ▼
                                                 [ChromaDB Persistent Vector Store]
                                                                │
 ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ──┼── ── ── ── ── ── ── ── ── ── ── ── ── ── ── ── 
                                                                │ (Query Phase)
                                                                ▼
[User Question] ──> [Query Vectorization] ──> [Top-K Semantic Retriever]
                                                          │
                                                          ▼
[Answer + Citations] <── [Groq LLM] <── [RAG Prompt Builder (Context + Strict System Prompt)]
```

---

## 📂 Project Directory Structure

```text
/Users/d-23-10623/Desktop/RAG/
├── .env                       # Environment credentials & RAG configuration
├── .env.example               # Template for environment settings
├── .gitignore                 # Git ignore configuration
├── requirements.txt           # Python dependencies manifest
├── main.py                    # FastAPI application entry point
├── README.md                  # Project documentation
├── app/
│   ├── config.py              # Pydantic BaseSettings & dotenv loader
│   ├── api/
│   │   ├── middlewares/
│   │   │   └── auth.py        # Authentication middleware hook
│   │   └── v1/
│   │       ├── router.py      # Aggregated API v1 router
│   │       └── endpoints/
│   │           ├── chat.py    # POST /chat (RAG Chat with Citations)
│   │           ├── documents.py # GET /documents, GET /documents/{id}, DELETE /documents/{id}
│   │           ├── health.py  # GET /api/v1/health
│   │           └── upload.py  # POST /upload (PDF ingestion & indexing)
│   ├── core/
│   │   ├── exceptions.py      # Custom exception classes & FastAPI handlers
│   │   └── logging_config.py  # Structured logging configuration
│   ├── llm/
│   │   ├── base.py            # Abstract BaseLLMProvider interface
│   │   └── groq_provider.py   # Groq SDK provider implementation
│   ├── prompts/
│   │   └── builder.py         # PromptBuilder for RAG system prompts
│   ├── schemas/
│   │   ├── chat.py            # ChatRequest, ChatResponse, Citation Pydantic models
│   │   └── document.py        # UploadResponse, DocumentDetailResponse models
│   ├── services/
│   │   ├── chunker.py         # Recursive text splitter service
│   │   ├── embedding_service.py # SentenceTransformers embedding generator & cache
│   │   ├── memory_service.py  # Conversation memory service
│   │   ├── pdf_processor.py   # PyMuPDF text & page extractor
│   │   ├── rag_pipeline.py    # Master RAG pipeline orchestrator
│   │   ├── retriever.py       # Top-K semantic retriever
│   │   └── vector_store.py    # ChromaDB persistent store connector
│   └── static/
│       └── index.html         # Interactive dark-mode web chat & PDF upload UI
├── data/                      # Persistent storage
│   ├── chroma/                # ChromaDB vector store
│   └── uploads/               # Uploaded PDF files & metadata registry
└── tests/                     # Automated unit and integration test suite
    ├── test_chat_service.py
    ├── test_chunker.py
    ├── test_embedding_service.py
    ├── test_groq_provider.py
    ├── test_pdf_processor.py
    ├── test_rag_pipeline.py
    └── test_vector_store.py
```

---

## 🛠 Tech Stack

- **Framework**: FastAPI (Python 3.12)
- **Server**: Uvicorn
- **LLM SDK**: Official Groq Python SDK (`groq`)
- **Default LLM Model**: `llama-3.3-70b-versatile` (configurable to `llama-3.1-8b-instant`, `gpt-oss-20b`, `gpt-oss-120b`, `qwen/qwen3-32b`)
- **PDF Extraction**: PyMuPDF (`fitz`)
- **Embedding Model**: `BAAI/bge-small-en-v1.5` via `sentence-transformers`
- **Vector DB**: ChromaDB
- **Data Validation**: Pydantic v2 & Pydantic-Settings
- **Test Framework**: Pytest & Pytest-Asyncio

---

## 🚀 Quick Start Guide

### 1. Prerequisites

Ensure Python 3.12 is installed on your system.

```bash
python3.12 --version
```

### 2. Environment Setup

Clone the repository and create a virtual environment:

```bash
git clone <repository_url>
cd RAG
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure `.env` File

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=your_actual_groq_api_key
MODEL_NAME=llama-3.3-70b-versatile
API_BASE_URL=http://localhost:8000
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
VECTOR_DB_PATH=./data/chroma
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
UPLOAD_FOLDER=./data/uploads
MAX_FILE_SIZE=52428800
```

### 4. Run Application

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive interfaces available at:
- **Web Chat & Upload UI**: [http://localhost:8000/chat-ui/](http://localhost:8000/chat-ui/)
- **Swagger OpenAPI Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 📑 API Endpoints Reference

### 1. Upload PDF Documents (`POST /upload`)

Upload single or multiple PDF documents for automated background text extraction, chunking, embedding generation, and ChromaDB vector indexing.

```bash
curl -X POST "http://localhost:8000/upload" \
     -F "files=@/path/to/document.pdf"
```

**Example Response:**
```json
[
  {
    "document_id": "e7f2a5ad-fce1-448d-bd36-1c7fbce8c65c",
    "filename": "document.pdf",
    "pages": 15,
    "chunk_count": 32,
    "status": "indexed"
  }
]
```

---

### 2. RAG Chat Query (`POST /chat`)

Submit questions. The pipeline retrieves relevant document chunks, constructs a grounded prompt, queries Groq Llama, and returns the response with page citations.

```bash
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{
           "message": "What is the return policy?",
           "temperature": 0.3
         }'
```

**Example Response:**
```json
{
  "response": "Items can be returned within 30 days of purchase if unused.",
  "model": "llama-3.3-70b-versatile",
  "citations": [
    {
      "document_id": "e7f2a5ad-fce1-448d-bd36-1c7fbce8c65c",
      "source_name": "Document e7f2a5ad...",
      "page_number": 3,
      "content": "Return Policy: Items can be returned within 30 days of purchase...",
      "score": 0.8125
    }
  ]
}
```

---

### 3. List Indexed Documents (`GET /documents`)

Retrieve metadata list for all indexed PDF documents.

```bash
curl -X GET "http://localhost:8000/documents"
```

**Example Response:**
```json
{
  "total": 1,
  "documents": [
    {
      "document_id": "e7f2a5ad-fce1-448d-bd36-1c7fbce8c65c",
      "filename": "document.pdf",
      "pages": 15,
      "chunk_count": 32,
      "upload_date": "2026-07-28T20:43:31.310841+00:00",
      "status": "indexed"
    }
  ]
}
```

---

### 4. Delete Document (`DELETE /documents/{id}`)

Deletes document file from disk and purges all vector embeddings from ChromaDB.

```bash
curl -X DELETE "http://localhost:8000/documents/e7f2a5ad-fce1-448d-bd36-1c7fbce8c65c"
```

**Example Response:**
```json
{
  "message": "Document 'e7f2a5ad-fce1-448d-bd36-1c7fbce8c65c' successfully deleted.",
  "purged_chunks": 32
}
```

---

### 5. Health Check (`GET /api/v1/health`)

```bash
curl -X GET "http://localhost:8000/api/v1/health"
```

**Example Response:**
```json
{
  "status": "healthy",
  "provider": "Groq",
  "configured_model": "llama-3.3-70b-versatile",
  "api_base_url": "http://localhost:8000"
}
```

---

## 🧪 Running Automated Tests

Run the complete test suite using Pytest:

```bash
pytest
```

**Test Output:**
```text
======================== 14 passed in 5.34s ========================
```

---

## 🛡 License

Distributed under the MIT License. See `LICENSE` for more information.
