import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# Load .env file explicitly
load_dotenv(override=True)


class Settings(BaseSettings):
    """
    Application Settings loaded from environment variables or .env file.
    """
    # LLM Settings
    GROQ_API_KEY: str = Field(default="", description="Groq API key")
    MODEL_NAME: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model name to use for chat completions"
    )
    API_BASE_URL: str = Field(
        default="http://localhost:8000",
        description="Base URL for the application API"
    )

    # RAG Pipeline Settings
    CHUNK_SIZE: int = Field(default=1000, description="Text chunk size in characters")
    CHUNK_OVERLAP: int = Field(default=200, description="Overlap between consecutive text chunks")
    TOP_K: int = Field(default=5, description="Number of top relevant chunks to retrieve")
    VECTOR_DB_PATH: str = Field(default="./data/chroma", description="Path for persistent ChromaDB storage")
    EMBEDDING_MODEL: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="HuggingFace model for generating embeddings"
    )
    UPLOAD_FOLDER: str = Field(default="./data/uploads", description="Directory to store uploaded files")
    MAX_FILE_SIZE: int = Field(default=52428800, description="Max allowed file size in bytes (50MB)")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


# Instantiate global settings singleton
settings = Settings()
