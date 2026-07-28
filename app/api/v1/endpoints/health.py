from fastapi import APIRouter
from app.config import settings

router = APIRouter()


@router.get(
    "/health",
    summary="Health Check",
    description="Returns service status and currently configured Groq model name."
)
async def health_check():
    """
    Health check endpoint returning system status and active configuration.
    """
    return {
        "status": "healthy",
        "provider": "Groq",
        "configured_model": settings.MODEL_NAME,
        "api_base_url": settings.API_BASE_URL
    }
