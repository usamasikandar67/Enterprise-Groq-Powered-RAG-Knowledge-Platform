from fastapi import APIRouter
from app.api.v1.endpoints import chat, health, upload, documents

api_v1_router = APIRouter(prefix="/v1")

# Include endpoint routers in v1 router
api_v1_router.include_router(health.router, tags=["Health"])
api_v1_router.include_router(chat.router, tags=["Chat"])
api_v1_router.include_router(upload.router, tags=["PDF Upload"])
api_v1_router.include_router(documents.router, tags=["Document Management"])
