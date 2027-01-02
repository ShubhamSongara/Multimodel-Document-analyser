"""Central API router registration."""

from fastapi import APIRouter

from app.api.routes import analytics, auth, chats, documents, health, rag, retrieval, workspaces

# Root-level operational routes (e.g., /health, /health/ready)
root_router = APIRouter()
root_router.include_router(health.router)

# Versioned business API router (mounted under settings.API_V1_PREFIX)
api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(workspaces.router)
api_router.include_router(documents.router)
api_router.include_router(retrieval.router)
api_router.include_router(rag.router)
api_router.include_router(analytics.router)
api_router.include_router(chats.router)
