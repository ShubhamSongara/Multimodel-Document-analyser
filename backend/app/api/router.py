"""Central API router registration."""

from fastapi import APIRouter

from app.api.routes import auth, documents, health, workspaces

# Root-level operational routes (e.g., /health, /health/ready)
root_router = APIRouter()
root_router.include_router(health.router)

# Versioned business API router (mounted under settings.API_V1_PREFIX)
api_router = APIRouter()
api_router.include_router(auth.router)
api_router.include_router(workspaces.router)
api_router.include_router(documents.router)
