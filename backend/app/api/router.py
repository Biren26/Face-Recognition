from fastapi import APIRouter

from app.api.routes import auth, health, monitoring_sessions

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(monitoring_sessions.router)
