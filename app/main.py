from fastapi import FastAPI

from app.api.routes.chat import router as chat_router
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(title=settings.app_name, version=settings.app_version)
app.include_router(chat_router, prefix="/api")


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Customer chatbot API is running.",
        "docs": "/docs",
        "chat_endpoint": "/api/chat",
    }
