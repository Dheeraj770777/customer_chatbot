from fastapi import APIRouter

from app.dependencies import get_rag_engine
from app.models.schemas import ChatRequest, ChatResponse, HealthResponse

router = APIRouter(tags=["chat"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    engine = get_rag_engine()
    return HealthResponse(status="ok", data_loaded=engine.data_loaded, chunks=engine.chunk_count)


@router.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    engine = get_rag_engine()
    answer, snippets = engine.answer(payload.question, payload.history)
    return ChatResponse(answer=answer, context_used=snippets)


@router.post("/reload")
def reload_knowledge() -> dict[str, str | int | bool]:
    engine = get_rag_engine()
    engine.refresh_knowledge()
    return {
        "status": "reloaded",
        "data_loaded": engine.data_loaded,
        "chunks": engine.chunk_count,
    }
