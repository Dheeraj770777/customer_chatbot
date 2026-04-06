from functools import lru_cache

from app.core.config import get_settings
from app.services.document_store import DocumentStore
from app.services.rag_engine import RAGEngine


@lru_cache
def get_rag_engine() -> RAGEngine:
    settings = get_settings()
    store = DocumentStore(
        data_path=settings.data_path,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    engine = RAGEngine(settings=settings, store=store)
    engine.initialize()
    return engine
