from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question")
    history: list[tuple[str, str]] = Field(default_factory=list, description="Recent chat turns")


class ChatResponse(BaseModel):
    answer: str
    context_used: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    data_loaded: bool
    chunks: int
