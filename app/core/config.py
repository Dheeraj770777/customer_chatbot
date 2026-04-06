from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Customer Support Chatbot"
    app_version: str = "1.0.0"

    data_file: str = "data.txt"
    chunk_size: int = 450
    chunk_overlap: int = 80
    top_k: int = 3

    llm_provider: str = "google"
    google_api_key: str = ""
    google_model: str = "gemini-1.5-flash"
    google_api_base: str = "https://generativelanguage.googleapis.com/v1beta"

    max_new_tokens: int = 192
    temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    request_timeout_seconds: int = 60

    @property
    def project_root(self) -> Path:
        return Path(__file__).resolve().parents[2]

    @property
    def data_path(self) -> Path:
        return self.project_root / self.data_file


@lru_cache
def get_settings() -> Settings:
    return Settings()
