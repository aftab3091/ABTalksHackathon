from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "AI Technical Interview Agent"
    VERSION: str = "2.0.0"
    DEBUG: bool = True

    # Requirements: Minimum 8 questions, at least 4 topics
    MIN_QUESTIONS: int = 8
    TOPICS: List[str] = ["RAG", "Vector DB", "Prompt Engineering", "Agents"]

    # API Keys & Credentials
    BREETH_API_KEY: str = ""
    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    MODEL_NAME: str = "gemini-2.5-flash"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )


settings = Settings()
