"""Application configuration using environment-driven settings."""

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global settings for model serving and evaluation behavior."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = Field(default="Resume Intelligence LLM")
    app_version: str = Field(default="0.1.0")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8000)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")

    model_id: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct")
    model_path: str | None = Field(default=None)
    enable_local_inference: bool = Field(default=False)
    quantization: Literal["4bit", "8bit", "none"] = Field(default="4bit")
    max_new_tokens: int = Field(default=512)
    temperature: float = Field(default=0.1)
    top_p: float = Field(default=0.9)

    schema_match_threshold: float = Field(default=0.9)
    hallucination_fuzzy_threshold: int = Field(default=70)
    request_timeout_seconds: int = Field(default=60)


settings = Settings()
