"""Project settings shared by the recommendation agents and research tools."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCAL_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class Settings(BaseModel):
    model_config = ConfigDict(
        frozen=True, str_strip_whitespace=True, validate_default=True, hide_input_in_errors=True,
    )

    llm_base_url: str = ""
    llm_model: str = ""
    llm_api_key: str = Field(default="", repr=False)
    hf_endpoint: str = "https://huggingface.co"
    hf_token: str = Field(default="", repr=False)
    arxiv_api_url: str = "https://export.arxiv.org/api/query"
    arxiv_min_interval: float = Field(default=3.0, ge=0, le=300)
    embedding_mode: Literal["local", "api"] = "local"
    embedding_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = Field(default="", repr=False)
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    chroma_collection: str = Field(default="model_evidence", min_length=1)
    http_timeout: float = Field(default=20.0, gt=0, le=300)
    max_source_bytes: int = Field(default=8 * 1024 * 1024, gt=0, le=64 * 1024 * 1024)
    chunk_size: int = Field(default=1400, gt=0, le=8000)
    chunk_overlap: int = Field(default=180, ge=0)
    max_chunks: int = Field(default=192, ge=1, le=1024)
    max_model_replans: int = Field(default=1, ge=0, le=3)
    max_evidence_replans: int = Field(default=1, ge=0, le=3)

    @field_validator("llm_base_url", "embedding_base_url", "hf_endpoint", "arxiv_api_url")
    @classmethod
    def normalize_endpoint(cls, value: str, info: ValidationInfo) -> str:
        if not value and info.field_name in {"embedding_base_url", "llm_base_url"}:
            return ""
        parsed = urlsplit(value)
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or any(char.isspace() for char in value)):
            raise ValueError("인증정보와 쿼리 문자열이 없는 HTTP(S) 주소를 입력하세요.")
        parsed.port  # Reject malformed port values before passing the URL to an SDK.
        value = value.rstrip("/")
        if info.field_name == "llm_base_url":
            return value.removesuffix("/chat/completions")
        if info.field_name == "embedding_base_url":
            return value.removesuffix("/embeddings")
        return value

    @field_validator("chroma_path")
    @classmethod
    def project_relative_storage(cls, path: Path) -> Path:
        return (PROJECT_ROOT / path.expanduser()).resolve()

    @model_validator(mode="after")
    def check_chunk_overlap(self):
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP은 CHUNK_SIZE보다 작아야 합니다.")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Read project-local .env values with explicit process variables taking precedence."""
    values = {**dotenv_values(PROJECT_ROOT / ".env"), **os.environ}
    return Settings.model_validate({
        field: values[field.upper()] for field in Settings.model_fields
        if values.get(field.upper()) is not None
    })
