"""Configuration management for the University Help-Desk Domain Chatbot."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


def _get_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None:
        return default
    stripped = raw.strip()
    return stripped if stripped else default


def _get_optional_str(name: str) -> str | None:
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass
class Settings:
    """Runtime settings loaded from environment variables and optional `.env` file."""

    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "llama3.2:3b"
    max_history_turns: int = 10
    gradio_server_port: int = 7860
    prompt_mode: str = "constrained"
    temperature: float = 0.3
    hf_token: str | None = None
    db_path: str | None = None
    faq_path: str = "data/university_faq.json"

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        """Load `.env` via `python-dotenv` (if present) and construct `Settings`."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file)
        else:
            load_dotenv()

        return cls(
            ollama_base_url=_get_str("OLLAMA_BASE_URL", cls.ollama_base_url),
            model_name=_get_str("MODEL_NAME", cls.model_name),
            max_history_turns=_get_int("MAX_HISTORY_TURNS", cls.max_history_turns),
            gradio_server_port=_get_int("GRADIO_SERVER_PORT", cls.gradio_server_port),
            prompt_mode=_get_str("PROMPT_MODE", cls.prompt_mode),
            temperature=_get_float("TEMPERATURE", cls.temperature),
            hf_token=_get_optional_str("HF_TOKEN"),
            db_path=_get_optional_str("DB_PATH"),
            faq_path=_get_str("FAQ_PATH", cls.faq_path),
        )
