"""Shared OpenAI model and environment configuration for both frameworks."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_PATH = DATA_DIR / "policies.json"
ENV_PATH = PROJECT_ROOT / ".env"

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
_PLACEHOLDER_KEYS = {"", "your_openai_api_key", "your-api-key-here", "CHANGE_ME"}


def load_project_env() -> None:
    """Load environment variables from the project .env file if present."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)


def get_openai_model() -> str:
    """Return the canonical OpenAI model ID shared by CrewAI and Google ADK."""
    load_project_env()
    raw_model = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip()
    if not raw_model:
        return DEFAULT_OPENAI_MODEL
    if raw_model.startswith("openai/"):
        return raw_model[len("openai/") :]
    return raw_model


def get_crewai_model_name() -> str:
    """Return the OpenAI model name formatted for CrewAI / LiteLLM."""
    return f"openai/{get_openai_model()}"


def get_adk_model_name() -> str:
    """Return the OpenAI model name formatted for Google ADK via LiteLLM."""
    return f"openai/{get_openai_model()}"


def get_openai_temperature() -> float:
    """Return the shared temperature setting used by both frameworks."""
    load_project_env()
    raw = os.getenv("OPENAI_TEMPERATURE", "0.2").strip()
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid OPENAI_TEMPERATURE value {raw!r}; expected a float between 0.0 and 2.0."
        ) from exc
    if not 0.0 <= value <= 2.0:
        raise ValueError(
            f"OPENAI_TEMPERATURE must be between 0.0 and 2.0, got {value}."
        )
    return value


def get_openai_api_key(required: bool = True) -> str:
    """Return OPENAI_API_KEY from the environment and validate it when required."""
    load_project_env()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if required and api_key in _PLACEHOLDER_KEYS:
        raise RuntimeError(
            "OPENAI_API_KEY is not configured. Copy .env.example to .env and set a valid "
            "OPENAI_API_KEY before running the agents."
        )
    return api_key


def configure_openai_env() -> str:
    """Validate and export OPENAI_API_KEY so both CrewAI and Google ADK use it."""
    api_key = get_openai_api_key(required=True)
    os.environ["OPENAI_API_KEY"] = api_key
    return api_key
