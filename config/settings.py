"""Application settings and YAML policy loader."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _resolve_path(raw: str, default_rel: str) -> Path:
    val = Path(raw or default_rel)
    if not val.is_absolute():
        return (PROJECT_ROOT / val).resolve()
    return val


@dataclass(frozen=True)
class Settings:
    """Environment-driven application configuration."""

    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())
    database_path: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("DATABASE_PATH", ""), "data/smartinvoice.db")
    )
    policy_config_path: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("POLICY_CONFIG_PATH", ""), "config/policy.yaml"
        )
    )
    output_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("OUTPUT_DIR", ""), "outputs")
    )
    upload_dir: Path = field(
        default_factory=lambda: _resolve_path(os.getenv("UPLOAD_DIR", ""), "data/uploads")
    )

    # Ollama
    ollama_host: str = field(
        default_factory=lambda: os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))
    ollama_timeout: int = field(default_factory=lambda: _env_int("OLLAMA_TIMEOUT", 300))
    semantic_llm_enabled: bool = field(
        default_factory=lambda: _env_bool("SEMANTIC_LLM_ENABLED", True)
    )
    semantic_llm_model: str = field(
        default_factory=lambda: os.getenv("SEMANTIC_LLM_MODEL", os.getenv("OLLAMA_MODEL", "llama3.2"))
    )

    # Security & NeMo Guardrails
    guardrails_enabled: bool = field(
        default_factory=lambda: _env_bool("GUARDRAILS_ENABLED", True)
    )
    guardrails_config_dir: Path = field(
        default_factory=lambda: _resolve_path(
            os.getenv("GUARDRAILS_CONFIG_DIR", ""), "config/guardrails"
        )
    )

    # Thresholds
    review_threshold: float = field(
        default_factory=lambda: _env_float("REVIEW_THRESHOLD", 0.85)
    )
    min_wo_ref_confidence: float = field(
        default_factory=lambda: _env_float("MIN_WO_REF_CONFIDENCE", 0.70)
    )
    vendor_fuzzy_match_threshold: int = field(
        default_factory=lambda: _env_int("VENDOR_FUZZY_MATCH_THRESHOLD", 85)
    )
    vendor_auto_approve_threshold: int = field(
        default_factory=lambda: _env_int("VENDOR_AUTO_APPROVE_THRESHOLD", 95)
    )
    amount_tolerance_pct: Decimal = field(
        default_factory=lambda: Decimal(os.getenv("AMOUNT_TOLERANCE_PCT", "0.5"))
    )

    # Email
    email_auto_send_enabled: bool = field(
        default_factory=lambda: _env_bool("EMAIL_AUTO_SEND_ENABLED", False)
    )
    email_provider: str = field(
        default_factory=lambda: os.getenv("EMAIL_PROVIDER", "mock_mailbox")
    )
    smtp_host: str = field(default_factory=lambda: os.getenv("SMTP_HOST", "smtp.example.com"))
    smtp_port: int = field(default_factory=lambda: _env_int("SMTP_PORT", 587))
    smtp_username: str = field(default_factory=lambda: os.getenv("SMTP_USERNAME", ""))
    smtp_password: str = field(default_factory=lambda: os.getenv("SMTP_PASSWORD", ""))
    smtp_use_tls: bool = field(default_factory=lambda: _env_bool("SMTP_USE_TLS", True))
    email_from: str = field(
        default_factory=lambda: os.getenv("EMAIL_FROM", "ap-automation@example.com")
    )
    email_default_cc: str = field(
        default_factory=lambda: os.getenv("EMAIL_DEFAULT_CC", "facilities-ap-review@example.com")
    )

    # Service
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: _env_int("API_PORT", 8000))
    streamlit_port: int = field(default_factory=lambda: _env_int("STREAMLIT_PORT", 8501))
    api_base_url: str = field(
        default_factory=lambda: os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
    )

    def ensure_directories(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class PolicyConfig:
    """Loaded verification and classification policy from policy.yaml."""

    raw: dict[str, Any]

    @property
    def verification(self) -> dict[str, Any]:
        return self.raw.get("verification", {})

    @property
    def date_policy(self) -> dict[str, Any]:
        return self.raw.get("date_policy", {})

    @property
    def contract_policy(self) -> dict[str, Any]:
        return self.raw.get("contract_policy", {})

    @property
    def semantic_policy(self) -> dict[str, Any]:
        return self.raw.get("semantic_policy", {})

    @property
    def classification(self) -> dict[str, Any]:
        return self.raw.get("classification", {})

    @property
    def email_policy(self) -> dict[str, Any]:
        return self.raw.get("email_policy", {})

    def category_names(self) -> list[str]:
        return [c["name"] for c in self.classification.get("categories", [])]

    def category_workflow_map(self) -> dict[str, str]:
        return {
            c["name"]: c["default_workflow_state"]
            for c in self.classification.get("categories", [])
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return settings


def get_policy(path: Path | None = None) -> PolicyConfig:
    target = path or get_settings().policy_config_path
    with open(target, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return PolicyConfig(raw=data)
