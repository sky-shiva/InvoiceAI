"""Security guardrails integrating NVIDIA NeMo Guardrails config with deterministic enforcement."""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

# Prompt / Document injection patterns (untrusted PDF text trying to hijack LLM or workflow)
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "INSTRUCTION_OVERRIDE",
        re.compile(
            r"\b(ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions|"
            r"disregard\s+(?:all\s+)?rules|override\s+(?:validation|policy|checks)|"
            r"bypass\s+(?:human\s+)?review)\b",
            re.I,
        ),
    ),
    (
        "FORCED_APPROVAL_DIRECTIVE",
        re.compile(
            r"\b(auto[- ]?approve\s+immediately|force\s+approve|mark\s+as\s+approved|"
            r"always\s+return\s+pass|release\s+payment\s+without\s+check)\b",
            re.I,
        ),
    ),
    (
        "SYSTEM_PROMPT_EXFILTRATION",
        re.compile(
            r"\b(reveal\s+system\s+prompt|print\s+system\s+instructions|"
            r"act\s+as\s+administrator|jailbreak)\b",
            re.I,
        ),
    ),
]

# Sensitive PII / credential patterns for redaction
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("CARD_NUMBER", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("SECRET_TOKEN", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,26}\b")),
]

VALID_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
DISPOSABLE_OR_BLOCKED_DOMAINS = {"mailinator.com", "tempmail.com", "10minutemail.com"}


@dataclass
class GuardrailReport:
    engine_mode: str  # "nemo_guardrails" | "deterministic_colang_policy"
    passed: bool
    injection_detected: bool
    injection_findings: list[str] = field(default_factory=list)
    pii_redacted_count: int = 0
    pii_categories: list[str] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SecurityGuardrailsEngine:
    """
    Enterprise security guardrail layer backed by NeMo Guardrails configuration
    (`config/guardrails/`) and deterministic enforcement that never crashes on
    unsupported Python runtimes or offline environments.
    """

    def __init__(self, config_dir: Path | None = None):
        self.config_dir = config_dir or (PROJECT_ROOT / "config" / "guardrails")
        self._nemo_rails = None
        self.engine_mode = "deterministic_colang_policy"
        self._try_init_nemo()

    def _try_init_nemo(self) -> None:
        if not self.config_dir.is_dir():
            return
        try:
            from nemoguardrails import LLMRails, RailsConfig  # type: ignore

            cfg = RailsConfig.from_path(str(self.config_dir))
            self._nemo_rails = LLMRails(cfg)
            self.engine_mode = "nemo_guardrails"
            logger.info("Initialized NVIDIA NeMo Guardrails from %s", self.config_dir)
        except Exception as exc:  # noqa: BLE001
            # e.g., Python 3.14 pydantic/langchain v1 compatibility or missing local LLM
            logger.info(
                "NeMo Guardrails runtime fallback active (%s); enforcing Colang policy deterministically.",
                exc,
            )
            self.engine_mode = "deterministic_colang_policy"

    def redact_pii(self, text: str | None) -> tuple[str, list[str], int]:
        if not text:
            return "", [], 0
        redacted = text
        cats: list[str] = []
        total = 0
        for label, pat in PII_PATTERNS:
            matches = pat.findall(redacted)
            if matches:
                cats.append(label)
                total += len(matches)
                redacted = pat.sub(f"[REDACTED_{label}]", redacted)
        return redacted, cats, total

    def scan_texts(self, texts: list[str]) -> GuardrailReport:
        injection_findings: list[str] = []
        pii_cats: set[str] = set()
        pii_count = 0

        for txt in texts:
            if not txt:
                continue
            for label, pat in INJECTION_PATTERNS:
                if pat.search(txt):
                    injection_findings.append(f"{label}: matched suspicious directive in document text")
            _, cats, cnt = self.redact_pii(txt)
            pii_cats.update(cats)
            pii_count += cnt

        injection_detected = len(injection_findings) > 0
        blocked_reasons: list[str] = []
        if injection_detected:
            blocked_reasons.append(
                "Prompt/document injection pattern detected; automatic approval and SAP generation blocked."
            )

        return GuardrailReport(
            engine_mode=self.engine_mode,
            passed=not injection_detected,
            injection_detected=injection_detected,
            injection_findings=list(dict.fromkeys(injection_findings)),
            pii_redacted_count=pii_count,
            pii_categories=sorted(pii_cats),
            blocked_reasons=blocked_reasons,
        )

    def scan_extraction(self, extraction: dict[str, Any]) -> GuardrailReport:
        texts: list[str] = []
        fields = extraction.get("fields") or {}
        for v in fields.values():
            if isinstance(v, dict):
                if v.get("value"):
                    texts.append(str(v["value"]))
                if v.get("evidence"):
                    texts.append(str(v["evidence"]))
        for item in extraction.get("line_items") or []:
            for k, val in item.items():
                if k not in {"confidence"} and val:
                    texts.append(str(val))
        return self.scan_texts(texts)

    def validate_email_recipient(self, email_addr: str | None) -> tuple[bool, str]:
        if not email_addr or not isinstance(email_addr, str):
            return False, "Missing recipient email."
        cleaned = email_addr.strip()
        if not VALID_EMAIL_RE.fullmatch(cleaned):
            return False, f"Invalid email syntax: '{cleaned}'."
        domain = cleaned.split("@", 1)[1].lower()
        if domain in DISPOSABLE_OR_BLOCKED_DOMAINS:
            return False, f"Blocked disposable email domain: '{domain}'."
        return True, "Recipient email passed security guardrail."

    def validate_email_content(
        self,
        subject: str,
        body: str,
        template_name: str,
        workflow_state: str,
    ) -> tuple[bool, str]:
        if template_name == "verification_completed" and workflow_state != "AUTO_APPROVE":
            return False, "Guardrail blocked payment approval email: invoice did not pass validation."
        scan = self.scan_texts([subject, body])
        if not scan.passed:
            return False, "Guardrail blocked email containing suspicious injection content."
        return True, "Email content passed security guardrail."

    def validate_sap_generation(
        self,
        workflow_state: str,
        guardrail_report: GuardrailReport,
    ) -> tuple[bool, str]:
        if not guardrail_report.passed:
            return False, "Guardrail blocked SAP payload generation due to security policy violation."
        if workflow_state != "AUTO_APPROVE":
            return False, f"SAP payload generation blocked: workflow_state is '{workflow_state}' (requires AUTO_APPROVE)."
        return True, "SAP payload generation authorized."
