"""Common Pydantic schemas and validation helpers shared by CrewAI and Google ADK."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

SentimentType = Literal["Positive", "Neutral", "Negative"]
PriorityType = Literal["Low", "Medium", "High"]
FrameworkName = Literal["CrewAI", "Google ADK"]

MIN_COMPLAINT_LENGTH = 5


class TicketInput(BaseModel):
    """Validated user complaint input submitted from Streamlit or tests."""

    model_config = ConfigDict(str_strip_whitespace=True)

    complaint: str = Field(..., description="Customer complaint text.")
    customer_id: str | None = Field(default=None, description="Optional customer ID.")
    order_id: str | None = Field(default=None, description="Optional order ID.")

    @field_validator("complaint")
    @classmethod
    def validate_complaint(cls, value: str) -> str:
        if not value or len(value) < MIN_COMPLAINT_LENGTH:
            raise ValueError(
                f"Please enter a customer complaint of at least {MIN_COMPLAINT_LENGTH} characters."
            )
        return value

    @field_validator("customer_id", "order_id", mode="before")
    @classmethod
    def normalize_optional_id(cls, value: Any) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    def to_prompt_text(self) -> str:
        """Format the ticket input consistently for both orchestration engines."""
        lines: list[str] = []
        if self.customer_id:
            lines.append(f"Customer ID: {self.customer_id}")
        if self.order_id:
            lines.append(f"Order ID: {self.order_id}")
        if lines:
            lines.append("")
        lines.append(self.complaint)
        return "\n".join(lines)


class TicketAnalysis(BaseModel):
    """Structured output of Agent 1 (Ticket Analysis Agent)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    issue_category: str = Field(..., min_length=1)
    sentiment: SentimentType
    priority: PriorityType
    customer_id: str | None = None
    order_id: str | None = None
    order_details: str = Field(default="Not specified")
    summary: str = Field(..., min_length=1)

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalize_sentiment(cls, value: Any) -> str:
        return _normalize_literal(value, ("Positive", "Neutral", "Negative"), "sentiment")

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: Any) -> str:
        return _normalize_literal(value, ("Low", "Medium", "High"), "priority")


class PolicyResearchResult(BaseModel):
    """Structured output of Agent 2 (Policy Research Agent)."""

    model_config = ConfigDict(str_strip_whitespace=True)

    policy_found: bool
    policy_reference: str = Field(..., min_length=1)
    applicable_conditions: list[str] = Field(default_factory=list)
    recommended_action: str = Field(..., min_length=1)
    eligibility_note: str = Field(..., min_length=1)


class SupportReport(BaseModel):
    """Seven-field final customer support report required for BOTH frameworks."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    issue_category: str = Field(
        ...,
        min_length=1,
        description=(
            "Complaint category, e.g. 'Delivery Delay', 'Damaged Product', "
            "'Refund', 'Missing Item', 'Order Cancellation', or "
            "'General / Needs clarification'."
        ),
    )
    sentiment: SentimentType = Field(
        ...,
        description="Customer sentiment: Positive, Neutral, or Negative.",
    )
    priority: PriorityType = Field(
        ...,
        description="Ticket priority: Low, Medium, or High.",
    )
    policy_reference: str = Field(
        ...,
        min_length=1,
        description="Matched policy name from policies.json, or 'No matching policy'.",
    )
    resolution: str = Field(
        ...,
        min_length=1,
        description="Recommended resolution grounded strictly in verified policy.",
    )
    customer_response: str = Field(
        ...,
        min_length=1,
        description=(
            "Draft polite response to the customer. Must never invent refund or "
            "compensation eligibility not established by policy."
        ),
    )
    escalation_required: bool = Field(
        ...,
        description="Whether the ticket should be escalated for manual support review.",
    )

    @field_validator("sentiment", mode="before")
    @classmethod
    def normalize_sentiment(cls, value: Any) -> str:
        return _normalize_literal(value, ("Positive", "Neutral", "Negative"), "sentiment")

    @field_validator("priority", mode="before")
    @classmethod
    def normalize_priority(cls, value: Any) -> str:
        return _normalize_literal(value, ("Low", "Medium", "High"), "priority")

    @field_validator("escalation_required", mode="before")
    @classmethod
    def validate_bool(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
        raise ValueError(
            f"escalation_required must be a boolean (true/false), got {value!r}."
        )


class FrameworkRunResult(BaseModel):
    """Unified execution result returned by both CrewAI and Google ADK runners."""

    framework: FrameworkName
    model: str
    report: SupportReport
    intermediate_outputs: dict[str, str] = Field(default_factory=dict)
    raw_output: str = ""
    elapsed_seconds: float = 0.0


def _normalize_literal(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}.")
    cleaned = value.strip().lower()
    for option in allowed:
        if cleaned == option.lower():
            return option
    raise ValueError(
        f"Invalid {field_name} value {value!r}; expected one of {', '.join(allowed)}."
    )


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM output text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Model returned empty output; expected a JSON SupportReport.")

    cleaned = text.strip()

    # Strip optional markdown code fences (```json ... ``` or ``` ... ```).
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # Attempt direct JSON parse first.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback: locate the outermost {...} JSON object.
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not locate a JSON object in output: {cleaned[:300]!r}")

    candidate = cleaned[start : end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON object from output: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}.")
    return parsed


def validate_support_report(raw: Any) -> SupportReport:
    """Validate raw output (SupportReport, dict, or JSON string) into SupportReport."""
    if isinstance(raw, SupportReport):
        return raw
    if isinstance(raw, dict):
        return SupportReport.model_validate(raw)
    if isinstance(raw, str):
        data = extract_json_object(raw)
        return SupportReport.model_validate(data)
    raise ValueError(
        f"Unsupported output type for SupportReport validation: {type(raw).__name__}."
    )
