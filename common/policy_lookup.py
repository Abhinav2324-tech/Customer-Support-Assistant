"""Read-only JSON policy lookup shared by CrewAI and Google ADK tools."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from common.config import POLICIES_PATH

# Explicit keyword/phrase mappings to policy keys in data/policies.json.
# Missing-item and unclear/general complaints intentionally have NO mapping
# so both frameworks report an explicit no-match instead of fabricating eligibility.
POLICY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "delivery_delay": (
        "delivery delay",
        "delayed delivery",
        "late delivery",
        "delivered late",
        "arrived late",
        "shipping delay",
        "order is late",
        "order was late",
        "package is late",
        "days late",
        "week late",
        "weeks late",
        "delay",
        "delayed",
        "late",
        "overdue",
        "behind schedule",
    ),
    "damaged_product": (
        "damaged product",
        "damaged item",
        "arrived damaged",
        "received damaged",
        "product is damaged",
        "item is damaged",
        "damage",
        "damaged",
        "broken",
        "cracked",
        "shattered",
        "defective",
        "scratched",
        "dented",
        "torn",
        "crushed",
    ),
    "refund": (
        "refund request",
        "requesting refund",
        "request a refund",
        "want a refund",
        "need a refund",
        "full refund",
        "partial refund",
        "money back",
        "reimbursement",
        "reimburse",
        "refund",
    ),
}

# Phrases indicating complaint types that deliberately lack a matching policy in policies.json.
_UNCOVERED_CATEGORY_PHRASES: tuple[str, ...] = (
    "missing item",
    "missing product",
    "item missing",
    "item is missing",
    "items missing",
    "missing from my order",
    "missing from the order",
    "missing from order",
    "not in the box",
    "left out of",
    "incomplete order",
    "order cancellation",
    "cancel order",
    "cancel my order",
    "general / needs clarification",
    "needs clarification",
    "unclear",
)


def load_policies(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """Load the read-only policies dictionary from data/policies.json."""
    policy_file = path or POLICIES_PATH
    if not policy_file.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_file}")
    try:
        with policy_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Policy file contains invalid JSON: {policy_file}") from exc
    if not isinstance(data, dict):
        raise ValueError("policies.json root must be a JSON object mapping keys to policies.")
    return data


def _normalize(text: str) -> str:
    lowered = text.lower().strip()
    lowered = re.sub(r"[^a-z0-9\s/]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered)


def _contains_phrase(normalized_text: str, phrase: str) -> bool:
    normalized_phrase = _normalize(phrase)
    pattern = rf"(?<![a-z0-9]){re.escape(normalized_phrase)}(?![a-z0-9])"
    return re.search(pattern, normalized_text) is not None


def search_policies(query: str, path: Path | None = None) -> dict[str, Any]:
    """Search data/policies.json and return matching policies or an explicit no-match.

    A missing policy match is a valid business outcome, never a runtime error.
    """
    policies = load_policies(path)
    raw_query = (query or "").strip()
    if not raw_query:
        return {
            "matched": False,
            "query": raw_query,
            "policy_reference": "No matching policy",
            "policies": [],
            "message": (
                "No search query provided. Clarify the customer issue before "
                "promising any resolution, refund, or compensation."
            ),
        }

    normalized = _normalize(raw_query)

    # First check exact policy key or policy_name matches.
    matched_keys: list[str] = []
    for key, policy in policies.items():
        policy_name = str(policy.get("policy_name", ""))
        key_phrase = key.replace("_", " ")
        if (
            _contains_phrase(normalized, key)
            or _contains_phrase(normalized, key_phrase)
            or (policy_name and _contains_phrase(normalized, policy_name))
        ):
            matched_keys.append(key)

    # Next check curated domain keywords/phrases.
    for key, keywords in POLICY_KEYWORDS.items():
        if key not in policies or key in matched_keys:
            continue
        if any(_contains_phrase(normalized, kw) for kw in keywords):
            matched_keys.append(key)

    if matched_keys:
        matches = [
            {
                "policy_key": key,
                "policy_name": policies[key]["policy_name"],
                "conditions": list(policies[key].get("conditions", [])),
                "action": policies[key]["action"],
            }
            for key in matched_keys
        ]
        policy_reference = ", ".join(m["policy_name"] for m in matches)
        return {
            "matched": True,
            "query": raw_query,
            "policy_reference": policy_reference,
            "policies": matches,
            "message": (
                "Matching policy found. Verify all conditions before approving "
                "any refund, replacement, or compensation."
            ),
        }

    uncovered_hint = any(
        _contains_phrase(normalized, phrase) for phrase in _UNCOVERED_CATEGORY_PHRASES
    )
    if uncovered_hint:
        message = (
            "No matching policy exists in policies.json for this issue category. "
            "Do NOT fabricate refund, replacement, or compensation eligibility; "
            "request clarification or route for manual support review."
        )
    else:
        message = (
            "No matching policy found in policies.json. Do NOT invent policy "
            "terms or eligibility; ask for clarification or escalate for manual review."
        )

    return {
        "matched": False,
        "query": raw_query,
        "policy_reference": "No matching policy",
        "policies": [],
        "message": message,
    }


def search_policies_json(query: str, path: Path | None = None) -> str:
    """Return search_policies(query) formatted as a JSON string for LLM tool use."""
    return json.dumps(search_policies(query, path=path), indent=2)
