"""Custom Google ADK function tool for read-only lookup against data/policies.json."""

from __future__ import annotations

from typing import Any

from common.policy_lookup import search_policies


def policy_search_tool(query: str) -> dict[str, Any]:
    """Search data/policies.json for company policies relevant to a complaint.

    Args:
        query: Complaint category or description (for example, 'delivery delay',
            'damaged product', 'refund', 'missing item', or 'unclear complaint').

    Returns:
        A dictionary containing matched policies (policy_name, conditions, action)
        or an explicit no-match outcome. No matching policy is a valid business
        outcome; never fabricate refund or compensation eligibility.
    """
    return search_policies(query)
