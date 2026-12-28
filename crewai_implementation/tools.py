"""Custom CrewAI tool for read-only lookup against data/policies.json."""

from __future__ import annotations

from crewai.tools import tool

from common.policy_lookup import search_policies_json


@tool("Company Policy Lookup")
def policy_search_tool(query: str) -> str:
    """Search data/policies.json for company policies relevant to a complaint.

    Args:
        query: Complaint category or description (for example, 'delivery delay',
            'damaged product', 'refund', 'missing item', or 'unclear complaint').

    Returns:
        JSON string containing matching policies (policy_name, conditions, action)
        or an explicit no-match message. No matching policy is a valid business
        outcome; never invent refund or compensation eligibility.
    """
    return search_policies_json(query)
