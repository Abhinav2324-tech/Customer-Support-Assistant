"""Test suite for the Multi-Agent Customer Support Assistant.

Includes:
1. Offline unit & contract tests (policy lookup, Pydantic validation, input validation,
   malformed output rejection, no-match policy handling) — run via `pytest`.
2. Five canonical end-to-end test cases (TC01–TC05) that can be executed against BOTH
   live CrewAI and Google ADK engines when OPENAI_API_KEY is configured:

       python tests/test_cases.py --live
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.config import get_adk_model_name, get_crewai_model_name, get_openai_model
from common.policy_lookup import load_policies, search_policies
from common.schemas import SupportReport, TicketInput, validate_support_report

# Minimum five test cases required by Section 7 of the specification.
TEST_CASES: list[dict[str, Any]] = [
    {
        "id": "TC01",
        "name": "Late delivery complaint",
        "customer_id": "C101",
        "order_id": "ORD1023",
        "complaint": (
            "I ordered a laptop accessory, and it was delivered four days late. "
            "I want compensation for the inconvenience caused."
        ),
        "expected_category": "Delivery Delay",
        "expected_policy_matched": True,
        "expected_policy_reference": "Late Delivery Policy",
    },
    {
        "id": "TC02",
        "name": "Damaged product received",
        "customer_id": "C204",
        "order_id": "ORD2088",
        "complaint": (
            "My ceramic mug arrived cracked and damaged inside the box. "
            "I need help resolving this."
        ),
        "expected_category": "Damaged Product",
        "expected_policy_matched": True,
        "expected_policy_reference": "Damaged Product Policy",
    },
    {
        "id": "TC03",
        "name": "Customer requesting refund",
        "customer_id": "C315",
        "order_id": "ORD3091",
        "complaint": (
            "I want to request a refund for my recent order because I changed my mind."
        ),
        "expected_category": "Refund",
        "expected_policy_matched": True,
        "expected_policy_reference": "Refund Policy",
    },
    {
        "id": "TC04",
        "name": "Missing item in order",
        "customer_id": "C412",
        "order_id": "ORD4150",
        "complaint": (
            "I ordered a keyboard and a mouse, but there is a missing item in my order: "
            "the mouse was not in the box."
        ),
        "expected_category": "Missing Item",
        "expected_policy_matched": False,
        "expected_policy_reference": "No matching policy",
    },
    {
        "id": "TC05",
        "name": "Unclear customer complaint",
        "customer_id": "C509",
        "order_id": None,
        "complaint": "Things are not right with my purchase. Please fix this.",
        "expected_category": "General / Needs clarification",
        "expected_policy_matched": False,
        "expected_policy_reference": "No matching policy",
    },
]


# ---------------------------------------------------------------------------
# Offline unit & contract tests (run cleanly without an API key)
# ---------------------------------------------------------------------------


def test_policies_json_has_expected_entries() -> None:
    policies = load_policies()
    assert set(policies.keys()) == {"delivery_delay", "damaged_product", "refund"}
    for key, policy in policies.items():
        assert "policy_name" in policy, f"Missing policy_name in {key}"
        assert isinstance(policy["conditions"], list) and policy["conditions"]
        assert "action" in policy and policy["action"]


@pytest.mark.parametrize("case", TEST_CASES, ids=[c["id"] for c in TEST_CASES])
def test_policy_lookup_matches_five_canonical_cases(case: dict[str, Any]) -> None:
    result = search_policies(case["complaint"])
    assert result["matched"] is case["expected_policy_matched"], (
        f"{case['id']} matched={result['matched']} expected={case['expected_policy_matched']}"
    )
    assert result["policy_reference"] == case["expected_policy_reference"]


def test_missing_item_never_triggers_false_policy_match() -> None:
    res = search_policies("Missing Item - item was left out of the shipment")
    assert res["matched"] is False
    assert res["policy_reference"] == "No matching policy"
    assert res["policies"] == []


def test_empty_policy_query_returns_no_match() -> None:
    res = search_policies("   ")
    assert res["matched"] is False
    assert res["policy_reference"] == "No matching policy"


def test_shared_model_names_stay_synchronized() -> None:
    canonical = get_openai_model()
    assert get_crewai_model_name() == f"openai/{canonical}"
    assert get_adk_model_name() == f"openai/{canonical}"


def test_ticket_input_validation_and_formatting() -> None:
    ticket = TicketInput(
        complaint=TEST_CASES[0]["complaint"],
        customer_id="C101",
        order_id="ORD1023",
    )
    formatted = ticket.to_prompt_text()
    assert "Customer ID: C101" in formatted
    assert "Order ID: ORD1023" in formatted
    assert TEST_CASES[0]["complaint"] in formatted

    with pytest.raises(ValidationError):
        TicketInput(complaint="   ")

    with pytest.raises(ValidationError):
        TicketInput(complaint="hi")


def test_support_report_validates_exact_seven_fields() -> None:
    sample_json = """```json
    {
      "issue_category": "Delivery Delay",
      "sentiment": "negative",
      "priority": "medium",
      "policy_reference": "Late Delivery Policy",
      "resolution": "Check compensation eligibility",
      "customer_response": "We apologise for the delay with order ORD1023.",
      "escalation_required": false
    }
    ```"""
    report = validate_support_report(sample_json)
    assert isinstance(report, SupportReport)
    assert report.sentiment == "Negative"
    assert report.priority == "Medium"
    assert report.escalation_required is False
    assert set(report.model_dump().keys()) == {
        "issue_category",
        "sentiment",
        "priority",
        "policy_reference",
        "resolution",
        "customer_response",
        "escalation_required",
    }


def test_support_report_rejects_malformed_and_extra_fields() -> None:
    # Missing required field
    with pytest.raises(ValidationError):
        validate_support_report({"issue_category": "Delivery Delay"})

    # Extra unexpected field
    with pytest.raises(ValidationError):
        validate_support_report(
            {
                "issue_category": "Delivery Delay",
                "sentiment": "Negative",
                "priority": "Medium",
                "policy_reference": "Late Delivery Policy",
                "resolution": "Check compensation eligibility",
                "customer_response": "We apologise for the delay.",
                "escalation_required": False,
                "fabricated_bonus_credit": 50,
            }
        )

    # Invalid literal values
    with pytest.raises(ValidationError):
        validate_support_report(
            {
                "issue_category": "Delivery Delay",
                "sentiment": "Angry",
                "priority": "Medium",
                "policy_reference": "Late Delivery Policy",
                "resolution": "Check compensation eligibility",
                "customer_response": "We apologise.",
                "escalation_required": False,
            }
        )

    # Non-JSON text
    with pytest.raises(ValueError):
        validate_support_report("Sorry, I cannot help with that.")


def test_both_frameworks_use_same_policy_tool_output() -> None:
    """Confirm CrewAI and ADK policy lookups are grounded in the identical helper."""
    from adk_implementation.tools import policy_search_tool as adk_policy_tool

    for case in TEST_CASES:
        expected = search_policies(case["complaint"])
        assert adk_policy_tool(case["complaint"]) == expected


# ---------------------------------------------------------------------------
# Live end-to-end runner against BOTH CrewAI and Google ADK
# ---------------------------------------------------------------------------


def run_live_suite(frameworks: tuple[str, ...] = ("CrewAI", "Google ADK")) -> int:
    """Run TC01–TC05 against live CrewAI and Google ADK pipelines and print summary."""
    from app import dispatch_framework

    failures = 0
    print(f"Running {len(TEST_CASES)} test cases across: {', '.join(frameworks)}\n")

    for case in TEST_CASES:
        ticket = TicketInput(
            complaint=case["complaint"],
            customer_id=case["customer_id"],
            order_id=case["order_id"],
        )
        print(f"=== {case['id']}: {case['name']} (expected: {case['expected_category']}) ===")
        for fw in frameworks:
            try:
                result = dispatch_framework(fw, ticket)
                rep = result.report
                print(
                    f"  [{fw}] ({result.elapsed_seconds:.2f}s) "
                    f"category={rep.issue_category!r} | sentiment={rep.sentiment} | "
                    f"priority={rep.priority} | policy={rep.policy_reference!r} | "
                    f"escalation={rep.escalation_required}"
                )
                print(f"    resolution: {rep.resolution}")
            except Exception as exc:
                failures += 1
                print(f"  [{fw}] FAILED: {exc}")
        print()

    print(f"Finished live test suite with {failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Multi-Agent Customer Support tests.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute TC01–TC05 against live CrewAI and Google ADK engines.",
    )
    parser.add_argument(
        "--framework",
        choices=["both", "crewai", "adk"],
        default="both",
        help="Select which framework(s) to run when --live is passed.",
    )
    args = parser.parse_args()

    if args.live:
        if args.framework == "crewai":
            selected = ("CrewAI",)
        elif args.framework == "adk":
            selected = ("Google ADK",)
        else:
            selected = ("CrewAI", "Google ADK")
        raise SystemExit(run_live_suite(selected))

    raise SystemExit(pytest.main([__file__, "-v"]))
