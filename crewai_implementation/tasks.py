"""Sequential CrewAI tasks with explicit task context chaining."""

from __future__ import annotations

from crewai import Agent, Task

from common.schemas import SupportReport


def create_tasks(
    ticket_analysis_agent: Agent,
    policy_research_agent: Agent,
    response_generation_agent: Agent,
) -> tuple[Task, Task, Task]:
    """Create the three ordered tasks chained via CrewAI task context."""
    ticket_analysis_task = Task(
        description=(
            "Analyze the following customer support ticket:\n\n"
            "{ticket_text}\n\n"
            "Extract and report strictly in valid JSON:\n"
            "- issue_category: Use one of 'Delivery Delay', 'Damaged Product', "
            "'Refund', 'Missing Item', 'Order Cancellation', or "
            "'General / Needs clarification'.\n"
            "- sentiment: One of 'Positive', 'Neutral', or 'Negative'.\n"
            "- priority: One of 'Low', 'Medium', or 'High'.\n"
            "- customer_id: Extracted ID or null if not provided.\n"
            "- order_id: Extracted ID or null if not provided.\n"
            "- order_details: Brief description of mentioned items/timing or 'Not specified'.\n"
            "- summary: Concise one-sentence summary of the complaint.\n\n"
            "Do NOT promise any refund or compensation."
        ),
        expected_output=(
            "A valid JSON object containing issue_category, sentiment, priority, "
            "customer_id, order_id, order_details, and summary."
        ),
        agent=ticket_analysis_agent,
    )

    policy_research_task = Task(
        description=(
            "Using the Ticket Analysis output from the previous task, call the "
            "'Company Policy Lookup' tool with the issue_category and key complaint "
            "details to check official company policies.\n\n"
            "Rules:\n"
            "1. You MUST invoke the 'Company Policy Lookup' tool.\n"
            "2. Report ONLY policies returned by the tool.\n"
            "3. If a policy matches: list exact policy_name, all applicable conditions, "
            "and recommended_action.\n"
            "4. If NO policy matches (for example, Missing Item or unclear/general "
            "complaints): set policy_found to false, policy_reference to "
            "'No matching policy', and recommended_action to request clarification "
            "or route for manual support review.\n"
            "5. NEVER fabricate policy terms, refunds, or compensation eligibility.\n\n"
            "Return valid JSON with keys: policy_found (boolean), policy_reference, "
            "applicable_conditions (list of strings), recommended_action, and "
            "eligibility_note."
        ),
        expected_output=(
            "A valid JSON object containing policy_found, policy_reference, "
            "applicable_conditions, recommended_action, and eligibility_note."
        ),
        agent=policy_research_agent,
        context=[ticket_analysis_task],
    )

    response_generation_task = Task(
        description=(
            "Using BOTH the Ticket Analysis output and the Policy Research output, "
            "produce the final customer support report.\n\n"
            "Strict grounding rules:\n"
            "1. Populate these EXACT 7 fields (and no extra fields):\n"
            "   - issue_category (string)\n"
            "   - sentiment ('Positive' | 'Neutral' | 'Negative')\n"
            "   - priority ('Low' | 'Medium' | 'High')\n"
            "   - policy_reference (exact policy name, or 'No matching policy')\n"
            "   - resolution (concise policy-grounded recommended action)\n"
            "   - customer_response (polite, empathetic message to the customer)\n"
            "   - escalation_required (boolean: true or false)\n"
            "2. NEVER promise refunds, replacements, or compensation when the policy "
            "does not establish eligibility.\n"
            "3. For Delivery Delay, Damaged Product, or Refund: mention that the team "
            "will verify the applicable policy conditions before confirming eligibility.\n"
            "4. For Missing Item or General / Needs clarification (no matching policy): "
            "do NOT invent a policy or resolution. Politely request clarification if "
            "details are unclear, or state the issue will be reviewed manually, and "
            "set escalation_required to true for unresolved missing-item cases requiring "
            "manual review.\n"
            "5. Reference Customer ID / Order ID in customer_response if provided.\n"
            "6. Return ONLY the JSON object matching the SupportReport schema."
        ),
        expected_output=(
            "A single valid JSON object matching SupportReport with exactly: "
            "issue_category, sentiment, priority, policy_reference, resolution, "
            "customer_response, and escalation_required."
        ),
        agent=response_generation_agent,
        context=[ticket_analysis_task, policy_research_task],
        output_pydantic=SupportReport,
    )

    return ticket_analysis_task, policy_research_task, response_generation_task
