"""Google ADK root SequentialAgent, sub-agents, and Runner powered by OpenAI via LiteLLM."""

from __future__ import annotations

import asyncio
import concurrent.futures
import time
import uuid
from typing import Any

from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from adk_implementation.tools import policy_search_tool
from common.config import (
    configure_openai_env,
    get_adk_model_name,
    get_openai_model,
    get_openai_temperature,
)
from common.schemas import (
    FrameworkRunResult,
    TicketInput,
    validate_support_report,
)

APP_NAME = "customer_support_assistant_adk"
USER_ID = "streamlit_user"


def build_openai_model(model_name: str | None = None) -> LiteLlm:
    """Wrap the shared OpenAI model in ADK's LiteLlm adapter."""
    target = model_name or get_adk_model_name()
    if not target.startswith("openai/"):
        target = f"openai/{target}"
    return LiteLlm(model=target)


def build_root_agent(model_name: str | None = None) -> SequentialAgent:
    """Build the deterministic ADK SequentialAgent with three sub-agents.

    Intermediate outputs are passed explicitly through shared ADK session state
    via output_key and {key} prompt interpolation.
    """
    shared_model = build_openai_model(model_name)
    gen_config = types.GenerateContentConfig(temperature=get_openai_temperature())

    ticket_analysis_agent = LlmAgent(
        name="ticket_analysis_agent",
        model=shared_model,
        description="Classifies complaints, analyses sentiment and priority, and extracts order details.",
        generate_content_config=gen_config,
        instruction=(
            "You are the Ticket Analysis Agent in a retail customer support pipeline.\n"
            "Analyze the user's customer complaint carefully and return ONLY valid JSON "
            "with these keys:\n"
            "- issue_category: One of 'Delivery Delay', 'Damaged Product', 'Refund', "
            "'Missing Item', 'Order Cancellation', or 'General / Needs clarification'.\n"
            "- sentiment: One of 'Positive', 'Neutral', or 'Negative'.\n"
            "- priority: One of 'Low', 'Medium', or 'High'.\n"
            "- customer_id: Extracted customer ID or null if not provided.\n"
            "- order_id: Extracted order ID or null if not provided.\n"
            "- order_details: Brief summary of mentioned items/timing or 'Not specified'.\n"
            "- summary: Concise one-sentence summary of the complaint.\n\n"
            "Do NOT promise refunds, replacements, or compensation."
        ),
        output_key="ticket_analysis",
    )

    policy_research_agent = LlmAgent(
        name="policy_research_agent",
        model=shared_model,
        description="Searches company policies in policies.json and checks applicable conditions.",
        generate_content_config=gen_config,
        instruction=(
            "You are the Policy Research Agent in a retail customer support pipeline.\n"
            "Here is the Ticket Analysis from the previous step:\n"
            "{ticket_analysis}\n\n"
            "You MUST call `policy_search_tool` using the issue_category and key complaint "
            "terms from the ticket analysis.\n\n"
            "Rules:\n"
            "1. Rely strictly on the data returned by `policy_search_tool`.\n"
            "2. If a policy matches: report exact policy_name, all applicable conditions, "
            "and recommended_action.\n"
            "3. If NO policy matches (such as Missing Item or unclear/general complaints): "
            "set policy_found to false, policy_reference to 'No matching policy', and "
            "recommended_action to request clarification or route for manual support review.\n"
            "4. NEVER fabricate policy terms, refunds, or compensation eligibility.\n\n"
            "Return ONLY valid JSON with keys: policy_found (boolean), policy_reference, "
            "applicable_conditions (list of strings), recommended_action, and eligibility_note."
        ),
        tools=[policy_search_tool],
        output_key="policy_findings",
    )

    response_generation_agent = LlmAgent(
        name="response_generation_agent",
        model=shared_model,
        description="Produces the final seven-field SupportReport JSON grounded in state outputs.",
        generate_content_config=gen_config,
        instruction=(
            "You are the Response Generation Agent in a retail customer support pipeline.\n\n"
            "Ticket Analysis (from session state):\n"
            "{ticket_analysis}\n\n"
            "Policy Research Findings (from session state):\n"
            "{policy_findings}\n\n"
            "Produce ONLY a single valid JSON object with EXACTLY these 7 fields "
            "(no extra keys, no markdown commentary outside JSON):\n"
            "- issue_category: string\n"
            "- sentiment: 'Positive' | 'Neutral' | 'Negative'\n"
            "- priority: 'Low' | 'Medium' | 'High'\n"
            "- policy_reference: exact policy name from Policy Research, or 'No matching policy'\n"
            "- resolution: concise policy-grounded recommended action\n"
            "- customer_response: polite, empathetic draft reply to the customer\n"
            "- escalation_required: boolean (true or false)\n\n"
            "Strict grounding rules:\n"
            "1. NEVER promise refunds, replacements, or compensation when the policy does "
            "not establish eligibility.\n"
            "2. For Delivery Delay, Damaged Product, or Refund: explain that the team will "
            "verify the applicable policy conditions before confirming eligibility.\n"
            "3. For Missing Item or General / Needs clarification (no matching policy): "
            "do NOT invent policy eligibility or unsupported resolutions. Request clarification "
            "if unclear, or route for manual review; set escalation_required to true for "
            "unresolved missing-item cases requiring manual review.\n"
            "4. Include Customer ID / Order ID in customer_response if present."
        ),
        output_key="final_report",
    )

    return SequentialAgent(
        name="customer_support_pipeline",
        description=(
            "Deterministic sequential workflow running Ticket Analysis, "
            "Policy Research, and Response Generation sub-agents."
        ),
        sub_agents=[
            ticket_analysis_agent,
            policy_research_agent,
            response_generation_agent,
        ],
    )


# Module-level root_agent exported for standard Google ADK discovery (e.g., adk run / adk web).
root_agent = build_root_agent()


def _state_value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _run_coro_sync(coro):
    """Run an async coroutine safely whether or not an event loop is already active."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


async def _execute_adk_async(ticket: TicketInput, model_name: str) -> tuple[str, dict[str, str]]:
    agent = build_root_agent(model_name=model_name)
    session_service = InMemorySessionService()
    session_id = f"session_{uuid.uuid4().hex[:12]}"

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )

    runner = Runner(
        agent=agent,
        app_name=APP_NAME,
        session_service=session_service,
    )

    content = types.Content(
        role="user",
        parts=[types.Part(text=ticket.to_prompt_text())],
    )

    final_event_text = ""
    async for event in runner.run_async(
        user_id=USER_ID,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            text_parts = [p.text for p in event.content.parts if getattr(p, "text", None)]
            if text_parts:
                final_event_text = "\n".join(text_parts).strip()

    session = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    state = session.state if session is not None else {}

    intermediate_outputs = {
        "Ticket Analysis": _state_value_to_text(state.get("ticket_analysis")),
        "Policy Research": _state_value_to_text(state.get("policy_findings")),
        "Response Generation": _state_value_to_text(state.get("final_report")) or final_event_text,
    }
    raw_final = intermediate_outputs["Response Generation"] or final_event_text
    return raw_final, intermediate_outputs


def run_adk_workflow(ticket: TicketInput) -> FrameworkRunResult:
    """Execute the complaint through the Google ADK SequentialAgent pipeline.

    Validates credentials, runs the Runner with InMemorySessionService, collects
    intermediate session state outputs, and validates the final report with Pydantic.
    """
    configure_openai_env()
    canonical_model = get_openai_model()
    adk_model = get_adk_model_name()

    start_time = time.perf_counter()
    raw_final, intermediate_outputs = _run_coro_sync(_execute_adk_async(ticket, adk_model))
    elapsed = round(time.perf_counter() - start_time, 2)

    report = validate_support_report(raw_final)

    return FrameworkRunResult(
        framework="Google ADK",
        model=canonical_model,
        report=report,
        intermediate_outputs=intermediate_outputs,
        raw_output=raw_final,
        elapsed_seconds=elapsed,
    )
