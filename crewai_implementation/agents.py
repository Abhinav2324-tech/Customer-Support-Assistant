"""Role-based CrewAI agent definitions sharing the configured OpenAI LLM."""

from __future__ import annotations

from crewai import LLM, Agent

from common.config import get_crewai_model_name, get_openai_temperature
from crewai_implementation.tools import policy_search_tool


def build_openai_llm() -> LLM:
    """Build the shared OpenAI LLM instance configured for CrewAI."""
    return LLM(
        model=get_crewai_model_name(),
        temperature=get_openai_temperature(),
    )


def create_agents(llm: LLM | None = None) -> tuple[Agent, Agent, Agent]:
    """Create the three sequential CrewAI agents with distinct roles."""
    shared_llm = llm or build_openai_llm()

    ticket_analysis_agent = Agent(
        role="Ticket Analysis Specialist",
        goal=(
            "Accurately classify customer complaints, assess sentiment and priority, "
            "and extract any customer ID, order ID, and relevant order details."
        ),
        backstory=(
            "You are a senior retail customer support triage specialist. You read "
            "complaints objectively and produce structured analysis without inventing "
            "missing details or promising resolutions."
        ),
        llm=shared_llm,
        allow_delegation=False,
        verbose=False,
    )

    policy_research_agent = Agent(
        role="Policy Research Specialist",
        goal=(
            "Look up official company policies using the Company Policy Lookup tool, "
            "identify applicable conditions, verify resolution eligibility limits, "
            "and report either the matched policy or an explicit no-match."
        ),
        backstory=(
            "You are a meticulous retail policy compliance analyst. You strictly rely "
            "on data returned by the Company Policy Lookup tool. You NEVER fabricate "
            "policies, refunds, or compensation eligibility. If no policy matches "
            "(such as missing-item or unclear complaints), you clearly state "
            "'No matching policy' and recommend clarification or manual review."
        ),
        tools=[policy_search_tool],
        llm=shared_llm,
        allow_delegation=False,
        verbose=False,
    )

    response_generation_agent = Agent(
        role="Customer Response Specialist",
        goal=(
            "Draft a polite, empathetic customer response, summarize the policy-backed "
            "resolution, decide whether escalation is required, and return the exact "
            "seven-field SupportReport JSON object."
        ),
        backstory=(
            "You are an experienced customer communications lead. You ground every "
            "word in the verified ticket analysis and policy research. You NEVER "
            "promise refunds, replacements, or compensation unless the policy clearly "
            "establishes eligibility. When no policy matches or details are unclear, "
            "you ask for clarification or escalate for manual review."
        ),
        llm=shared_llm,
        allow_delegation=False,
        verbose=False,
    )

    return ticket_analysis_agent, policy_research_agent, response_generation_agent
