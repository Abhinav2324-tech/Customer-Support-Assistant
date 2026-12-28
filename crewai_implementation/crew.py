"""CrewAI sequential orchestration runner returning the unified FrameworkRunResult."""

from __future__ import annotations

import time

from crewai import Crew, Process

from common.config import configure_openai_env, get_openai_model
from common.schemas import (
    FrameworkRunResult,
    TicketInput,
    validate_support_report,
)
from crewai_implementation.agents import create_agents
from crewai_implementation.tasks import create_tasks


def build_crew() -> tuple[Crew, tuple]:
    """Build the sequential Crew and return (crew, tasks_tuple)."""
    ticket_agent, policy_agent, response_agent = create_agents()
    tasks = create_tasks(ticket_agent, policy_agent, response_agent)
    crew = Crew(
        agents=[ticket_agent, policy_agent, response_agent],
        tasks=list(tasks),
        process=Process.sequential,
        verbose=False,
    )
    return crew, tasks


def _task_output_to_text(task) -> str:
    output = getattr(task, "output", None)
    if output is None:
        return ""
    if getattr(output, "pydantic", None) is not None:
        return output.pydantic.model_dump_json(indent=2)
    raw = getattr(output, "raw", None)
    if raw is not None:
        return str(raw).strip()
    return str(output).strip()


def run_crewai_workflow(ticket: TicketInput) -> FrameworkRunResult:
    """Execute the complaint through the CrewAI sequential pipeline.

    Validates credentials, runs all three tasks sequentially with task context,
    collects intermediate outputs, and validates the final report with Pydantic.
    """
    configure_openai_env()
    model_name = get_openai_model()

    start_time = time.perf_counter()
    crew, (analysis_task, policy_task, response_task) = build_crew()

    crew_output = crew.kickoff(inputs={"ticket_text": ticket.to_prompt_text()})
    elapsed = round(time.perf_counter() - start_time, 2)

    intermediate_outputs = {
        "Ticket Analysis": _task_output_to_text(analysis_task),
        "Policy Research": _task_output_to_text(policy_task),
        "Response Generation": _task_output_to_text(response_task),
    }

    # Prefer the structured Pydantic output if CrewAI produced one, then validate
    # strictly against the shared SupportReport contract.
    raw_final: object = ""
    if getattr(crew_output, "pydantic", None) is not None:
        raw_final = crew_output.pydantic.model_dump()
        raw_text = crew_output.pydantic.model_dump_json(indent=2)
    elif getattr(crew_output, "json_dict", None):
        raw_final = crew_output.json_dict
        raw_text = str(getattr(crew_output, "raw", crew_output))
    else:
        raw_text = str(getattr(crew_output, "raw", crew_output)).strip()
        raw_final = raw_text

    report = validate_support_report(raw_final)

    return FrameworkRunResult(
        framework="CrewAI",
        model=model_name,
        report=report,
        intermediate_outputs=intermediate_outputs,
        raw_output=raw_text,
        elapsed_seconds=elapsed,
    )
