"""Streamlit UI for the Multi-Agent Customer Support Assistant.

Single interface supporting two independent orchestration engines
(CrewAI and Google ADK) sharing the same OpenAI model, read-only policy
JSON file, and seven-field Pydantic output contract.
"""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from common.config import get_openai_api_key, get_openai_model, get_openai_temperature
from common.schemas import FrameworkRunResult, TicketInput

SAMPLE_CASES: dict[str, dict[str, str]] = {
    "Custom input": {"customer_id": "", "order_id": "", "complaint": ""},
    "TC01 – Late delivery": {
        "customer_id": "C101",
        "order_id": "ORD1023",
        "complaint": (
            "I ordered a laptop accessory, and it was delivered four days late. "
            "I want compensation for the inconvenience caused."
        ),
    },
    "TC02 – Damaged product": {
        "customer_id": "C204",
        "order_id": "ORD2088",
        "complaint": (
            "My ceramic mug arrived cracked and completely unusable inside the shipping box. "
            "Please help me get this resolved."
        ),
    },
    "TC03 – Refund request": {
        "customer_id": "C315",
        "order_id": "ORD3091",
        "complaint": (
            "I placed an order yesterday but changed my mind and would like a full refund "
            "back to my original payment method."
        ),
    },
    "TC04 – Missing item": {
        "customer_id": "C412",
        "order_id": "ORD4150",
        "complaint": (
            "I ordered a keyboard and a wireless mouse, but only the keyboard was in the "
            "package. The mouse is missing from my order."
        ),
    },
    "TC05 – Unclear complaint": {
        "customer_id": "C509",
        "order_id": "",
        "complaint": "Things are not right with my purchase. Please fix this.",
    },
}


def dispatch_framework(framework: str, ticket: TicketInput) -> FrameworkRunResult:
    """Execute ONLY the selected orchestration framework."""
    if framework == "CrewAI":
        from crewai_implementation.crew import run_crewai_workflow

        return run_crewai_workflow(ticket)

    if framework == "Google ADK":
        from adk_implementation.agent import run_adk_workflow

        return run_adk_workflow(ticket)

    raise ValueError(f"Unsupported framework selected: {framework!r}")


def render_result(result: FrameworkRunResult) -> None:
    """Render the validated seven-field report and intermediate agent outputs."""
    report = result.report
    st.success(
        f"Completed via **{result.framework}** using `{result.model}` "
        f"in {result.elapsed_seconds:.2f}s (Pydantic validated)."
    )

    st.subheader("Final Customer Support Report")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Issue Category", report.issue_category)
    col2.metric("Sentiment", report.sentiment)
    col3.metric("Priority", report.priority)
    col4.metric("Escalation Required", "Yes" if report.escalation_required else "No")

    st.markdown(f"**Policy Reference:** `{report.policy_reference}`")
    if report.policy_reference.lower() == "no matching policy":
        st.info(
            "No matching policy exists in `data/policies.json` for this complaint. "
            "This is a valid business outcome — no refund or compensation eligibility "
            "was fabricated."
        )

    st.markdown(f"**Recommended Resolution:** {report.resolution}")

    st.markdown("**Draft Customer Response:**")
    st.write(report.customer_response)

    with st.expander("Validated JSON Output (7-field SupportReport contract)", expanded=False):
        st.json(report.model_dump())

    st.subheader("Intermediate Agent Outputs")
    for stage_name, stage_output in result.intermediate_outputs.items():
        with st.expander(stage_name, expanded=False):
            if stage_output:
                st.code(stage_output, language="json")
            else:
                st.caption("No intermediate output recorded for this step.")


def main() -> None:
    st.set_page_config(
        page_title="Multi-Agent Customer Support Assistant",
        page_icon="🛠️",
        layout="centered",
    )

    st.title("Multi-Agent Customer Support Assistant")
    st.caption(
        "Compare **CrewAI** (role-based sequential crew) and **Google ADK** "
        "(SequentialAgent + session state) on the same OpenAI model, policy JSON, "
        "and Pydantic output contract."
    )

    # Sidebar: shared configuration status & quick test case loader.
    with st.sidebar:
        st.header("Shared Configuration")
        try:
            shared_model = get_openai_model()
            shared_temp = get_openai_temperature()
            st.markdown(f"- **Provider:** OpenAI")
            st.markdown(f"- **Model:** `{shared_model}`")
            st.markdown(f"- **Temperature:** `{shared_temp}`")
        except Exception as exc:
            st.error(f"Config error: {exc}")

        api_key = get_openai_api_key(required=False)
        api_key_set = bool(api_key) and api_key != "your_openai_api_key"
        if api_key_set:
            st.markdown("- **OPENAI_API_KEY:** Configured in `.env`")
        else:
            st.warning(
                "**OPENAI_API_KEY** is not configured yet. Copy `.env.example` to "
                "`.env` and add a valid key to run live agents."
            )

        st.divider()
        st.subheader("Load Sample Test Case")
        selected_sample = st.selectbox("Scenario", list(SAMPLE_CASES.keys()))
        if st.button("Fill Form"):
            sample = SAMPLE_CASES[selected_sample]
            st.session_state["customer_id_input"] = sample["customer_id"]
            st.session_state["order_id_input"] = sample["order_id"]
            st.session_state["complaint_input"] = sample["complaint"]
            st.rerun()

    # Main submission form.
    with st.form("support_form"):
        col_cid, col_oid = st.columns(2)
        with col_cid:
            customer_id = st.text_input(
                "Customer ID (optional)",
                key="customer_id_input",
                placeholder="e.g. C101",
            )
        with col_oid:
            order_id = st.text_input(
                "Order ID (optional)",
                key="order_id_input",
                placeholder="e.g. ORD1023",
            )

        complaint = st.text_area(
            "Customer complaint",
            key="complaint_input",
            height=130,
            placeholder="My order was delivered late. I want compensation for the delay.",
        )

        framework = st.radio(
            "Framework",
            options=["CrewAI", "Google ADK"],
            horizontal=True,
        )

        submitted = st.form_submit_button("Analyze Complaint", type="primary")

    if submitted:
        # Step 1: Validate input before dispatching to any framework.
        try:
            ticket = TicketInput(
                complaint=complaint,
                customer_id=customer_id,
                order_id=order_id,
            )
        except ValidationError as exc:
            first_msg = exc.errors()[0].get("msg", str(exc))
            st.error(f"Invalid input: {first_msg}")
            st.stop()

        # Step 2: Execute ONLY the selected framework and handle runtime/validation errors.
        with st.spinner(f"Running {framework} sequential workflow..."):
            try:
                result = dispatch_framework(framework, ticket)
            except ImportError as exc:
                st.error(
                    f"Missing dependency for **{framework}**: `{exc}`. "
                    "Install project requirements with `pip install -r requirements.txt`."
                )
            except ValidationError as exc:
                st.error(
                    f"Validation failure: **{framework}** returned output that did not "
                    "match the seven-field SupportReport schema."
                )
                with st.expander("Validation error details"):
                    st.code(str(exc))
            except Exception as exc:
                st.error(f"Execution error in **{framework}**: {exc}")
            else:
                render_result(result)


if __name__ == "__main__":
    main()
