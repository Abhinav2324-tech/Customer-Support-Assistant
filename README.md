# Multi-Agent Customer Support Assistant

A retail customer support application implemented with **two independent agentic AI frameworks** — **CrewAI** and **Google ADK** — sharing the **same OpenAI model**, **read-only policy JSON file**, **seven-field Pydantic output contract**, and a single **Streamlit UI**.

> **LLM Configuration Note:** While the original reference document lists Google Gemini, this implementation is configured to use **OpenAI** (`OPENAI_API_KEY` + `OPENAI_MODEL`, default `gpt-4o-mini`) as the single shared LLM across both **CrewAI** and **Google ADK** (via ADK's `LiteLlm` adapter). Both frameworks still share the exact same model ID, temperature, input complaints, policy JSON, and Pydantic output contract for a fair side-by-side comparison.

---

## System Architecture

```text
Streamlit UI (app.py)
  Complaint + optional Customer/Order IDs + Framework Selection
          │
          ▼
Input Validation & Framework Dispatcher
  Executes ONLY the selected implementation
     ├──► CrewAI (crewai_implementation/)          [Process.sequential + task context]
     └──► Google ADK (adk_implementation/)         [SequentialAgent + session state]
                    │
                    ├── Shared OpenAI Model & Settings (common/config.py + .env)
                    ├── Shared Read-Only Policy Lookup (data/policies.json + common/policy_lookup.py)
                    ▼
Common Pydantic Validation (common/schemas.py — 7-field SupportReport)
                    │
                    ▼
Streamlit Result / Intermediate Outputs / Error Display
```

### Three Specialized Agents (Both Frameworks)

1. **Ticket Analysis Agent** — Classifies complaint category, analyses sentiment, assigns priority, and extracts customer/order IDs and details.
2. **Policy Research Agent** — Calls the custom policy search tool against `data/policies.json`, identifies applicable conditions, and reports either the matching policy or an explicit `No matching policy` outcome.
3. **Response Generation Agent** — Produces a polite draft reply, summarizes the policy-grounded resolution, determines `escalation_required`, and emits the validated seven-field JSON report.

> **Policy Safety Rule:** Neither framework invents refund, replacement, or compensation eligibility when `data/policies.json` does not establish it. A missing policy match (e.g., *Missing Item* or *General / Needs clarification*) is a valid business outcome, not a runtime error.

---

## Common Output Contract (`common/schemas.py`)

Both frameworks validate their final output against `SupportReport`:

```json
{
  "issue_category": "Delivery Delay",
  "sentiment": "Negative",
  "priority": "Medium",
  "policy_reference": "Late Delivery Policy",
  "resolution": "Check compensation eligibility",
  "customer_response": "We apologise for the delay...",
  "escalation_required": false
}
```

---

## CrewAI vs. Google ADK Comparison

| Dimension | CrewAI (`crewai_implementation/`) | Google ADK (`adk_implementation/`) |
|---|---|---|
| Orchestration primitive | `Crew` with `Process.sequential` | Root `SequentialAgent` + `Runner` |
| Core building blocks | `Agent` (role, goal, backstory) + `Task` | `LlmAgent` sub-agents in an ordered hierarchy |
| Shared LLM adapter | `crewai.LLM(model="openai/...")` | `google.adk.models.lite_llm.LiteLlm(model="openai/...")` |
| Tool definition | `@tool("Company Policy Lookup")` | Plain Python function tool `policy_search_tool` |
| Inter-agent data passing | Task `context=[...]` chaining | Shared `InMemorySessionService` state via `output_key` & `{key}` interpolation |
| Execution style | Deterministic sequential task pipeline (`allow_delegation=False`) | Deterministic sequential workflow (vs. LLM-driven delegation in coordinator agents) |
| Structured validation | `output_pydantic=SupportReport` + shared `validate_support_report()` | Prompted JSON + shared `validate_support_report()` |

---

## Project Structure

```text
customer_support_assistant/
├── app.py                        # Unified Streamlit UI & dispatcher
├── crewai_implementation/
│   ├── __init__.py
│   ├── agents.py                 # 3 role-based CrewAI agents (OpenAI)
│   ├── tasks.py                  # 3 sequential tasks with task context
│   ├── tools.py                  # Custom CrewAI @tool policy lookup
│   └── crew.py                   # Crew runner returning FrameworkRunResult
├── adk_implementation/
│   ├── __init__.py
│   ├── agent.py                  # Root SequentialAgent + LiteLlm (OpenAI) + Runner
│   └── tools.py                  # Custom ADK function tool policy lookup
├── common/
│   ├── __init__.py
│   ├── config.py                 # Shared OpenAI model/temp/API key config
│   ├── policy_lookup.py          # Read-only JSON policy search helper
│   └── schemas.py                # TicketInput, SupportReport, validation helpers
├── data/
│   └── policies.json             # Read-only retail company policy dataset
├── tests/
│   └── test_cases.py             # Offline unit tests + live TC01–TC05 runner
├── .env.example                  # Safe environment variable template
├── .gitignore                    # Excludes .env, venv/, __pycache__, secrets
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=your_real_openai_api_key
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.2
```

> Never hardcode API keys in source files or commit `.env` to Git.

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

---

## Test Cases (`tests/test_cases.py`)

| ID | Input Scenario | Expected Category | Policy Match |
|---|---|---|---|
| TC01 | Late delivery complaint (`C101` / `ORD1023`) | Delivery Delay | `Late Delivery Policy` |
| TC02 | Damaged product received | Damaged Product | `Damaged Product Policy` |
| TC03 | Customer requesting refund | Refund | `Refund Policy` |
| TC04 | Missing item in order | Missing Item | `No matching policy` |
| TC05 | Unclear customer complaint | General / Needs clarification | `No matching policy` |

### Run offline contract & unit tests (no API key required)

```bash
pytest tests/test_cases.py -v
```

### Run live end-to-end comparison against both engines (requires `OPENAI_API_KEY`)

```bash
python tests/test_cases.py --live
```

Target a single engine:

```bash
python tests/test_cases.py --live --framework crewai
python tests/test_cases.py --live --framework adk
```

### Run with Google ADK CLI (optional)

Because `adk_implementation/agent.py` exports `root_agent`, you can also inspect the ADK pipeline with:

```bash
adk run adk_implementation
```

---

## Git Workflow

- `main` starts with only `README.md`.
- Each component is developed on its own `feature/<short-name>` branch created from `main`:
  - `feature/project-setup`
  - `feature/crewai-workflow`
  - `feature/google-adk-workflow`
  - `feature/streamlit-ui`
  - `feature/tests-and-docs`
- Commits follow `[Abhinav]:short info about the commit`.
- Each feature branch is pushed to GitHub and merged into `main` before creating the next feature branch.

---

## AI Assistance Disclosure

Google Antigravity was used to scaffold the project structure, implement both the CrewAI and Google ADK workflows with OpenAI, create the Streamlit UI, write the test suite, and draft documentation. Every component follows the provided project specification and architecture diagrams.
