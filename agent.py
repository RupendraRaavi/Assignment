"""
agent.py — The Customer Insight Agent (Google ADK, Gemini-powered).

Wraps the four tools from tools.py and lets Gemini decide which to call for a
given natural-language query. The reasoning (which tools fire, and in what
order) is driven by the instruction below plus the tool docstrings.

Routing the agent is expected to learn from the instruction:
  - Aggregate / trend questions -> list_tickets, then loop extract_* over the
    results, then summarize the numbers.
  - Single-ticket questions      -> summarize_document / extract_core_issue
    directly on one ticket.
  - Mixed questions              -> do both: aggregate, then summarize a few
    representative tickets.

Run interactively:  python agent.py
"""

import asyncio

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

# Import the tools. Works both when run as a script (python agent.py) and when
# ADK imports this file as a package module (adk web), where `tools` is a
# sibling module and must be imported relatively.
try:
    from tools import (
        list_tickets,
        summarize_document,
        extract_core_issue,
        extract_entities,
        GEMINI_MODEL,
    )
except ImportError:
    from .tools import (
        list_tickets,
        summarize_document,
        extract_core_issue,
        extract_entities,
        GEMINI_MODEL,
    )

# Load GCP settings (project, location, Vertex flag, credentials) from .env.
load_dotenv()

APP_NAME = "customer_insight_agent"
USER_ID = "analyst"


# --- Agent definition --------------------------------------------------------

INSTRUCTION = """
You are a Customer Insight Agent for a support team. You answer questions about
a corpus of customer support tickets using the tools provided. Think about which
tools you actually need before calling them.

You have four tools:
- list_tickets(category, priority, ticket_type): a plain metadata lookup (no AI)
  that returns matching tickets (ticket_id + file path). Use it to find WHICH
  tickets are relevant before doing any analysis.
- summarize_document(path): a 1-2 sentence plain-English summary of one ticket.
- extract_core_issue(path): structured fields for one ticket (core_issue,
  category, urgency, key_metrics).
- extract_entities(path): named entities + sentiment score for one ticket.

How to decide:
- Aggregate / trend questions (e.g. "what are the most common high-priority
  issues?"): call list_tickets to get the relevant set, then call the extraction
  tools over those tickets, then aggregate the results yourself (counts,
  averages) and answer from the numbers. Do NOT analyze every ticket if the user
  only needs a few — sample a reasonable number.
- Single-ticket questions (e.g. "summarize ticket_0005"): call summarize_document
  or extract_core_issue directly on that one ticket. No listing needed.
- Mixed questions (e.g. "top issues with a couple of examples"): aggregate first,
  then summarize a few representative tickets.

Always ground your answer in tool output. Be concise. If you aggregated numbers,
briefly state them.
""".strip()


root_agent = Agent(
    name=APP_NAME,
    model=GEMINI_MODEL,
    instruction=INSTRUCTION,
    tools=[
        list_tickets,
        summarize_document,
        extract_core_issue,
        extract_entities,
    ],
)


# --- Runner / helper ---------------------------------------------------------

_session_service = InMemorySessionService()
_runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=_session_service,
)


async def ask(query: str, session_id: str = "default") -> str:
    """Send one query to the agent and return its final text answer."""
    # Ensure the session exists (idempotent create).
    await _session_service.create_session(
        app_name=APP_NAME, user_id=USER_ID, session_id=session_id
    )

    message = types.Content(role="user", parts=[types.Part(text=query)])

    final_text = ""
    async for event in _runner.run_async(
        user_id=USER_ID, session_id=session_id, new_message=message
    ):
        if event.is_final_response() and event.content:
            final_text = event.content.parts[0].text

    return final_text


# --- Interactive CLI ---------------------------------------------------------

async def _main() -> None:
    print("Customer Insight Agent — type a question, or 'quit' to exit.\n")
    while True:
        query = input("you > ").strip()
        if query.lower() in {"quit", "exit"}:
            break
        if not query:
            continue
        answer = await ask(query)
        print(f"\nagent > {answer}\n")


if __name__ == "__main__":
    asyncio.run(_main())
