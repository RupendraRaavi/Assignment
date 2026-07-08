"""
tools.py — The agent's tools, written as plain Python functions.

Each function is standalone and testable on its own. In the final step they get
wrapped as ADK FunctionTools for the agent, but the logic lives here.

Tools:
  list_tickets        — metadata lookup, NO AI
  summarize_document  — Gemini
  extract_core_issue  — Gemini
  extract_entities    — Cloud Natural Language API

Data location (local vs GCS) is handled entirely in data_access.py; these tools
just read through its helpers.
"""

import json
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.cloud import language_v1
from google.oauth2 import service_account
from pydantic import BaseModel

# All data-location / reading logic (local or GCS) lives in data_access.py.
from data_access import read_ticket_text, load_metadata

# Load .env (GOOGLE_CLOUD_PROJECT, LOCATION, credentials, Vertex flag).
load_dotenv()

# --- Configuration -----------------------------------------------------------

# Gemini model used for summarization and extraction.
GEMINI_MODEL = "gemini-2.5-flash"


# --- Gemini client -----------------------------------------------------------

# Created once, lazily, and reused. Reads project/location/Vertex settings from
# the environment (set in .env), so no credentials are hard-coded here.
_genai_client: genai.Client | None = None


def _get_genai_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        # Explicitly point the SDK at Vertex AI and read the project/region from
        # the environment (loaded from .env above). The service-account key is
        # picked up from GOOGLE_APPLICATION_CREDENTIALS via Application Default
        # Credentials — no key material is handled in code.
        _genai_client = genai.Client(
            vertexai=True,
            project=os.environ["GOOGLE_CLOUD_PROJECT"],
            location=os.environ["GOOGLE_CLOUD_LOCATION"],
        )
    return _genai_client


# Cloud Natural Language client, created once and reused. It authenticates with
# the same service-account key (GOOGLE_APPLICATION_CREDENTIALS).
_language_client: language_v1.LanguageServiceClient | None = None


def _get_language_client() -> language_v1.LanguageServiceClient:
    global _language_client
    if _language_client is None:
        # The Natural Language API is enabled on a separate project, so we
        # authenticate this client with its own service-account key
        # (GOOGLE_APPLICATION_CREDS_NEW). The NL API is a global endpoint and
        # derives the project from the key itself — no project/location needed.
        # Falls back to default credentials if the variable is not set.
        creds_path = os.environ.get("GOOGLE_APPLICATION_CREDS_NEW")
        if creds_path:
            credentials = service_account.Credentials.from_service_account_file(
                creds_path
            )
            _language_client = language_v1.LanguageServiceClient(
                credentials=credentials
            )
        else:
            _language_client = language_v1.LanguageServiceClient()
    return _language_client


# --- Tool: list_tickets ------------------------------------------------------

# Valid filter values, listed explicitly so the agent knows the vocabulary it
# may pass. These mirror the labels present in the dataset.
VALID_CATEGORIES = [
    "Billing and Payments",
    "Customer Service",
    "General Inquiry",
    "Human Resources",
    "IT Support",
    "Product Support",
    "Returns and Exchanges",
    "Sales and Pre-Sales",
    "Service Outages and Maintenance",
    "Technical Support",
]
VALID_PRIORITIES = ["low", "medium", "high"]
VALID_TYPES = ["Request", "Incident", "Problem", "Change"]


def list_tickets(category: str | None = None,
                 priority: str | None = None,
                 ticket_type: str | None = None) -> list[dict]:
    """Filter the ticket metadata index and return matching tickets.

    This is a plain lookup over the metadata — NO AI. The agent uses it to
    narrow down *which* tickets to analyze before calling the AI tools.

    Args:
        category: filter by queue. One of:
            "Billing and Payments", "Customer Service", "General Inquiry",
            "Human Resources", "IT Support", "Product Support",
            "Returns and Exchanges", "Sales and Pre-Sales",
            "Service Outages and Maintenance", "Technical Support".
        priority: filter by priority. One of: "low", "medium", "high".
        ticket_type: filter by type. One of:
            "Request", "Incident", "Problem", "Change".

    All filters are optional and case-insensitive. Passing none returns every
    ticket.

    Returns:
        List of {ticket_id, path, queue, priority, type} dicts that match.
    """
    tickets = load_metadata()

    def matches(t: dict) -> bool:
        if category and (t.get("queue") or "").lower() != category.lower():
            return False
        if priority and (t.get("priority") or "").lower() != priority.lower():
            return False
        if ticket_type and (t.get("type") or "").lower() != ticket_type.lower():
            return False
        return True

    return [
        {
            "ticket_id": t["ticket_id"],
            "path": t["path"],
            "queue": t.get("queue"),
            "priority": t.get("priority"),
            "type": t.get("type"),
        }
        for t in tickets
        if matches(t)
    ]


# --- Tool: summarize_document ------------------------------------------------

def summarize_document(path: str) -> str:
    """Generate a concise, human-readable summary of a ticket.

    Reads the raw ticket text at `path` and asks Gemini for a 1-2 sentence
    plain-English summary of what the customer needs.

    Args:
        path: file path to the raw ticket text (from list_tickets).

    Returns:
        A 1-2 sentence summary string.
    """
    text = read_ticket_text(path)

    prompt = (
        "Summarize the following customer support ticket in 1-2 short, "
        "plain-English sentences. Focus on what the customer needs. "
        "Do not add a preamble.\n\n"
        f"{text}"
    )

    response = _get_genai_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
    )
    return response.text.strip()


# --- Tool: extract_core_issue ------------------------------------------------

class CoreIssue(BaseModel):
    """Structured result of the core-issue extraction."""
    core_issue: str      # one sentence: the underlying problem
    category: str        # Gemini's own category guess (compared vs. gold queue)
    urgency: str         # "low" | "medium" | "high"
    key_metrics: list[str]  # any concrete numbers/quantities mentioned


def extract_core_issue(path: str) -> dict:
    """Use Gemini to extract the core issue of a ticket as structured data.

    Unlike summarize_document (free text), this returns typed fields so the
    agent can aggregate over them. `category` is Gemini's own generative guess,
    which we later compare against the gold `queue` label from the metadata
    (the NER/gold vs. generative-extraction discussion).

    Args:
        path: file path to the raw ticket text (from list_tickets).

    Returns:
        Dict with keys: core_issue, category, urgency, key_metrics.
    """
    text = read_ticket_text(path)

    prompt = (
        "Analyze the following customer support ticket and extract:\n"
        "- core_issue: one sentence describing the underlying problem\n"
        "- category: the single best category for this ticket\n"
        "- urgency: one of low, medium, high\n"
        "- key_metrics: any concrete numbers or quantities mentioned "
        "(empty list if none)\n\n"
        f"{text}"
    )

    # response_schema forces Gemini to return JSON matching CoreIssue, so we
    # don't have to parse free text or handle malformed output.
    response = _get_genai_client().models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CoreIssue,
        ),
    )
    return json.loads(response.text)


# --- Tool: extract_entities --------------------------------------------------

def extract_entities(path: str) -> dict:
    """Use the Cloud Natural Language API to extract entities and sentiment.

    This is classic NER (names, organizations, products, locations) plus an
    overall document sentiment score — a pre-trained model, not generative.
    Contrast with extract_core_issue, which uses Gemini to *interpret* the text.

    Args:
        path: file path to the raw ticket text (from list_tickets).

    Returns:
        Dict with:
          entities: list of {name, type} (deduplicated, most salient first)
          sentiment_score: float in [-1.0, 1.0]  (negative -> unhappy customer)
    """
    text = read_ticket_text(path)
    document = language_v1.Document(
        content=text,
        type_=language_v1.Document.Type.PLAIN_TEXT,
    )
    client = _get_language_client()

    # One call for entities, one for overall sentiment.
    entity_response = client.analyze_entities(document=document)
    sentiment_response = client.analyze_sentiment(document=document)

    # Keep entity name + human-readable type; the API already orders by salience.
    entities = [
        {"name": e.name, "type": language_v1.Entity.Type(e.type_).name}
        for e in entity_response.entities
    ]

    return {
        "entities": entities,
        "sentiment_score": round(sentiment_response.document_sentiment.score, 3),
    }


# --- Quick manual test -------------------------------------------------------

if __name__ == "__main__":
    all_tickets = list_tickets()
    print(f"Total tickets: {len(all_tickets)}")

    high_tech = list_tickets(category="Technical Support", priority="high")
    print(f"High-priority Technical Support tickets: {len(high_tech)}")
    for t in high_tech[:3]:
        print(f"  {t['ticket_id']} | {t['queue']} | {t['priority']} | {t['type']}")

    # Test the first Gemini call on one ticket.
    print("\n--- summarize_document (ticket_0001) ---")
    print(summarize_document("data/tickets/raw/ticket_0001.txt"))

    print("\n--- extract_core_issue (ticket_0001) ---")
    print(json.dumps(extract_core_issue("data/tickets/raw/ticket_0001.txt"), indent=2))

    print("\n--- extract_entities (ticket_0001) ---")
    print(json.dumps(extract_entities("data/tickets/raw/ticket_0001.txt"), indent=2))

