# Customer Insight Agent (GCP + Google ADK)

A prototype that turns a corpus of customer-support tickets into answers. An
agent built on the **Google Agent Development Kit (ADK)** decides which tools to
call for a natural-language question, using **Gemini (Vertex AI)** for
summarization and structured extraction and the **Cloud Natural Language API**
for entity/sentiment analysis.

## What it does

Given a question like *"How many high-priority billing tickets are there, and
what are they about?"*, the agent:

1. filters the ticket corpus by metadata (category / priority / type),
2. summarizes or extracts the core issue from individual tickets with Gemini,
3. optionally pulls entities + sentiment with the Natural Language API,
4. and returns a grounded answer based only on the retrieved tickets.

## Architecture

```
                    ┌─────────────────────────────┐
   user question →  │  Customer Insight Agent      │  (Google ADK + Gemini)
                    │  picks tools from the query  │
                    └──────────────┬──────────────┘
                                   │ calls
        ┌──────────────┬──────────┴───────┬───────────────────┐
        ▼              ▼                  ▼                   ▼
  list_tickets   summarize_document  extract_core_issue   extract_entities
  (metadata,      (Gemini)           (Gemini, JSON)       (NL API: entities
   no AI)                                                  + sentiment)
        │              │                  │                   │
        └──────────────┴──────────────────┴───────────────────┘
                                   │ reads via
                          ┌────────▼─────────┐
                          │  data_access.py  │  local files  ↔  GCS (gs://)
                          └──────────────────┘
```

## Project layout

| File | Purpose |
|------|---------|
| `data_prep.py` | One-time pipeline: streams the dataset, keeps 300 English tickets, writes raw text files + `metadata.jsonl`. (It's in the repo already but you can rerun and increase the dataset to test more extensively). | 
| `data_access.py` | Single source of truth for where the data lives and how it's read (local filesystem **or** GCS). |
| `tools.py` | The four agent tools as plain Python functions (`list_tickets`, `summarize_document`, `extract_core_issue`, `extract_entities`). |
| `agent.py` | The ADK agent that wraps the tools and routes queries. Runnable interactively. |
| `evaluate.py` | Offline evaluation: category-classification accuracy (exact + grouped) plus qualitative summary/entity samples. |
| `upload_to_gcs.py` | One-time step to publish the local `data/` tree to a Cloud Storage bucket. |
| `eda.ipynb` | Exploratory data analysis + charts. |

## Dataset

[`Tobi-Bueck/customer-support-tickets`](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
(Hugging Face). We stream it and take the first 300 valid English tickets as a
small, cheap prototype corpus. The dataset's `queue` field is kept as the
ground-truth category label used in evaluation.

## GCP requirements

The prototype uses two Google Cloud APIs, which may live in one project or two:

| Capability | API | Auth |
|------------|-----|------|
| Summaries + structured extraction | **Vertex AI** (Gemini) | `GOOGLE_APPLICATION_CREDENTIALS` |
| Entities + sentiment | **Cloud Natural Language API** | `GOOGLE_APPLICATION_CREDS_NEW` |
| Dataset storage (optional) | **Cloud Storage** | `GOOGLE_APPLICATION_CREDS_NEW` |

Enable the **Vertex AI**, **Cloud Natural Language**, and (optionally) **Cloud
Storage** APIs on the relevant project(s), and grant the service account(s) the
matching roles (`roles/aiplatform.user`, `roles/language.viewer` or usage via
the NL API, `roles/storage.objectAdmin`).

## Setup

```bash
# 1. Create a virtual environment (uv shown; venv/pip also fine) and install deps
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# 2. Configure GCP credentials + settings in a .env file (see below)

# 3. Prepare the data (one time — writes data/tickets/raw/ + data/metadata.jsonl)
python data_prep.py
```

### `.env`

```dotenv
GOOGLE_GENAI_USE_VERTEXAI="True"
GOOGLE_CLOUD_PROJECT="<your-vertex-project>"
GOOGLE_CLOUD_LOCATION="us-central1"
GOOGLE_APPLICATION_CREDENTIALS="/path/to/vertex-service-account.json"

# Service-account key for the Natural Language API + Cloud Storage
GOOGLE_APPLICATION_CREDS_NEW="/path/to/nl-storage-service-account.json"

# Where the data lives: a local directory (default) or a GCS location.
# DATA_ROOT="data"
# DATA_ROOT="gs://your-bucket"

# Optional: bucket name for upload_to_gcs.py
# GCS_BUCKET="your-bucket"
```

## Usage

```bash
# Ask the agent questions interactively
python agent.py

# Or run it in the ADK web UI
adk web

# Run the offline evaluation (writes data/eval_report.txt + eval_results*.json)
python evaluate.py

# Publish the dataset to Cloud Storage (one time)
python upload_to_gcs.py
```

### Local ↔ cloud data

All reads go through `data_access.py`, so switching from local files to Cloud
Storage is a single environment variable — no code changes:

```dotenv
DATA_ROOT="gs://your-bucket"
```

## Evaluation

`evaluate.py` scores Gemini's category classification against the dataset's gold
`queue` label on a sample of tickets, reporting two numbers:

- **Exact-match accuracy** — the predicted queue equals the gold queue.
- **Grouped accuracy** — both are mapped to coarse business areas
  (Technical / Billing / Sales / Returns / General) first.

The gap between the two is expected: several source queues overlap heavily
(e.g. *Technical Support* vs *IT Support* vs *Service Outages*), so many
"misses" are actually correct at the business-triage level. It also emits
qualitative summary and entity samples for a NER-vs-generative comparison.

## Notes

- `upload_to_gcs.py` is a demonstration of publishing data to GCS; the agent
  itself runs locally against Vertex AI and the NL API.
- The corpus is a convenience sample (first 300 valid English tickets), not a
  random draw — it is sized for a fast, low-cost prototype.
