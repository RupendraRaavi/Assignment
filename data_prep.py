"""
data_prep.py — One-time data preparation pipeline (not an agent tool).

What it does, in order:
  1. Stream the customer-support-tickets dataset from Hugging Face.
  2. Keep only English tickets with a non-trivial body.
  3. Stop as soon as we have MAX_TICKETS (convenience sample, not random).
  4. Give each ticket a stable ticket_id.
  5. Write one raw text file per ticket (subject + body) -> data/tickets/raw/.
  6. Build a metadata index (metadata.jsonl) used later by the list_tickets tool.

Design notes:
  - We stream instead of downloading all 61k rows: we only need 300 for the
    prototype, so we take the first 300 valid English tickets and stop.
  - `queue` is kept as the GROUND-TRUTH category label. Later, the Gemini-based
    extraction tool re-derives a category from raw text, and we compare the two
    (NER/gold vs. generative extraction) in the evaluation section.
  - This script writes local files only. Uploading to GCS is a separate step.
"""

import json
import os
from datasets import load_dataset

# --- Configuration -----------------------------------------------------------

DATASET_NAME = "Tobi-Bueck/customer-support-tickets"
MAX_TICKETS = 300          # cap the corpus for a cheap, fast prototype
MIN_BODY_CHARS = 20        # drop empty / near-empty bodies (one-line stubs)
LANGUAGE = "en"            # keep English tickets only

RAW_DIR = "data/tickets/raw"
METADATA_PATH = "data/metadata.jsonl"

# Ticket text fields we care about; everything else (answer, version, ...) is dropped.
TAG_FIELDS = ["tag_1", "tag_2", "tag_3", "tag_4", "tag_5", "tag_6", "tag_7", "tag_8"]


# --- Helpers -----------------------------------------------------------------

def is_valid(row: dict) -> bool:
    """Keep only English tickets whose body has real content."""
    if row.get("language") != LANGUAGE:
        return False
    body = (row.get("body") or "").strip()
    return len(body) >= MIN_BODY_CHARS


def collect_tags(row: dict) -> list[str]:
    """Gather the non-empty tag_1..tag_8 values into a clean list."""
    tags = []
    for field in TAG_FIELDS:
        value = row.get(field)
        if value and str(value).strip() and str(value).lower() != "nan":
            tags.append(str(value).strip())
    return tags


def clean_text(value: str) -> str:
    """Turn literal escape sequences (\\n, \\t, \\r) stored as text into real
    whitespace. The source dataset stores newlines as the two characters
    backslash-n, which would otherwise reach Gemini / the NL API as noise."""
    return (
        value.replace("\\n", "\n")
        .replace("\\t", "\t")
        .replace("\\r", "")
        .strip()
    )


def build_ticket_text(row: dict) -> str:
    """The raw document the tools will read: subject as a header, then body."""
    subject = clean_text(row.get("subject") or "")
    body = clean_text(row.get("body") or "")
    return f"Subject: {subject}\n\nBody:\n{body}\n"


# --- Main pipeline -----------------------------------------------------------

def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(METADATA_PATH), exist_ok=True)

    # Stream so we don't pull the whole 61k-row dataset just to keep 300.
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True)

    # Counters for an auditable drop funnel (goes into the report's Data Prep note).
    seen = 0
    kept = 0

    metadata_lines = []

    for row in dataset:
        seen += 1

        if not is_valid(row):
            continue

        kept += 1
        ticket_id = f"ticket_{kept:04d}"
        text_path = os.path.join(RAW_DIR, f"{ticket_id}.txt")

        # 1) Write the raw ticket text (what the extraction/summarization tools read).
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(build_ticket_text(row))

        # 2) Record a metadata row (what the list_tickets lookup tool filters on).
        metadata_lines.append({
            "ticket_id": ticket_id,
            "path": text_path,
            "queue": row.get("queue"),        # ground-truth category label
            "priority": row.get("priority"),  # low / medium / high
            "type": row.get("type"),          # Request / Incident / Problem / Change
            "tags": collect_tags(row),
        })

        if kept >= MAX_TICKETS:
            break

    # Write the metadata index as JSONL (one JSON object per line).
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        for item in metadata_lines:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Auditable summary of what happened.
    print("Data preparation complete.")
    print(f"  Rows scanned (streamed):   {seen}")
    print(f"  Tickets kept (en, >={MIN_BODY_CHARS} chars): {kept}")
    print(f"  Raw text files:            {RAW_DIR}/")
    print(f"  Metadata index:            {METADATA_PATH}")


if __name__ == "__main__":
    main()
