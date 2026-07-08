"""
data_access.py — where the data lives and how we read it.

This module is the single place that knows about data locations. The dataset can
sit on the local filesystem or in Cloud Storage, and everything else in the
project reads through the helpers here without caring which one is active.

Switching local <-> cloud is one environment variable:
    DATA_ROOT="data"                          # local directory (default)
    DATA_ROOT="gs://my-bucket[/prefix]"       # Cloud Storage

Keeping this separate from tools.py keeps the agent's tools focused on their
logic, while all GCS/filesystem plumbing stays in one small, testable module.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google.oauth2 import service_account

# Load .env so DATA_ROOT and credential paths are available on import.
load_dotenv()

# --- Configuration -----------------------------------------------------------

# Single source of truth for where the data lives. Set DATA_ROOT to a local
# directory ("data") or a Cloud Storage location ("gs://bucket[/prefix]").
DATA_ROOT = os.environ.get("DATA_ROOT", "data")
METADATA_PATH = f"{DATA_ROOT.rstrip('/')}/metadata.jsonl"


def is_gcs(location: str) -> bool:
    """True if a location string points at Cloud Storage (gs://...)."""
    return location.startswith("gs://")


# --- Cloud Storage client ----------------------------------------------------

# Created once, lazily, and only when a gs:// location is actually used.
_storage_client = None


def get_storage_client():
    """Lazy Cloud Storage client.

    Imported and constructed only when needed (GCS access or upload), so purely
    local runs don't require the storage library. Authenticates with the
    personal-project key (GOOGLE_APPLICATION_CREDS_NEW) — the same key used to
    upload the data — and falls back to default credentials.
    """
    global _storage_client
    if _storage_client is None:
        from google.cloud import storage  # imported lazily: only needed for GCS

        creds_path = os.environ.get("GOOGLE_APPLICATION_CREDS_NEW")
        if creds_path:
            credentials = service_account.Credentials.from_service_account_file(
                creds_path
            )
            _storage_client = storage.Client(
                credentials=credentials, project=credentials.project_id
            )
        else:
            _storage_client = storage.Client()
    return _storage_client


# --- Reading -----------------------------------------------------------------

def split_gcs_uri(uri: str) -> tuple[str, str]:
    """Split 'gs://bucket/path/to/blob' into ('bucket', 'path/to/blob')."""
    without_scheme = uri[len("gs://"):]
    bucket, _, blob = without_scheme.partition("/")
    return bucket, blob


def read_text(location: str) -> str:
    """Read a UTF-8 text file from either the local filesystem or GCS,
    depending on whether the location is a gs:// URI."""
    if is_gcs(location):
        bucket_name, blob_name = split_gcs_uri(location)
        blob = get_storage_client().bucket(bucket_name).blob(blob_name)
        return blob.download_as_text()
    return Path(location).read_text(encoding="utf-8")


def resolve_data_path(path: str) -> str:
    """Rebase a stored ticket path onto the current DATA_ROOT.

    Metadata stores paths like 'data/tickets/raw/ticket_0001.txt'. We drop the
    leading 'data/' and re-anchor the remainder on DATA_ROOT, so the same
    metadata works whether DATA_ROOT is a local folder or a gs:// bucket.
    """
    parts = Path(path).parts
    if parts and parts[0] == "data":
        parts = parts[1:]
    rel = "/".join(parts)
    return f"{DATA_ROOT.rstrip('/')}/{rel}"


def read_ticket_text(path: str) -> str:
    """Read a raw ticket by the path stored in metadata, honoring DATA_ROOT."""
    return read_text(resolve_data_path(path))


def load_metadata() -> list[dict]:
    """Read the metadata index (one JSON object per line)."""
    lines = read_text(METADATA_PATH).splitlines()
    return [json.loads(line) for line in lines if line.strip()]
