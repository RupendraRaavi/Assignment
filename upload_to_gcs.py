"""
upload_to_gcs.py — one-time step: push the local data/ directory to GCS.

This mirrors the local `data/` tree (raw ticket text files, metadata.jsonl, and
the EDA/eval artifacts) into a Cloud Storage bucket, so the dataset lives in the
cloud as the source of truth for a productionised pipeline.

The running prototype reads the tickets locally by default (DATA_ROOT); this
script is the "publish the data to the cloud" step and demonstrates that the
pipeline output is portable to GCS. To have the tools read from GCS instead,
set DATA_ROOT="gs://<bucket>" — data_access.py handles the rest.

Auth: reuses the shared Cloud Storage client from data_access.py, which uses the
personal-project key (GOOGLE_APPLICATION_CREDS_NEW). Bucket name/prefix come
from the environment.
"""

import os
from pathlib import Path

from data_access import DATA_ROOT, get_storage_client

# --- Configuration -----------------------------------------------------------

# Local directory to publish. If DATA_ROOT is already a gs:// location there is
# nothing to upload, so we default to the local "data" folder for this script.
LOCAL_DATA_DIR = Path("data" if DATA_ROOT.startswith("gs://") else DATA_ROOT)
# Bucket names are globally unique; override via .env if this one is taken.
BUCKET_NAME = os.environ.get("GCS_BUCKET", "rupendra-gcp-support-tickets")
# Optional "folder" inside the bucket (e.g. a dataset version). Empty = root.
GCS_PREFIX = os.environ.get("GCS_PREFIX", "")
# Region for the bucket if it has to be created.
BUCKET_LOCATION = "us-central1"


# --- Bucket ------------------------------------------------------------------

def _get_or_create_bucket(client, name):
    """Return the bucket, creating it in BUCKET_LOCATION if it does not exist."""
    bucket = client.bucket(name)
    if bucket.exists():
        return bucket
    print(f"Bucket '{name}' not found — creating in {BUCKET_LOCATION}.")
    return client.create_bucket(name, location=BUCKET_LOCATION)


# --- Upload ------------------------------------------------------------------

def main() -> None:
    client = get_storage_client()
    bucket = _get_or_create_bucket(client, BUCKET_NAME)

    files = sorted(p for p in LOCAL_DATA_DIR.rglob("*") if p.is_file())
    if not files:
        print(f"No files found under {LOCAL_DATA_DIR}/ — nothing to upload.")
        return

    for path in files:
        # Preserve the folder structure under data/ inside the bucket.
        rel = path.relative_to(LOCAL_DATA_DIR).as_posix()
        blob_name = f"{GCS_PREFIX}/{rel}" if GCS_PREFIX else rel
        bucket.blob(blob_name).upload_from_filename(str(path))

    prefix = f"/{GCS_PREFIX}" if GCS_PREFIX else ""
    print(f"Uploaded {len(files)} files to gs://{BUCKET_NAME}{prefix}")


if __name__ == "__main__":
    main()
