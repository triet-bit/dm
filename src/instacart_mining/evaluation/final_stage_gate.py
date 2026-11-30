"""Enforce owner-approved immutable source access before held-out preparation."""

from __future__ import annotations

import json
from pathlib import Path

from instacart_mining.evaluation.compact_models import digest
from instacart_mining.evaluation.plan05_publication import create_final_lock
from style_experiment_io import checksum


def verify_source_lock(path: Path) -> dict:
    """Validate approval, content identity and every bound source before test reads."""
    record = json.loads(path.read_text())
    payload = {k: v for k, v in record.items() if k != "lock_id"}
    if (
        record.get("schema_version") != "final-source-lock-v1"
        or record.get("owner_approved") is not True
        or record.get("lock_id") != digest(payload)
    ):
        raise ValueError("Invalid source access lock")
    for name, expected in record["files"].items():
        if checksum(Path(name)) != expected:
            raise ValueError("Source access signature mismatch: " + name)
    return record


def create_source_lock(path: Path, payload: dict) -> dict:
    """Publish exclusively; source authorization permits preparation, not evaluation."""
    if payload.get("schema_version") != "final-source-lock-v1":
        raise ValueError("Invalid source lock schema")
    record = dict(payload, lock_id=digest(payload))
    with path.open("x") as stream:
        json.dump(record, stream, indent=2)
    verify_source_lock(path)
    return record


def evaluation_lock(path: Path, manifest: dict, selection: dict, source_lock: Path) -> dict:
    """Require valid source authorization before official materialized evaluation lock."""
    verify_source_lock(source_lock)
    return create_final_lock(path, manifest, selection)
