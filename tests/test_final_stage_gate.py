"""Two-stage source gate rejects missing approval and source mutations."""

import json

import pytest

from instacart_mining.evaluation.final_stage_gate import create_source_lock, verify_source_lock
from style_experiment_io import checksum


def test_source_lock_is_exclusive_and_detects_mutation(tmp_path):
    source = tmp_path / "source"
    source.write_text("original")
    lock = tmp_path / "lock.json"
    payload = dict(
        schema_version="final-source-lock-v1",
        owner_approved=True,
        files={str(source): checksum(source)},
    )
    create_source_lock(lock, payload)
    verify_source_lock(lock)
    with pytest.raises(FileExistsError):
        create_source_lock(lock, payload)
    source.write_text("changed")
    with pytest.raises(ValueError, match="signature"):
        verify_source_lock(lock)


def test_source_lock_requires_approval_and_integrity(tmp_path):
    lock = tmp_path / "lock.json"
    with pytest.raises(ValueError, match="Invalid"):
        create_source_lock(
            lock, dict(schema_version="final-source-lock-v1", owner_approved=False, files={})
        )
    data = json.loads(lock.read_text())
    data["owner_approved"] = True
    lock.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Invalid"):
        verify_source_lock(lock)
