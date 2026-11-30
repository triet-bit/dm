"""File-level integrity helpers shared by the style experiment command-line scripts."""

import json
from hashlib import file_digest, sha256
from pathlib import Path


def checksum(path: Path) -> str:
    """Hash a file without reading its complete contents into RAM."""
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def code_checksum(paths: list[Path]) -> str:
    """Hash an ordered list of relevant implementation files."""
    return sha256("".join(checksum(p) for p in paths).encode()).hexdigest()


def save_json(path: Path, value: dict) -> None:
    """Publish strict JSON using a same-directory temporary file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validated_manifest(path: Path, expected_names: set[str]) -> dict:
    """Reject incomplete output inventories, missing files and changed bytes."""
    manifest = json.loads(path.read_text())
    outputs = manifest.get("outputs")
    if (
        manifest.get("status") != "complete"
        or not isinstance(outputs, dict)
        or set(outputs) != expected_names
        or any(
            Path(name).name != name
            or not (path.parent / name).is_file()
            or checksum(path.parent / name) != digest
            for name, digest in outputs.items()
        )
    ):
        raise ValueError(f"Incomplete or corrupt cache: {path}")
    return manifest
