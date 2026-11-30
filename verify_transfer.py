"""Verify transferred project payloads and optionally compare the pinned runtime."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path


def main() -> None:
    """Check every packaged file against its SHA256 digest; do not modify files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-env', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'TRANSFER_MANIFEST.json').read_text())
    for number, (name, item) in enumerate(manifest['files'].items(), 1):
        path = root / name
        if not path.is_file() or path.stat().st_size != item['bytes']:
            raise ValueError(f'Missing file or size mismatch: {name}')
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != item['sha256']:
            raise ValueError(f'Checksum mismatch: {name}')
        if number % 500 == 0:
            print(f'Verified {number} files', flush=True)
    print(f'Payload verified: {len(manifest["files"])} files')
    if args.check_env:
        environment = json.loads((root / 'migration_environment.json').read_text())
        if platform.python_version() != environment['python_version']:
            raise ValueError('Python version differs from exported environment')
        for name, expected in environment['critical_packages'].items():
            if importlib.metadata.version(name) != expected:
                raise ValueError(f'Installed package version differs: {name}')
        print('Critical runtime versions match')


if __name__ == '__main__':
    main()
