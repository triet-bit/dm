"""Dependency-gated entrypoint for compact stability experiments."""
import argparse
import json
from pathlib import Path

from instacart_mining.evaluation.plan04_stability import run_stability


def main() -> None:
    """Preflight by default; execute only after explicit resource approval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--shortlist', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--history-manifest', type=Path)
    parser.add_argument('--execute-approved-batch', action='store_true')
    parser.add_argument('--execution-manifest', type=Path)
    args = parser.parse_args()
    if args.execution_manifest:
        import hashlib
        lock = json.loads(args.execution_manifest.read_text())
        if lock.get('status') != 'READY_TO_RUN':
            raise ValueError('Plan04 is not ready')
        for group in ('files', 'code'):
            for name, expected in lock[group].items():
                if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
                    raise ValueError('Execution binding changed: ' + name)
        for job in lock['jobs']:
            if job.get('sha256') and hashlib.sha256(
                    Path(job['path']).read_bytes()).hexdigest() != job['sha256']:
                raise ValueError('Reused checkpoint checksum mismatch')
    print(json.dumps(run_stability(args.manifest, args.shortlist, args.output,
                                  execute=args.execute_approved_batch,
                                  history_manifest=args.history_manifest), indent=2))


if __name__ == '__main__':
    main()
