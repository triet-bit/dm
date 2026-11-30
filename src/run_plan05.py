"""Compact Plan05: scoped inputs, preflight, approved validation, lock and final test."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

from instacart_mining.evaluation.plan05_publication import create_final_lock, generate_report
from instacart_mining.evaluation.plan05_runner import preflight, run_final_test, run_validation


def main() -> None:
    """Require explicit batch approval; preflight is the default read-only operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare-inputs')
    for name in ('ids', 'orders', 'prior-items', 'final-items', 'products', 'output'):
        prepare.add_argument('--'+name, type=Path, required=True)
    prepare.add_argument('--split', choices=('train', 'validation'), default='validation')
    prepare.add_argument('--chunksize', type=int, default=100000)
    for name in ('preflight', 'validation', 'test'):
        child = commands.add_parser(name)
        child.add_argument('--manifest', type=Path, required=True)
        if name != 'preflight':
            child.add_argument('--output', type=Path, required=True)
            child.add_argument('--execute-approved-batch', action='store_true', required=True)
        if name == 'test':
            child.add_argument('--validation-output', type=Path, required=True)
            child.add_argument('--lock', type=Path, required=True)
    lock = commands.add_parser('lock')
    lock.add_argument('--validation-output', type=Path, required=True)
    lock.add_argument('--selection', type=Path, required=True)
    report = commands.add_parser('report')
    report.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'prepare-inputs':
        from instacart_mining.evaluation.plan05_inputs import prepare_inputs
        result = prepare_inputs(args.ids, args.orders, args.prior_items, args.final_items,
                                args.products, args.output, args.split, args.chunksize)
    elif args.command == 'preflight':
        result = preflight(args.manifest)
    elif args.command == 'validation':
        result = run_validation(args.manifest, args.output)
    elif args.command == 'test':
        result = run_final_test(args.manifest, args.validation_output, args.lock, args.output)
    elif args.command == 'lock':
        manifest = json.loads((args.validation_output/'plan05_manifest.json').read_text())
        selection = json.loads(args.selection.read_text())
        result = create_final_lock(args.validation_output/'final_lock.json', manifest, selection)
    else:
        manifest = json.loads((args.output/'plan05_manifest.json').read_text())
        generate_report(args.output, manifest)
        result = dict(status='complete', summary=str(args.output/'summary.md'))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
