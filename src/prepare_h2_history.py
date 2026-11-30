"""Prepare isolated H2 C20 prefix cache from explicitly scoped validation inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from instacart_mining.evaluation.compact_models import atomic_json
from instacart_mining.features.h2_prefix import adjusted_prefix_views
from instacart_mining.features.history_adjusted import H2, brute_force_distinct


def checksum(path: Path) -> str:
    """Stream SHA256 without loading large sources into memory."""
    value = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def prepare(orders_path: Path, items_path: Path, output: Path, source_hash: str,
            representation: str) -> dict:
    """Build complete feature views, independently verify adjusted quantities, resume by hash."""
    binding = {'orders': checksum(orders_path), 'items': checksum(items_path),
               'source_hash': source_hash, 'representation': representation}
    marker = output / 'manifest.json'
    if marker.exists():
        meta = json.loads(marker.read_text())
        if meta['binding'] != binding:
            raise ValueError('Cache belongs to different inputs')
        if any(checksum(output / p) != h for p, h in meta['checksums'].items()):
            raise ValueError('Cache checksum mismatch')
        return meta
    orders = pd.read_parquet(orders_path)
    items = pd.read_parquet(items_path)
    if 'split' not in orders or not orders.split.eq('validation').all():
        raise ValueError('Explicit validation-only scoped metadata required')
    views = adjusted_prefix_views(orders, items)
    checked = list(views['5'].index[:20])
    for uid in checked:
        for window in ('5', '10'):
            selected = orders.loc[orders.user_id.eq(uid) & orders.order_number.le(int(window))]
            expected = brute_force_distinct(items, selected.order_id.tolist())
            if abs(expected-views[window].loc[uid, 'expected_distinct_3_orders']) > 1e-9:
                raise ValueError('Independent rarefaction verification failed')
            for column, target in [('order_hour_of_day', 'hour_pairwise_concentration'),
                                   ('order_dow', 'weekday_pairwise_concentration')]:
                values = selected[column].tolist()
                pairs = [values[i] == values[j] for i in range(len(values))
                         for j in range(i+1, len(values))]
                if abs(sum(pairs)/len(pairs)-views[window].loc[uid, target]) > 1e-12:
                    raise ValueError('Independent timing verification failed')
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for window, frame in views.items():
        path = output / f'h2_prefix_{window}.parquet'
        frame.reset_index().to_parquet(path, index=False)
        paths[window] = path.name
    feature_hash = hashlib.sha256(json.dumps(list(H2)).encode()).hexdigest()
    meta = {'schema_version': 1, 'status': 'complete', 'split': 'validation',
            'policy': 'prefix_from_first_prior', 'source_hash': source_hash,
            'history_count_column': 'n_orders', 'raw_verification_passed': True,
            'verification_evidence': {'users_checked': len(checked),
                                      'method': 'enumerated triples and unordered timing pairs'},
            'representations': {representation: {'feature_definition_hash': feature_hash,
                                                 'views': paths}},
            'binding': binding, 'checksums': {p: checksum(output/p) for p in paths.values()}}
    atomic_json(marker, meta)
    return meta


def main() -> None:
    """Read scoped Parquet inputs; never implicitly read raw or test files."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('orders', 'items', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--source-hash', required=True)
    parser.add_argument('--representation', required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.orders, args.items, args.output,
                             args.source_hash, args.representation), indent=2))


if __name__ == '__main__':
    main()
