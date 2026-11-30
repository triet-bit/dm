"""Immutable model locks and factual report publication for Compact Plan 05."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

_TABLE_NAMES = (
    'decision_table', 'cluster_sizes', 'conditional_profiles', 'standardized_profiles',
    'profile_effects', 'future_outcomes_by_cluster', 'future_behavior_metrics',
    'future_conditional_metrics', 'cohort_eligibility', 'feature_discrimination',
    'validation_metrics', 'final_test_metrics', 'test_profiles', 'resource_log',
    'profile_selection_bias', 'pooled_shares',
)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _validate_manifest(manifest: dict) -> None:
    if (manifest.get('status') != 'complete' or manifest.get('phase') != 'validation'
            or manifest.get('test_accessed') is not False):
        raise ValueError('A complete validation manifest with test untouched is required')
    for field in ('input_hash', 'split_hashes', 'protocol', 'bootstrap', 'outcome_definitions',
                  'representation_id', 'models', 'artifact_hashes'):
        if not manifest.get(field):
            raise ValueError(f'Validation manifest missing {field}')
    models = manifest['models']
    if not 1 <= len(models) <= 3 or len({m['model_id'] for m in models}) != len(models):
        raise ValueError('Validation manifest requires one to three unique finalist models')
    if manifest['representation_id'] not in {m['rep_id'] for m in models}:
        raise ValueError('Validation manifest representation is absent from finalists')


def _validate_test_spec(manifest: dict) -> None:
    """Check trusted upstream metadata without opening any held-out artifact."""
    spec = manifest.get('test_spec')
    if not isinstance(spec, dict) or spec.get('locked') is not True:
        raise ValueError('Test specification must be present and explicitly locked')

    def valid_hash(value: Any) -> bool:
        return isinstance(value, str) and re.fullmatch(r'[0-9a-fA-F]{64}', value) is not None

    if not valid_hash(spec.get('ids_hash')):
        raise ValueError('Test IDs require a SHA256 hash')
    sources = spec.get('sources')
    required = ('orders_path', 'prior_items_path', 'final_items_path', 'products_path')
    if not isinstance(sources, dict) or not set(required).issubset(sources):
        raise ValueError('Test source paths are incomplete')
    paths = [spec.get('features_path'), spec.get('profiles_path'), *sources.values()]
    if 'prior_shares_path' in spec:
        paths.append(spec['prior_shares_path'])
    if any(not isinstance(value, str) or not value.strip() for value in paths):
        raise ValueError('Test artifact paths must be nonempty strings')
    checksums = spec.get('file_hashes')
    if (not isinstance(checksums, dict) or not set(paths).issubset(checksums)
            or any(not valid_hash(value) for value in checksums.values())):
        raise ValueError('Test file checksums must cover all artifact paths with SHA256 hashes')


def _validate_selection(selection: dict, manifest: dict) -> None:
    models = {m['model_id']: m for m in manifest['models']}
    chosen = selection.get('model_ids', [])
    if (not isinstance(chosen, list) or len(chosen) != 1
            or len(set(chosen)) != len(chosen) or not set(chosen).issubset(models)
            or not chosen):
        raise ValueError('Select exactly one final model')
    if not isinstance(selection.get('rationale'), str) or not selection['rationale'].strip():
        raise ValueError('Explicit validation selection rationale is required')
    if (selection.get('test_approved') is not True
            or not isinstance(selection.get('approved_by'), str)
            or not selection['approved_by'].strip()):
        raise ValueError('Explicit named test approval is required')
    try:
        approved_at = datetime.fromisoformat(selection['approved_at'])
        if approved_at.tzinfo is None or approved_at.utcoffset() is None:
            raise ValueError('Timezone is required')
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('Test approval timestamp must be ISO 8601 with timezone') from error
    names = selection.get('cluster_names', {})
    if not isinstance(names, dict) or set(names) != set(chosen):
        raise ValueError('Validation cluster names must cover exactly the selected models')
    for model_id in chosen:
        mapping = names[model_id]
        if (not isinstance(mapping, dict) or not mapping
                or any(not isinstance(v, str) or not v.strip() for v in mapping.values())):
            raise ValueError('Nonempty validation cluster names are required')
        if ('cluster_ids' in models[model_id]
                and set(map(str, mapping)) != set(map(str, models[model_id]['cluster_ids']))):
            raise ValueError('Validation cluster names must cover every frozen cluster ID')


def create_final_lock(path: Path, manifest: dict, selection: dict) -> dict:
    """Exclusively publish an approved lock bound to the full validation manifest."""
    _validate_manifest(manifest)
    _validate_test_spec(manifest)
    _validate_selection(selection, manifest)
    payload = {'schema_version': 'plan05-final-lock-v1',
               'validation_manifest_hash': _digest(manifest),
               'validation_manifest': manifest, 'selection': selection,
               'prediction_policy': 'frozen_train_only_no_refit', 'test_approved': True}
    lock = json.loads(json.dumps({**payload, 'lock_id': _digest(payload)}, allow_nan=False))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, encoding='utf-8',
                                         prefix=f'.{path.name}.', delete=False) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(lock, temporary, indent=2, allow_nan=False)
            temporary.write('\n')
            temporary.flush()
            os.fsync(temporary.fileno())
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return lock


def validate_final_lock(lock: dict, manifest: dict) -> None:
    """Reject altered locks, missing approvals and changed validation artifacts."""
    if lock.get('schema_version') != 'plan05-final-lock-v1':
        raise ValueError('Unsupported final lock schema')
    _validate_manifest(manifest)
    _validate_test_spec(manifest)
    payload = {k: v for k, v in lock.items() if k != 'lock_id'}
    if lock.get('lock_id') != _digest(payload):
        raise ValueError('Final lock integrity mismatch')
    if (lock.get('validation_manifest_hash') != _digest(manifest)
            or lock.get('validation_manifest') != manifest):
        raise ValueError('Final lock validation manifest mismatch')
    if (lock.get('test_approved') is not True
            or lock.get('prediction_policy') != 'frozen_train_only_no_refit'):
        raise ValueError('Final lock requires explicit test approval and frozen prediction policy')
    _validate_selection(lock.get('selection', {}), manifest)


def _markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, (dict, list)):
            value = json.dumps(value, sort_keys=True)
        elif pd.isna(value):
            value = 'undefined'
        return str(value).replace('|', '\\|').replace('\n', '<br>')

    if frame.empty:
        return 'No rows recorded.\n'
    columns = list(frame.columns)
    lines = ['| ' + ' | '.join(map(str, columns)) + ' |',
             '| ' + ' | '.join('---' for _ in columns) + ' |']
    lines.extend('| ' + ' | '.join(cell(v) for v in row) + ' |'
                 for row in frame.itertuples(index=False, name=None))
    return '\n'.join(lines) + '\n'


def report_text(manifest: dict, tables: dict[str, pd.DataFrame]) -> str:
    """Render supplied observed results without ranking models or causal conclusions."""
    test_tables = {'final_test_metrics', 'test_profiles'} & set(tables)
    if test_tables and not (manifest.get('phase') in {'test', 'final_test'}
                            and manifest.get('test_approved') is True
                            and manifest.get('final_lock_id')):
        raise ValueError('Test tables require an approved final lock and test phase')
    lines = ['# Plan 05 — Profiling and final evaluation', '',
             f"Status: {manifest.get('status', 'unknown')}.",
             f"Phase: {manifest.get('phase', 'unknown')}.",
             f"Recorded models: {len(manifest.get('models', []))}.",
             'New clustering fits: 0.', '',
             'Validation is used for selection; its intervals describe evaluation-sample '
             'variation with frozen models and exclude model-selection uncertainty.',
             'Missing final baskets are excluded from observed-final outcomes; '
             'eligibility denominators remain recorded.', '']
    if manifest.get('models'):
        lines.extend(['## Model specifications', '',
                      _markdown_table(pd.DataFrame(manifest['models'])), ''])
    for name, frame in tables.items():
        lines.extend([f"## {name.replace('_', ' ').capitalize()}", '',
                      _markdown_table(frame), ''])
    if {'validation_metrics', 'final_test_metrics'}.issubset(tables):
        left, right = tables['validation_metrics'], tables['final_test_metrics']
        if ('model_id' in left and 'model_id' in right
                and left.model_id.is_unique and right.model_id.is_unique):
            common = [c for c in left.select_dtypes('number').columns
                      if c in right.select_dtypes('number').columns and c != 'model_id']
            paired = left[['model_id', *common]].merge(
                right[['model_id', *common]], on='model_id', how='outer',
                suffixes=('_validation', '_test'), validate='one_to_one')
            for metric in common:
                paired[f'{metric}_test_minus_validation'] = (
                    paired[f'{metric}_test'] - paired[f'{metric}_validation'])
            lines.extend(['## Validation/test comparison', '', _markdown_table(paired), ''])
    lines.extend(['## Limitations', ''])
    limitations = manifest.get('limitations', [])
    lines.extend(f'- {str(value)}' for value in limitations)
    if not limitations:
        lines.append('No additional limitations recorded in the supplied manifest.')
    if test_tables:
        lines.extend(['', 'Test scores use the frozen validation-selected pipeline. '
                      'This is a holdout from the same dataset.'])
    return '\n'.join(lines).rstrip() + '\n'


def generate_report(output: Path, manifest: dict) -> None:
    """Read Plan 05 result tables and atomically regenerate the local summary."""
    output = Path(output)
    tables = {}
    names = [*_TABLE_NAMES, *(p.stem for p in sorted(output.glob('upstream_*.csv'))
                              if p.is_file() and not p.is_symlink())]
    for name in names:
        path = output / f'{name}.csv'
        if path.exists():
            try:
                tables[name] = pd.read_csv(path)
            except pd.errors.EmptyDataError:
                tables[name] = pd.DataFrame()
    result = report_text(manifest, tables)
    temporary = output / '.summary.md.tmp'
    temporary.write_text(result, encoding='utf-8')
    os.replace(temporary, output / 'summary.md')
