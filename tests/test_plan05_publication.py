"""Tests for immutable Plan 05 publication and explicit test approval."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from instacart_mining.evaluation.plan05_publication import (
    create_final_lock,
    generate_report,
    report_text,
    validate_final_lock,
)


def validation_manifest() -> dict:
    """Return a toy complete validation record with dynamic model names."""
    return {
        'status': 'complete', 'phase': 'validation', 'representation_id': 'space-x',
        'test_accessed': False, 'input_hash': 'input-v1',
        'test_spec': {
            'locked': True, 'ids_hash': 'a' * 64,
            'features_path': 'unopened-test.csv', 'profiles_path': 'unopened-profiles.csv',
            'sources': {'orders_path': 'orders-test.csv', 'prior_items_path': 'prior-test.csv',
                        'final_items_path': 'final-test.csv', 'products_path': 'products.csv'},
            'file_hashes': {p: 'b' * 64 for p in (
                'unopened-test.csv', 'unopened-profiles.csv', 'orders-test.csv',
                'prior-test.csv', 'final-test.csv', 'products.csv')},
        },
        'split_hashes': {'train': 'train-hash', 'validation': 'validation-hash'},
        'models': [
            {'model_id': 'reference-x', 'rep_id': 'space-x', 'config': {'algorithm': 'kmeans'},
             'cluster_ids': [0, 1], 'fit_key': 'fit-x', 'run_sha256': 'sha-x'},
            {'model_id': 'candidate-y', 'rep_id': 'space-x', 'config': {'algorithm': 'gmm'},
             'cluster_ids': [0, 1], 'fit_key': 'fit-y', 'run_sha256': 'sha-y'},
        ],
        'protocol': {'prediction_policy': 'frozen_train_only', 'test_sample_seed': 5400},
        'bootstrap': {'replicates': 500, 'seed': 5100},
        'outcome_definitions': {'next_gap': 'capped days'},
        'artifact_hashes': {'decision_table.csv': 'decision-hash'},
        'limitations': ['Same dataset validation.'],
    }


def approved_selection() -> dict:
    """Return explicit reviewed names and test approval."""
    return {'model_ids': ['reference-x'], 'rationale': 'Retain reference for final evaluation.',
            'cluster_names': {'reference-x': {'0': 'Smaller baskets', '1': 'Larger baskets'}},
            'test_approved': True, 'approved_by': 'reviewer',
            'approved_at': '2026-11-29T14:00:00+07:00'}


def test_lock_binds_all_manifest_content_and_preserves_frozen_models(tmp_path: Path) -> None:
    manifest = validation_manifest()
    lock = create_final_lock(tmp_path / 'final_lock.json', manifest, approved_selection())
    assert lock['validation_manifest'] == manifest
    assert lock['selection']['model_ids'] == ['reference-x']
    assert json.loads((tmp_path / 'final_lock.json').read_text()) == lock
    validate_final_lock(lock, manifest)
    changed = copy.deepcopy(manifest)
    changed['models'][0]['run_sha256'] = 'new-model'
    with pytest.raises(ValueError, match='manifest'):
        validate_final_lock(lock, changed)


def test_lock_cannot_be_overwritten_or_approved_implicitly(tmp_path: Path) -> None:
    path = tmp_path / 'final_lock.json'
    create_final_lock(path, validation_manifest(), approved_selection())
    with pytest.raises(FileExistsError):
        create_final_lock(path, validation_manifest(), approved_selection())
    selection = approved_selection()
    selection.pop('test_approved')
    with pytest.raises(ValueError, match='approval'):
        create_final_lock(tmp_path / 'other.json', validation_manifest(), selection)


@pytest.mark.parametrize('change', ['names', 'models', 'timestamp', 'rationale', 'multiple'])
def test_lock_rejects_incomplete_or_unreviewed_selection(tmp_path: Path, change: str) -> None:
    selection = approved_selection()
    if change == 'names':
        selection['cluster_names']['reference-x'].pop('1')
    elif change == 'models':
        selection['model_ids'] = ['unknown']
    elif change == 'timestamp':
        selection['approved_at'] = 'yesterday'
    elif change == 'rationale':
        selection['rationale'] = ''
    else:
        selection['model_ids'] = ['reference-x', 'candidate-y']
    with pytest.raises(ValueError):
        create_final_lock(tmp_path / 'final_lock.json', validation_manifest(), selection)


def test_lock_rejects_tampering_incomplete_validation_and_test_access(tmp_path: Path) -> None:
    manifest = validation_manifest()
    lock = create_final_lock(tmp_path / 'lock.json', manifest, approved_selection())
    lock['selection']['rationale'] = 'tampered'
    with pytest.raises(ValueError, match='integrity'):
        validate_final_lock(lock, manifest)
    for field, value in [('status', 'partial'), ('phase', 'test'), ('test_accessed', True)]:
        changed = {**manifest, field: value}
        with pytest.raises(ValueError):
            create_final_lock(tmp_path / 'bad.json', changed, approved_selection())


def test_factual_report_keeps_failure_undefined_and_evidence_rows(tmp_path: Path) -> None:
    manifest = validation_manifest()
    decision = pd.DataFrame([
        {'model_id': 'reference-x', 'status': 'complete', 'silhouette_native_H2': .2},
        {'model_id': 'candidate-y', 'status': 'failed', 'silhouette_native_H2': None},
    ])
    text = report_text(manifest, {'decision_table': decision})
    assert 'candidate-y' in text and 'failed' in text and 'undefined' in text
    assert 'Same dataset validation.' in text
    decision.to_csv(tmp_path / 'decision_table.csv', index=False)
    generate_report(tmp_path, manifest)
    assert (tmp_path / 'summary.md').read_text() == text


def test_report_prevents_test_tables_without_explicit_test_phase() -> None:
    with pytest.raises(ValueError, match='test'):
        report_text(validation_manifest(), {'final_test_metrics': pd.DataFrame({'score': [1.]})})


def test_approved_test_report_pairs_validation_and_test_scores() -> None:
    manifest = {**validation_manifest(), 'phase': 'test', 'test_approved': True,
                'final_lock_id': 'locked-v1'}
    tables = {
        'validation_metrics': pd.DataFrame(
            {'model_id': ['reference-x'], 'silhouette_native_H2': [.2]}),
        'final_test_metrics': pd.DataFrame(
            {'model_id': ['reference-x'], 'silhouette_native_H2': [.1]}),
    }
    text = report_text(manifest, tables)
    assert 'Validation/test comparison' in text
    assert 'test_minus_validation' in text
    assert '-0.1' in text
    assert 'space-x' in text
    assert 'holdout from the same dataset' in text


@pytest.mark.parametrize('change', ['missing', 'unlocked', 'ids_hash', 'features', 'profiles',
                                   'source', 'coverage', 'checksum', 'optional_coverage'])
def test_lock_requires_complete_metadata_only_test_spec(tmp_path: Path, change: str) -> None:
    manifest = validation_manifest()
    test_spec = manifest['test_spec']
    if change == 'missing':
        manifest.pop('test_spec')
    elif change == 'unlocked':
        test_spec['locked'] = False
    elif change == 'ids_hash':
        test_spec['ids_hash'] = 'not-a-sha256'
    elif change == 'features':
        test_spec['features_path'] = ''
    elif change == 'profiles':
        test_spec.pop('profiles_path')
    elif change == 'source':
        test_spec['sources'].pop('final_items_path')
    elif change == 'coverage':
        test_spec['file_hashes'].pop('orders-test.csv')
    elif change == 'checksum':
        test_spec['file_hashes']['products.csv'] = 'invalid'
    else:
        test_spec['prior_shares_path'] = 'prior-shares.parquet'
    with pytest.raises(ValueError, match='[Tt]est'):
        create_final_lock(tmp_path / 'lock.json', manifest, approved_selection())
    assert not (tmp_path / 'lock.json').exists()


def test_report_includes_local_profile_selection_and_upstream_evidence(tmp_path: Path) -> None:
    for name in ('profile_selection_bias', 'pooled_shares', 'upstream_P03_bss'):
        pd.DataFrame({'model_id': ['reference-x'], 'source': [name]}).to_csv(
            tmp_path / f'{name}.csv', index=False)
    generate_report(tmp_path, validation_manifest())
    result = (tmp_path / 'summary.md').read_text()
    assert 'profile_selection_bias' in result
    assert 'pooled_shares' in result
    assert 'upstream_P03_bss' in result


def test_lock_accepts_single_nonbaseline_finalist(tmp_path: Path) -> None:
    """Final selection may choose any one validated model."""
    selection = approved_selection()
    selection['model_ids'] = ['candidate-y']
    selection['cluster_names'] = {'candidate-y': {'0': 'A', '1': 'B'}}
    create_final_lock(tmp_path / 'lock.json', validation_manifest(), selection)
