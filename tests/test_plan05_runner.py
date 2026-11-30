"""Plan05 orchestration uses frozen upstream models and protects test access."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.compact_models import (
    canonical_key,
    fit_candidate,
    load_bundle,
)
from instacart_mining.evaluation.plan05_runner import preflight, run_validation


@pytest.fixture
def experiment(tmp_path):
    rng = np.random.default_rng(4)
    for split, ids in [('train', range(1, 21)), ('validation', range(101, 111))]:
        pd.DataFrame({'user_id': list(ids), 'custom': rng.normal(size=len(ids)),
                      'history': np.full(len(ids), 4)}).to_csv(tmp_path/f'{split}.csv', index=False)
    pd.DataFrame({'user_id': range(101, 111)}).to_csv(tmp_path/'sample.csv', index=False)
    upstream = dict(status='complete', approved=True, source_hash='toy',
                    representation_mode='single_h2',
                    train_path='train.csv', validation_path='validation.csv',
                    sample_ids_path='sample.csv', scoring_sample_size=10, history_column='history',
                    representations=[dict(id='arbitrary', features=['custom'], transforms={},
                                          weights=[1], baseline=False)])
    (tmp_path/'upstream.json').write_text(json.dumps(upstream))
    bundle = load_bundle(tmp_path/'upstream.json')
    config = dict(algorithm='kmeans', k=2, seed=42)
    result = fit_candidate(bundle, bundle['representations'][0], config)
    joblib.dump(result, tmp_path/'model.joblib')
    shortlist = dict(status='complete', approved=True, models=[dict(
        model_id='baseline', rep_id='arbitrary', config=config, run_path='model.joblib',
        fit_key=canonical_key(bundle, bundle['representations'][0], config))])
    (tmp_path/'shortlist.json').write_text(json.dumps(shortlist))
    orders, prior, final = [], [], []
    for uid in range(101, 111):
        orders += [dict(order_id=uid, user_id=uid, eval_set='prior', order_number=1,
                        order_dow=2, order_hour_of_day=10, days_since_prior_order=np.nan),
                   dict(order_id=uid+1000, user_id=uid, eval_set='train', order_number=2,
                        order_dow=3, order_hour_of_day=11, days_since_prior_order=0)]
        prior += [dict(order_id=uid, product_id=1)]
        final += [dict(order_id=uid+1000, product_id=1, reordered=1),
                  dict(order_id=uid+1000, product_id=2, reordered=0)]
    for name, rows in [('orders', orders), ('prior', prior), ('final', final),
                       ('products', [dict(product_id=1, aisle_id=2, department_id=3),
                                     dict(product_id=2, aisle_id=4, department_id=5)])]:
        pd.DataFrame(rows).to_csv(tmp_path/f'{name}.csv', index=False)
    spec = dict(schema_version=1, upstream_manifest='upstream.json', shortlist='shortlist.json',
                profiles=dict(validation_path='validation.csv', scalar_columns=['custom'],
                              context_columns=['history'], history_column='history'),
                sources=dict(validation=dict(orders_path='orders.csv', prior_items_path='prior.csv',
                                             final_items_path='final.csv',
                                             products_path='products.csv')),
                test_spec=dict(locked=True), bootstrap=dict(replicates=500, seed=5100))
    path = tmp_path/'experiment.json'
    path.write_text(json.dumps(spec))
    return path


def configure_test_split(tmp_path, experiment):
    """Create a disjoint synthetic test split and bind it in the experiment spec."""
    from instacart_mining.evaluation.compact_models import digest
    from instacart_mining.evaluation.plan05_runner import file_hash

    test_ids = list(range(201, 211))
    frame = pd.read_csv(tmp_path/'validation.csv')
    frame['user_id'] = test_ids
    frame.to_csv(tmp_path/'test.csv', index=False)
    orders = pd.read_csv(tmp_path/'orders.csv')
    orders['user_id'] += 100
    orders['order_id'] += 100
    orders.to_csv(tmp_path/'test_orders.csv', index=False)
    for name in ('prior', 'final'):
        items = pd.read_csv(tmp_path/f'{name}.csv')
        items['order_id'] += 100
        items.to_csv(tmp_path/f'test_{name}.csv', index=False)
    paths = dict(orders_path='test_orders.csv', prior_items_path='test_prior.csv',
                 final_items_path='test_final.csv', products_path='products.csv')
    spec = json.loads(experiment.read_text())
    spec['test_spec'] = dict(locked=True, features_path='test.csv', profiles_path='test.csv',
                             ids_hash=digest(test_ids), sources=paths,
                             file_hashes={p: file_hash(tmp_path/p) for p in
                                          ['test.csv', *paths.values()]})
    experiment.write_text(json.dumps(spec))
    return spec


def approved_selection(validation):
    """Return an explicit reviewed selection for the toy baseline model."""
    return dict(model_ids=['baseline'], rationale='Toy approval only',
                cluster_names={'baseline': {str(c): f'Observed group {c}' for c in
                                             validation['models'][0]['cluster_ids']}},
                test_approved=True, approved_by='synthetic test',
                approved_at='2026-11-29T12:00:00+07:00')


def test_preflight_no_outputs_or_test_read(experiment, tmp_path):
    result = preflight(experiment)
    assert result['new_fits_required'] == 0
    assert result['test_accessed'] is False
    assert not (tmp_path/'out').exists()


def test_validation_resume_and_mutation_gate(experiment, tmp_path):
    output = tmp_path/'out'
    result = run_validation(experiment, output)
    assert result['status'] == 'complete'
    assert (output/'customer_profiles.parquet').exists()
    assert (output/'future_behavior_metrics.csv').exists()
    assert run_validation(experiment, output)['input_hash'] == result['input_hash']
    with (tmp_path/'validation.csv').open('a') as stream:
        stream.write('111,0,4\n')
    with pytest.raises(ValueError):
        run_validation(experiment, output)


def test_no_unreviewed_shortlist(experiment):
    path = experiment.parent/'shortlist.json'
    data = json.loads(path.read_text())
    data['approved'] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='shortlist'):
        preflight(experiment)


def test_cli_preflight(experiment, tmp_path):
    import os
    import subprocess
    import sys

    command = [sys.executable, str(Path(__file__).resolve().parents[1]/'src/run_plan05.py'),
               'preflight', '--manifest', str(experiment)]
    result = subprocess.run(command, capture_output=True, text=True,
                            env={**os.environ, 'PYTHONPATH': 'src'}, check=True)
    assert json.loads(result.stdout)['new_fits_required'] == 0


def test_frozen_validation_never_fits(experiment, tmp_path, monkeypatch):
    from sklearn.cluster import KMeans
    from sklearn.mixture import GaussianMixture

    def forbidden(*args, **kwargs):
        raise AssertionError('Plan05 must never fit')

    monkeypatch.setattr(KMeans, 'fit', forbidden)
    monkeypatch.setattr(GaussianMixture, 'fit', forbidden)
    assert run_validation(experiment, tmp_path/'out')['new_fits_required'] == 0


def test_test_requires_approved_lock_before_any_test_access(experiment, tmp_path):
    from instacart_mining.evaluation.plan05_runner import run_final_test

    output = tmp_path/'out'
    run_validation(experiment, output)
    lock = tmp_path/'rejected.json'
    lock.write_text('{}')
    with pytest.raises(ValueError, match='lock schema'):
        run_final_test(experiment, output, lock, tmp_path/'test-out')
    assert not (output/'test_access_claim.json').exists()


def test_final_once_and_validation_freezes(experiment, tmp_path):
    from instacart_mining.evaluation.plan05_publication import create_final_lock
    from instacart_mining.evaluation.plan05_runner import file_hash, run_final_test

    # Construct a separate test artifact without touching the validation fixture's files.
    configure_test_split(tmp_path, experiment)
    output = tmp_path/'out'
    validation = run_validation(experiment, output)
    lock_path = output/'final_lock.json'
    create_final_lock(lock_path, validation, approved_selection(validation))
    assert run_validation(experiment, output) == validation
    final = run_final_test(experiment, output, lock_path, tmp_path/'test-out')
    assert final['test_accessed'] is True
    assert (tmp_path/'test-out/final_test_metrics.csv').exists()
    assert 'Validation/test comparison' in (tmp_path/'test-out/summary.md').read_text()
    meta = json.loads((tmp_path/'test-out/plan05_manifest.json').read_text())
    assert meta['status'] == 'complete' and meta['phase'] == 'test'
    assert meta['validation_provenance']['validation_input_hash'] == validation['input_hash']
    assert 'test_files' in meta and 'artifact_hashes' in meta
    assert meta['artifact_hashes'] != validation['artifact_hashes']
    for name, sha in meta['artifact_hashes'].items():
        assert file_hash(tmp_path/'test-out'/name) == sha
    with pytest.raises(FileExistsError):
        run_final_test(experiment, output, lock_path, tmp_path/'another-test-out')


def test_publication_contract_and_sample_scores(experiment, tmp_path):
    output = tmp_path/'out'
    run_validation(experiment, output)
    for name in ('validation_metrics.csv', 'future_conditional_metrics.csv',
                 'cohort_eligibility.csv', 'profile_selection_bias.csv', 'pooled_shares.csv'):
        assert (output/name).exists()
    scores = pd.read_csv(output/'validation_metrics.csv')
    assert 'negative_pct_native_H2' in scores
    assert 'negative_pct_R0' not in scores
    manifest = json.loads((output/'plan05_manifest.json').read_text())
    assert manifest['representation_id'] == 'arbitrary'
    assert 'baseline_model_id' not in manifest
    assert manifest['protocol']['scoring_geometry'].startswith('native frozen H2')
    per_model = next(output.glob('model_*'))
    assert (per_model/'fig_plan05_profiles.pdf').exists()
    bias = pd.read_csv(output/'profile_selection_bias.csv')
    assert set(bias.model_id) == {'baseline'}
    pooled = pd.read_csv(output/'pooled_shares.csv')
    assert 'model_id' in pooled.columns


def test_unrelated_customers_filtered_before_outcome_validation(experiment, tmp_path):
    """Unauthorized rows that would fail outcome gates must never be inspected."""
    orders = pd.read_csv(tmp_path/'orders.csv')
    orders = pd.concat([orders, pd.DataFrame([dict(
        order_id=9001, user_id=999, eval_set='bogus', order_number=1,
        order_dow=9, order_hour_of_day=99, days_since_prior_order=999)])],
        ignore_index=True)
    orders.to_csv(tmp_path/'orders.csv', index=False)
    prior = pd.read_csv(tmp_path/'prior.csv')
    prior = pd.concat([prior, pd.DataFrame([dict(order_id=9001, product_id=-9)])],
                      ignore_index=True)
    prior.to_csv(tmp_path/'prior.csv', index=False)
    final = pd.read_csv(tmp_path/'final.csv')
    final = pd.concat([final, pd.DataFrame([dict(order_id=9001, product_id=-9, reordered=8)])],
                      ignore_index=True)
    final.to_csv(tmp_path/'final.csv', index=False)
    products = pd.read_csv(tmp_path/'products.csv')
    products = pd.concat([products, pd.DataFrame([dict(product_id=-9, aisle_id=-9,
                                                       department_id=-9)])], ignore_index=True)
    products.to_csv(tmp_path/'products.csv', index=False)
    result = run_validation(experiment, tmp_path/'out')
    assert result['status'] == 'complete'
    audit = json.loads((tmp_path/'out/future_cohort_manifest.json').read_text())
    assert audit['authorized_n'] == 10


def test_final_test_invalid_destination_does_not_consume_claim(experiment, tmp_path):
    from instacart_mining.evaluation.plan05_publication import create_final_lock
    from instacart_mining.evaluation.plan05_runner import run_final_test

    configure_test_split(tmp_path, experiment)
    output = tmp_path/'out'
    validation = run_validation(experiment, output)
    lock_path = output/'final_lock.json'
    create_final_lock(lock_path, validation, approved_selection(validation))
    occupied = tmp_path/'occupied-test-out'
    occupied.mkdir()
    (occupied/'existing.txt').write_text('occupied')
    with pytest.raises(ValueError, match='new and empty'):
        run_final_test(experiment, output, lock_path, occupied)
    assert not (output/'test_access_claim.json').exists()


def test_final_test_requires_its_own_bound_prior_shares(experiment, tmp_path):
    from instacart_mining.evaluation.plan05_publication import create_final_lock
    from instacart_mining.evaluation.plan05_runner import run_final_test

    shares = pd.DataFrame({
        'user_id': list(range(101, 111)),
        'hour_share_10': [1.0]*10, 'day_share_2': [1.0]*10,
        'prior_department_share_3': [1.0]*10, 'prior_aisle_share_2': [1.0]*10,
        'prior_order_count': [1]*10, 'prior_item_lines': [1]*10})
    shares.to_csv(tmp_path/'validation_shares.csv', index=False)
    spec = json.loads(experiment.read_text())
    spec['profiles']['prior_shares_path'] = 'validation_shares.csv'
    experiment.write_text(json.dumps(spec))
    configure_test_split(tmp_path, experiment)
    output = tmp_path/'out'
    validation = run_validation(experiment, output)
    lock_path = output/'final_lock.json'
    create_final_lock(lock_path, validation, approved_selection(validation))
    with pytest.raises(ValueError, match='prior share'):
        run_final_test(experiment, output, lock_path, tmp_path/'test-out')
    assert not (output/'test_access_claim.json').exists()


def test_final_test_rejects_changed_test_spec_after_lock(experiment, tmp_path):
    from instacart_mining.evaluation.plan05_publication import create_final_lock
    from instacart_mining.evaluation.plan05_runner import run_final_test

    configure_test_split(tmp_path, experiment)
    output = tmp_path/'out'
    validation = run_validation(experiment, output)
    lock_path = output/'final_lock.json'
    create_final_lock(lock_path, validation, approved_selection(validation))
    spec = json.loads(experiment.read_text())
    spec['test_spec']['ids_hash'] = '0' * 64
    experiment.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match='changed since'):
        run_final_test(experiment, output, lock_path, tmp_path/'test-out')
    assert not (output/'test_access_claim.json').exists()
