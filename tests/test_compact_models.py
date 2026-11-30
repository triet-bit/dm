"""Synthetic contract, isolation and exact-resume tests for Compact runner."""
import json

import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.compact_models import (
    RepresentationPipeline,
    canonical_key,
    fit_candidate,
    load_bundle,
    load_checkpoint,
    save_checkpoint,
)
from run_plan03 import execute


@pytest.fixture
def bundle_path(tmp_path):
    rng = np.random.default_rng(10)
    for split, offset, count in [('train', 0, 40), ('validation', 100, 20)]:
        pd.DataFrame({'user_id': np.arange(count)+offset,
                      'custom_a': rng.normal(size=count),
                      'custom_b': rng.normal(size=count),
                      'history': np.full(count, 25)}).to_csv(tmp_path/f'{split}.csv', index=False)
    pd.DataFrame({'user_id': np.arange(100, 120)}).to_csv(tmp_path/'sample.csv', index=False)
    meta = dict(status='complete', approved=True, source_hash='synthetic',
                train_path='train.csv', validation_path='validation.csv',
                sample_ids_path='sample.csv', scoring_sample_size=20, history_column='history',
                representations=[dict(id='dynamic', features=['custom_a', 'custom_b'],
                                      transforms={}, weights=[1, 2], pca=None, baseline=True)])
    path = tmp_path/'input.json'
    path.write_text(json.dumps(meta))
    return path


def test_train_only_and_gate(bundle_path, tmp_path):
    bundle = load_bundle(bundle_path)
    pipeline = RepresentationPipeline(bundle['representations'][0]).fit(bundle['train'])
    np.testing.assert_allclose(pipeline.scaler.mean_,
                               bundle['train'][['custom_a', 'custom_b']].mean())
    result = execute(bundle_path, tmp_path/'output')
    assert result['new_fits'] == 35
    assert not (tmp_path/'output'/'runs').exists()


@pytest.mark.parametrize('algorithm', ['kmeans', 'gmm'])
def test_fit_resume(bundle_path, tmp_path, algorithm):
    bundle = load_bundle(bundle_path)
    rep = bundle['representations'][0]
    config = dict(algorithm=algorithm, k=2, seed=42, covariance_type='full')
    result = fit_candidate(bundle, rep, config)
    assert len(result['validation_labels']) == 20
    path = tmp_path/'run.joblib'
    save_checkpoint(path, result)
    assert load_checkpoint(path, canonical_key(bundle, rep, config))['fit_key']==result['fit_key']
    with pytest.raises(ValueError):
        load_checkpoint(path, 'wrong')
    with pytest.raises(FileExistsError):
        save_checkpoint(path, result)
    config['seed'] = 43
    assert canonical_key(bundle, rep, config) != result['fit_key']


def test_leakage_rejected(bundle_path):
    meta = json.loads(bundle_path.read_text())
    meta['validation_path'] = 'train.csv'
    bundle_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='leakage'):
        load_bundle(bundle_path)


def test_grid_integration(bundle_path, tmp_path):
    output = tmp_path/'batch'
    result = execute(bundle_path, output, approved=True)
    assert result['status'] == 'complete'
    grid = pd.read_parquet(output/'algorithm_grid.parquet')
    assert len(grid) == 35
    chosen = grid[(grid.algorithm == 'kmeans') & grid.converged].iloc[0].model_id
    shortlist = tmp_path/'shortlist.json'
    shortlist.write_text(json.dumps({'approved': True, 'models': [
        {'model_id': chosen, 'rationale': 'synthetic test', 'caveats': []}]}))
    resumed = execute(bundle_path, output, approved=True, shortlist_path=shortlist)
    assert resumed['new_fits'] == 0
    assert (output/'plan04_model_shortlist.json').exists()
    assert (output/'silhouette_samples.parquet').exists()


def test_input_payload_checksum_gate(bundle_path):
    from style_experiment_io import checksum

    meta = json.loads(bundle_path.read_text())
    table = bundle_path.parent / meta['train_path']
    meta['output_hashes'] = {meta['train_path']: checksum(table)}
    bundle_path.write_text(json.dumps(meta))
    load_bundle(bundle_path)
    table.write_text(table.read_text() + '\n')
    with pytest.raises(ValueError, match='checksum'):
        load_bundle(bundle_path)


def test_execution_handoff_rejects_wrong_upstream(bundle_path, tmp_path):
    from run_plan03 import verify_execution_manifest

    lock = tmp_path / 'execution.json'
    lock.write_text(json.dumps(dict(status='READY_TO_RUN',
                                   upstream={'sha256': 'wrong'}, output=str(tmp_path))))
    with pytest.raises(ValueError, match='binding mismatch'):
        verify_execution_manifest(lock, bundle_path, tmp_path)
