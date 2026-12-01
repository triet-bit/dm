"""Synthetic checks for compact Plan04 comparison and fixed-history protocols."""
import numpy as np
import pandas as pd
import pytest

from instacart_mining.evaluation.plan04_stability import (
    compare_partitions,
    history_predictions,
    raw_transitions,
    resample_indices,
)


def test_matching_is_permutation_invariant():
    metrics, matching = compare_partitions(np.array([0, 0, 1, 1]), np.array([5, 5, 3, 3]))
    assert metrics['ari'] == metrics['jaccard_min'] == 1
    assert len(matching) == 2


def test_rectangular_matching_retains_unmatched_clusters():
    metrics, matching = compare_partitions(np.array([0, 0, 1, 1, 2, 2]),
                                          np.array([0, 0, 0, 0, 1, 1]))
    assert len(matching) == 3
    assert metrics['jaccard_min'] == 0


def test_resampling_is_shared_deterministic_sorted_and_exact():
    ids = np.arange(101)[::-1]
    a = resample_indices(ids, 4100)
    assert len(a) == 80
    np.testing.assert_equal(a, resample_indices(ids, 4100))
    assert np.all(np.diff(ids[a]) > 0)
    assert len(set(a)) == 80


def test_raw_transitions_do_not_match_labels():
    rows = raw_transitions(np.array([0, 0, 1, 1]), np.array([1, 1, 0, 0]))
    assert rows.loc[rows.reference_cluster.eq(rows.cluster), 'n'].sum() == 0


class FixedPipeline:
    def transform(self, frame):
        return frame[['x']].to_numpy()


class FixedModel:
    def predict(self, matrix):
        return (matrix[:, 0] > 0).astype(int)


def test_history_uses_fixed_models_and_exact_alignment():
    ids = np.array([4, 9])
    views = {k: pd.DataFrame({'x': [-1, 1]}, index=ids) for k in ['5', '10', '20', 'full']}
    views['5'] = pd.DataFrame({'x': [-1, -1]}, index=ids)
    predictions, scores, transitions = history_predictions(
        FixedPipeline(), FixedModel(), views, ids)
    assert len(predictions) == 8
    assert len(scores) == 5
    assert scores.loc[scores.window.eq('5'), 'exact_agreement'].eq(.5).all()
    assert len(transitions) > 0
    views['10'] = views['10'].iloc[:1]
    with pytest.raises(ValueError, match='cohort'):
        history_predictions(FixedPipeline(), FixedModel(), views, ids)


def test_nonfinite_history_is_a_gate_not_silent_drop():
    ids = np.array([1, 2])
    views = {k: pd.DataFrame({'x': [-1, np.nan]}, index=ids)
             for k in ['5', '10', '20', 'full']}
    with pytest.raises(ValueError, match='Nonfinite'):
        history_predictions(FixedPipeline(), FixedModel(), views, ids)


def test_end_to_end_stability_and_resume(tmp_path):
    import json

    from instacart_mining.evaluation.compact_models import (
        fit_candidate,
        load_bundle,
        save_checkpoint,
    )
    from instacart_mining.evaluation.plan04_stability import run_stability

    rng = np.random.default_rng(7)
    for split, n, offset in [('train', 30, 0), ('validation', 12, 100)]:
        pd.DataFrame({'user_id': np.arange(n) + offset, 'x': rng.normal(size=n),
                      'history': np.full(n, 20)}).to_csv(tmp_path / f'{split}.csv', index=False)
    pd.DataFrame({'user_id': np.arange(12) + 100}).to_csv(tmp_path / 'sample.csv', index=False)
    meta = {'status': 'complete', 'approved': True, 'source_hash': 'synthetic',
            'train_path': 'train.csv', 'validation_path': 'validation.csv',
            'sample_ids_path': 'sample.csv', 'scoring_sample_size': 12,
            'history_column': 'history', 'representations': [
                {'id': 'dynamic', 'features': ['x'], 'weights': [1.], 'baseline': True}]}
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(meta))
    bundle = load_bundle(manifest)
    config = {'algorithm': 'kmeans', 'k': 2, 'seed': 42}
    result = fit_candidate(bundle, meta['representations'][0], config)
    reference = tmp_path / 'reference.joblib'
    save_checkpoint(reference, result)
    shortlist = tmp_path / 'shortlist.json'
    shortlist.write_text(json.dumps({'status': 'complete', 'approved': True, 'models': [
        {'model_id': 'candidate', 'rep_id': 'dynamic', 'config': config,
         'run_path': str(reference)}]}))
    out = tmp_path / 'output'
    assert run_stability(manifest, shortlist, out)['maximum_new_fits'] == 7
    assert not out.exists()
    history = tmp_path / 'history.json'
    views = {}
    for window in ['5', '10', '20', 'full']:
        frame = pd.read_csv(tmp_path / 'validation.csv')
        name = f'view_{window}.parquet'
        frame.to_parquet(tmp_path / name, index=False)
        views[window] = name
    history.write_text(json.dumps({
        'status': 'complete', 'split': 'validation', 'raw_verification_passed': True,
        'source_hash': 'synthetic', 'verification_evidence': {'users_checked': 20},
        'policy': 'prefix_from_first_prior', 'history_count_column': 'history',
        'representations': {'dynamic': {'feature_definition_hash': 'synthetic', 'views': views}}}))
    first = run_stability(manifest, shortlist, out, execute=True, history_manifest=history)
    assert first['status'] == 'complete'
    assert len(list(out.glob('*.joblib'))) == 7
    second = run_stability(manifest, shortlist, out, execute=True, history_manifest=history)
    assert second == first
    assert run_stability(manifest, shortlist, out)['new_fits_required'] == 0
    assert len(pd.read_csv(out / 'history_stability.csv')) == 5
    assert len(pd.read_csv(out / 'resampling_stability.csv')) == 5
    assert len(pd.read_csv(out / 'pairwise_stability.csv')) == 13


def test_history_cluster_retention_tracks_fixed_label_identity():
    ids = np.array([1, 2])
    views = {w: pd.DataFrame({'a': [0., 1.]}, index=ids)
             for w in ('5', '10', '20', 'full')}

    class Pipeline:
        def transform(self, frame):
            return frame.to_numpy()

    class Model:
        def predict(self, values):
            return values[:, 0].astype(int)

    _, scores, transitions = history_predictions(Pipeline(), Model(), views, ids)
    assert scores.switch_rate.eq(0).all()
    assert transitions.retention.eq(1).all()
    assert transitions.jaccard.eq(1).all()
