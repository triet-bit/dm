"""Synthetic and unit tests for fit-free model diagnostics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import silhouette_samples
from sklearn.mixture import GaussianMixture

from instacart_mining.evaluation.plan03_diagnostics import (
    covariance_diagnostics,
    feature_discrimination,
    generate_report,
    history_eta_squared,
    hyperparameter_sensitivity,
    posterior_summary,
    silhouette_diagnostics,
    validate_shortlist,
)


def test_silhouette_matches_sklearn_with_singleton():
    x = np.array([[0], [1], [4], [5], [10.]])
    labels = np.array([0, 0, 1, 1, 2])
    samples, clusters, overlap = silhouette_diagnostics(x, labels)
    np.testing.assert_allclose(samples.silhouette, silhouette_samples(x, labels))
    assert samples.iloc[-1].singleton
    assert samples.iloc[-1].silhouette == 0
    np.testing.assert_allclose(overlap.groupby('cluster').row_fraction.sum(), 1)
    assert clusters.n.sum() == len(x)


def test_undefined_partition():
    samples, clusters, overlap = silhouette_diagnostics(np.ones((3, 2)), np.zeros(3))
    assert samples.silhouette.isna().all()
    assert clusters.negative_pct.isna().all()
    assert overlap.empty


def test_feature_discrimination_and_history():
    result = feature_discrimination(np.array([[0, 1], [0, 1], [2, 1], [2, 1.]]),
                                    np.array([0, 0, 1, 1]), ['dynamic_a', 'constant'])
    assert result.eta_squared.iloc[0] == 1
    assert np.isnan(result.eta_squared.iloc[1])
    assert result.bss_share.iloc[0] == 1
    assert np.isnan(history_eta_squared(np.ones(4), np.array([0, 0, 1, 1])))


@pytest.mark.parametrize('covariance', ['spherical', 'diag', 'tied', 'full'])
def test_all_covariance_types(covariance):
    x = np.random.default_rng(42).normal(size=(40, 2))
    model = GaussianMixture(n_components=2, covariance_type=covariance,
                            random_state=42).fit(x)
    result = covariance_diagnostics(model, model.predict_proba(x))
    assert result['pass'].all()
    assert result.effective_size.sum() == pytest.approx(40)
    model.converged_ = False
    assert not covariance_diagnostics(model)['pass'].any()


def test_posterior_confidence():
    result = posterior_summary(np.array([[1., 0], [.5, .5]]))
    assert result['entropy_mean'] == .5
    assert result['max_probability_below_0.6_pct'] == 50
    with pytest.raises(ValueError):
        posterior_summary(np.array([[2., 0.]]))


def test_shortlist_gate_and_grid_sensitivity():
    grid = pd.DataFrame([{'model_id': f'm{k}', 'rep_id': 'baseline', 'algorithm': 'K-means',
                          'k': k, 'status': 'complete', 'converged': True}
                         for k in (2, 3, 5)])
    shortlist = {'approved': True,
                 'models': [{'model_id': 'm2', 'rationale': 'reviewed tradeoff', 'caveats': []}]}
    assert validate_shortlist(shortlist, grid, 'baseline')[0]['k'] == 2
    assert len(hyperparameter_sensitivity(grid)) == 1
    assert 'Recorded runs: 3' in generate_report(grid)
    shortlist['approved'] = False
    with pytest.raises(ValueError):
        validate_shortlist(shortlist, grid, 'baseline')


def test_pareto_and_centroid_margin():
    from instacart_mining.evaluation.plan03_diagnostics import (
        centroid_margin,
        pareto_candidates,
    )

    np.testing.assert_allclose(centroid_margin(np.array([[0.], [5.]]),
                                              np.array([[0.], [10.]])), [10, 0])
    result = pareto_candidates(pd.DataFrame({'quality': [1., .5, .8], 'cost': [2., 3., 1.]}),
                               {'quality': 'max', 'cost': 'min'})
    assert result.pareto_nondominated.tolist() == [True, False, True]


def test_shortlist_rejects_missing_baseline_and_failed_models():
    grid = pd.DataFrame([dict(model_id='a', rep_id='other', algorithm='gmm',
                              k=2, status='complete', converged=True)])
    shortlist = dict(approved=True, models=[dict(model_id='a', rationale='review', caveats=[])])
    with pytest.raises(ValueError, match='baseline'):
        validate_shortlist(shortlist, grid, 'official')
    grid.loc[0, 'converged'] = False
    with pytest.raises(ValueError, match='unconverged'):
        validate_shortlist(shortlist, grid, 'other')


def test_plan03_rescores_upstream_without_fit(tmp_path, monkeypatch):
    import json

    import run_plan03
    from instacart_mining.evaluation.compact_models import (
        canonical_key,
        fit_candidate,
        load_bundle,
        save_checkpoint,
    )

    rng = np.random.default_rng(42)
    for split, ids in [('train', np.arange(30)), ('validation', np.arange(100, 112))]:
        pd.DataFrame({'user_id': ids, 'arbitrary': rng.normal(size=len(ids)),
                      'history': np.arange(len(ids)) + 20}).to_csv(
                          tmp_path / f'{split}.csv', index=False)
    pd.DataFrame({'user_id': np.arange(100, 112)}).to_csv(tmp_path / 'sample.csv', index=False)
    meta = dict(status='complete', approved=True, source_hash='synthetic',
                train_path='train.csv', validation_path='validation.csv',
                sample_ids_path='sample.csv', scoring_sample_size=12, history_column='history',
                representations=[dict(id='dynamic', features=['arbitrary'], weights=[1],
                                      baseline=True)])
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(meta))
    bundle = load_bundle(manifest)
    rep = bundle['representations'][0]
    config = dict(algorithm='kmeans', k=2, seed=42)
    result = fit_candidate(bundle, rep, config)
    key = canonical_key(bundle, rep, config)
    result['sample_hash'] = 'old-scoring-sample'
    upstream = tmp_path / 'upstream.joblib'
    save_checkpoint(upstream, result)
    before = upstream.read_bytes()
    meta['reuse'] = {key: 'upstream.joblib'}
    manifest.write_text(json.dumps(meta))
    monkeypatch.setattr(
        run_plan03, 'schedule', lambda bundle: [dict(rep_id='dynamic', config=config)])

    def forbidden_fit(*args, **kwargs):
        raise AssertionError('Compatible upstream model must not be refit')

    monkeypatch.setattr(run_plan03, 'fit_candidate', forbidden_fit)
    output = tmp_path / 'output'
    report = run_plan03.execute(manifest, output, approved=True)
    assert report['new_fits'] == 0
    assert report['status'] == 'complete'
    assert upstream.read_bytes() == before
    assert (output / 'runs' / f'{key}.joblib').exists()
    assert (output / 'kmeans_centroid_margins.parquet').exists()
