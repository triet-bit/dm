"""Plan02 publication through downstream diagnostics, stability, validation and lock."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from instacart_mining.evaluation.compact_models import digest, load_bundle
from instacart_mining.evaluation.plan02_bridge import import_publication
from instacart_mining.evaluation.plan04_stability import run_stability
from instacart_mining.evaluation.plan05_publication import create_final_lock
from instacart_mining.evaluation.plan05_runner import run_validation
from instacart_mining.features.history_adjusted import H2, transform_adjusted
from run_plan03 import execute
from test_plan05_runner import approved_selection, configure_test_split, experiment  # noqa: F401


@pytest.mark.parametrize('projected', [False, True])
def test_complete_workflow(experiment: Path, tmp_path: Path, projected: bool) -> None:  # noqa: F811
    rng = np.random.default_rng(55)
    frames = {}
    for split in ('train', 'validation'):
        frame = pd.read_csv(tmp_path/f'{split}.csv')
        for feature in H2:
            frame[feature] = rng.uniform(.1, 1, len(frame))
        frame['n_orders'] = 20
        frame.to_parquet(tmp_path/f'{split}.parquet')
        frames[split] = frame
    x = transform_adjusted(frames['train'], H2)
    scaler = StandardScaler().fit(x)
    joblib.dump(scaler, tmp_path/'scaler.joblib')
    native = {s: scaler.transform(transform_adjusted(f, H2)) for s, f in frames.items()}
    np.savez(tmp_path/'matrix.npz', fit=native['train'], eval=native['validation'],
             fit_ids=frames['train'].user_id, eval_ids=frames['validation'].user_id,
             score_positions=np.arange(10))

    def descriptor(name):
        return dict(path=name, sha256=hashlib.sha256((tmp_path/name).read_bytes()).hexdigest())

    source = dict(representations=[dict(id='H2', columns=list(H2), matrix=descriptor('matrix.npz'),
                                       pipeline=dict(scaler=descriptor('scaler.joblib'),
                                                     source_sha256='synthetic'))])
    (tmp_path/'source.json').write_text(json.dumps(source))
    selected = dict(id='H2', origin='P0')
    if projected:
        pca = PCA(.9, svd_solver='full').fit(native['train'])
        np.savez(tmp_path/'basis.npz', components=pca.components_, mean=pca.mean_)
        selected.update(id='H2__PCA90', origin='PCA90', dimension=int(pca.n_components_),
                        pca_basis=descriptor('basis.npz'))
    publication = dict(status='complete', test_access=False, fit_scope='train',
                       eval_scope='validation', representation_specs=[selected],
                       upstream_manifest=descriptor('source.json'))
    path = tmp_path/'publication.json'
    path.write_text(json.dumps(publication))
    args = (path, tmp_path/'train.parquet', tmp_path/'validation.parquet', tmp_path/'bound')
    manifest = import_publication(*args)
    assert import_publication(*args) == manifest
    load_bundle(manifest)
    out = tmp_path/'p03'
    assert execute(manifest, out)['new_fits'] == 35
    execute(manifest, out, True)
    assert execute(manifest, out)['new_fits'] == 0
    grid = pd.read_parquet(out/'algorithm_grid.parquet')
    chosen = grid.loc[grid.algorithm.eq('kmeans') & grid.k.eq(2)].iloc[0]
    review = tmp_path/'review.json'
    review.write_text(json.dumps(dict(approved=True, models=[dict(
        model_id=chosen.model_id, rationale='synthetic only', caveats=[])])))
    execute(manifest, out, True, review)
    shortlist = out/'plan04_model_shortlist.json'
    views = {}
    history = tmp_path/'history'
    history.mkdir()
    for window in ('5', '10', '20', 'full'):
        name = f'{window}.parquet'
        frames['validation'].to_parquet(history/name, index=False)
        views[window] = name
    hm = dict(status='complete', split='validation', raw_verification_passed=True,
              policy='prefix_from_first_prior', source_hash='synthetic',
              verification_evidence={'users_checked': 20}, history_count_column='n_orders',
              representations={selected['id']: dict(feature_definition_hash=digest(list(H2)),
                                                     views=views)})
    hp = history/'manifest.json'
    hp.write_text(json.dumps(hm))
    stability = tmp_path/'p04'
    assert run_stability(manifest, shortlist, stability, execute=True,
                         history_manifest=hp)['status'] == 'complete'
    assert run_stability(manifest, shortlist, stability,
                         history_manifest=hp)['new_fits_required'] == 0
    finalists = json.loads((stability/'plan05_finalist_shortlist.json').read_text())
    finalists.update(status='complete', approved=True)
    fp = tmp_path/'finalists.json'
    fp.write_text(json.dumps(finalists))
    config = json.loads(experiment.read_text())
    config.update(upstream_manifest=str(manifest), shortlist=str(fp))
    experiment.write_text(json.dumps(config))
    # Bind only synthetic held-out metadata for lock validation; never evaluate test.
    configure_test_split(tmp_path, experiment)
    validation = run_validation(experiment, tmp_path/'p05')
    assert run_validation(experiment, tmp_path/'p05')['status'] == 'complete'
    selection = approved_selection(validation)
    model_id = validation['models'][0]['model_id']
    selection['model_ids'] = [model_id]
    selection['cluster_names'] = {model_id: {str(c): f'Group {c}' for c in
                                            validation['models'][0]['cluster_ids']}}
    create_final_lock(tmp_path/'lock.json', validation, selection)
    assert (tmp_path/'lock.json').exists()
    assert not validation['test_accessed']
    (tmp_path/'matrix.npz').write_bytes(b'corruption')
    with pytest.raises(ValueError, match='checksum'):
        import_publication(*args)

