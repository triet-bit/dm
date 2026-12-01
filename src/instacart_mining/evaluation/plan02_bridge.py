"""Read-only numerical binding checks for downstream Plan02 state imports."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from instacart_mining.evaluation.compact_models import RepresentationPipeline
from instacart_mining.features.history_adjusted import H2


def checked_path(root: Path, descriptor: dict) -> Path:
    """Resolve an explicitly checksummed local publication."""
    path = root / descriptor['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != descriptor['sha256']:
        raise ValueError('Artifact checksum mismatch')
    return path


def verify_binding(spec: dict, raw: pd.DataFrame, ids: np.ndarray,
                   matrix: np.ndarray) -> RepresentationPipeline:
    """Verify exact ID order, official H2 recipe and frozen matrix replay."""
    if spec['features'] != list(H2) or spec['weights'] != [1.0]*9:
        raise ValueError('Only official ordered H2 W0 is permitted')
    transforms = {name: 'log1p' for name in H2 if name in (
        'mean_basket', 'basket_iqr', 'expected_distinct_3_orders')}
    if spec.get('transforms') != transforms:
        raise ValueError('H2 transforms mismatch')
    if not raw.index.is_unique or not np.array_equal(raw.index, ids):
        raise ValueError('Ordered IDs mismatch')
    state = spec['frozen_state']
    for key in ('mean', 'scale'):
        if np.asarray(state[key]).shape != (9,) or not np.isfinite(state[key]).all():
            raise ValueError('Invalid scaler state')
    if (np.asarray(state['scale']) <= 0).any():
        raise ValueError('Invalid scale')
    pipeline = RepresentationPipeline(spec).fit(raw)
    replay = pipeline.transform(raw)
    if replay.shape != matrix.shape or not np.isfinite(matrix).all():
        raise ValueError('Matrix shape/nonfinite mismatch')
    if not np.allclose(replay, matrix, rtol=1e-10, atol=1e-12):
        raise ValueError('Frozen preprocessing replay mismatch')
    return pipeline


def import_publication(publication: Path, raw_train: Path, raw_validation: Path,
                       output: Path) -> Path:
    """Bind a complete Plan02 shortlist to raw H2 tables; deliberately refit clustering."""
    import json

    import joblib
    from sklearn.preprocessing import StandardScaler

    from instacart_mining.evaluation.compact_models import atomic_json, read_table

    if any(output.resolve() == path.resolve().parent for path in (
            publication, raw_train, raw_validation)):
        raise ValueError('Output must be isolated from upstream and raw sources')
    meta = json.loads(publication.read_text())
    if (meta.get('status') != 'complete' or meta.get('test_access') is not False
            or meta.get('fit_scope') != 'train' or meta.get('eval_scope') != 'validation'):
        raise ValueError('Complete full-train/validation publication required')
    specs = meta['representation_specs']
    if len(specs) != 1 or specs[0]['origin'] not in ('P0', 'PCA90'):
        raise ValueError('Exactly one selected H2 representation required')
    chosen = specs[0]
    upstream = checked_path(publication.parent, meta['upstream_manifest'])
    source = json.loads(upstream.read_text())
    if 'registry' in meta and meta['registry']:
        checked_path(publication.parent, meta['registry'])
    entries = [r for r in source['representations'] if r['id'] == 'H2']
    if len(entries) != 1 or entries[0]['columns'] != list(H2):
        raise ValueError('Official H2 source missing')
    entry = entries[0]
    arrays = np.load(checked_path(upstream.parent, entry['matrix']), allow_pickle=False)
    scaler = joblib.load(checked_path(upstream.parent, entry['pipeline']['scaler']))
    if not isinstance(scaler, StandardScaler) or scaler.n_features_in_ != 9:
        raise ValueError('Invalid scaler estimator signature')
    state = dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    spec = dict(id=chosen['id'], baseline=True, features=list(H2), weights=[1.0]*9,
                transforms={n: 'log1p' for n in (
                    'mean_basket', 'basket_iqr', 'expected_distinct_3_orders')},
                frozen_state=state)
    matrices = {s: arrays[s] for s in ('fit', 'eval')}
    if chosen['origin'] == 'PCA90':
        basis = np.load(checked_path(publication.parent, chosen['pca_basis']), allow_pickle=False)
        q = chosen['dimension']
        if not 1 <= q <= 9:
            raise ValueError('Invalid PCA dimension')
        components, mean = basis['components'][:q], basis['mean']
        if components.shape != (q, 9) or not np.isfinite(components).all():
            raise ValueError('Invalid PCA components')
        if not np.allclose(components @ components.T, np.eye(q), atol=1e-8):
            raise ValueError('PCA basis is not orthonormal')
        state.update(components=components.tolist(), pca_mean=mean.tolist())
        spec['pca'] = {'n_components': .9}
        matrices = {s: (m-mean) @ components.T for s, m in matrices.items()}
    frames = {}
    for split, key, path in [('train', 'fit', raw_train),
                             ('validation', 'eval', raw_validation)]:
        frame = read_table(path).set_index('user_id')
        if 'split' in frame and not frame.split.eq(split).all():
            raise ValueError('Raw table split mismatch')
        verify_binding(dict(spec, pca=None), frame, arrays[f'{key}_ids'], arrays[key])
        verify_binding(spec, frame, arrays[f'{key}_ids'], matrices[key])
        frames[split] = frame
    if frames['train'].index.intersection(frames['validation'].index).size:
        raise ValueError('Customer split leakage')
    binding = dict(publication=hashlib.sha256(publication.read_bytes()).hexdigest(),
                   train=hashlib.sha256(raw_train.read_bytes()).hexdigest(),
                   validation=hashlib.sha256(raw_validation.read_bytes()).hexdigest())
    marker = output / 'upstream.json'
    if marker.exists():
        if json.loads(marker.read_text()).get('binding') != binding:
            raise ValueError('Output binding mismatch')
        from instacart_mining.evaluation.compact_models import load_bundle
        stored = json.loads(marker.read_text())
        for name, expected in stored['output_hashes'].items():
            if hashlib.sha256((output/name).read_bytes()).hexdigest() != expected:
                raise ValueError('Imported artifact checksum mismatch')
        load_bundle(marker)
        return marker
    output.mkdir(parents=True, exist_ok=True)
    for split, frame in frames.items():
        frame.reset_index().to_parquet(output/f'{split}.parquet', index=False)
    sample = frames['validation'].index[arrays['score_positions']]
    pd.DataFrame({'user_id': sample}).to_parquet(output/'sample.parquet', index=False)
    atomic_json(marker, dict(status='complete', approved=True, binding=binding,
                            source_hash=entry['pipeline']['source_sha256'],
                            train_path='train.parquet', validation_path='validation.parquet',
                            sample_ids_path='sample.parquet', scoring_sample_size=len(sample),
                            history_column='n_orders', representations=[spec], reuse={},
                            reuse_policy='fresh clustering: NPZ estimator state incomplete',
                            output_hashes={name: hashlib.sha256(
                                (output/name).read_bytes()).hexdigest()
                                           for name in ('train.parquet', 'validation.parquet',
                                                        'sample.parquet')}))
    return marker
