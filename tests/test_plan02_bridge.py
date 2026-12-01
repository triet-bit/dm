"""Frozen H2 and PCA state replay independent of production publications."""
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from instacart_mining.evaluation.plan02_bridge import verify_binding
from instacart_mining.features.history_adjusted import H2, transform_adjusted


@pytest.mark.parametrize('use_pca', [False, True])
def test_frozen_replay(use_pca: bool) -> None:
    raw = pd.DataFrame(np.random.default_rng(42).uniform(size=(30, 9)), columns=H2)
    transformed = transform_adjusted(raw, H2)
    scaler = StandardScaler().fit(transformed)
    matrix = scaler.transform(transformed)
    state = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()}
    spec = {'features': list(H2), 'weights': [1.0]*9, 'frozen_state': state,
            'transforms': {n: 'log1p' for n in (
                'mean_basket', 'basket_iqr', 'expected_distinct_3_orders')}}
    if use_pca:
        pca = PCA(n_components=.9, svd_solver='full').fit(matrix)
        state.update(pca_mean=pca.mean_.tolist(), components=pca.components_.tolist())
        spec['pca'] = {'n_components': .9}
        matrix = pca.transform(matrix)
    pipeline = verify_binding(spec, raw, raw.index.to_numpy(), matrix)
    np.testing.assert_allclose(pipeline.transform(raw), matrix)
    with pytest.raises(ValueError, match='replay'):
        verify_binding(spec, raw, raw.index.to_numpy(), matrix+1)
