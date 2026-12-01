"""Publication table rendering smoke tests using synthetic profile statistics."""

import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from instacart_mining.visualization.plan05_profiles import plot_profiles


def profiles():
    return pd.DataFrame([
        {'cluster': cluster, 'feature': feature, 'median': value,
         'n': 20, 'n_valid': 19, 'n_missing': 1, 'unit': unit, 'group': 'scalar'}
        for cluster, feature, value, unit in (
            (0, 'arbitrary_dynamic_feature', 12.5, 'items/order'),
            (1, 'arbitrary_dynamic_feature', 18.5, 'items/order'),
            (0, 'another_feature', .25, 'proportion'),
            (1, 'another_feature', np.nan, 'proportion'))
    ])


def test_publication_table_files_dimensions_and_source_metadata(tmp_path):
    result = plot_profiles(profiles(), tmp_path)
    assert result['pdf'].name == 'fig_plan05_profiles.pdf'
    assert result['png'].name == 'fig_plan05_profiles.png'
    for extension in ('pdf', 'png', 'metadata'):
        assert result[extension].stat().st_size > 100
    with Image.open(result['png']) as preview:
        assert preview.width == pytest.approx(183 / 25.4 * 300, abs=1)
        assert preview.info['dpi'][0] >= 299
    meta = json.loads(result['metadata'].read_text())
    assert meta['width_mm'] == 183
    assert meta['statistic'] == 'per-user median in raw feature units'
    assert meta['data_ranges']['another_feature'] == {'min': .25, 'max': .25}
    assert meta['units']['arbitrary_dynamic_feature'] == 'items/order'
    assert len(meta['source_hash']) == 64
    assert meta['normalization'] == 'none; numeric table without color scale'
    assert meta['missing_display'] == 'NA'
    assert meta['caption']


def test_multiple_models_or_duplicate_cells_are_rejected(tmp_path):
    frame = profiles()
    frame['model_id'] = ['a', 'b', 'a', 'b']
    with pytest.raises(ValueError, match='one model'):
        plot_profiles(frame, tmp_path)
    with pytest.raises(ValueError, match='Duplicate'):
        plot_profiles(pd.concat([profiles(), profiles()]), tmp_path)


def test_infinite_statistics_and_empty_input_rejected(tmp_path):
    frame = profiles()
    frame.loc[0, 'median'] = np.inf
    with pytest.raises(ValueError, match='finite'):
        plot_profiles(frame, tmp_path)
    with pytest.raises(ValueError, match='nonempty'):
        plot_profiles(profiles().iloc[:0], tmp_path)
