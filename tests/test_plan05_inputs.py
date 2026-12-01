"""Split-filtered, chunked input preparation for Plan 05."""
import json
from pathlib import Path

import pandas as pd
import pytest

from instacart_mining.evaluation.plan05_inputs import prepare_inputs


def sources(tmp_path: Path):
    ids = tmp_path / 'ids.csv'
    pd.DataFrame({'user_id': [1], 'split': ['validation']}).to_csv(ids, index=False)
    orders = tmp_path / 'all_orders.csv'
    pd.DataFrame([
        (10, 1, 'prior', 1, 0, 10, None),
        (11, 1, 'prior', 2, 1, 11, 5),
        (12, 1, 'train', 3, 2, 12, 7),
        (20, 999, 'prior', 1, 9, 99, None),
        (21, 999, 'train', 2, 9, 99, 5),
    ], columns=['order_id', 'user_id', 'eval_set', 'order_number', 'order_dow',
                'order_hour_of_day', 'days_since_prior_order']).to_csv(orders, index=False)
    prior = tmp_path / 'prior.csv'
    pd.DataFrame({'order_id': [10, 11, 11, 20], 'product_id': [100, 100, 101, -9],
                  'unused': [0]*4}).to_csv(prior, index=False)
    final = tmp_path / 'final.csv'
    pd.DataFrame({'order_id': [12, 21], 'product_id': [101, -9],
                  'reordered': [1, 8]}).to_csv(final, index=False)
    products = tmp_path / 'products.csv'
    pd.DataFrame({'product_id': [100, 101, -9], 'aisle_id': [1, 2, -9],
                  'department_id': [1, 1, -9], 'unused': [0]*3}).to_csv(products, index=False)
    return ids, orders, prior, final, products


def test_prepares_chunk_filtered_prior_profiles_and_resumes(tmp_path):
    args = sources(tmp_path)
    out = tmp_path / 'prepared'
    result = prepare_inputs(*args, out, chunksize=1)
    orders = pd.read_parquet(out / 'orders.parquet')
    assert orders.user_id.unique().tolist() == [1]
    assert pd.read_parquet(out / 'prior_items.parquet').shape == (3, 2)
    assert pd.read_parquet(out / 'final_items.parquet').reordered.tolist() == [1]
    profile = pd.read_parquet(out / 'prior_shares.parquet').set_index('user_id')
    assert profile.loc[1, 'hour_share_10'] == .5
    assert profile.loc[1, 'hour_share_11'] == .5
    assert profile.loc[1, 'day_share_0'] == .5
    assert profile.loc[1, 'prior_item_lines'] == 3
    assert profile.loc[1, 'prior_order_count'] == 2
    assert profile.loc[1, 'prior_aisle_share_1'] == 2/3
    assert len([x for x in profile if x.startswith('hour_share_')]) == 24
    assert len([x for x in profile if x.startswith('day_share_')]) == 7
    assert result['status'] == 'complete'
    assert prepare_inputs(*args, out, chunksize=1) == result
    manifest = json.loads((out / 'inputs_manifest.json').read_text())
    assert manifest['new_clustering_fits'] == 0


def test_test_split_rejected_before_io(tmp_path):
    missing = tmp_path / 'missing.csv'
    with pytest.raises(ValueError, match='train/validation'):
        prepare_inputs(missing, missing, missing, missing, missing, tmp_path / 'out', split='test')
    assert not (tmp_path / 'out').exists()


def test_mutations_and_output_collision_rejected(tmp_path):
    args = sources(tmp_path)
    out = tmp_path / 'prepared'
    prepare_inputs(*args, out)
    frame = pd.read_parquet(out / 'prior_shares.parquet')
    frame['prior_item_lines'] = 50
    frame.to_parquet(out / 'prior_shares.parquet', index=False)
    with pytest.raises(ValueError, match='checksum'):
        prepare_inputs(*args, out)
    with pytest.raises(ValueError, match='source'):
        prepare_inputs(*args, tmp_path)


def test_split_ids_and_missing_product_gate(tmp_path):
    args = sources(tmp_path)
    pd.DataFrame({'user_id': [1], 'split': ['test']}).to_csv(args[0], index=False)
    with pytest.raises(ValueError, match='split'):
        prepare_inputs(*args, tmp_path / 'out')
    pd.DataFrame({'user_id': [1], 'split': ['validation']}).to_csv(args[0], index=False)
    pd.read_csv(args[4]).iloc[:1].to_csv(args[4], index=False)
    with pytest.raises(ValueError, match='product'):
        prepare_inputs(*args, tmp_path / 'out')
    assert not (tmp_path / 'out').exists()


def test_scoped_reader_csv_parquet_and_empty(tmp_path):
    from instacart_mining.evaluation.plan05_inputs import read_scoped_table
    frame = pd.DataFrame({'user_id': [1, 2, 3], 'value': [10, 20, 30], 'unused': [0]*3})
    csv_path = tmp_path / 'data.csv'
    parquet_path = tmp_path / 'data.parquet'
    frame.to_csv(csv_path, index=False)
    frame.to_parquet(parquet_path, index=False)
    csv = read_scoped_table(csv_path, ['user_id', 'value'], 'user_id', {1, 3}, chunksize=1)
    parquet = read_scoped_table(parquet_path, ['user_id', 'value'], 'user_id', {1, 3})
    pd.testing.assert_frame_equal(csv.reset_index(drop=True), parquet.reset_index(drop=True))
    assert read_scoped_table(tmp_path / 'missing.csv', ['user_id'], 'user_id', set()).empty
    with pytest.raises(ValueError, match='Unsupported'):
        read_scoped_table(tmp_path / 'data.xlsx', ['user_id'], 'user_id', {1})
