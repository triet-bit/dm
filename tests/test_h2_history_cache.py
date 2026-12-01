"""History cache publication, scoped input gate and checksum-bound resume."""
from pathlib import Path

import pandas as pd
import pytest

from prepare_h2_history import prepare


def test_cache_resume_and_corruption(tmp_path: Path) -> None:
    orders = pd.DataFrame({'user_id': [1]*20, 'order_id': range(1, 21),
                           'order_number': range(1, 21), 'eval_set': ['prior']*20,
                           'split': ['validation']*20,
                           'days_since_prior_order': [None]+[7]*19,
                           'order_hour_of_day': [10]*20, 'order_dow': [1]*20})
    items = pd.DataFrame({'order_id': range(1, 21), 'product_id': range(1, 21)})
    op, ip = tmp_path/'orders.parquet', tmp_path/'items.parquet'
    orders.to_parquet(op)
    items.to_parquet(ip)
    out = tmp_path/'cache'
    meta = prepare(op, ip, out, 'source', 'H2')
    assert meta == prepare(op, ip, out, 'source', 'H2')
    frame = pd.read_parquet(out/'h2_prefix_5.parquet')
    assert len(frame.columns) == 10
    assert frame.mean_gap.iloc[0] == 7
    (out/'h2_prefix_5.parquet').write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='checksum'):
        prepare(op, ip, out, 'source', 'H2')
