"""Check the scaling shared by clustering exports and customer visualizations."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from instacart_mining.features.customer_scaling import scale_customer_features


def test_scale_customer_features_preserves_all_ids_and_fits_only_on_train():
    features = pd.DataFrame(
        {"count": [3, 1_000, 7, 31], "rate": [0.2, 1.0, 0.4, 0.5]},
        index=pd.Index([20, 40, 10, 30], name="user_id"),
    )
    train_ids = pd.Index([10, 20])

    actual = scale_customer_features(features, train_ids, ["count"])

    transformed = features.assign(count=np.log1p(features["count"]))
    scaler = StandardScaler().fit(transformed.loc[train_ids])
    pd.testing.assert_index_equal(actual.index, features.index)
    pd.testing.assert_index_equal(actual.columns, features.columns)
    np.testing.assert_allclose(actual.to_numpy(), scaler.transform(transformed))
