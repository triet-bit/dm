"""Transform customer features using scaling fitted only on training rows."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def scale_customer_features(
    features: pd.DataFrame, train_ids: pd.Index, log_features: list[str]
) -> pd.DataFrame:
    """Apply log1p to selected columns and scale all rows using the training IDs."""
    transformed = features.astype(np.float64)
    transformed[log_features] = np.log1p(transformed[log_features])
    scaler = StandardScaler().fit(transformed.loc[train_ids])
    return pd.DataFrame(
        scaler.transform(transformed), index=features.index, columns=features.columns
    )
