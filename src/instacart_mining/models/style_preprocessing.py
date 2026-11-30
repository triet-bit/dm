"""Train-only transformations shared by the fixed shopping-style experiments."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from instacart_mining.features.customer import CLUSTERING_CANDIDATES

LOG_FEATURES = ("mean_basket", "distinct_products", "basket_iqr")
TREND = "basket_size_trend"
VARIANTS = {
    "full": list(CLUSTERING_CANDIDATES),
    "no_distinct": [n for n in CLUSTERING_CANDIDATES if n != "distinct_products"],
    "no_concentration": [
        n for n in CLUSTERING_CANDIDATES if n not in ("hour_concentration", "weekday_concentration")
    ],
}


def prepare_style_matrix(table: pd.DataFrame) -> tuple[pd.DataFrame, StandardScaler]:
    """Transform twelve scalars and scale using only the declared train customers."""
    if (
        not table.index.is_unique
        or not set(table["split"]).issubset({"train", "validation", "test"})
        or not table["split"].eq("train").any()
    ):
        raise ValueError("Expected unique customer IDs and a valid train split.")
    values = table.loc[:, CLUSTERING_CANDIDATES].astype("float64").copy()
    if not np.isfinite(values.to_numpy()).all() or values[list(LOG_FEATURES)].lt(0).any().any():
        raise ValueError("Expected finite features and nonnegative log inputs; no imputation.")
    values[list(LOG_FEATURES)] = np.log1p(values[list(LOG_FEATURES)])
    values[TREND] = np.sign(values[TREND]) * np.log1p(values[TREND].abs())
    scaler = StandardScaler().fit(values.loc[table["split"].eq("train")])
    scaled = pd.DataFrame(scaler.transform(values), index=table.index, columns=values.columns)
    return scaled, scaler
