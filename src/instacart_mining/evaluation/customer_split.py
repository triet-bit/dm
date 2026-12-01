"""Deterministic assignment of customers to disjoint experiment splits."""

import numpy as np
import pandas as pd


def split_customer_ids(customer_ids: pd.Index, seed: int) -> pd.Series:
    """Assign 70%, 15%, and the remainder of customer IDs to train, validation, and test."""
    if not customer_ids.is_unique or customer_ids.hasnans:
        raise ValueError("Customer IDs must be unique and nonmissing.")

    shuffled = np.random.default_rng(seed).permutation(customer_ids.sort_values().to_numpy())
    count = len(shuffled)
    train_count = count * 70 // 100
    validation_count = count * 15 // 100
    labels = np.repeat(
        ["train", "validation", "test"],
        [train_count, validation_count, count - train_count - validation_count],
    )
    return pd.Series(labels, index=pd.Index(shuffled, name="user_id"), name="split").sort_index()
