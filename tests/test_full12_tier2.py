"""Frozen Tier2 manifest and membership contracts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_adaptive_manifest_has_locked_canonical_fit_counts():
    manifest = json.loads(
        (ROOT / "artifacts/full12_feature_weighting/selection/adaptive_manifest.json").read_text()
    )
    runs = manifest["runs"]
    assert len(runs) == 280
    assert len({row["canonical_key_sha256"] for row in runs}) == 280
    assert sum(row["status"] == "reusable_tier1" for row in runs) == 28
    assert sum(row["status"] == "not_run" for row in runs) == 252
    assert {row["k"] for row in runs} == set(range(2, 9))
    assert {row["alpha"] for row in runs} == {0, 1}


def test_seed42_resample_reproduces_inner_fit_ids_in_order():
    split = pd.read_csv(ROOT / "artifacts/customer_split.csv", index_col="user_id")
    train_ids = split.index[split["split"].eq("train")].to_numpy()
    selected = np.random.default_rng(42).permutation(np.sort(train_ids))[
        : int(0.8 * len(train_ids))
    ]
    inner = pd.read_csv(ROOT / "artifacts/full12_feature_weighting/pilot/inner_fit_ids.csv")[
        "user_id"
    ].to_numpy()
    np.testing.assert_array_equal(selected, inner)


def test_validation_sample_is_exactly_5000_validation_users():
    sample = pd.read_csv(ROOT / "artifacts/style_clustering/prepared/sample_validation_ids.csv")[
        "user_id"
    ]
    validation = pd.read_csv(ROOT / "artifacts/style_clustering/prepared/validation_ids.csv")[
        "user_id"
    ]
    assert len(sample) == 5000 and sample.is_unique
    assert sample.isin(set(validation)).all()
