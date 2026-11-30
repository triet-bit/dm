"""Check paired ablation/reference summaries without re-fitting or re-scaling."""

import numpy as np
import pytest

from instacart_mining.evaluation.style_clustering import (
    additional_runs,
    grid_runs,
    select_finalists,
)
from instacart_mining.evaluation.style_results import summarize_ablations, summarize_initialization


def test_ablation_differences_use_matching_seed_and_common_feature_space():
    grid = [
        {**r, "status": "complete", "converged": True, "silhouette": 0.3 - r["k"] * 0.001}
        for r in grid_runs()
    ]
    chosen = select_finalists(grid)
    rows = grid + [
        {**r, "status": "complete", "converged": True, "silhouette": 0.5}
        for r in additional_runs(chosen)
    ]
    for r in rows:
        r.update(
            silhouette_no_distinct=0.25 if r["variant"] == "full" else 0.2,
            silhouette_no_concentration=0.2 if r["variant"] == "full" else 0.3,
            history_eta_squared=0.4 if r["variant"] == "full" else 0.3,
            min_cluster_pct=20.0,
        )
    labels = {r["id"]: np.array([0, 0, 1, 1]) for r in rows}
    paired = summarize_ablations(rows, labels, chosen)
    assert len(paired) == 12
    np.testing.assert_allclose(
        paired.loc[paired.variant.eq("no_distinct"), "delta_silhouette"], -0.05
    )
    np.testing.assert_allclose(
        paired.loc[paired.variant.eq("no_concentration"), "delta_silhouette"], 0.1
    )
    assert paired.ari_to_full.eq(1).all()
    assert paired.seed.value_counts().to_dict() == {42: 4, 43: 4, 44: 4}
    stability = summarize_initialization(rows, labels, chosen)
    assert len(stability) == 18
    assert stability.ari.eq(1).all()
    labels[paired.iloc[0].ablation_id] = np.array([0])
    with pytest.raises(ValueError, match="labels"):
        summarize_ablations(rows, labels, chosen)
