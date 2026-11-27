"""Verify units, quartiles, and alignment in the clustering feature plots."""

import matplotlib.pyplot as plt
import pandas as pd

from instacart_mining.visualization.customer_feature_distributions import (
    plot_feature_distributions,
)


def test_plot_uses_raw_units_and_boxplot_statistics():
    sample = pd.DataFrame(
        {
            "mean_gap": [2, 4, 6, 8, 10],
            "mean_basket": [1, 2, 3, 4, 20],
            "distinct_products": [5, 10, 15, 20, 25],
            "reorder_rate": [0, 0.25, 0.5, 0.75, 1],
        }
    )
    fig, summary = plot_feature_distributions(sample)
    try:
        assert len(fig.axes) == 8
        assert summary["reorder_rate"] == {
            "unit": "%", "min": 0, "q1": 25, "median": 50, "q3": 75, "max": 100, "outliers": 0,
        }
        assert summary["mean_basket"]["outliers"] == 1
        for hist, box in zip(fig.axes[:4], fig.axes[4:], strict=True):
            assert sum(bar.get_height() for bar in hist.patches) == len(sample)
            assert hist.get_shared_x_axes().joined(hist, box)
    finally:
        plt.close(fig)
