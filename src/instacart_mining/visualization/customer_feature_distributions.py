"""Draw four clustering features as histograms and horizontal boxplots."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cbook import boxplot_stats
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

HISTOGRAM_BINS = 30
WHISKER_IQR = 1.5
FEATURES = (
    ("mean_gap", "Khoảng cách giữa đơn", "Ngày", 1),
    ("mean_basket", "Kích thước giỏ", "Sản phẩm/đơn", 1),
    ("distinct_products", "Sản phẩm khác nhau", "Sản phẩm", 1),
    ("reorder_rate", "Tỷ lệ mua lại", "%", 100),
)
BLUE = "#3C78B5"
GREEN = "#4D9A85"
GRAY = "#6C757D"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}


def plot_feature_distributions(
    profiles: pd.DataFrame,
) -> tuple[Figure, dict[str, dict[str, str | int | float]]]:
    """Return aligned plots and the statistics underlying the boxes in display units."""
    values_by_feature = profiles[[feature[0] for feature in FEATURES]].to_numpy(dtype=float)
    if not len(values_by_feature) or not np.isfinite(values_by_feature).all():
        raise ValueError("The customer sample must contain finite values for all four features.")

    summaries = {}
    with plt.rc_context(STYLE):
        fig, (hist_axes, box_axes) = plt.subplots(
            2,
            4,
            figsize=(183 / 25.4, 78 / 25.4),
            layout="constrained",
            sharex="col",
            gridspec_kw={"height_ratios": [3, 1]},
        )
        for i, (name, label, unit, multiplier) in enumerate(FEATURES):
            values = values_by_feature[:, i] * multiplier
            hist, box = hist_axes[i], box_axes[i]
            stats = boxplot_stats(values, whis=WHISKER_IQR)[0]
            hist.hist(values, bins=HISTOGRAM_BINS, color=BLUE, edgecolor="white", linewidth=0.2)
            hist.set_title(f"{'ABCD'[i]}  {label}", loc="left", fontweight="bold", fontsize=8)
            hist.yaxis.set_major_locator(MaxNLocator(4, integer=True))
            box.bxp(
                [stats],
                orientation="horizontal",
                widths=0.45,
                manage_ticks=False,
                patch_artist=True,
                boxprops={"facecolor": GREEN, "edgecolor": GREEN, "alpha": 0.55},
                medianprops={"color": "#202734", "linewidth": 1.1},
                whiskerprops={"color": GRAY, "linewidth": 0.7},
                capprops={"color": GRAY, "linewidth": 0.7},
                flierprops={
                    "marker": "o", "markersize": 1.8, "markerfacecolor": GRAY,
                    "markeredgecolor": "none", "alpha": 0.45,
                },
            )
            box.set_title("EFGH"[i], loc="left", fontweight="bold", fontsize=8)
            box.set(xlabel=unit, ylim=(0.48, 1.52), yticks=[])
            box.spines["left"].set_visible(False)
            box.xaxis.set_major_locator(MaxNLocator(4))
            summaries[name] = {
                "unit": unit,
                "min": float(values.min()),
                "q1": float(stats["q1"]),
                "median": float(stats["med"]),
                "q3": float(stats["q3"]),
                "max": float(values.max()),
                "outliers": len(stats["fliers"]),
            }
        hist_axes[0].set_ylabel("Số khách")
    return fig, summaries
