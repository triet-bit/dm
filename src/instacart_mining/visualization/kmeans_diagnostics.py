"""Draw publication-width K-means Silhouette and PCA comparisons."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator

from instacart_mining.evaluation.kmeans_diagnostics import K_VALUES
from instacart_mining.visualization.customer_feature_distributions import BLUE, GRAY, GREEN, STYLE

WIDTH_MM = 89
SILHOUETTE_HEIGHT_MM = 57
PCA_HEIGHT_MM = 66
CLUSTER_COLORS = (BLUE, "#E07A5F", GREEN)
CLUSTER_MARKERS = ("o", "^", "s")


def plot_silhouettes(sample: pd.DataFrame) -> Figure:
    """Draw sorted Silhouette distributions with one band per cluster."""
    score_cols = [f"k{k}_silhouette" for k in K_VALUES]
    xmin = min(-0.2, float(sample[score_cols].min().min())) - 0.02
    xmax = max(0.6, float(sample[score_cols].max().max())) + 0.02
    gap = len(sample) * 0.022
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(WIDTH_MM / 25.4, SILHOUETTE_HEIGHT_MM / 25.4),
            sharex=True, layout="constrained",
        )
        for ax, k, panel in zip(axes, K_VALUES, "AB", strict=True):
            scores = sample[f"k{k}_silhouette"]
            labels = sample[f"k{k}_cluster"]
            offset = gap
            ticks = []
            for cluster in range(k):
                values = np.sort(scores[labels.eq(cluster)].to_numpy())
                ranks = np.arange(len(values)) + offset
                ax.fill_betweenx(ranks, 0, values, facecolor=CLUSTER_COLORS[cluster], linewidth=0)
                ticks.append(offset + len(values) / 2)
                offset += len(values) + gap
            ax.axvline(0, color=GRAY, linewidth=0.55)
            ax.axvline(scores.mean(), color="#202734", linestyle="--", linewidth=0.85)
            ax.set_title(f"{panel}   k = {k}", loc="left", fontweight="bold", fontsize=8)
            ax.set(yticks=ticks, yticklabels=list(range(k)), ylim=(0, len(sample) + 4 * gap))
            ax.tick_params(axis="y", length=0)
            ax.xaxis.set_major_locator(MultipleLocator(0.2))
        axes[0].set(ylabel="Cụm", xlim=(xmin, xmax))
        fig.supxlabel("Silhouette", fontsize=7)
    return fig


def plot_cluster_pca(sample: pd.DataFrame, variance_ratio: np.ndarray) -> Figure:
    """Show the same two PCA axes for both sets of K-means labels."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(WIDTH_MM / 25.4, PCA_HEIGHT_MM / 25.4),
            sharex=True, sharey=True, layout="constrained",
        )
        for ax, k, panel in zip(axes, K_VALUES, "AB", strict=True):
            for cluster, points in sample.groupby(f"k{k}_cluster"):
                ax.scatter(
                    points["pc1"], points["pc2"], s=3.0, alpha=0.38,
                    c=CLUSTER_COLORS[cluster], marker=CLUSTER_MARKERS[cluster], linewidths=0,
                )
            ax.set_title(f"{panel}   k = {k}", loc="left", fontweight="bold", fontsize=8)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
        axes[0].set_ylabel(f"PC2 ({variance_ratio[1]:.1%})")
        fig.supxlabel(f"PC1 ({variance_ratio[0]:.1%})", fontsize=7)
        cluster_styles = zip(CLUSTER_COLORS, CLUSTER_MARKERS, strict=True)
        legend = [
            Line2D(
                [], [], marker=marker, color=color, linewidth=0, markersize=4,
                label=f"Cụm {cluster}",
            )
            for cluster, (color, marker) in enumerate(cluster_styles)
        ]
        fig.legend(handles=legend, loc="outside upper center", ncols=3, frameon=False, fontsize=6.5)
    return fig
