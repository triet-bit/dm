"""Plot loadings, explained variance and standardized cluster profiles."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from instacart_mining.visualization.customer_feature_distributions import STYLE
from instacart_mining.visualization.kmeans_diagnostics import CLUSTER_COLORS, CLUSTER_MARKERS

SHORT_FEATURES = ["Gap", "Basket", "Diversity", "Reorder"]


def plot_engagement_diagnostics(
    loadings: pd.DataFrame, variance: pd.DataFrame, profiles: pd.DataFrame,
) -> Figure:
    """Render four related diagnostics at 183 mm with median and IQR profiles."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 69 / 25.4), layout="constrained")
        colors = LinearSegmentedColormap.from_list("signed", ["#E07A5F", "white", "#3C78B5"])
        axes[0].imshow(loadings, cmap=colors, vmin=-1, vmax=1, aspect="auto")
        axes[0].set(xticks=range(4), xticklabels=loadings.columns,
                    yticks=range(4), yticklabels=SHORT_FEATURES)
        for i in range(4):
            for j in range(4):
                value = loadings.iloc[i, j]
                axes[0].text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5.5,
                             color="white" if abs(value) > 0.75 else "#202734")
        axes[0].tick_params(length=0)
        axes[1].plot(range(1, 5), 100 * variance["ratio"], "o-", color="#3C78B5", ms=3, lw=1)
        axes[1].set(xticks=range(1, 5), xlabel="Component", ylabel="Explained variance (%)",
                    ylim=(0, 60))
        for ax, k in zip(axes[2:], [2, 3], strict=True):
            rows = profiles.loc[profiles["k"].eq(k)]
            for cluster in range(k):
                group = rows.loc[rows["cluster"].eq(cluster)]
                med = group["median"].to_numpy()
                ax.errorbar(
                    np.arange(4) + (cluster - (k - 1) / 2) * 0.08, med,
                    yerr=np.stack([med - group["q1"], group["q3"] - med]),
                    color=CLUSTER_COLORS[cluster], marker=CLUSTER_MARKERS[cluster],
                    label=str(cluster), ms=3, lw=0.7, capsize=1.5,
                )
            ax.axhline(0, color="#6C757D", lw=0.4, linestyle="--")
            ax.set(xticks=range(4), xticklabels=SHORT_FEATURES, ylim=(-2.3, 2.3))
            ax.tick_params(axis="x", rotation=55)
            ax.set_ylabel("Standardized feature")
        for ax, title in zip(axes, ["A  Loadings", "B  Variance", "C  k = 2", "D  k = 3"],
                             strict=True):
            ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
        handles, labels = axes[3].get_legend_handles_labels()
        fig.legend(handles, labels, title="Cluster", loc="outside upper center", ncols=3,
                   frameon=False, fontsize=6, title_fontsize=6)
    return fig
