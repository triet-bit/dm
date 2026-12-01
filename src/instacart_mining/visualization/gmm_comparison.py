"""Publication-width figures comparing hard partitions and Gaussian mixtures."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from instacart_mining.visualization.customer_feature_distributions import BLUE, GRAY, STYLE

ORANGE = "#E07A5F"
GREEN = "#4D9A85"
COVARIANCE_STYLES = {
    "full": ("o", "-"), "tied": ("s", "--"), "diag": ("^", ":"),
    "spherical": ("D", "-."),
}
FIGURE_STYLE = {**STYLE, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.titlesize": 7}


def _curves(rows: list[dict[str, Any]], fields: list[tuple[str, str]], baseline: bool) -> Figure:
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(
            2, 2, figsize=(89 / 25.4, 110 / 25.4), layout="constrained",
        )
        table = pd.DataFrame(rows)
        for ax, (field, label), panel in zip(axes.flat, fields, "ABCD", strict=True):
            for covariance, (marker, linestyle) in COVARIANCE_STYLES.items():
                part = table.loc[table["covariance_type"].eq(covariance)].sort_values("k")
                ax.plot(
                    part["k"], part[field], color=ORANGE, marker=marker,
                    linestyle=linestyle, linewidth=0.85, markersize=2.6,
                )
                failed = part.loc[~part["converged"].eq(True)]  # noqa: E712
                ax.scatter(failed["k"], failed[field], c=GRAY, marker="x", s=18)
            if baseline:
                km = table.loc[table["algorithm"].eq("K-means")].sort_values("k")
                ax.plot(km["k"], km[field], color=BLUE, marker="o", markersize=2.8, lw=1.1)
            ax.set_title(panel, loc="left", fontweight="bold")
            ax.set(xlabel="k", ylabel=label, xticks=[2, 4, 6, 8])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            if field == "fit_seconds":
                ax.set_yscale("log")
            if field in ("train_bic", "train_aic", "calinski_harabasz"):
                ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
        handles = [
            Line2D([], [], color=ORANGE, marker=m, linestyle=s, label=c, markersize=3, lw=0.8)
            for c, (m, s) in COVARIANCE_STYLES.items()
        ]
        if baseline:
            handles.insert(0, Line2D([], [], color=BLUE, marker="o", label="K-means", lw=1))
        fig.legend(handles=handles, loc="outside upper center", ncols=3, fontsize=6, frameon=False)
    return fig


def plot_partition_search(rows: list[dict[str, Any]]) -> Figure:
    """Compare sample partition geometry and recorded fit time across the grid."""
    return _curves(rows, [
        ("silhouette", "Silhouette ↑"), ("davies_bouldin", "Davies–Bouldin ↓"),
        ("calinski_harabasz", "Calinski–Harabasz ↑"), ("fit_seconds", "Fit time (s, log)"),
    ], baseline=True)


def plot_density_search(rows: list[dict[str, Any]]) -> Figure:
    """Show GMM information criteria, held-out likelihood and assignment entropy."""
    return _curves(rows, [
        ("train_bic", "Train BIC ↓"), ("train_aic", "Train AIC ↓"),
        ("validation_log_likelihood", "Validation log density ↑"),
        ("entropy_median", "Median entropy / log(k)"),
    ], baseline=False)


def plot_selected_diagnostics(sample: pd.DataFrame, summary: dict[str, Any]) -> Figure:
    """Show Silhouette bands and the common train-fitted PCA for selected partitions."""
    rows = {row["id"]: row for row in summary["results"]}
    aliases = ("kmeans", "gmm_silhouette")
    selected = [rows[summary["selected"][alias]] for alias in aliases]
    # Selected models may have more than four clusters: use marker and shade combinations.
    colors = (BLUE, ORANGE, GREEN, GRAY)
    markers = ("o", "^", "s", "D", "v", "P", "X", "*")
    scores = sample[[f"{alias}_silhouette" for alias in aliases]].to_numpy()
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(
            2, 2, figsize=(89 / 25.4, 100 / 25.4), layout="constrained",
            sharex="row",
        )
        pca_limits = {
            "xlim": (sample["pc1"].min() - 0.2, sample["pc1"].max() + 0.2),
            "ylim": (sample["pc2"].min() - 0.2, sample["pc2"].max() + 0.2),
        }
        for col, (alias, row) in enumerate(zip(aliases, selected, strict=True)):
            label = f"K-means k={row['k']}" if col == 0 else (
                f"GMM {row['covariance_type']} k={row['k']}"
            )
            ax = axes[0, col]
            ax.set_title(f"{'AB'[col]}  {label}", loc="left", fontweight="bold", fontsize=6.5)
            offset = 0
            ticks = []
            for cluster in range(row["k"]):
                points = sample.loc[sample[f"{alias}_cluster"].eq(cluster)]
                values = np.sort(points[f"{alias}_silhouette"].to_numpy())
                ax.fill_betweenx(
                    np.arange(len(values)) + offset, 0, values,
                    color=colors[cluster % len(colors)], linewidth=0,
                )
                ticks.append(offset + len(values) / 2)
                offset += len(values) + len(sample) * 0.025
                axes[1, col].scatter(
                    points["pc1"], points["pc2"], c=colors[cluster % len(colors)],
                    marker=markers[cluster], s=2.5, alpha=0.35, linewidths=0,
                )
            ax.axvline(0, color=GRAY, lw=0.5)
            ax.axvline(row["silhouette"], color="#202734", linestyle="--", lw=0.8)
            ax.set(yticks=ticks, yticklabels=range(row["k"]), xlabel="Silhouette")
            ax.set_xlim(min(-0.2, scores.min()) - 0.02, max(0.6, scores.max()) + 0.02)
            ax.xaxis.set_major_locator(MaxNLocator(4))
            axes[1, col].set_title("CD"[col], loc="left", fontweight="bold")
            axes[1, col].set_xlabel(f"PC1 ({summary['pca_explained_variance_ratio'][0]:.1%})")
            axes[1, col].set(**pca_limits)
            axes[1, col].xaxis.set_major_locator(MaxNLocator(4))
            axes[1, col].yaxis.set_major_locator(MaxNLocator(4))
        axes[0, 0].set_ylabel("Cluster (local ID)")
        axes[1, 0].set_ylabel(f"PC2 ({summary['pca_explained_variance_ratio'][1]:.1%})")
        handles = [
            Line2D([], [], color=colors[c % 4], marker=markers[c], lw=0, markersize=3,
                   label=str(c)) for c in range(max(row["k"] for row in selected))
        ]
        fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=6, frameon=False)
    return fig


def plot_posteriors(assignments: pd.DataFrame, summary: dict[str, Any]) -> Figure:
    """Display empirical CDFs for validation posterior maxima and normalized entropy."""
    rows = {row["id"]: row for row in summary["results"]}
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(89 / 25.4, 55 / 25.4), layout="constrained")
        for alias, color, style in (
            ("gmm_silhouette", ORANGE, "-"), ("gmm_bic", GRAY, "--"),
        ):
            row = rows[summary["selected"][alias]]
            label = f"{row['covariance_type']}, k={row['k']}"
            for ax, field in zip(axes, ("max_probability", "entropy"), strict=True):
                values = np.sort(assignments[f"{alias}_{field}"].to_numpy())
                ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post",
                        color=color, linestyle=style, linewidth=1, label=label)
                ax.set(xlim=(0, 1), ylim=(0, 1))
                ax.xaxis.set_major_locator(MaxNLocator(3))
        axes[0].set(xlabel="Max posterior", ylabel="Cumulative fraction")
        axes[1].set_xlabel("Entropy / log(k)")
        for ax, panel in zip(axes, "AB", strict=True):
            ax.set_title(panel, loc="left", fontweight="bold")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False, fontsize=6)
    return fig
