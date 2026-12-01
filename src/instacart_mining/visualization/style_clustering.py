"""Four-panel publication figures for the fixed grid and paired feature removals."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from instacart_mining.visualization.customer_feature_distributions import BLUE, GRAY, GREEN, STYLE

ORANGE = "#E07A5F"
FAMILIES = (
    ("K-means", None, BLUE, "o", "K-means"),
    ("GMM", "tied", ORANGE, "s", "GMM tied"),
    ("GMM", "full", GREEN, "^", "GMM full"),
)


def _heading(ax, letter: str, text: str) -> None:
    ax.set_title(f"{letter}  {text}", loc="left", fontsize=7, fontweight="bold")
    ax.yaxis.set_major_locator(MaxNLocator(4))


def plot_style_grid(metrics: pd.DataFrame) -> Figure:
    """Show seed42 quality, density fit and observed fit costs on identical features."""
    grid = metrics.loc[metrics.variant.eq("full") & metrics.seed.eq(42)]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 73 / 25.4), layout="constrained")
        for algorithm, covariance, color, marker, label in FAMILIES:
            part = grid.loc[grid.algorithm.eq(algorithm)]
            if covariance:
                part = part.loc[part.covariance_type.eq(covariance)]
            part = part.sort_values("k")
            for ax, metric in zip(
                axes, ("silhouette", "davies_bouldin", "train_bic", "fit_seconds"), strict=True
            ):
                if metric == "train_bic" and algorithm == "K-means":
                    continue
                ax.plot(
                    part.k,
                    part[metric],
                    color=color,
                    marker=marker,
                    markersize=3,
                    linewidth=0.8,
                    label=label,
                )
                failed = part.loc[~part.converged]
                if len(failed):
                    ax.scatter(failed.k, failed[metric], color=color, marker="x", s=30)
        for ax, letter, title, ylabel in zip(
            axes,
            "ABCD",
            ("Silhouette", "Davies–Bouldin", "GMM BIC", "Fit time"),
            ("Full12 reference", "Full12 reference", "Train BIC", "Seconds"),
            strict=True,
        ):
            _heading(ax, letter, title)
            ax.set(xlabel="Clusters (k)", ylabel=ylabel, xticks=[2, 4, 6, 8])
        axes[2].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=3)
    return fig


def _seed_summary(ax, x: float, values: np.ndarray, color: str, marker: str) -> None:
    valid = values[np.isfinite(values)]
    if not len(valid):
        return
    ax.scatter(
        x + np.linspace(-0.035, 0.035, len(valid)),
        valid,
        s=12,
        color=color,
        marker=marker,
        alpha=0.65,
    )
    q1, median, q3 = np.quantile(valid, [0.25, 0.5, 0.75])
    ax.errorbar(
        x,
        median,
        yerr=[[median - q1], [q3 - median]],
        color=color,
        marker=marker,
        markersize=4,
        capsize=2,
        linewidth=1.0,
    )


def plot_style_ablations(paired: pd.DataFrame, selected_runs: pd.DataFrame) -> Figure:
    """Show all three seeds and median/IQR; pair differences use common reference spaces."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 78 / 25.4), layout="constrained")
        gmm_cov = paired.loc[paired.algorithm.eq("GMM"), "covariance_type"].iloc[0]
        families = [FAMILIES[0], next(f for f in FAMILIES if f[1] == gmm_cov)]
        for j, (algorithm, _, color, marker, label) in enumerate(families):
            offset = -0.13 if j == 0 else 0.13
            for panel, variant in enumerate(("no_distinct", "no_concentration")):
                part = paired.loc[paired.algorithm.eq(algorithm) & paired.variant.eq(variant)]
                _seed_summary(axes[panel], j, part.delta_silhouette.to_numpy(), color, marker)
                _seed_summary(axes[3], panel + offset, part.ari_to_full.to_numpy(), color, marker)
            for i, variant in enumerate(("full", "no_distinct", "no_concentration")):
                part = selected_runs.loc[
                    selected_runs.algorithm.eq(algorithm) & selected_runs.variant.eq(variant)
                ]
                _seed_summary(
                    axes[2], i + offset, part.history_eta_squared.to_numpy(), color, marker
                )
            axes[3].plot([], [], color=color, marker=marker, label=label)
        for i in (0, 1):
            axes[i].axhline(0, color=GRAY, linewidth=0.6, linestyle="--")
            axes[i].set(xticks=[0, 1], xticklabels=["K-means", "GMM"], ylabel="Δ Silhouette")
        _heading(axes[0], "A", "Remove diversity")
        _heading(axes[1], "B", "Remove concentration")
        _heading(axes[2], "C", "History association")
        _heading(axes[3], "D", "Partition change")
        axes[2].set(
            xticks=[0, 1, 2],
            xticklabels=["A0", "A1", "A2"],
            ylabel="η² of log1p(n_orders)",
            ylim=(0, 1),
        )
        axes[3].set(
            xticks=[0, 1], xticklabels=["A1", "A2"], ylabel="ARI versus A0", ylim=(-0.05, 1.05)
        )
        handles, labels = axes[3].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", frameon=False, ncol=2)
    return fig
