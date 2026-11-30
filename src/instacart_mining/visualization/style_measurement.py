"""Publication-size figures for descriptive feature and recent-window diagnostics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, PercentFormatter

from instacart_mining.visualization.customer_feature_distributions import BLUE, GRAY, GREEN, STYLE

ORANGE = "#E07A5F"
WINDOW_COLORS = {3: BLUE, 5: ORANGE, 10: GREEN}
UNITS = {
    "gap_iqr": "Recorded days",
    "basket_iqr": "Products / order",
    "basket_size_trend": "Products / order step",
}


def _ecdf(ax, values: pd.Series, color: str, label: str | None = None) -> None:
    x, counts = np.unique(values.dropna().to_numpy(), return_counts=True)
    ax.step(
        x, np.cumsum(counts) / counts.sum(), where="post", color=color, linewidth=0.85, label=label
    )


def _label(ax, letter: str, name: str) -> None:
    ax.set_title(f"{letter}  {name}", loc="left", fontweight="bold", fontsize=7)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))


def plot_recent_measurement(data: pd.DataFrame, summary: pd.DataFrame) -> Figure:
    """Plot coverage on all train and three ECDFs on the same long-history cohort."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(183 / 25.4, 69 / 25.4), layout="constrained")
        coverage = summary.loc[summary["cohort"].eq("all_train")].sort_values("window")
        axes[0].plot(coverage["window"], coverage["full_window_share"], color=GRAY, linewidth=0.8)
        for window, color in WINDOW_COLORS.items():
            value = coverage.loc[coverage["window"].eq(window), "full_window_share"].iloc[0]
            axes[0].scatter(window, value, s=18, color=color)
            axes[0].annotate(
                f"{value:.1%}",
                (window, value),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=6,
            )
        axes[0].set(
            xticks=list(WINDOW_COLORS),
            xlabel="Window (orders)",
            ylabel="Customers with ≥ W eligible orders",
            ylim=(0, 1.12),
        )
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        long = data.loc[data["eligible_orders"].ge(10)]
        columns = ("span_days_recorded", "absolute_global_difference", "delete_one_sensitivity")
        titles = ("Recorded span", "Recent versus global", "Delete-one change")
        labels = (
            "Recorded days (internal gaps)",
            "Absolute rate difference",
            "Mean absolute rate change",
        )
        for i, (name, title, xlabel) in enumerate(zip(columns, titles, labels, strict=True), 1):
            for window, color in WINDOW_COLORS.items():
                _ecdf(axes[i], long.xs(window, level="window")[name], color, f"W = {window}")
            _label(axes[i], "ABCD"[i], title)
            axes[i].set(xlabel=xlabel, ylabel="ECDF", ylim=(0, 1.02))
            if i > 1:
                axes[i].xaxis.set_major_formatter(PercentFormatter(1))
        _label(axes[0], "A", "Full-window coverage")
        axes[0].set_xticks(list(WINDOW_COLORS))
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    return fig


def plot_dispersion_distributions(train: pd.DataFrame) -> Figure:
    """Show raw and exploratory transformed histograms, plus full raw ECDFs."""
    names = ("gap_iqr", "basket_iqr", "basket_size_trend")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 3, figsize=(183 / 25.4, 137 / 25.4), layout="constrained")
        for col, name in enumerate(names):
            values = train[name]
            signed = name == "basket_size_trend"
            changed = np.sign(values) * np.log1p(np.abs(values)) if signed else np.log1p(values)
            transform = "signed log1p" if signed else "log1p"
            for row, x, color, xlabel in (
                (0, values, BLUE, UNITS[name]),
                (1, changed, ORANGE, transform + " (raw value)"),
            ):
                ax = axes[row, col]
                ax.hist(x, bins=50, color=color, edgecolor="white", linewidth=0.15)
                _label(ax, "ABCDEFGHI"[row * 3 + col], name)
                ax.set(xlabel=xlabel, ylabel="Customers")
                if signed:
                    ax.axvline(0, color=GRAY, linewidth=0.55, linestyle=":")
            _ecdf(axes[2, col], values, BLUE)
            _label(axes[2, col], "GHI"[col], name)
            axes[2, col].set(xlabel=UNITS[name], ylabel="ECDF", ylim=(0, 1.02))
    return fig


def plot_bounded_distributions(train: pd.DataFrame) -> Figure:
    """Plot histograms and ECDFs of four bounded scalar candidates."""
    names = (
        "basket_jaccard_mean",
        "daytime_order_share",
        "hour_concentration",
        "weekday_concentration",
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(183 / 25.4, 94 / 25.4), layout="constrained")
        for col, name in enumerate(names):
            values = train[name]
            axes[0, col].hist(
                values, bins=np.linspace(0, 1, 31), color=BLUE, edgecolor="white", linewidth=0.15
            )
            _ecdf(axes[1, col], values, BLUE)
            for row in (0, 1):
                _label(axes[row, col], "ABCDEFGH"[row * 4 + col], name.replace("_", "_\n", 1))
                axes[row, col].set(xlim=(0, 1), xlabel="Ratio")
            axes[0, col].set_ylabel("Customers")
            axes[1, col].set(ylabel="ECDF", ylim=(0, 1.02))
    return fig


def plot_style_dependence(train: pd.DataFrame) -> Figure:
    """Show all train observations in vector hexbins, without random subsampling."""
    pairs = (
        ("mean_gap", "gap_iqr"),
        ("mean_basket", "basket_iqr"),
        ("mean_basket", "basket_size_trend"),
        ("reorder_rate", "basket_jaccard_mean"),
        ("n_orders", "gap_iqr"),
        ("n_orders", "basket_iqr"),
        ("n_orders", "hour_concentration"),
        ("n_orders", "weekday_concentration"),
    )
    cmap = LinearSegmentedColormap.from_list("white_blue", ["#EAF1F8", BLUE])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 4, figsize=(183 / 25.4, 109 / 25.4), layout="constrained")
        plots = []
        for i, (ax, (x, y)) in enumerate(zip(axes.flat, pairs, strict=True)):
            plots.append(
                ax.hexbin(
                    train[x],
                    train[y],
                    gridsize=30,
                    mincnt=1,
                    cmap=cmap,
                    norm=LogNorm(),
                    linewidths=0,
                )
            )
            rho = train[x].corr(train[y], method="spearman")
            _label(ax, "ABCDEFGH"[i], f"ρ = {rho:.3f}")
            ax.set(xlabel=x, ylabel=y)
        maximum = max(plot.get_array().max() for plot in plots)
        for plot in plots:
            plot.set_norm(LogNorm(vmin=1, vmax=maximum))
        colorbar = fig.colorbar(
            plots[0], ax=axes, label="Customers / hexagon", shrink=0.8, pad=0.015
        )
        if colorbar.solids is not None:
            colorbar.solids.set_rasterized(False)
            colorbar.solids.set_edgecolor("face")
    return fig
