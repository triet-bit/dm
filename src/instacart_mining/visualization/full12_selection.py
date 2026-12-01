"""Publication-sized figures for measured Tier1 selection trade-offs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from instacart_mining.visualization.customer_feature_distributions import BLUE, GRAY, GREEN, STYLE
from instacart_mining.weighting.feature_spaces import FEATURE_GROUPS, FEATURES

ORANGE = "#E07A5F"
SHORT = {
    "mean_gap": "Mean gap",
    "gap_iqr": "Gap IQR",
    "mean_basket": "Mean basket",
    "basket_iqr": "Basket IQR",
    "basket_size_trend": "Basket trend",
    "distinct_products": "Distinct products",
    "reorder_rate": "Reorder",
    "recent_reorder_rate": "Recent reorder",
    "basket_jaccard_mean": "Jaccard",
    "daytime_order_share": "Daytime share",
    "hour_concentration": "Hour concentration",
    "weekday_concentration": "Day concentration",
}


def heading(ax, letter: str, text: str) -> None:
    """Label a panel without repeating the figure caption."""
    ax.set_title(f"{letter}  {text}", loc="left", fontweight="bold", fontsize=7)


def plot_group_diagnostics(correlation: pd.DataFrame, variance: pd.DataFrame) -> Figure:
    """Show the five semantic groups and PC1 variance on inner-fit only."""
    cmap = LinearSegmentedColormap.from_list("signed_association", [ORANGE, "white", BLUE])
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(183 / 25.4, 115 / 25.4), layout="constrained")
        for ax, (group, names), letter in zip(axes.flat, FEATURE_GROUPS.items(), "ABCDE"):
            values = correlation.loc[list(names), list(names)].to_numpy()
            boundaries = np.arange(len(names) + 1) - 0.5
            ax.pcolormesh(
                boundaries, boundaries, values, vmin=-1, vmax=1, cmap=cmap, rasterized=False
            )
            ax.set_ylim(len(names) - 0.5, -0.5)
            ax.set_aspect("equal")
            for i in range(len(names)):
                for j in range(len(names)):
                    ax.text(
                        j,
                        i,
                        f"{values[i, j]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if abs(values[i, j]) > 0.65 else "black",
                    )
            ax.set(
                xticks=range(len(names)),
                yticks=range(len(names)),
                xticklabels=[SHORT[name].replace(" ", "\n", 1) for name in names],
                yticklabels=[SHORT[name].replace(" ", "\n", 1) for name in names],
            )
            ax.tick_params(labelsize=5.5, length=0)
            heading(ax, letter, f"{group} — Spearman")
            for spine in ax.spines.values():
                spine.set_visible(False)
        ax = axes.flat[-1]
        pc1 = variance.loc[variance.component.eq(1)]
        ax.scatter(pc1.explained_variance_ratio * 100, np.arange(5), color=GREEN, s=16)
        ax.set(yticks=np.arange(5), yticklabels=pc1.group, xlabel="PC1 variance (%)", xlim=(0, 105))
        ax.invert_yaxis()
        heading(ax, "F", "PCA after E3 + scaling")
        ax.text(0, -0.22, "G3 has one feature", transform=ax.transAxes, fontsize=5.5)
    return fig


def plot_global_ablation(paired: pd.DataFrame) -> Figure:
    """Display each same-space contrast without pooling unrelated common-pair spaces."""
    available = set(paired.loc[paired.algorithm.eq("KMeans"), "label"])
    order = [f"LOFO_drop_{feature}" for feature in FEATURES]
    order += [f"LOGO_drop_{group}" for group in FEATURE_GROUPS]
    order += ["Extra_drop_two_concentration", "Extra_drop_distinct_and_concentrations"]
    labels = [label for label in order if label in available]

    def display(label: str) -> str:
        if label.startswith("LOFO_drop_"):
            return "Drop " + SHORT[label.removeprefix("LOFO_drop_")]
        if label.startswith("LOGO_drop_"):
            return "Drop " + label.removeprefix("LOGO_drop_")
        return (
            "Drop concentration"
            if label == "Extra_drop_two_concentration"
            else "Drop diversity + conc."
        )

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(183 / 25.4, 130 / 25.4), sharey=True, layout="constrained"
        )
        for ax, metric, title, letter in zip(
            axes,
            ("delta_s_common", "delta_eta_history"),
            ("Common-space Silhouette", "History association"),
            "AB",
            strict=True,
        ):
            for position, label in enumerate(labels):
                values = paired.loc[paired.label.eq(label) & paired.algorithm.eq("KMeans"), metric]
                q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
                ax.scatter(
                    values,
                    position + np.linspace(-0.15, 0.15, len(values)),
                    color=BLUE,
                    s=7,
                    alpha=0.55,
                )
                ax.plot([q1, q3], [position, position], color=BLUE, linewidth=1.2)
                ax.scatter([median], [position], color=BLUE, marker="D", s=10)
                gmm = paired.loc[paired.label.eq(label) & paired.algorithm.eq("GMM"), metric]
                if len(gmm):
                    ax.scatter(
                        gmm, np.full(len(gmm), position + 0.25), color=ORANGE, marker="s", s=10
                    )
            ax.axvline(0, color=GRAY, linestyle="--", linewidth=0.6)
            ax.set(
                xlabel="Δ ablation − Full12",
                yticks=range(len(labels)),
                yticklabels=[display(label) for label in labels],
            )
            ax.tick_params(labelsize=6)
            heading(ax, letter, title)
        axes[0].invert_yaxis()
        axes[0].plot([], [], color=BLUE, marker="o", markersize=3, label="K-means k=2…8")
        axes[0].plot(
            [], [], color=ORANGE, marker="s", markersize=3, linestyle="none", label="GMM full k=2"
        )
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_tradeoffs(metrics: pd.DataFrame, anchor: int) -> Figure:
    """Show fixed-k reference quality and history association for every global K-means input."""
    table = metrics.loc[
        metrics.algorithm.eq("KMeans") & metrics.k.eq(anchor) & ~metrics.stage.eq("A3")
    ]
    families = (
        (table.stage.eq("B0"), BLUE, "o", "Full12 W0"),
        (table.stage.str.startswith("C_"), GREEN, "^", "Full12 W1–W4"),
        (table.stage.eq("B3_Representative5"), ORANGE, "o", "Representative5"),
        (table.stage.str.startswith("B2"), GRAY, "s", "Global ablations"),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 82 / 25.4), layout="constrained")
        for ax, reference, letter in zip(axes, ("R0", "R1"), "AB", strict=True):
            for mask, color, marker, label in families:
                part = table.loc[mask]
                ax.scatter(
                    part.history_eta_squared_log1p_n_orders,
                    part[f"scoring_{reference}.silhouette_mean"],
                    color=color,
                    marker=marker,
                    s=13 if label == "Full12 W0" else 9,
                    alpha=0.9 if label.startswith("Full12") else 0.65,
                    label=label,
                )
            ax.set(xlabel="η² of log1p(prior orders)", ylabel=f"Silhouette on {reference}")
            heading(ax, letter, f"Fixed k={anchor}; {reference}")
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False, fontsize=6)
    return fig


def plot_prefix_differences(prefix: pd.DataFrame) -> Figure:
    """Plot all paired raw-unit difference distributions, preserving their distinct units."""
    frames = {n: prefix.loc[prefix.prefix_orders.eq(n)].set_index("user_id") for n in (5, 10, 20)}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 3, figsize=(183 / 25.4, 180 / 25.4), layout="constrained")
        for index, (ax, feature) in enumerate(zip(axes.flat, FEATURES, strict=True)):
            for n, color in ((5, BLUE), (10, ORANGE)):
                delta = (frames[n][feature] - frames[20][feature]).sort_values().to_numpy()
                ax.step(
                    delta,
                    np.arange(1, len(delta) + 1) / len(delta),
                    where="post",
                    color=color,
                    linewidth=0.8,
                    label=f"Prefix {n} − 20",
                )
            ax.axvline(0, color=GRAY, linewidth=0.5, linestyle="--")
            unit = (
                "days"
                if feature in ("mean_gap", "gap_iqr")
                else (
                    "products/order step"
                    if feature == "basket_size_trend"
                    else (
                        "products"
                        if feature == "distinct_products"
                        else (
                            "products/order"
                            if feature in ("mean_basket", "basket_iqr")
                            else "fraction"
                        )
                    )
                )
            )
            ax.set(xlabel=f"Δ ({unit})", ylim=(0, 1), yticks=[0, 0.5, 1])
            if index % 3 == 0:
                ax.set_ylabel("ECDF")
            heading(ax, "ABCDEFGHIJKL"[index], SHORT[feature])
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False)
    return fig
