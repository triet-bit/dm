"""Run measurement-only recent-window and shopping-style diagnostics on train."""

import json
import time
import tomllib
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from export_customer_style_features import digest, run_export
from instacart_mining.evaluation.style_measurement import (
    NEW_FEATURES,
    describe_style_features,
    summarize_recent_windows,
)
from instacart_mining.features.customer import CLUSTERING_CANDIDATES
from instacart_mining.features.recent_windows import build_recent_windows
from instacart_mining.visualization.style_measurement import (
    plot_bounded_distributions,
    plot_dispersion_distributions,
    plot_recent_measurement,
    plot_style_dependence,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Validate caches, export descriptive measurements and four figure pairs."""
    started = time.perf_counter()
    config = tomllib.loads((ROOT / "config/project.toml").read_text())
    cache = run_export(ROOT, config)
    artifacts = ROOT / config["paths"]["artifacts_dir"]
    figures = ROOT / "docs/figures"
    figures.mkdir(exist_ok=True, parents=True)
    features = pd.read_csv(
        artifacts / "customer_style_features.csv", index_col="user_id", float_precision="round_trip"
    )
    orders = pd.read_csv(artifacts / "customer_prior_order_features.csv", index_col="order_id")
    windows = build_recent_windows(orders, (3, 5, 10))
    windows = windows.join(features["split"], on="user_id", validate="many_to_one")
    measured, summary, comparisons = summarize_recent_windows(windows, features)
    train = features.loc[features["split"].eq("train")]
    names = [f for f in CLUSTERING_CANDIDATES if f != "recent_reorder_rate"]
    stats, transformed = describe_style_features(train[names])
    correlation = train[[*names, "n_orders", "n_items"]].corr(method="spearman")
    output_paths = []
    tables = {
        "customer_recent_windows.csv": windows,
        "recent_window_measurement_summary.csv": summary,
        "recent_window_pairwise_comparisons.csv": comparisons,
        "customer_style_distribution_stats.csv": stats,
        "customer_style_transform_diagnostics.csv": transformed,
        "customer_style_spearman.csv": correlation,
        "customer_style_diagnostic_train_ids.csv": train.index.to_series().to_frame("user_id"),
    }
    for filename, table in tables.items():
        path = artifacts / filename
        indexed = filename in ("customer_recent_windows.csv", "customer_style_spearman.csv")
        table.to_csv(path, index=indexed)
        output_paths.append(path)
    builders = {
        "recent_window_measurement": lambda: plot_recent_measurement(measured, summary),
        "style_dispersion_distributions": lambda: plot_dispersion_distributions(train),
        "style_bounded_distributions": lambda: plot_bounded_distributions(train),
        "style_feature_dependence": lambda: plot_style_dependence(train),
    }
    for name, build in builders.items():
        fig = build()
        for extension in ("pdf", "png"):
            path = figures / f"fig_{name}.{extension}"
            fig.savefig(
                path,
                dpi=300,
                metadata={"Creator": "Instacart measurement diagnostics"}
                if extension == "pdf"
                else None,
            )
            output_paths.append(path)
        plt.close(fig)
        print(f"Saved fig_{name}.pdf/.png", flush=True)
    code_paths = [
        Path(__file__),
        ROOT / "src/instacart_mining/evaluation/style_measurement.py",
        ROOT / "src/instacart_mining/visualization/style_measurement.py",
        ROOT / "src/instacart_mining/visualization/customer_feature_distributions.py",
    ]
    metadata = {
        "status": "complete",
        "mode": "measurement_only_no_model_fits",
        "windows": [3, 5, 10],
        "eligible_order_minimum": 2,
        "long_cohort_minimum_eligible_orders": 10,
        "diagnostic_split": "train",
        "train_customers": len(train),
        "long_cohort_customers": int(train["n_orders"].sub(1).ge(10).sum()),
        "split_seed": config["reproducibility"]["random_seed"],
        "random_sampling": None,
        "quantile_interpolation": "linear",
        "equality_atol": 1e-12,
        "feature_list_without_recent": names,
        "new_features_plotted": list(NEW_FEATURES),
        "transformations": "diagnostic only; no scaler or baseline changes",
        "undefined_statistics": "CSV empty cells; no imputation",
        "span_definition": "sum of m-1 internal recorded gaps; gaps capped at 30",
        "delete_one_definition": "mean absolute pooled-rate change after removing each order",
        "customer_cache_manifest": digest(artifacts / "customer_style_features_manifest.json"),
        "customer_cache_counts": {
            k: cache[k] for k in ("customers", "prior_orders", "prior_item_rows")
        },
        "sources": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (
                artifacts / "customer_style_features.csv",
                artifacts / "customer_prior_order_features.csv",
            )
        },
        "code_hash": sha256("".join(digest(p) for p in code_paths).encode()).hexdigest(),
        "outputs": {str(p.relative_to(ROOT)): digest(p) for p in output_paths},
        "versions": {k: version(k) for k in ("numpy", "pandas", "matplotlib", "scikit-learn")},
        "elapsed_seconds": time.perf_counter() - started,
    }
    (artifacts / "customer_style_measurement_manifest.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(
        summary[
            [
                "cohort",
                "window",
                "n_customers",
                "full_window_share",
                "span_days_recorded_median",
                "absolute_global_difference_median",
                "delete_one_sensitivity_median",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
