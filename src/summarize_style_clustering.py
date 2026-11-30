"""Export paired diagnostics, original-unit profiles and figures from recorded style fits."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from instacart_mining.evaluation.style_clustering import select_finalists
from instacart_mining.evaluation.style_results import (
    profile_style_run,
    summarize_ablations,
    summarize_initialization,
)
from instacart_mining.visualization.style_clustering import plot_style_ablations, plot_style_grid
from run_style_clustering import RUN_FILES
from style_experiment_io import checksum, code_checksum, save_json, validated_manifest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Read completed checkpoints without model fitting or feature transformations."""
    output = ROOT / "artifacts/style_clustering"
    summary = json.loads((output / "summary.json").read_text())
    if summary["status"] != "complete" or len(summary["results"]) != 37:
        raise ValueError("Expected37 complete recorded attempts before final summary.")
    rows = summary["results"]
    chosen = select_finalists(rows)
    ids = pd.Index(pd.read_csv(output / "prepared/validation_ids.csv")["user_id"], name="user_id")
    labels, fingerprints = {}, {}
    for row in rows:
        directory = output / "runs" / row["id"]
        manifest = validated_manifest(directory / "checkpoint.json", RUN_FILES)
        if manifest["signature"]["prepared_manifest"] != summary["signature"]["prepared_manifest"]:
            raise ValueError("Run/preprocessing signatures disagree.")
        labels[row["id"]] = np.load(directory / "labels.npy", allow_pickle=False)
        if labels[row["id"]].shape != (len(ids),):
            raise ValueError("Validation labels disagree with saved customer IDs.")
        fingerprints[row["id"]] = checksum(directory / "checkpoint.json")
    paired = summarize_ablations(rows, labels, chosen)
    stability = summarize_initialization(rows, labels, chosen)
    paired.to_csv(output / "ablation_pairs.csv", index=False)
    stability.to_csv(output / "initialization_pairs.csv", index=False)
    metrics = pd.DataFrame(rows)
    selected_rows = metrics.loc[
        metrics.apply(
            lambda r: (
                r["k"] == chosen[r["algorithm"]]["k"]
                and (
                    (r["algorithm"] == "K-means")
                    or r["covariance_type"] == chosen[r["algorithm"]]["covariance_type"]
                )
            ),
            axis=1,
        )
    ]
    selected_rows.drop(
        columns=["features", "warnings", "validation_cluster_counts", "weights"], errors="ignore"
    ).to_csv(
        output / "selected_seed_metrics.csv",
        index=False,
    )
    raw = (
        pd.read_csv(
            ROOT / "artifacts/customer_style_features.csv",
            index_col="user_id",
            float_precision="round_trip",
        )
        .loc[ids]
        .drop(columns="split")
    )
    profile_source = ROOT / "artifacts/customer_style_profiles.csv"
    raw_manifest = json.loads(
        (ROOT / "artifacts/customer_style_features_manifest.json").read_text()
    )
    if checksum(profile_source) != raw_manifest["outputs"][profile_source.name]:
        raise ValueError("Profiling cache checksum changed.")
    profiles = pd.read_csv(profile_source, index_col="user_id", float_precision="round_trip")
    raw = raw.join(profiles.loc[ids].drop(columns="split"), validate="one_to_one")
    pd.concat([profile_style_run(raw, labels[r["id"]], r) for r in rows], ignore_index=True).to_csv(
        output / "cluster_profiles.csv",
        index=False,
    )
    assignments = pd.DataFrame(index=ids)
    for algorithm, chosen_row in chosen.items():
        assignments[algorithm] = labels[chosen_row["id"]]
    assignments.to_csv(output / "selected_validation_labels.csv")
    figures = ROOT / "docs/figures"
    figure_paths = []
    for name, figure in (
        ("style_clustering_grid", plot_style_grid(metrics)),
        ("style_clustering_ablations", plot_style_ablations(paired, selected_rows)),
    ):
        for extension in ("pdf", "png"):
            path = figures / f"fig_{name}.{extension}"
            figure.savefig(path, dpi=300)
            figure_paths.append(path)
        plt.close(figure)
    table_names = (
        "ablation_pairs.csv",
        "initialization_pairs.csv",
        "selected_seed_metrics.csv",
        "cluster_profiles.csv",
        "selected_validation_labels.csv",
    )
    paths = [output / n for n in table_names] + figure_paths
    save_json(
        output / "analysis_manifest.json",
        {
            "status": "complete",
            "experiment_summary": checksum(output / "summary.json"),
            "run_checkpoints": fingerprints,
            "profile_source": checksum(profile_source),
            "code_hash": code_checksum(
                [
                    Path(__file__),
                    ROOT / "src/instacart_mining/evaluation/style_results.py",
                    ROOT / "src/instacart_mining/visualization/style_clustering.py",
                ]
            ),
            "outputs": {str(p.relative_to(ROOT)): checksum(p) for p in paths},
            "figures": {"width_mm": 183, "panels_per_row": 4, "png_dpi": 300},
            "statistics": "raw3 seeds plus median/IQR; paired seed comparisons; no inference tests",
            "test_evaluated": False,
        },
    )
    print("Saved paired metrics, all37 profiles and two four-panel figures", flush=True)
    print({a: r["id"] for a, r in chosen.items()})


if __name__ == "__main__":
    main()
