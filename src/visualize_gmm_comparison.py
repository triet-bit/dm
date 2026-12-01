"""Render GMM comparison figures using saved metrics and validation diagnostics."""

import json
from hashlib import file_digest
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from instacart_mining.visualization.gmm_comparison import (
    plot_density_search,
    plot_partition_search,
    plot_posteriors,
    plot_selected_diagnostics,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Export four publication-width figures as vector PDF and 300 dpi PNG."""
    artifacts = ROOT / "artifacts"
    summary_path = artifacts / "gmm_comparison.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sample = pd.read_csv(artifacts / "gmm_comparison_plot_data.csv", index_col="user_id")
    assignments = pd.read_csv(artifacts / "gmm_validation_assignments.csv", index_col="user_id")
    figures = {
        "fig_gmm_partition_search": plot_partition_search(summary["results"]),
        "fig_gmm_density_search": plot_density_search(summary["results"]),
        "fig_gmm_selected_diagnostics": plot_selected_diagnostics(sample, summary),
        "fig_gmm_posteriors": plot_posteriors(assignments, summary),
    }
    figure_dir = ROOT / "docs/figures"
    metadata = {
        "generator": "src/visualize_gmm_comparison.py",
        "sources": [str(summary_path.relative_to(ROOT)),
                    "artifacts/gmm_comparison_plot_data.csv",
                    "artifacts/gmm_validation_assignments.csv"],
        "source_feature_sha256": summary["input_sha256"], "width_mm": 89,
        "panels_per_row": 2, "placement": "single column", "png_dpi": 300,
        "figures": {},
    }
    for name, fig in figures.items():
        outputs = []
        for extension in ("pdf", "png"):
            path = figure_dir / f"{name}.{extension}"
            with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
                fig.savefig(path, dpi=300, facecolor="white")
            outputs.append(str(path.relative_to(ROOT)))
        with (figure_dir / f"{name}.pdf").open("rb") as handle:
            digest = file_digest(handle, "sha256").hexdigest()
        metadata["figures"][name] = {
            "outputs": outputs, "height_mm": float(fig.get_figheight() * 25.4),
            "pdf_sha256": digest,
        }
        plt.close(fig)
        print(f"Exported {name}")
    (ROOT / "docs/gmm_figures_summary.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
