"""Compact factual evidence summaries from complete and partial artifacts."""

import json

import pandas as pd
from PIL import Image

from instacart_mining.visualization.plan02_summary import generate_summary


def test_missing_artifacts_are_explicit_without_fabricated_figure(tmp_path):
    generate_summary(tmp_path)
    text = (tmp_path / "report_fragment.md").read_text()
    assert "Not available" in text
    assert "Preprocessing sensitivity and permutation null were not performed" in text
    assert not (tmp_path / "figures/fig_plan02_null_gap.pdf").exists()


def test_summary_aggregates_hopkins_and_exports_publication_figure(tmp_path):
    pd.DataFrame(
        [
            dict(
                representation="base",
                hopkins=h,
                dimension=2,
                duplicate_fraction=0.1,
                nearest_tie_fraction=0.2,
                status="ok" if h is not None else "undefined",
            )
            for h in [0.2, 0.4, 0.6, None]
        ]
    ).to_csv(tmp_path / "hopkins.csv", index=False)
    pd.DataFrame(
        [
            dict(
                representation="base",
                kind=kind,
                real_max=0.3,
                null_median=median,
                null_min=0.1,
                null_max=0.4,
                monte_carlo_tail=0.25,
                n_valid=3,
                B=3,
                status="ok",
            )
            for kind, median in [("U", 0.2), ("G", 0.25)]
        ]
    ).to_csv(tmp_path / "null_summary.csv", index=False)
    pd.DataFrame(
        [
            dict(
                representation="base",
                k=k,
                gap=gap,
                s_k=0.1,
                selected_k=1,
                selection_status="one_se",
            )
            for k, gap in [(1, 0.4), (2, 0.45)]
        ]
    ).to_csv(tmp_path / "gap_curve.csv", index=False)
    pd.DataFrame(
        [
            dict(
                representation="base",
                k=2,
                dimension=2,
                silhouette_native=0.3,
                silhouette_R0=0.3,
                davies_bouldin_R0=0.8,
                paired_ari=0.9,
                pc1_history_correlation=0.12,
            )
        ]
    ).to_csv(tmp_path / "pca_metrics.csv", index=False)
    generate_summary(tmp_path)
    text = (tmp_path / "report_fragment.md").read_text()
    assert "0.4 [0.3, 0.5]" in text
    assert "0.2–0.6" in text
    assert "one_se" in text
    assert "exploratory" in text
    assert "0.12" in text
    assert "base | 2" in text
    directory = tmp_path / "figures"
    assert (directory / "fig_plan02_null_gap.pdf").stat().st_size > 1000
    with Image.open(directory / "fig_plan02_null_gap.png") as figure:
        assert abs(figure.width - 183 / 25.4 * 300) <= 2
    metadata = json.loads((directory / "fig_plan02_null_gap.json").read_text())
    assert metadata["width_mm"] == 183
    assert "gap_curve.csv" in metadata["sources"]
    assert metadata["sources"]["gap_curve.csv"]["sha256"]


def test_integrated_main_figure_requires_actual_vat_and_gap(tmp_path):
    import numpy as np

    directory = tmp_path / "vat_ivat"
    directory.mkdir()
    np.savez(
        directory / "base_2100.npz",
        vat=np.array([[0.0, 2.0], [2.0, 0.0]]),
        ivat=np.array([[0.0, 1.0], [1.0, 0.0]]),
        ids=np.array([8, 9]),
    )
    pd.DataFrame([dict(representation="base", k=1, gap=0.4, s_k=0.1)]).to_csv(
        tmp_path / "gap_curve.csv", index=False
    )
    generate_summary(tmp_path)
    figures = tmp_path / "figures"
    assert (figures / "fig_plan02_main.pdf").stat().st_size > 1000
    with Image.open(figures / "fig_plan02_main.png") as image:
        assert abs(image.width - 183 / 25.4 * 300) <= 2
    metadata = json.loads((figures / "fig_plan02_main.json").read_text())
    assert metadata["normalization"] == "Each heatmap: 0..own maximum"
    assert metadata["matrix_maxima"]["base"] == {"vat": 2.0, "ivat": 1.0}
    assert "vat_ivat/base_2100.npz" in metadata["sources"]
    text = (tmp_path / "report_fragment.md").read_text()
    assert "](figures/fig_plan02_main.png)" in text
    assert "](figures/fig_plan02_null_gap.png)" not in text
    assert (figures / "fig_plan02_null_gap.png").is_file()
