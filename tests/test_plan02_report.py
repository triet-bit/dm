"""Evidence-preserving report and scientific figure smoke tests."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from instacart_mining.visualization.plan02_report import (
    generate_report,
    render_pca,
    render_vat,
)


def _check_exports(directory: Path, stem: str) -> None:
    for suffix in ("png", "pdf", "json"):
        assert (directory / "figures" / f"fig_{stem}.{suffix}").stat().st_size > 100
    with Image.open(directory / "figures" / f"fig_{stem}.png") as image:
        assert abs(image.width - 183 / 25.4 * 300) < 2
        assert image.height > 500
        assert image.info["dpi"][0] >= 299


def test_vat_uses_independent_scales_and_zero_fallback(tmp_path: Path) -> None:
    render_vat(tmp_path, "Full12 W0", 2100, [[0, 4], [4, 0]], np.zeros((2, 2)))
    _check_exports(tmp_path, "vat_ivat_Full12_W0_2100")
    meta = json.loads((tmp_path / "figures/fig_vat_ivat_Full12_W0_2100.json").read_text())
    assert meta["matrix_maxima"] == [4.0, 0.0]
    assert meta["seed"] == 2100


@pytest.mark.parametrize("dimensions", [1, 2])
def test_pca_handles_one_dimension(tmp_path: Path, dimensions: int) -> None:
    scores = np.random.default_rng(42).normal(size=(30, dimensions))
    render_pca(tmp_path, "toy", scores, np.ones(dimensions) / dimensions)
    _check_exports(tmp_path, "pca_toy")


def test_invalid_matrices_do_not_render(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="square"):
        render_vat(tmp_path, "bad", 1, np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        render_pca(tmp_path, "bad", [[np.nan]], [1])


def test_empty_report_is_explicit(tmp_path: Path) -> None:
    generate_report(tmp_path)
    report = (tmp_path / "tendency_summary.md").read_text()
    assert "Not available: `representation_registry.json`" in report
    assert "Not available: `null_runs.parquet`" in report
    assert "permutation null" in report
    assert "No figure previews recorded" in report


def test_partial_report_keeps_undefined_and_failures(tmp_path: Path) -> None:
    pd.DataFrame({"representation_id": ["toy"], "hopkins": [np.nan],
                  "status": ["undefined: zero distances"]}).to_csv(
        tmp_path / "hopkins.csv", index=False,
    )
    pd.DataFrame({"status": ["failed", "ok"], "score": [np.nan, 0.2]}).to_parquet(
        tmp_path / "null_runs.parquet", index=False,
    )
    (tmp_path / "representation_registry.json").write_text('{"status": "partial"}')
    generate_report(tmp_path)
    report = (tmp_path / "tendency_summary.md").read_text()
    assert "undefined: zero distances" in report
    assert "failed" in report
    assert '"status": "partial"' in report
    assert "missing cells: 1" in report
