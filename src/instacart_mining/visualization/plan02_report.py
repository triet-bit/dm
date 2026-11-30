"""Render factual, standalone Plan 02 evidence from completed or partial artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 8,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.5,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
}
PRIMARY = "#3C78B5"
SECONDARY = "#E07A5F"


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip(".") or "representation"


def _save(fig: Figure, output_dir: Path, name: str, metadata: dict[str, Any]) -> None:
    directory = output_dir / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for extension in ("pdf", "png"):
            fig.savefig(directory / f"fig_{name}.{extension}", dpi=300)
        metadata.update({"generator": __name__, "width_mm": 183, "png_dpi": 300})
        (directory / f"fig_{name}.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    finally:
        plt.close(fig)


def render_vat(
    output_dir: Path, representation_id: str, seed: int, vat: ArrayLike, ivat: ArrayLike,
) -> None:
    """Export paired VAT/iVAT matrices using separate zero-to-maximum grayscale scales."""
    matrices = [np.asarray(vat, dtype=float), np.asarray(ivat, dtype=float)]
    for matrix in matrices:
        if (matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]
                or not np.isfinite(matrix).all() or (matrix < 0).any()):
            raise ValueError("VAT/iVAT must be finite, nonnegative, nonempty square matrices")
    if matrices[0].shape != matrices[1].shape:
        raise ValueError("VAT and iVAT shapes must match")
    maxima = [float(matrix.max()) for matrix in matrices]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 90 / 25.4), layout="constrained")
        for ax, matrix, maximum, label in zip(
            axes, matrices, maxima, ["A  VAT", "B  iVAT"], strict=True,
        ):
            # A zero matrix has an explicit display fallback, without changing its recorded max.
            artist = ax.imshow(matrix, cmap="gray_r", vmin=0, vmax=maximum or 1,
                               interpolation="nearest", rasterized=True)
            ax.set(xlabel="Ordered fit-user index", ylabel="Ordered fit-user index")
            ax.set_title(label, loc="left", fontweight="bold")
            bar = fig.colorbar(artist, ax=ax, fraction=0.045, pad=0.025)
            bar.set_label(f"Distance (own max = {maximum:.4g})")
            if maximum == 0:
                bar.set_ticks([0])
        _save(fig, output_dir, f"vat_ivat_{_slug(representation_id)}_{seed}", {
            "representation_id": representation_id, "seed": int(seed),
            "n": matrices[0].shape[0], "matrix_maxima": maxima,
            "normalization": "Each panel uses 0 to its own maximum; all-zero fallback 0..1.",
            "source": f"vat_ivat/{representation_id}; supplied VAT-ordered matrices",
            "caption": "Euclidean VAT and minimax-path iVAT distances in native space. "
                       "Each panel has an independent grayscale normalization.",
            "question": "What distance patterns are present under the VAT ordering?",
        })


def render_pca(
    output_dir: Path, representation_id: str, scores: ArrayLike,
    explained_variance: ArrayLike,
) -> None:
    """Export PC projections (a 1D histogram for one component) and variance ratios."""
    values = np.asarray(scores, dtype=float)
    variance = np.asarray(explained_variance, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if (values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all()
            or variance.ndim != 1 or len(variance) < values.shape[1]
            or not np.isfinite(variance).all() or (variance < 0).any()):
        raise ValueError("Provide finite nonempty PCA scores and nonnegative variance ratios")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(183 / 25.4, 75 / 25.4), layout="constrained")
        if values.shape[1] >= 2:
            axes[0].scatter(values[:, 0], values[:, 1], s=2, alpha=0.3,
                            color=PRIMARY, linewidths=0)
            axes[0].set(xlabel=f"PC1 ({variance[0]:.1%})",
                        ylabel=f"PC2 ({variance[1]:.1%})")
        else:
            axes[0].hist(values[:, 0], bins="auto", color=PRIMARY)
            axes[0].set(xlabel=f"PC1 ({variance[0]:.1%})", ylabel="Fit users (count)")
        components = np.arange(1, len(variance) + 1)
        axes[1].plot(components, 100 * variance, "o-", color=PRIMARY, ms=3,
                     label="Per component")
        axes[1].plot(components, 100 * np.cumsum(variance), "o-", color=SECONDARY, ms=3,
                     label="Cumulative")
        axes[1].set(xlabel="Principal component", ylabel="Explained variance (%)",
                    xticks=components)
        handles, labels = axes[1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", frameon=False,
                   fontsize=6, ncols=2)
        for ax, label in zip(axes, ["A", "B"], strict=True):
            ax.set_title(label, loc="left", fontweight="bold")
        _save(fig, output_dir, f"pca_{_slug(representation_id)}", {
            "representation_id": representation_id, "n": len(values),
            "explained_variance_ratio": variance.tolist(),
            "source": "Supplied fit-space PCA scores and explained variance ratios",
            "caption": "Fit-user PCA scores and explained variance ratios; no whitening. "
                       "One-component inputs are displayed as a histogram.",
            "question": "How are fit-user scores and variance distributed over the PCs?",
        })


def _cell(value: Any) -> str:
    if pd.isna(value):
        return "undefined"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows recorded.\n"
    header = "| " + " | ".join(map(_cell, frame.columns)) + " |"
    divider = "| " + " | ".join("---" for _ in frame.columns) + " |"
    rows = ["| " + " | ".join(map(_cell, row)) + " |"
            for row in frame.itertuples(index=False, name=None)]
    return "\n".join([header, divider, *rows]) + "\n"


def generate_report(output_dir: Path) -> None:
    """Write tendency_summary.md from available artifacts without inferring missing results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Plan 02 — recorded evidence", "",
             "Artifact availability is listed below. Missing files and undefined values are "
             "retained explicitly; availability alone does not establish batch completion.", ""]
    registry = output_dir / "representation_registry.json"
    lines.extend(["## Representation registry", ""])
    if registry.exists():
        try:
            payload = json.loads(registry.read_text(encoding="utf-8"))
            lines.extend(["Source: `representation_registry.json`", "", "```json",
                          json.dumps(payload, indent=2, ensure_ascii=False), "```", ""])
        except (OSError, ValueError) as exc:
            lines.extend([f"Unreadable registry: {exc}", ""])
    else:
        lines.extend(["Not available: `representation_registry.json`.", ""])
    for filename, title in [
        ("hopkins.csv", "Hopkins runs"), ("pca_metrics.csv", "PCA and model metrics"),
        ("pca_loadings.csv", "PCA loadings"), ("null_summary.csv", "Real and null summary"),
        ("gap_curve.csv", "Gap curve"), ("resource_log.csv", "Resource and execution log"),
    ]:
        lines.extend([f"## {title}", "", f"Source: `{filename}`", ""])
        path = output_dir / filename
        if not path.exists():
            lines.extend(["Not available.", ""])
            continue
        try:
            frame = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.EmptyDataError) as exc:
            lines.extend([f"Unreadable or empty artifact: {exc}", ""])
            continue
        lines.extend([f"Recorded rows: {len(frame)}; missing cells: "
                      f"{int(frame.isna().sum().sum())}.", "", _table(frame), ""])
    runs = output_dir / "null_runs.parquet"
    lines.extend(["## Null run ledger", ""])
    if runs.exists():
        try:
            # Read the ledger itself to expose invalid and failed runs, not only valid summaries.
            frame = pd.read_parquet(runs)
            lines.extend(["Source: `null_runs.parquet`", "", f"Recorded rows: {len(frame)}; "
                          f"missing cells: {int(frame.isna().sum().sum())}.", ""])
            status_columns = [column for column in frame.columns
                              if any(token in column.lower()
                                     for token in ("status", "error", "fail", "reason"))]
            if status_columns:
                counts = frame.groupby(status_columns, dropna=False).size().reset_index(name="rows")
                lines.extend([_table(counts), ""])
            else:
                lines.extend(["No explicit status/failure columns recorded in this ledger.", ""])
        except (OSError, ValueError, ImportError) as exc:
            lines.extend([f"Unreadable null run ledger: {exc}", ""])
    else:
        lines.extend(["Not available: `null_runs.parquet`.", ""])
    lines.extend(["## Figure inventory", ""])
    figures = sorted((output_dir / "figures").glob("fig_*.png"))
    if not figures:
        lines.extend(["No figure previews recorded.", ""])
    for path in figures:
        lines.extend([f"![{path.stem}](figures/{path.name})", ""])
        caption_path = path.with_suffix(".json")
        if caption_path.exists():
            try:
                caption = json.loads(caption_path.read_text(encoding="utf-8")).get("caption")
                if caption:
                    lines.extend([str(caption), ""])
            except (OSError, ValueError):
                lines.extend(["Caption metadata unreadable.", ""])
    lines.extend(["## Scope and unperformed sensitivities", "",
                  "Preprocessing sensitivity and permutation null are not performed under the "
                  "compact protocol. PCA whitening, 80%/95% thresholds, PC1-only clustering, "
                  "and additional optimizer sensitivity are omitted.", "",
                  "VAT consistency, continuous gradients, outlier boundaries, and any "
                  "interpretation require author review; no automatic cluster count or "
                  "natural-cluster conclusion is generated.", ""])
    (output_dir / "tendency_summary.md").write_text("\n".join(lines), encoding="utf-8")
