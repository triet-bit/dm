"""Compact factual Plan 02 report tables and publication-size null/Gap panels."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from instacart_mining.visualization.plan02_report import STYLE

SOURCES = ("hopkins.csv", "null_summary.csv", "gap_curve.csv", "pca_metrics.csv")
COLORS = {"real": "#3C78B5", "U": "#E07A5F", "G": "#4D9A85"}


def _number(value: Any) -> str:
    if value is None or pd.isna(value):
        return "undefined"
    return f"{float(value):.4g}"


def _table(columns: list[str], rows: list[list[str]]) -> str:
    def line(values: list[str]) -> str:
        return (
            "| " + " | ".join(str(v).replace("|", "\\|").replace("\n", " ") for v in values) + " |"
        )

    return "\n".join([line(columns), line(["---"] * len(columns)), *map(line, rows)])


def _group(frame: pd.DataFrame, rep: str) -> pd.DataFrame:
    return (
        frame[frame["representation"].astype(str).eq(rep)]
        if "representation" in frame
        else (pd.DataFrame())
    )


def _first(frame: pd.DataFrame, column: str) -> Any:
    values = frame[column].dropna() if column in frame else pd.Series(dtype=float)
    return values.iloc[0] if len(values) else None


def _range(frame: pd.DataFrame, column: str) -> str:
    values = pd.to_numeric(frame.get(column, pd.Series(dtype=float)), errors="coerce").dropna()
    return f"{_number(values.min())}–{_number(values.max())}" if len(values) else "undefined"


def _null_cell(frame: pd.DataFrame, kind: str) -> str:
    if "kind" not in frame:
        return "Not available"
    rows = frame[frame.kind.eq(kind)]
    if rows.empty:
        return "Not available"
    row = rows.iloc[0]
    return (
        f"real={_number(row.get('real_max'))}; null median={_number(row.get('null_median'))} "
        f"[{_number(row.get('null_min'))}, {_number(row.get('null_max'))}]; "
        f"MC tail={_number(row.get('monte_carlo_tail'))}; "
        f"valid={_number(row.get('n_valid'))}/{_number(row.get('B'))}; "
        f"status={row.get('status', 'undefined')}"
    )


def _figure(output: Path, names: list[str], frames: dict, sources: dict) -> bool:
    names = [
        name
        for name in names
        if not _group(frames["gap_curve.csv"], name).empty
        or not _group(frames["null_summary.csv"], name).empty
    ]
    if not names:
        return False
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(names),
            2,
            squeeze=False,
            figsize=(183 / 25.4, (64 * len(names) + 12) / 25.4),
            layout="constrained",
        )
        try:
            for index, name in enumerate(names):
                left, right = axes[index]
                gap = _group(frames["gap_curve.csv"], name)
                valid = (
                    gap.dropna(subset=["k", "gap", "s_k"])
                    if all(c in gap for c in ("k", "gap", "s_k"))
                    else pd.DataFrame()
                )
                if len(valid):
                    valid = valid.sort_values("k")
                    left.errorbar(
                        valid.k,
                        valid.gap,
                        yerr=valid.s_k,
                        fmt="o-",
                        ms=3,
                        lw=0.8,
                        capsize=2,
                        color=COLORS["real"],
                    )
                    left.set_xticks(valid.k)
                else:
                    left.text(0.5, 0.5, "Gap unavailable", ha="center", transform=left.transAxes)
                left.set(xlabel="K-means k", ylabel="Gap (log inertia difference)")
                summary = _group(frames["null_summary.csv"], name)
                real = _first(summary, "real_max")
                if real is not None:
                    right.plot(float(real), 0, "o", ms=4, color=COLORS["real"])
                for y, kind in enumerate(("U", "G"), start=1):
                    subset = summary[summary.kind.eq(kind)] if "kind" in summary else pd.DataFrame()
                    median = _first(subset, "null_median")
                    low, high = _first(subset, "null_min"), _first(subset, "null_max")
                    if low is not None and high is not None:
                        right.plot([low, high], [y, y], lw=1, color=COLORS[kind])
                    if median is not None:
                        right.plot(float(median), y, "o", ms=4, color=COLORS[kind])
                right.set(
                    yticks=[0, 1, 2],
                    yticklabels=["Real", "Uniform", "Gaussian"],
                    ylim=(2.6, -0.6),
                    xlabel="Maximum evaluation silhouette over k=2..8",
                )
                for offset, ax in enumerate((left, right)):
                    ax.set_title(
                        f"{chr(65 + 2 * index + offset)}  {name}", loc="left", fontweight="bold"
                    )
            basename = directory / "fig_plan02_null_gap"
            fig.savefig(basename.with_suffix(".pdf"))
            fig.savefig(basename.with_suffix(".png"), dpi=300)
            metadata = dict(
                generator=__name__,
                width_mm=183,
                png_dpi=300,
                seed="not applicable",
                sources=sources,
                representations=names,
                question="What Gap curves and real/null silhouette summaries were recorded?",
                message="Recorded Gap values and null ranges on matched fit/evaluation samples.",
                caption="Left: Gap(k) with s_k error bars from uniform-null log inertias "
                "(sample standard deviation, ddof=1, times sqrt(1+1/B)). "
                "Right: real maximum silhouette, null medians and empirical min–max ranges "
                "of replicate maxima over k=2..8. Uniform and Gaussian are fitted nulls; "
                "B is recorded in the source artifacts. No hypothesis "
                "test or multiple-testing correction is applied. Missing values are omitted.",
            )
            basename.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        finally:
            plt.close(fig)
    return True


def generate_summary(output: Path) -> None:
    """Write compact factual tables and a vector/raster figure from available CSVs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    frames, sources, availability = {}, {}, []
    for filename in SOURCES:
        path = output / filename
        frames[filename] = pd.DataFrame()
        if not path.exists():
            availability.append(f"Not available: `{filename}`.")
            continue
        sources[filename] = dict(path=filename, sha256=sha256(path.read_bytes()).hexdigest())
        try:
            frames[filename] = pd.read_csv(path)
        except (OSError, ValueError, pd.errors.EmptyDataError):
            availability.append(f"Not available (empty or unreadable): `{filename}`.")
    names = sorted(
        {
            str(name)
            for frame in frames.values()
            if "representation" in frame
            for name in frame.representation.dropna().unique()
        }
    )
    rows = []
    for name in names:
        hop = _group(frames["hopkins.csv"], name)
        values = pd.to_numeric(hop.get("hopkins", pd.Series(dtype=float)), errors="coerce").dropna()
        h = (
            (
                f"{_number(values.median())} [{_number(values.quantile(0.25))}, "
                f"{_number(values.quantile(0.75))}]; {_range(hop, 'hopkins')}"
            )
            if len(values)
            else ("Not available")
        )
        undefined = int(hop["hopkins"].isna().sum()) if "hopkins" in hop else len(hop)
        if "status" in hop and "hopkins" in hop:
            undefined = int((hop.hopkins.isna() | ~hop.status.isin(["ok", "complete"])).sum())
        controls = (
            f"D={_range(hop, 'dimension')}; duplicates={_range(hop, 'duplicate_fraction')}; "
            f"ties={_range(hop, 'nearest_tie_fraction')}; undefined={undefined}/{len(hop)}"
        )
        null = _group(frames["null_summary.csv"], name)
        gap = _group(frames["gap_curve.csv"], name)
        selection = (
            f"{_number(_first(gap, 'selected_k'))}; "
            f"{_first(gap, 'selection_status') or 'undefined'}"
        )
        rows.append([name, h, controls, _null_cell(null, "U"), _null_cell(null, "G"), selection])
    lines = [
        "# Plan 02 — compact recorded results",
        "",
        *availability,
        "",
        "Hopkins values are summarized across recorded seeds as median [Q1, Q3]; min–max. "
        "D, duplicate fractions and nearest-neighbor tie fractions are shown as min–max. "
        "Null ranges summarize replicate maxima. Monte Carlo (MC) tails are exploratory "
        "plus-one estimates for fitted nulls; undefined values retain their source status.",
        "",
    ]
    lines.append(
        _table(
            [
                "Representation",
                "Hopkins",
                "Hopkins controls",
                "Real / U",
                "Real / G",
                "Gap selected k; status",
            ],
            rows,
        )
        if rows
        else "Not available: result rows."
    )
    lines += [
        "",
        "PCA / P0 comparisons use the same recorded evaluation IDs. "
        "Each silhouette / Davies–Bouldin pair retains its scoring geometry. "
        "Full grids, seeds and replicate details remain in the source CSVs.",
        "",
    ]
    pca_rows = []
    for row in frames["pca_metrics.csv"].to_dict("records"):
        pca_rows.append(
            [
                str(row.get("representation", "undefined")),
                _number(row.get("k")),
                _number(row.get("dimension")),
                *[
                    f"{_number(row.get(f'silhouette_{space}'))} / "
                    f"{_number(row.get(f'davies_bouldin_{space}'))}"
                    for space in ("native", "H2", "R0", "R1")
                ],
                _number(row.get("paired_ari")),
                _number(row.get("history_eta_squared")),
                _number(row.get("pc1_history_correlation")),
                str(row.get("status", "undefined")),
            ]
        )
    lines.append(
        _table(
            [
                "Representation",
                "k",
                "D",
                "Native S / DB",
                "Common H2 S / DB",
                "R0 S / DB",
                "R1 S / DB",
                "Paired ARI",
                "History eta²",
                "PC1/history r",
                "Status",
            ],
            pca_rows,
        )
        if pca_rows
        else "Not available: PCA model metrics."
    )
    detail_available = _figure(output, names, frames, sources)
    main_available = _main_figure(output, names, frames["gap_curve.csv"], sources)
    if main_available:
        lines += [
            "",
            "![Recorded VAT, iVAT and Gap](figures/fig_plan02_main.png)",
            "",
            "VAT and iVAT: separate grayscale scales from zero to each matrix maximum. "
            "Gap error bars: s_k. Source and measurement details: "
            "`figures/fig_plan02_main.json`. Null comparison detail: "
            "`figures/fig_plan02_null_gap.pdf`.",
        ]
    elif detail_available:
        lines += [
            "",
            "![Recorded null and Gap summaries](figures/fig_plan02_null_gap.png)",
            "",
            "Gap error bars: s_k. Null points: median; intervals: empirical min–max. "
            "Real points: maximum evaluation silhouette over k=2..8. "
            "Source and measurement details: `figures/fig_plan02_null_gap.json`.",
        ]
    lines += [
        "",
        "Preprocessing sensitivity and permutation null were not performed under the "
        "compact protocol. PCA whitening, 80%/95% thresholds, PC1-only clustering and "
        "additional optimizer sensitivity are excluded.",
        "",
    ]
    (output / "report_fragment.md").write_text("\n".join(lines), encoding="utf-8")


def _main_figure(output: Path, names: list[str], gap: pd.DataFrame, sources: dict) -> bool:
    """Combine existing ordered VAT/iVAT matrices and recorded Gap curves."""
    selected = []
    for name in names:
        rows = _group(gap, name)
        if not all(column in rows for column in ("k", "gap", "s_k")):
            continue
        rows = rows.dropna(subset=["k", "gap", "s_k"]).sort_values("k")
        files = sorted((output / "vat_ivat").glob(f"{name}_*.npz"))
        if rows.empty or not files:
            continue
        path = next((p for p in files if p.stem == f"{name}_2100"), files[0])
        with np.load(path, allow_pickle=False) as archive:
            vat, ivat, ids = archive["vat"], archive["ivat"], archive["ids"]
        if (
            vat.ndim != 2
            or vat.shape[0] == 0
            or vat.shape != ivat.shape
            or vat.shape != (len(ids), len(ids))
            or not np.isfinite(vat).all()
            or not np.isfinite(ivat).all()
            or (vat < 0).any()
            or (ivat < 0).any()
        ):
            raise ValueError(f"Invalid VAT/iVAT payload: {path}")
        selected.append((name, path, rows, vat, ivat, len(ids)))
    if not selected:
        return False
    if len(selected) > 3:
        raise ValueError("Integrated main figure supports at most three representations")
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    metadata = dict(
        generator=__name__,
        width_mm=183,
        png_dpi=300,
        sources=dict(sources),
        matrix_maxima={},
        representations=[],
        sample_counts={},
        normalization="Each heatmap: 0..own maximum",
        seed="Recorded in source filenames",
        question="What ordered distance matrices and Gap curves were recorded?",
        message="Recorded native-space VAT/iVAT distances and uniform-reference Gap curves.",
        caption="VAT and iVAT show ordered Euclidean and minimax-path distances, respectively. "
        "Each grayscale spans zero to its own matrix maximum; all-zero display uses 0..1. "
        "Gap error bars show s_k from uniform-null log inertias (sample SD, ddof=1, "
        "times sqrt(1+1/B)); k is the fitted number of K-means clusters. "
        "No hypothesis test or multiple-testing correction is applied.",
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            len(selected),
            3,
            squeeze=False,
            figsize=(183 / 25.4, (59 * len(selected) + 8) / 25.4),
            layout="constrained",
        )
        try:
            for row_index, (name, path, rows, vat, ivat, count) in enumerate(selected):
                metadata["representations"].append(name)
                metadata["sample_counts"][name] = count
                metadata["sources"][str(path.relative_to(output))] = dict(
                    path=str(path.relative_to(output)), sha256=sha256(path.read_bytes()).hexdigest()
                )
                metadata["matrix_maxima"][name] = dict(vat=float(vat.max()), ivat=float(ivat.max()))
                for column, (matrix, title) in enumerate(((vat, "VAT"), (ivat, "iVAT"))):
                    ax = axes[row_index, column]
                    maximum = float(matrix.max())
                    artist = ax.imshow(
                        matrix,
                        cmap="gray_r",
                        vmin=0,
                        vmax=maximum or 1,
                        rasterized=True,
                        interpolation="nearest",
                    )
                    ax.set(xlabel="Ordered fit-user index", ylabel="Ordered fit-user index")
                    ax.set_title(
                        f"{chr(65 + row_index * 3 + column)}  {name}: {title}",
                        loc="left",
                        fontweight="bold",
                        fontsize=7,
                    )
                    bar = fig.colorbar(artist, ax=ax, fraction=0.04, pad=0.025)
                    bar.ax.tick_params(labelsize=5)
                    bar.set_label("Distance", fontsize=5)
                ax = axes[row_index, 2]
                ax.errorbar(
                    rows.k,
                    rows.gap,
                    yerr=rows.s_k,
                    fmt="o-",
                    lw=0.8,
                    ms=3,
                    capsize=2,
                    color=COLORS["real"],
                )
                ax.set(xlabel="K-means k", ylabel="Gap (log inertia difference)", xticks=rows.k)
                ax.set_title(
                    f"{chr(67 + row_index * 3)}  {name}: Gap",
                    loc="left",
                    fontweight="bold",
                    fontsize=7,
                )
            target = directory / "fig_plan02_main"
            fig.savefig(target.with_suffix(".pdf"))
            fig.savefig(target.with_suffix(".png"), dpi=300)
            target.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        finally:
            plt.close(fig)
    return True
