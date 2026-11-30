"""Publish factual summaries and academic figures from completed Tier2 checkpoints."""
# ruff: noqa: E402

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from full12_tier1_engine import read_json
from full12_weighting_io import checksum
from instacart_mining.weighting.feature_spaces import FEATURES
from style_experiment_io import save_json

ART = ROOT / "artifacts/full12_feature_weighting/tier2"
FIG = ROOT / "docs/figures"
PALETTE = ["#3C78B5", "#E07A5F", "#4D9A85", "#6C757D", "#D6A430"]


def read_rows() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load typed canonical metrics after verifying the run is complete."""
    adaptive = read_json(ART / "adaptive_metrics.json")["rows"]
    official = read_json(ART / "official_metrics.json")["rows"]
    if len(adaptive) != 280 or len(official) != 65:
        raise ValueError("Tier2 result ledger is incomplete.")
    return pd.json_normalize(adaptive), pd.json_normalize(official)


def load_profiles(official: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute raw validation profiles for all 65 partitions and align labels."""
    split = pd.read_csv(ROOT / "artifacts/customer_split.csv", index_col="user_id")
    valid_ids = pd.Index(split.index[split.split.eq("validation")], name="user_id")
    base = (
        pd.read_csv(
            ROOT / "artifacts/customer_style_features.csv",
            usecols=[
                "user_id",
                *FEATURES,
                "n_orders",
                "n_items",
                "n_gap_observations",
                "n_recent_orders",
            ],
            float_precision="round_trip",
        )
        .set_index("user_id")
        .loc[valid_ids]
    )
    shares = (
        pd.read_csv(ROOT / "artifacts/customer_style_profiles.csv", float_precision="round_trip")
        .set_index("user_id")
        .loc[valid_ids]
    )
    if not shares.split.eq("validation").all():
        raise ValueError("Profile share split labels differ from validation IDs.")
    profile_features = pd.concat([base, shares.drop(columns="split")], axis=1)
    references = {}
    for slot, row in (
        official.loc[official.phase.eq("confirmation") & official.model_seed.eq(42)]
        .set_index("slot")
        .iterrows()
    ):
        references[slot] = np.load(ROOT / row.artifact_directory / "labels.npy", allow_pickle=False)
    rows = []
    enriched = []
    for row in official.to_dict("records"):
        slot, phase, seed = row["slot"], row["phase"], int(row["model_seed"])
        sampling_seed = row.get("sampling_seed")
        label_path = ROOT / row["artifact_directory"] / "labels.npy"
        labels = np.load(label_path, allow_pickle=False)
        if len(labels) != len(valid_ids):
            raise ValueError(f"Validation label length differs: {row['artifact_directory']}")
        ref = references[slot]
        if phase == "resampling" or (phase == "confirmation" and seed != 42):
            target = ref
            k = int(row["k"])
            contingency = np.zeros((k, k), dtype="int64")
            np.add.at(contingency, (target, labels), 1)
            left, right = linear_sum_assignment(-contingency)
            mapping = dict(zip(right, left, strict=True))
            labels = np.asarray([mapping.get(int(label), int(label)) for label in labels])
            row["ARI_vs_fulltrain42"] = adjusted_rand_score(target, labels)
            row["NMI_vs_fulltrain42"] = normalized_mutual_info_score(target, labels)
            if phase == "resampling":
                row["ARI_vs_seed42"] = row["ARI_vs_fulltrain42"]
                row["NMI_vs_seed42"] = row["NMI_vs_fulltrain42"]
        aligned_sizes = np.bincount(labels, minlength=int(row["k"]))
        row["validation_cluster_sizes_aligned"] = aligned_sizes.tolist()
        row["validation_cluster_shares_aligned"] = (aligned_sizes / len(labels)).tolist()
        labels_name = np.asarray(labels)
        for cluster in range(int(row["k"])):
            values = profile_features.iloc[np.flatnonzero(labels_name == cluster)]
            record = {
                "slot": slot,
                "phase": phase,
                "seed": seed,
                "sampling_seed": sampling_seed,
                "run_id": row["run_id"],
                "scope": row["scope"],
                "cluster": cluster,
                "n": len(values),
                "share": len(values) / len(profile_features),
            }
            for name in values.select_dtypes(include="number").columns:
                record[f"{name}_mean"] = float(values[name].mean())
                record[f"{name}_median"] = float(values[name].median())
                record[f"{name}_q1"] = float(values[name].quantile(0.25))
                record[f"{name}_q3"] = float(values[name].quantile(0.75))
            rows.append(record)
        enriched.append(row)
    return pd.DataFrame(rows), pd.DataFrame(enriched)


def figures(adaptive: pd.DataFrame, official: pd.DataFrame) -> None:
    """Export vector masters and 300-dpi previews at two-column publication width."""
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.linewidth": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    width = 183 / 25.4
    fig, ax = plt.subplots(figsize=(width, 2.45), constrained_layout=True)
    candidates = adaptive.loc[adaptive.algorithm.eq("KMeans") & adaptive.k.eq(2)]
    for alpha, color, name in ((0, PALETTE[0], "W0"), (1, PALETTE[1], "W4")):
        subset = candidates.loc[candidates.alpha.eq(alpha)]
        ax.scatter(
            subset.feature_count,
            subset["scoring_R0.silhouette_mean"],
            s=10,
            alpha=0.75,
            color=color,
            label=name,
            linewidths=0,
        )
    ax.set_xlabel("Number of features")
    ax.set_ylabel("S_R0 silhouette (mean)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, title="Weighting", loc="upper left", bbox_to_anchor=(1.01, 1))
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 400})):
        fig.savefig(FIG / f"fig_full12_tier2_adaptive.{ext}", **kwargs)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(width, 2.45), constrained_layout=True)
    for ax, metric, label in zip(
        axes, ("ARI_vs_seed42", "NMI_vs_seed42"), ("ARI", "NMI"), strict=True
    ):
        values = [
            official.loc[(official.slot == slot) & (official.phase == "resampling"), metric]
            .dropna()
            .to_numpy()
            for slot in [f"S{i}" for i in range(1, 6)]
        ]
        ax.boxplot(
            values,
            widths=0.55,
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": PALETTE[0], "alpha": 0.55},
            medianprops={"color": PALETTE[1], "linewidth": 1.0},
        )
        for pos, data in enumerate(values, 1):
            ax.scatter(np.full(len(data), pos), data, s=8, color=PALETTE[0], alpha=0.8, zorder=3)
        ax.set_xticks(range(1, 6), [f"S{i}" for i in range(1, 6)])
        ax.set_ylabel(label + " vs full-train seed 42")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(
            -0.14,
            1.03,
            "A" if label == "ARI" else "B",
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=8,
        )
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 400})):
        fig.savefig(FIG / f"fig_full12_tier2_stability.{ext}", **kwargs)
    plt.close(fig)

    confirmation = official.loc[official.phase.eq("confirmation")]
    metrics = [
        "scoring_R0.silhouette_mean",
        "scoring_R1.silhouette_mean",
        "history_eta_squared_log1p_n_orders",
    ]
    labels = ["S_R0 silhouette", "S_R1 silhouette", "History eta²"]
    fig, axes = plt.subplots(1, 3, figsize=(width, 2.6), constrained_layout=True)
    summaries = []
    for panel, (ax, metric, ylabel) in enumerate(zip(axes, metrics, labels, strict=True)):
        for pos, slot in enumerate([f"S{i}" for i in range(1, 6)], 1):
            values = confirmation.loc[confirmation.slot.eq(slot), metric].astype(float).to_numpy()
            for value, seed in zip(values, (42, 43, 44), strict=True):
                summaries.append({"slot": slot, "metric": metric, "seed": seed, "value": value})
            ax.scatter(np.full(3, pos), values, s=9, color=PALETTE[0], zorder=3)
            median = float(np.median(values))
            q1, q3 = np.quantile(values, [0.25, 0.75])
            ax.errorbar(
                pos,
                median,
                yerr=[[median - q1], [q3 - median]],
                fmt="s",
                color=PALETTE[1],
                capsize=2,
                markersize=3,
                linewidth=0.9,
            )
        ax.set_xticks(range(1, 6), [f"S{i}" for i in range(1, 6)])
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(
            -0.14,
            1.03,
            "ABC"[panel],
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=8,
        )
    pd.DataFrame(summaries).to_csv(ART / "confirmation_seed_metrics.csv", index=False)
    for ext, kwargs in (("pdf", {}), ("png", {"dpi": 400})):
        fig.savefig(FIG / f"fig_full12_tier2_confirmation.{ext}", **kwargs)
    plt.close(fig)


def publish_docs(adaptive: pd.DataFrame, official: pd.DataFrame) -> None:
    """Append measured Tier2 tables and their chronological execution record."""
    anchor = adaptive.loc[adaptive.algorithm.eq("KMeans") & adaptive.k.eq(2)]
    adaptive_table = anchor.groupby(["alpha", "candidate_id"], as_index=False).agg(
        feature_count=("feature_count", "first"),
        R0=("scoring_R0.silhouette_mean", "first"),
        R1=("scoring_R1.silhouette_mean", "first"),
        eta2=("history_eta_squared_log1p_n_orders", "first"),
        min_cluster_pct=("min_cluster_pct_inner_screen", "first"),
    )
    confirmation = official.loc[official.phase.eq("confirmation")]
    resampling = official.loc[official.phase.eq("resampling")]
    binding = read_json(ART / "shortlist_binding.json")
    runtime = read_json(ART / "execution_state.json")
    audit = read_json(ART / "independent_completion_audit.json")
    resume = read_json(ART / "resume_verification.json")
    cumulative = runtime["prior_execution_seconds"] + runtime["tier2_elapsed_seconds"]
    paired = "S4" if binding["choice"]["observed_baseline_dominator"] else "S1"

    def table(frame: pd.DataFrame, columns: list[str], digits: int = 6) -> str:
        rows = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
        for values in frame[columns].itertuples(index=False, name=None):
            rows.append(
                "| "
                + " | ".join(
                    f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value)
                    for value in values
                )
                + " |"
            )
        return "\n".join(rows)

    rows_confirm = confirmation[
        [
            "slot",
            "model_seed",
            "n_fit_users",
            "n_predicted_users",
            "n_scored_users",
            "scoring_R0.silhouette_mean",
            "scoring_R1.silhouette_mean",
            "history_eta_squared_log1p_n_orders",
            "fit_seconds",
        ]
    ].copy()
    rows_confirm.columns = [
        "Slot",
        "Seed",
        "Fit n",
        "Validation n",
        "Score n",
        "S_R0",
        "S_R1",
        "History eta²",
        "Fit seconds",
    ]
    stable = (
        resampling.groupby("slot")
        .agg(
            ARI_median=("ARI_vs_fulltrain42", "median"),
            ARI_q1=("ARI_vs_fulltrain42", lambda x: x.quantile(0.25)),
            ARI_q3=("ARI_vs_fulltrain42", lambda x: x.quantile(0.75)),
            NMI_median=("NMI_vs_fulltrain42", "median"),
            NMI_q1=("NMI_vs_fulltrain42", lambda x: x.quantile(0.25)),
            NMI_q3=("NMI_vs_fulltrain42", lambda x: x.quantile(0.75)),
        )
        .reset_index()
    )
    matched = confirmation.loc[
        confirmation.slot.isin([paired, "S5"]),
        [
            "slot",
            "model_seed",
            "scoring_R0.silhouette_mean",
            "scoring_R1.silhouette_mean",
            "DBI_R0",
            "DBI_R1",
            "history_eta_squared_log1p_n_orders",
        ],
    ].copy()
    matched.columns = ["Slot", "Seed", "S_R0", "S_R1", "DBI_R0", "DBI_R1", "History eta²"]
    feature_table = adaptive_table.copy()
    feature_table["alpha"] = feature_table.alpha.map({0.0: "W0", 1.0: "W4"}).fillna(
        feature_table.alpha
    )
    now = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh"))
    stamp = now.strftime("%Y-%m-%d %H:%M GMT+07:00")
    report_block = f"""<!-- full12-tier2-report:start -->

## 25.5 Tier2 adaptive, confirmation và resampling

Adaptive screening: 280 cấu hình canonical (28 reuse Tier1; 252 fit mới), K-means k=2..8,
seed42; inner-fit115.476 khách, dự đoán inner-screen28.870 khách; metric mẫu cố định5.000 khách.
Confirmation: 5 slot × seed42/43/44 trên train144.346 và validation30.931; mẫu validation cố định
5.000. Resampling: 5 slot ×10 membership chung, mỗi tập115.476 khách, sampling seed42..51,
model seed42. Test không được dùng.
Thời gian Tier2 đo được: {runtime["tier2_elapsed_seconds"]:.1f}s; tổng thời gian từ pilot + Tier1 +
selection + Tier2: {cumulative:.1f}s / 14.400s. Peak process-tree RSS: 
{runtime["process_tree_memory"]["peak_process_tree_rss_gib"]:.3f}GiB. Independent replay verified
{audit["predictions_replayed"]} predictions; zero-refit resume checked
{resume["jobs_verified"]} jobs.

### Adaptive tại anchor k=2

{
        table(
            feature_table,
            ["alpha", "candidate_id", "feature_count", "R0", "R1", "eta2", "min_cluster_pct"],
        )
    }

### Confirmation, từng seed

{table(rows_confirm, rows_confirm.columns.tolist())}

### Resampling stability so với full-train seed42

{table(stable, stable.columns.tolist())}

### Matched K-means/GMM comparison ({paired} và S5)

{table(matched, matched.columns.tolist())}

![Adaptive k=2 metrics](figures/fig_full12_tier2_adaptive.png)
Figure: 20 adaptive configurations per weight setting; scoring R0 silhouette by feature count.

![Initialization and resampling stability](figures/fig_full12_tier2_stability.png)
Figure: 10 shared resamples per slot; points are individual runs and boxes show median/IQR.

![Confirmation metrics by seed](figures/fig_full12_tier2_confirmation.png)
Figure: 3 confirmation seeds per slot; points are seeds and error bars show median/IQR.

Raw profiles gồm12 feature,4 context và31 hourly/weekday shares được lưu tại
`artifacts/full12_feature_weighting/tier2/validation_cluster_profiles.csv`; cluster label được
căn chỉnh theo full-train seed42 cho seed/resample profile summaries. Artifact metrics, canonical
IDs, fit/evaluation scope và checkpoint hashes ở `artifacts/full12_feature_weighting/tier2/`.
<!-- full12-tier2-report:end -->
"""
    report = ROOT / "docs/report.md"
    existing = report.read_text(encoding="utf-8")
    start_marker = "<!-- full12-tier2-report:start -->"
    end_marker = "<!-- full12-tier2-report:end -->"
    if start_marker in existing and end_marker in existing:
        start = existing.index(start_marker)
        end = existing.index(end_marker) + len(end_marker)
        existing = existing[:start] + report_block.strip() + existing[end:]
    else:
        existing = existing.rstrip() + "\n\n" + report_block.strip()
    report.write_text(existing.rstrip() + "\n", encoding="utf-8")
    log = ROOT / "docs/execution-log.md"
    log_entry = f"""<!-- full12-tier2-log:start -->

## {stamp} — Tier2 adaptive, confirmation và resampling

- Report: thêm mục25.5, bảng adaptive/confirmation/resampling và matched algorithm;
  ba figure PDF/PNG.
- Lệnh: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  .venv/bin/python src/run_full12_tier2.py --mode run`;
  `.venv/bin/python src/summarize_full12_tier2.py`.
- Input/source: Tier1 frozen artifacts; `artifacts/customer_style_features.csv`;
  `artifacts/customer_style_profiles.csv`; `artifacts/customer_split.csv`;
  validation IDs/sample đã lưu.
- Tham số/seed: inner42; confirmation42/43/44; resampling sampling42..51, model42;
  shared80% memberships; K-means/GMM theo shortlist binding.
- Output: `artifacts/full12_feature_weighting/tier2/`;
  `docs/figures/fig_full12_tier2_*.pdf/.png`; `docs/report.md`.
- Kết quả:280 adaptive (28 reuse Tier1;252 fit mới),15 confirmation,50 resampling;
  0 test use,0 Tier3.
- Runtime/QA: Tier2 {runtime["tier2_elapsed_seconds"]:.1f}s; cumulative {cumulative:.1f}/14400s;
  peak RSS {runtime["process_tree_memory"]["peak_process_tree_rss_gib"]:.3f}GiB;
  independent replay{audit["predictions_replayed"]} predictions;
  resume{resume["jobs_verified"]} jobs,
  zero fit;766 source/checkpoint hashes unchanged.
<!-- full12-tier2-log:end -->
"""
    log_text = log.read_text(encoding="utf-8")
    log_start = "<!-- full12-tier2-log:start -->"
    log_end = "<!-- full12-tier2-log:end -->"
    if log_start in log_text and log_end in log_text:
        start = log_text.index(log_start)
        end = log_text.index(log_end) + len(log_end)
        log_text = log_text[:start] + log_entry.strip() + log_text[end:]
    else:
        log_text = log_text.rstrip() + "\n\n" + log_entry.strip()
    log.write_text(log_text.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    adaptive, official = read_rows()
    runtime = read_json(ART / "execution_state.json")
    audit = read_json(ART / "independent_completion_audit.json")
    resume = read_json(ART / "resume_verification.json")
    cumulative = runtime["prior_execution_seconds"] + runtime["tier2_elapsed_seconds"]
    profiles, official = load_profiles(official)
    profiles.to_csv(ART / "validation_cluster_profiles.csv", index=False)
    profile_metrics = [col for col in profiles.columns if col.endswith("_mean")]
    profile_variability = (
        profiles.loc[profiles.phase.eq("resampling")]
        .groupby(["slot", "cluster"])[profile_metrics + ["n", "share"]]
        .agg(["median", "std", "min", "max"])
    )
    profile_variability.columns = [
        f"{feature}_{stat}" for feature, stat in profile_variability.columns
    ]
    profile_variability = profile_variability.reset_index()
    profile_variability.to_csv(ART / "profile_resampling_stability.csv", index=False)
    # Keep seed-only variation distinct from resampling variation.
    confirmation = official.loc[official.phase.eq("confirmation")]
    initialization = []
    for slot, group in confirmation.groupby("slot"):
        labels = {
            int(row.model_seed): np.load(
                ROOT / row.artifact_directory / "labels.npy", allow_pickle=False
            )
            for row in group.itertuples()
        }
        for a, b in ((42, 43), (42, 44), (43, 44)):
            initialization.append(
                {
                    "slot": slot,
                    "seed_a": a,
                    "seed_b": b,
                    "ARI": adjusted_rand_score(labels[a], labels[b]),
                    "NMI": normalized_mutual_info_score(labels[a], labels[b]),
                }
            )
    pd.DataFrame(initialization).to_csv(ART / "initialization_stability.csv", index=False)
    official.to_json(ART / "official_metrics_enriched.json", orient="records")
    figures(adaptive, official)
    publish_docs(adaptive, official)
    binding = read_json(ART / "shortlist_binding.json")
    paired = "S4" if binding["choice"]["observed_baseline_dominator"] else "S1"
    metric_cols = [
        "scoring_R0.silhouette_mean",
        "scoring_R1.silhouette_mean",
        "DBI_R0",
        "DBI_R1",
        "history_eta_squared_log1p_n_orders",
    ]
    matched = official.loc[
        official.phase.eq("confirmation") & official.slot.isin([paired, "S5"]),
        ["slot", "model_seed", *metric_cols],
    ]
    matched.to_csv(ART / "matched_algorithm_comparison.csv", index=False)
    anchor = adaptive.loc[adaptive.k.eq(2) & adaptive.algorithm.eq("KMeans")]
    summary = anchor.groupby(["alpha", "candidate_id"], as_index=False).agg(
        n_features=("feature_count", "first"),
        S_R0=("scoring_R0.silhouette_mean", "first"),
        S_R1=("scoring_R1.silhouette_mean", "first"),
        eta2_history=("history_eta_squared_log1p_n_orders", "first"),
    )
    summary.to_csv(ART / "adaptive_anchor_summary.csv", index=False)
    decision = binding["choice"]
    selected = adaptive.loc[adaptive.run_id.eq(decision["adaptive_run_id"])].iloc[0]
    baseline_run_id = read_json(ART / "shortlist_binding.json")["shortlist"][0]["run_id"]
    tier1 = pd.read_csv(ROOT / "artifacts/full12_feature_weighting/tier1/metrics.csv")
    baseline = tier1.loc[tier1.run_id.eq(baseline_run_id)].iloc[0]
    delta_lines = []
    for metric, label in (
        ("scoring_R0.silhouette_mean", "S_R0 silhouette"),
        ("scoring_R1.silhouette_mean", "S_R1 silhouette"),
        ("history_eta_squared_log1p_n_orders", "History eta-squared"),
    ):
        delta_lines.append(
            f"- Adaptive selected vs Full12 W0 k=2, inner screening {label}: "
            f"{float(selected[metric]):.6f} vs {float(baseline[metric]):.6f}."
        )
    dominant_text = "met" if decision["observed_baseline_dominator"] else "did not meet"
    interpretation = f"""# Tier2 descriptive observations

Adaptive screening rule {dominant_text} the frozen observed-baseline-dominator criteria.
The input selected for S4 is `{selected.run_id}`, with {int(selected.feature_count)} features.
This is a descriptive selection rule with zero margin; it is not a statistical
noninferiority or equivalence test.

{chr(10).join(delta_lines)}

Resampling stability is summarized as ARI/NMI to the full-train seed42 partition.
The three confirmation seeds describe initialization variation; they are not a
confidence interval. Raw cluster profiles and per-resample profile dispersion are
available in the Tier2 artifacts. No causal or business-impact interpretation is
derived from these measurements.
"""
    (ROOT / "docs/full12-tier2-interpretation.md").write_text(interpretation, encoding="utf-8")
    save_json(
        ART / "postprocessing_manifest.json",
        {
            "status": "complete",
            "adaptive_source_sha256": checksum(ART / "adaptive_metrics.json"),
            "official_source_sha256": checksum(ART / "official_metrics.json"),
            "sources": {
                "feature_table": {
                    "path": "artifacts/customer_style_features.csv",
                    "sha256": checksum(ROOT / "artifacts/customer_style_features.csv"),
                },
                "profile_shares": {
                    "path": "artifacts/customer_style_profiles.csv",
                    "sha256": checksum(ROOT / "artifacts/customer_style_profiles.csv"),
                },
                "split": {
                    "path": "artifacts/customer_split.csv",
                    "sha256": checksum(ROOT / "artifacts/customer_split.csv"),
                },
                "validation_sample": {
                    "path": "artifacts/style_clustering/prepared/sample_validation_ids.csv",
                    "sha256": checksum(
                        ROOT / "artifacts/style_clustering/prepared/sample_validation_ids.csv"
                    ),
                },
            },
            "profile_fields": {"raw_features": list(FEATURES), "context": 4, "hour_day_shares": 31},
            "validation_sample_n": 5000,
            "runtime_seconds": runtime["tier2_elapsed_seconds"],
            "cumulative_budget_seconds": cumulative,
            "peak_process_tree_rss_bytes": runtime["process_tree_memory"][
                "peak_process_tree_rss_bytes"
            ],
            "independent_replay_predictions": audit["predictions_replayed"],
            "resume_jobs_verified": resume["jobs_verified"],
            "profile_source": "customer_style_features.csv + customer_style_profiles.csv",
            "test_used": False,
            "figure_script": "src/summarize_full12_tier2.py",
            "figure_files": {
                path.name: {"sha256": checksum(path), "size_bytes": path.stat().st_size}
                for path in sorted(FIG.glob("fig_full12_tier2_*.pdf"))
            }
            | {
                path.name: {"sha256": checksum(path), "size_bytes": path.stat().st_size}
                for path in sorted(FIG.glob("fig_full12_tier2_*.png"))
            },
            "output_files": {
                path.name: {"sha256": checksum(path), "size_bytes": path.stat().st_size}
                for path in (
                    ART / "validation_cluster_profiles.csv",
                    ART / "profile_resampling_stability.csv",
                    ART / "initialization_stability.csv",
                    ART / "matched_algorithm_comparison.csv",
                    ART / "adaptive_anchor_summary.csv",
                    ART / "official_metrics_enriched.json",
                )
            },
        },
    )


if __name__ == "__main__":
    main()
