"""Publish a factual Tier1 completion overview from verified saved artifacts; never fit."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from full12_tier1_engine import read_json
from full12_weighting_io import checksum
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- full12-tier1-completion:start -->"
END = "<!-- full12-tier1-completion:end -->"


def main() -> None:
    """Write completion counts and selected descriptive comparisons without feature selection."""
    directory = ROOT / "artifacts/full12_feature_weighting/tier1"
    manifest = read_json(directory / "experiment_manifest.json")
    state = read_json(directory / "execution_state.json")
    audit = read_json(directory / "completion_audit.json")
    metrics = pd.read_csv(directory / "metrics.csv", float_precision="round_trip")
    if (manifest["counts"] != {"complete": 760, "failed": 0, "pending": 0}
            or audit["verified_checkpoints"] != 760 or not metrics["converged"].all()):
        raise ValueError("A complete, verified Tier1 ledger is required.")
    columns = [
        "run_id", "label", "algorithm", "k", "covariance_type", "feature_count", "alpha",
        "native.silhouette_mean", "scoring_R0.silhouette_mean", "scoring_R1.silhouette_mean",
        "history_eta_squared_log1p_n_orders", "min_cluster_pct_inner_screen",
    ]
    rows = []
    selectors = [
        ("Full12 W0", "KMeans", "Full12_W0", 2, None),
        ("Full12 W0", "KMeans", "Full12_W0", 3, None),
        ("Full12 W4", "KMeans", "Full12_W4", 3, None),
        ("Bỏ distinct_products", "KMeans", "LOFO_drop_distinct_products", 3, None),
        ("Bỏ hai concentration", "KMeans", "Extra_drop_two_concentration", 3, None),
        ("Bỏ distinct và hai concentration", "KMeans",
         "Extra_drop_distinct_and_concentrations", 3, None),
        ("Representative5_35", "KMeans", "Representative5_35", 2, None),
        ("Full12 W0", "GMM", "Full12_W0", 2, "full"),
    ]
    for display, algorithm, label, k, covariance in selectors:
        selected = metrics.loc[
            metrics["algorithm"].eq(algorithm) & metrics["label"].eq(label) & metrics["k"].eq(k)
        ]
        if covariance is not None:
            selected = selected.loc[selected["covariance_type"].eq(covariance)]
        if len(selected) != 1:
            raise ValueError(f"Expected exactly one descriptive row: {label}/{k}")
        rows.append({"display": display, **selected.iloc[0][columns].to_dict()})
    overview = pd.DataFrame(rows)
    overview.to_csv(directory / "screening_overview.csv", index=False)
    summary = {
        "status": "tier1_complete_no_tier2_selection", "canonical_runs": len(metrics),
        "algorithms": metrics["algorithm"].value_counts().to_dict(),
        "pilot_reused": manifest["pilot_reused"], "new_fits": 750,
        "all_converged": True, "batch_elapsed_seconds": state["elapsed_seconds"],
        "peak_process_tree_rss_gib": state["process_tree_memory"]["peak_process_tree_rss_gib"],
        "peak_distance_cache_bytes": audit["peak_active_distance_cache_bytes"],
        "verified_checkpoints": audit["verified_checkpoints"],
        "payload_hashes_verified": audit["payload_hashes_verified"],
        "new_fit_calls_in_completion_audit": 0,
        "tier2_started": False, "tier3_started": False, "test_evaluated": False,
        "source_hashes": {
            name: checksum(directory / name) for name in (
                "metrics.csv", "experiment_manifest.json", "execution_state.json",
                "completion_audit.json",
            )
        },
    }
    save_json(directory / "screening_summary.json", summary)
    lines = [
        START, "### 25.3. Tier 1 — hoàn tất 760 lượt canonical", "",
        "714 K-means và 46 GMM; 10 checkpoint pilot tái sử dụng và 750 lượt fit mới. "
        "Complete=760, failed=0, pending=0; 760/760 hội tụ. "
        "Inner-fit=115.476, inner-screen=28.870, scoring=5.000 khách; seed42. "
        "Tier 2/Tier 3 chưa chạy; validation/test chưa được đánh giá trong Tier 1.", "",
        f"Thời gian batch: {state['elapsed_seconds']:.2f} s "
        f"({state['elapsed_seconds'] / 60:.2f} phút); peak process-tree RSS: "
        f"{summary['peak_process_tree_rss_gib']:.3f} GiB, lấy mẫu 0,25 s. "
        f"Peak distance cache: {audit['peak_active_distance_cache_bytes']:,} bytes. "
        f"102 representation jobs; {audit['native_distance_builds']} native distance builds.", "",
        "Đối soát 760 checkpoint và 2.280 hash payload; kích thước/miền nhãn, histogram cụm, "
        "cấu hình, cohort và metric CSV khớp checkpoint. Audit không gọi fit mới.", "",
        "Các hàng dưới đây là các cấu hình mô tả, chưa là shortlist. "
        "S_native dùng không gian riêng của model; S_R0 và S_R1 dùng cùng hai "
        "reference Full12 W0/W4 trên cùng mẫu 5.000 khách. "
        "Eta² là between/total sum of squares của log1p(n_orders) trên inner-screen.", "",
        "| Cấu hình | Thuật toán | k | S_native | S_R0 | S_R1 | Eta² history |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        algorithm = row["algorithm"] + (" full" if row["algorithm"] == "GMM" else "")
        lines.append(
            f"| {row['display']} | {algorithm} | {row['k']} | "
            f"{row['native.silhouette_mean']:.6f} | {row['scoring_R0.silhouette_mean']:.6f} | "
            f"{row['scoring_R1.silhouette_mean']:.6f} | "
            f"{row['history_eta_squared_log1p_n_orders']:.6f} |"
        )
    lines += [
        "", "Representative5_35 gồm gap_iqr, mean_basket, distinct_products, "
        "basket_jaccard_mean và hour_concentration.", "",
        "Nguồn: `artifacts/full12_feature_weighting/tier1/metrics.csv`, "
        "`experiment_manifest.json`, `execution_state.json`, `completion_audit.json`. "
        "Tổng hợp: `screening_summary.json`, `screening_overview.csv`. "
        "Common-pair analysis, profiling, adaptive sets và shortlist chưa xuất trong bước này.",
        END, "", "",
    ]
    report_path = ROOT / "docs/report.md"
    previous = report_path.read_text(encoding="utf-8")
    section = "\n".join(lines)
    if START in previous:
        left, rest = previous.split(START, 1)
        _, right = rest.split(END, 1)
        updated = left + section.rstrip() + right
    else:
        updated = previous.replace("## 26. File sinh ra", section + "## 26. File sinh ra", 1)
    report_path.write_text(updated, encoding="utf-8")
    if updated != previous:
        stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M")
        entry = f"""\n## {stamp} GMT+07:00 — Đối soát và tổng hợp kết quả Tier 1

- Report: mục25.3, số lượt hoàn tất, tài nguyên và bảng cấu hình mô tả; chưa chọn feature.
- Lệnh/script: Python gọi load_context/load_completed đối soát760 checkpoint;
  `.venv/bin/python src/summarize_full12_tier1.py`.
- Input/source: artifacts/full12_feature_weighting/tier1/ và pilot/;
  các nguồn được xác thực theo preflight. Metrics/hash nguồn trong screening_summary.json.
- Tham số/seed: giữ canonical grid/inner-fit115.476/inner-screen28.870/scoring5.000;
  seed42, E3/StandardScaler inner-fit-only. Lấy mẫu mới/imputation/kiểm định: not applicable.
- Output: completion_audit.json, screening_summary.json, screening_overview.csv trong tier1/;
  docs/report.md, docs/execution-log.md. Figure: not applicable.
- Số liệu:760/760 hoàn tất và hội tụ (714KM,46GMM;10 pilot,750 mới);
  batch{state['elapsed_seconds']:.2f}s, RSS{summary['peak_process_tree_rss_gib']:.3f}GiB;
  cache{audit['peak_active_distance_cache_bytes']}B;760 checkpoint/2.280 payload hash hợp lệ.
- Kiểm tra: cohort, canonical config, nhãn/histogram và các metric số đã đối soát;
  không predict lại toàn760 model, không fit mới trong audit/tổng hợp.
- Phạm vi:Tier2/Tier3 và validation/test chưa chạy; bảng mô tả chưa là shortlist;
  common-pair/PCA/profiling và các phân tích chọn feature còn ở bước tiếp theo.
"""
        with (ROOT / "docs/execution-log.md").open("a", encoding="utf-8") as stream:
            stream.write(entry)
    print("Published Tier1 completion overview; no model fitted.")


if __name__ == "__main__":
    main()
