"""Publish factual tables from the completed fixed clustering experiment."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Update a delimited report subsection and append its execution record."""
    output = ROOT / "artifacts/style_clustering"
    summary = json.loads((output / "summary.json").read_text())
    if summary["status"] != "complete":
        raise ValueError("Experiment is incomplete.")
    metrics = pd.read_csv(output / "metrics.csv")
    paired = pd.read_csv(output / "ablation_pairs.csv")
    stability = pd.read_csv(output / "initialization_pairs.csv")
    profiles = pd.read_csv(output / "cluster_profiles.csv")
    prep = json.loads((output / "prepared/manifest.json").read_text())
    lines = [
        "## 25. So sánh phong cách mua hàng: 37 lượt fit và hai ablation",
        "",
        "Đã chạy 37 lượt fit ngoài: 21 cấu hình seed42, 4 lượt lặp A0 seed43/44 và "
        "12 lượt ablation. Tất cả 37 lượt hoàn thành và hội tụ. "
        "n_init=10 cho K-means và n_init=5 cho GMM là khởi tạo bên trong lượt fit.",
        "",
        "Fit toàn bộ 144.346 khách train; gán nhãn/profile trên 30.931 khách validation. "
        "Cùng 5.000 user_id validation từ RandomState42 permutation cho các điểm phân hoạch. "
        "30.932 khách test chỉ được chuẩn bị ma trận, không đánh giá hoặc chọn mô hình.",
        "",
        "Tiền xử lý được chạy và lưu trước khi fit: log1p cho mean_basket, distinct_products, "
        "basket_iqr; signed-log1p cho basket_size_trend; StandardScaler fit train cho 12 scalar. "
        "W=5. Hai vector 31 tỷ lệ giờ/ngày chỉ profiling. Các lượt fit chỉ đọc NPY đã chuẩn hóa. "
        "A0 đủ12 biến; A1 bỏ distinct_products; A2 bỏ hour_concentration/weekday_concentration, "
        "giữ daytime_order_share. A1/A2 độc lập, không loại tích lũy.",
        "",
        "GMM dùng init_params=kmeans, max_iter=300, tol=1e-3, reg_covar=1e-6. "
        "K-means dùng k-means++, Lloyd. Chọn cấu hình đại diện theo Silhouette full12 "
        "validation seed42 lớn nhất trong các cấu hình hội tụ; hòa chính xác ưu tiên k nhỏ "
        "rồi tied. Giữ k/covariance đó khi lặp seed và ablation.",
        "",
        "| Thuật toán | k | Silhouette full12 | Davies–Bouldin | Train BIC | Fit (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in metrics.loc[metrics.variant.eq("full") & metrics.seed.eq(42)].itertuples():
        name = r.algorithm + (f" {r.covariance_type}" if r.algorithm == "GMM" else "")
        bic = f"{r.train_bic:.1f}" if pd.notna(r.train_bic) else "not applicable"
        lines.append(
            f"| {name} | {r.k} | {r.silhouette:.6f} | {r.davies_bouldin:.6f} "
            f"| {bic} | {r.fit_seconds:.2f} |"
        )
    lines += [
        "",
        "![Khảo sát k và covariance](figures/fig_style_clustering_grid.png)",
        "",
        "*Hình 39. A/B: Silhouette và Davies–Bouldin trên cùng mẫu validation, "
        "cùng full12. C: BIC train của GMM trong cùng biểu diễn12 biến. D: thời gian "
        "fit theo đồng hồ thực, gồm các khởi tạo n_init. Mỗi điểm là một lượt seed42, "
        "không có error bar. Hình183mm, PDF vector/PNG300dpi.*",
        "",
        "[PDF vector](figures/fig_style_clustering_grid.pdf).",
        "",
        "Cấu hình đại diện: " + "; ".join(summary["selected"].values()) + ".",
        "",
        "#### Hai ablation ghép theo seed",
        "",
        "A1: A0/A1 cùng common11 không chứa distinct. A2: A0/A2 cùng common10 "
        "không chứa hai concentration. Delta là ablation trừ A0 trong đúng không gian "
        "chung của cặp; không so trực tiếp delta giữa hai không gian. ARI dùng toàn "
        "validation. Eta² là between-cluster SS / total SS của log1p(n_orders), "
        "thống kê mô tả về liên hệ nhãn với độ dài lịch sử, không là tiêu chí chọn.",
        "",
        "| Thuật toán | Ablation | Seed | S(A0) chung | S(ablation) chung | Delta S | "
        "ARI với A0 | Eta² A0 | Eta² ablation |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in paired.itertuples():
        lines.append(
            f"| {r.algorithm} | {r.variant} | {r.seed} | {r.baseline_silhouette:.6f} "
            f"| {r.ablation_silhouette:.6f} | {r.delta_silhouette:+.6f} "
            f"| {r.ari_to_full:.6f} | {r.baseline_eta_squared:.6f} "
            f"| {r.ablation_eta_squared:.6f} |"
        )
    lines += [
        "",
        "![Hai ablation và mức gắn với lịch sử](figures/fig_style_clustering_ablations.png)",
        "",
        "*Hình40. A/B: delta Silhouette common11/common10 khi bỏ distinct/hai concentration. "
        "C: eta² lịch sử theo A0/A1/A2. D: ARI ablation so A0 cùng seed. "
        "Các điểm nhỏ là ba seed42/43/44; điểm lớn và thanh là median/Q1–Q3. "
        "Các điểm trùng có thể chồng nhau. Không kiểm định hoặc suy ra CI. Hình183mm.*",
        "",
        "[PDF vector](figures/fig_style_clustering_ablations.pdf).",
        "",
        "#### Độ nhạy khởi tạo",
        "",
        "| Thuật toán | Biến thể | ARI median [Q1–Q3] |",
        "|---|---|---:|",
    ]
    for (algorithm, variant), g in stability.groupby(["algorithm", "variant"], sort=False):
        q1, median, q3 = g.ari.quantile([0.25, 0.5, 0.75])
        lines.append(f"| {algorithm} | {variant} | {median:.6f} [{q1:.6f}–{q3:.6f}] |")
    lines += [
        "",
        "Mỗi hàng gồm ba cặp seed từ ba lượt fit cùng toàn train. "
        "Các cặp dùng chung lượt fit; không coi là ba mẫu độc lập để kiểm định. "
        "Đây là độ nhạy khởi tạo, không phải resampling stability.",
        "",
        "#### Profile cấu hình đại diện seed42 ở đơn vị gốc",
        "",
        "| Model | Cụm | n | Tỷ trọng (%) | Mean gap median | Mean basket median | "
        "Distinct median | Reorder median | n_orders median |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model_id in summary["selected"].values():
        part = profiles.loc[profiles.run_id.eq(model_id)]
        for cluster, g in part.groupby("cluster"):
            values = g.set_index("feature")
            r = g.iloc[0]
            numbers = " | ".join(
                f"{values.loc[n, 'median']:.4f}"
                for n in (
                    "mean_gap",
                    "mean_basket",
                    "distinct_products",
                    "reorder_rate",
                    "n_orders",
                )
            )
            lines.append(
                f"| {model_id} | {cluster} | {int(r.n_customers)} | {r.share_pct:.2f} | {numbers} |"
            )
    lines += [
        "",
        "Reorder trình bày dạng tỷ lệ [0,1]. Profile đầy đủ cho cả37 lượt gồm "
        "mean,median,Q1,Q3,n,tỷ trọng của 12 scalar,4 context và31 tỷ lệ profiling.",
        "",
        "#### Artifact và tái lập",
        "",
    ]
    for name in (
        "summary.json",
        "metrics.csv",
        "ablation_pairs.csv",
        "initialization_pairs.csv",
        "selected_seed_metrics.csv",
        "cluster_profiles.csv",
        "selected_validation_labels.csv",
        "analysis_manifest.json",
        "prepared/manifest.json",
        "prepared/scaler.joblib",
    ):
        lines.append(f"- [{name}](../artifacts/style_clustering/{name})")
    lines += [
        "",
        "Mỗi thư mục runs/<run_id> lưu model.joblib,labels.npy,posterior.npz, "
        "scores.npz,metrics.json và checkpoint.json có hash. "
        "Ma trận CSV/NPY và IDs nằm trong prepared/. "
        f"Chuẩn bị dữ liệu: {prep['elapsed_seconds']:.2f}s; tổng thời gian fit ghi nhận "
        f"cho37 model: {summary['total_recorded_fit_seconds']:.2f}s. "
        "Pilot là ba model trong grid, không tính/chạy lặp thêm.",
        "",
        "```bash",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        ".venv/bin/python src/prepare_style_clustering.py",
        "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        ".venv/bin/python src/run_style_clustering.py --phase all",
        "MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/summarize_style_clustering.py",
        ".venv/bin/python src/write_style_clustering_report.py",
        "```",
        "",
    ]
    start, end = "<!-- style-clustering-results:start -->", "<!-- style-clustering-results:end -->"
    block = start + "\n" + "\n".join(lines) + "\n" + end + "\n\n"
    report = ROOT / "docs/report.md"
    original = report.read_text()
    if start in original:
        head, rest = original.split(start, 1)
        updated = head + block + rest.split(end, 1)[1].lstrip("\n")
    else:
        updated = original.replace("## 26. File sinh ra", block + "## 26. File sinh ra", 1)
    if updated == original:
        print("Factual report already current")
        return
    report.write_text(updated)
    stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M")
    with (ROOT / "docs/execution-log.md").open("a") as log:
        log.write(
            f"\n## {stamp} GMT+07:00 — So sánh style clustering và hai ablation\n\n"
            "- Report: mục25, bảng37 lượt, hai ablation, profile và Hình39–40.\n"
            "- Lệnh: các lệnh prepare/run/summarize/write_style_clustering_report.py "
            "ghi trong report; OMP4/OPENBLAS1/MKL1; pilot3 model được tái dùng.\n"
            "- Input: customer_style_features.csv, customer_style_profiles.csv, "
            "customer_split.csv và manifest prior trong artifacts/; config/project.toml.\n"
            "- Tham số/seed: 12/11/10 feature; log3 biến/signed-logtrend/StandardScaler "
            "train-only; k2–8, GMM tied/full, seed42 khảo sát và43/44 lặp; "
            "sample5000validation cố định; test không đánh giá. Imputation, "
            "resampling và kiểm định: not applicable.\n"
            "- Output: artifacts/style_clustering/{prepared,runs,summary.json,metrics.csv,"
            "ablation_pairs.csv,initialization_pairs.csv,cluster_profiles.csv,"
            "analysis_manifest.json}; "
            "docs/figures/fig_style_clustering_{grid,ablations}.pdf/.png.\n"
            "- Số liệu:37/37 lượt hội tụ; K-means k3 Silhouette0.174151; "
            "GMM full k2 Silhouette0.161696. Seed42 bỏconcentration: "
            "K-means delta common10=+0.004597, ARI0.792391, eta²0.422149→0.355711; "
            "GMM delta−0.000131, ARI0.998829, eta²0.571662→0.571704.\n"
            "- Review: reviewer độc lập không chạy được do quota; kiểm tra trực tiếp "
            "công thức/scope/cache và tests bởi agent chính. Kết quả kiểm tra/QA cuối "
            "ghi bổ sung dưới đây; không có xác nhận độc lập.\n"
        )
    print("Published factual report and execution log")


if __name__ == "__main__":
    main()
