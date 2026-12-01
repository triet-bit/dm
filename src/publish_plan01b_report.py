"""Audit completed Plan01B artifacts and publish factual and interpretive reports; no fits."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import full12_tier2_engine as legacy
from full12_weighting_io import checksum
from instacart_mining.features.history_adjusted import H2, transform_adjusted
from plan01b_io import OUT, assert_sources, ids, inventory, read
from run_plan01b import PARAMS, baseline_rows
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]


def markdown(frame: pd.DataFrame) -> str:
    """Format a numeric table without optional rendering dependencies."""
    lines = [
        "| " + " | ".join(map(str, frame.columns)) + " |",
        "|" + "|".join(["---"] * len(frame.columns)) + "|",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join(f"{x:.6f}" if isinstance(x, (float, np.floating)) else str(x) for x in row)
            + " |"
        )
    return "\n".join(lines)


def replace_block(path: Path, name: str, block: str) -> None:
    """Replace only the named generated block, preserving every surrounding section."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    text = path.read_text(encoding="utf-8")
    marked = f"{start}\n\n{block.rstrip()}\n\n{end}"
    if start in text:
        a, b = text.index(start), text.index(end) + len(end)
        text = text[:a] + marked + text[b:]
    else:
        text = text.rstrip() + "\n\n" + marked + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    """Replay predictions, verify inputs/protected hashes and write measured report blocks."""
    source = ROOT / OUT
    manifest = read(source / "experiment_manifest.json")
    assert_sources(ROOT, manifest)
    cache = inventory(source / "features")
    inventory(source / "evaluation")
    comparison = pd.read_csv(source / "evaluation/comparison_metrics.csv")
    correlation = pd.read_csv(source / "evaluation/history_correlations.csv")
    reliability = pd.read_csv(source / "evaluation/prefix_reliability.csv")
    profiles = pd.read_csv(source / "evaluation/conditional_profiles_exact_n_orders.csv")
    features = pd.read_parquet(source / "features/customer_features.parquet")
    model_rows = []
    with (
        threadpool_limits(1),
        patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("Reporting must not fit")),
    ):
        scaler = joblib.load(source / "prepared/inner/H2/scaler.joblib")
        raw_fit = transform_adjusted(features.loc[ids(ROOT, "inner", "fit")], H2)
        np.testing.assert_allclose(scaler.mean_, raw_fit.mean(axis=0), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scaler.var_, raw_fit.var(axis=0), rtol=1e-12, atol=1e-12)
        evaluation = scaler.transform(
            transform_adjusted(features.loc[ids(ROOT, "inner", "evaluation")], H2)
        )
        np.testing.assert_array_equal(
            evaluation, np.load(source / "prepared/inner/H2/evaluation.npy")
        )
        for directory in sorted((source / "runs").iterdir()):
            if not directory.is_dir():
                continue
            inventory(directory)
            row = read(directory / "metrics.json")
            if row["scope"] != "inner" or row["representation"] != "H2" or row["seed"] != 42:
                raise ValueError(
                    "Unexpected model scope; update reporting specification explicitly."
                )
            model = joblib.load(directory / "model.joblib")
            if model.random_state != 42 or model.n_clusters != row["k"]:
                raise ValueError("Model identity mismatch.")
            for key, expected in PARAMS.items():
                if model.get_params()[key] != expected:
                    raise ValueError("Model parameters changed.")
            np.testing.assert_array_equal(
                model.predict(evaluation), np.load(directory / "labels.npy")
            )
            if not row["converged"]:
                raise ValueError("Nonconverged screening model.")
            model_rows.append(row)
        if len(model_rows) != 7 or {r["k"] for r in model_rows} != set(range(2, 9)):
            raise ValueError("Expected exactly seven H2 screening models.")
        for k in range(2, 9):
            audit = read(source / f"reuse_H1_k{k}.json")
            old = legacy.collect_run(ROOT, audit["spec"]["reuse_candidate"])
            if old is None or audit["status"] != "verified":
                raise ValueError("Missing H1 reuse audit.")
            matrices = np.load(source / "prepared/inner/H1/evaluation.npy")
            model = joblib.load(old[2] / "model.joblib")
            np.testing.assert_array_equal(model.predict(matrices), old[1])
            comparison.loc[
                comparison.representation.eq("H1") & comparison.k.eq(k), "silhouette_native"
            ] = old[0]["native"]["silhouette_mean"]
        for k in range(2, 9):
            for control in baseline_rows(ROOT, "inner", k):
                comparison.loc[
                    comparison.representation.eq(control["slot"]) & comparison.k.eq(k),
                    "silhouette_native",
                ] = control["metrics"]["native"]["silhouette_mean"]
    protected = manifest["protected_plan01"]
    for path, expected in protected.items():
        if checksum(ROOT / path) != expected:
            raise ValueError(f"Protected Plan01 payload changed: {path}")
    checks = read(source / "features/brute_force_checks.json")["checks"]
    for check in checks:
        np.testing.assert_allclose(check["formula"], check["brute_force"], rtol=1e-12, atol=1e-12)
    if (source / "confirmation_choice.json").exists():
        raise ValueError("Confirmation exists; extend this screening-only publication first.")
    output = ROOT / "artifacts/plan01b_reporting"
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "comparison_metrics_with_native.csv", index=False)
    stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M GMT+07:00")
    save_json(
        output / "report_audit.json",
        {
            "timestamp": stamp,
            "status": "passed",
            "new_H2_models": len(model_rows),
            "reused_H1_models": 7,
            "predictions_replayed": 14,
            "clustering_fit_calls": 0,
            "protected_plan01_payloads_verified": len(protected),
            "brute_force_checks": len(checks),
            "confirmation_run": False,
            "test_used": False,
            "source_hashes": {
                str(p.relative_to(ROOT)): checksum(p)
                for p in [
                    source / "experiment_manifest.json",
                    source / "evaluation/comparison_metrics.csv",
                    source / "evaluation/history_correlations.csv",
                    source / "evaluation/prefix_reliability.csv",
                ]
            },
        },
    )
    anchor = comparison[comparison.k.eq(2)].copy()
    anchor["order"] = anchor.representation.map({"S1": 0, "S3": 1, "S4": 2, "H1": 3, "H2": 4})
    anchor = anchor.sort_values("order")
    columns = [
        "representation",
        "silhouette_native",
        "silhouette_R0",
        "silhouette_R1",
        "history_eta_squared",
        "min_cluster_share",
        "ARI_S4",
    ]
    screen = comparison[comparison.representation.isin(["H1", "H2"])].sort_values(
        ["representation", "k"]
    )
    corr = correlation.pivot(index="feature", columns="method", values="correlation").reset_index()
    rel = reliability[reliability.prefix.isin([5, 10])][
        [
            "feature",
            "prefix",
            "spearman",
            "median_absolute_difference",
            "signed_median",
            "signed_iqr",
        ]
    ]
    conditional = profiles[
        profiles.representation.eq("H2") & profiles.k.eq(2) & profiles.n_orders.isin([5, 10, 20])
    ][
        [
            "n_orders",
            "cluster",
            "n",
            "cohort_n",
            "mean_basket",
            "expected_distinct_3_orders",
            "basket_jaccard_mean",
        ]
    ]
    runtime = read(source / "runtime.json")
    factual = f"""## 25.6 Plan01B — History-adjusted Representation: screening

Plan01B là vòng exploratory bổ sung sau Plan01. Đã ghi nhận14 screening outcomes:
7 checkpoint H1 tái sử dụng và7 lượt fit H2 mới (bao gồm pilot k2). K-means k2–8,
seed42, W0; inner-fit115.476, inner-screen28.870 và scoring sample5.000 như Plan01.
Cả7 H2 checkpoint có converged=true. Chưa có confirmation choice/checkpoint,
chưa dự đoán official validation trong các fit Plan01B; không dùng test.

H1 bỏ distinct_products, hour_concentration và weekday_concentration khỏi S4.
H2 thay chúng bằng expected_distinct_3_orders, hour_pairwise_concentration và
weekday_pairwise_concentration; giữ nguyên6 feature khác. Rarefaction tính chính
xác kỳ vọng union product ID của3 đơn lấy không hoàn lại. Pairwise concentration
là sum[n_j(n_j−1)]/[n(n−1)]. Log1p áp dụng mean_basket, basket_iqr và feature
rarefaction; các feature còn lại identity, rồi StandardScaler fit trên inner-fit.

### Cache và kiểm tra

Một pass prior-items: {cache["scanned_item_rows"]:,} dòng đọc,
{cache["retained_item_rows"]:,} dòng giữ cho train/validation; thời gian cache
{cache["seconds"]:.3f}s. peak_partition_bytes được ghi là
{cache["peak_partition_bytes"]:,} bytes (tổng kích thước các file partition tạm
sau staging, không phải kích thước lớn nhất của một partition riêng lẻ).
{len(checks)} brute-force checks có formula và enumeration khớp rtol/atol1e-12.

Runtime artifact ghi cumulative elapsed {runtime["elapsed_seconds"]:.3f}s;
peak_rss_bytes={runtime["peak_rss_bytes"]:,} của lượt CLI ghi runtime cuối cùng.
Trường peak này không phải maximum được tích lũy qua mọi stage. Không có số đo
I/O riêng trong runtime artifact. Reporting audit replay14 prediction arrays,
0 clustering fits; xác minh {len(protected)} protected Plan01 payload hashes.

### Correlation với log1p(n_orders), inner-fit n=115.476

{markdown(corr)}

### Screening tại cùng k2

{markdown(anchor[columns])}

min_cluster_share là tỷ trọng cụm nhỏ nhất trên28.870 inner-screen customers.
ARI_S4 so với S4 cùng k/seed/cohort. Native dùng biểu diễn của từng model;
R0/R1 là Full12 W0/W4 fixed references trên cùng5.000 scoring customers.

### H1/H2 theo k

{
        markdown(
            screen[
                [
                    "representation",
                    "k",
                    "silhouette_native",
                    "silhouette_R0",
                    "silhouette_R1",
                    "history_eta_squared",
                    "min_cluster_share",
                    "ARI_S4",
                ]
            ]
        )
    }

### Reliability trên cùng C20 n=35.425

prefix20 là reference. Median absolute difference, signed median và signed IQR
có đơn vị của từng feature; distinct counts đo sản phẩm, concentration là tỷ lệ.

{markdown(rel)}

Các giá trị prefix20 so với chính nó có absolute difference0; bảng trên chỉ ghi
prefix5/10. Individual differences lưu trong prefix_differences.parquet.

### Conditional profiling, H2 k2 seed42

Median raw features trong từng cluster và exact n_orders cohort của inner-screen.
Bảng dưới trích cohort5/10/20; file gốc chứa mọi cohort cùng12 feature cũ và3
feature mới. n là cluster-cell count, cohort_n là tổng khách có cùng số prior
orders. Cluster IDs là định danh của riêng H2, không ánh xạ sang S4.

{markdown(conditional)}

Nguồn: artifacts/plan01b_history_adjusted/evaluation/ và features/;
reused native Silhouette lấy từ metrics checkpoint gốc vì cột native của reused
rows bị trống trong comparison_metrics.csv. Bảng bổ sung không sửa nguồn:
artifacts/plan01b_reporting/comparison_metrics_with_native.csv.
Audit: artifacts/plan01b_reporting/report_audit.json.
Script: src/publish_plan01b_report.py. Protocol Plan01/Tier2 không thay đổi.
"""
    analysis = f"""## Stage1B — Plan01B: History-adjusted Representation

### Phạm vi đã hoàn tất

Cache, pilot, screening và evaluation trên inner train đã hoàn tất. Có7 fit H2
mới và7 H1 reuse; chưa confirmation trên official validation. Đây là vòng
exploratory sau Plan01, không thuộc locked Tier2. Chi tiết factual xem
[report.md, mục25.6](report.md).

### Hiệu chỉnh feature giảm rõ liên hệ với số đơn

Spearman của distinct_products với log1p(n_orders) giảm từ0,6731 xuống0,0808
khi thay bằng expected_distinct_3_orders. Trị tuyệt đối Spearman của concentration
hour giảm từ0,6147 xuống0,1792; weekday từ0,4538 xuống0,0687.

Rarefaction chuẩn hóa quy mô lịch sử được lấy mẫu về3 đơn nên giảm cơ hội tích
lũy product ID chỉ vì có thêm đơn. Nó vẫn phản ánh kích thước giỏ và mức chồng
lấn sản phẩm, không phải độ đa dạng thuần túy độc lập với mọi hành vi khác.

Pairwise concentration đo xác suất hai đơn khác nhau cùng category. Feature cũ
đo tỷ lệ ở category phổ biến nhất. Vì estimand thay đổi, phần khác biệt không
thể quy hoàn toàn cho loại bỏ history dependence. Pearson và Spearman của giờ
cũng khác nhau (−0,0203 và0,1792), nên không coi correlation Pearson gần0 là
bằng chứng không còn quan hệ.

### Reliability cải thiện nhưng lịch sử ngắn vẫn bất định

Spearman prefix5→20 của diversity tăng0,8588→0,9035; hour tăng0,3088→0,3762;
weekday tăng0,4309→0,4721. Tại prefix10, các cặp tương ứng là0,9360→0,9578;
0,5424→0,6615;0,6547→0,7215. Pairwise timing vẫn có độ ổn định thứ hạng hạn
chế khi chỉ có5 đơn. Không so trực tiếp raw absolute differences của hai đại
lượng có thang đo/ý nghĩa khác nhau để kết luận mức cải thiện.

Prefix truncation còn trộn lượng quan sát, biến đổi hành vi theo thời gian và
measurement uncertainty; prefix20 không phải ground truth. Chưa có assignment
history stability hoặc future behavior validation cho H2.

### Chất lượng phân hoạch là trade-off

{markdown(anchor[columns])}

Tại k2, H2 có history η²0,02064, thấp hơn H1(0,04546) và S4(0,20757).
Tuy nhiên R0 giảm0,17199→0,14456 và R1 giảm0,20526→0,16759 so với S4,
tương ứng khoảng15,9% và18,4%. H2 cũng có R0/R1 thấp hơn H1 một lượng nhỏ.
Vì vậy, chưa thể gọi H2 là cấu hình thắng đồng thời về chất lượng và lịch sử.

Native Silhouette H2=0,20506 mô tả hình học của không gian mới. Không dùng nó
để tuyên bố H2 tốt hơn S4, vì hai native spaces khác nhau. Ngược lại, R0/R1
vẫn chứa các chiều cũ nhạy với lịch sử: giảm điểm trong reference spaces không
đủ để kết luận mọi cấu trúc hành vi của H2 đều kém hơn. Hai kết quả cần được
trình bày cùng profile và mục tiêu nghiên cứu.

ARI H2 so với S4 tại k2 là0,4590; H2 tạo một phân hoạch khác đáng kể, không
chỉ thay đổi nhẹ nhãn cũ. ARI ở đây đo agreement giữa biểu diễn, không phải
độ ổn định qua seed hoặc resampling. min cluster share H2=35,25%, không xuất
hiện cụm cực nhỏ tại k2. Trong H2, k2 có native/R0/R1 cao nhất và history η²
thấp nhất trong k2–8 đã thử; đây là quan sát exploratory, chưa phải kiểm chứng
k tối ưu trên official validation.

### Conditional profiling và quyết định tiếp theo

Các median dưới đây so khách có cùng số đơn, giúp xem khác biệt hành vi còn
xuất hiện khi giữ cố định lượng lịch sử. Bảng mô tả không phải kiểm định độc lập
của feature, vì chính các feature đã được dùng để tạo nhãn cụm.

{markdown(conditional)}

Cần đọc kèm cell counts, phân phối và các cohort còn lại trong file gốc;
không dùng riêng các cohort trích dẫn để suy rộng cho mọi khách. Profiling
cùng n_orders giảm một nguồn nhiễu nhưng không giữ cố định mọi yếu tố hành vi.

Giữ S4 là cấu hình chính đã có confirmation/stability của Plan01. H2 k2 là
ứng viên exploratory hợp lý nếu ưu tiên giảm liên hệ với lượng lịch sử, nhưng
chưa được xác nhận và không tự động thay S4. H1 là đối chứng cho việc bỏ ba
biến, cho thấy phần lớn mức giảm history η² cũng có thể đạt bằng cách bỏ chúng.
Việc chốt một ứng viên mới/confirmation vẫn cần quyết định dựa trên trade-off
đã quan sát; báo cáo này không tự chạy confirmation hoặc mở thêm feature search.

Handoff Plan02–05 giữ tối đa3 biểu diễn: Full12W0 baseline, Adaptive9W0 S4 và
nếu được chốt, H2k2 là ứng viên thứ3. S3/H1 vẫn là controls, không thêm thành
biểu diễn thứ4/thứ5. Chỉ tái sử dụng seed/resampling khi signature tương thích;
H2 không được kế thừa stability numbers của S4. Plan04 cần bổ sung history
stability cho biểu diễn mới; Plan05 cần conditional customer profiling và
future behavior validation theo cohort số đơn. Không dùng test.

### Giới hạn và khả năng tái lập

Đã audit14 prediction arrays và protected Plan01 hashes, không fit thêm model.
Correlation/η² giảm không chứng minh loại bỏ hoàn toàn history dependence,
không có ý nghĩa nhân quả và không thay thế kiểm chứng tương lai. Không có
confirmation, seed/resampling stability hoặc future behavior evaluation cho
H2 trong artifact hiện tại.

Nguồn chính: artifacts/plan01b_history_adjusted/evaluation/;
[protocol](plans/plan01b_history_adjusted_representation.md).
Script xuất báo cáo: src/publish_plan01b_report.py;
audit và native-score supplement nằm trong artifacts/plan01b_reporting/.
"""
    replace_block(ROOT / "docs/report.md", "plan01b-report", factual)
    replace_block(ROOT / "docs/report_new.md", "plan01b-analysis", analysis)
    log = ROOT / "docs/execution-log.md"
    entry = f"""\n\n## {stamp} — Publish Plan01B screening and analysis

- Report: thêm/cập nhật mục25.6 docs/report.md; diễn giải riêng Stage1B trong
  docs/report_new.md. Không sửa kết quả/protocol Tier1/Tier2.
- Lệnh thực thi trong lượt xuất báo cáo: `.venv/bin/python src/publish_plan01b_report.py`.
  Các stage đã có artifact: run_plan01b.py cache/pilot/screen/evaluate; không chạy
  lại chúng trong lượt này. CLI runtime ghi cumulative{runtime["elapsed_seconds"]:.3f}s.
- Input/source: artifacts/plan01b_history_adjusted/experiment_manifest.json,
  features/, prepared/, runs/, evaluation/, reuse_H1_k*.json và checkpoint Plan01.
- Tham số/seed: K-means k2–8 seed42 W0; inner-fit115476, inner-screen28870,
  scoring5000; C20 cohort35425, prefix5/10/20. Scaler fit inner-fit.
- Output: docs/report.md, docs/report_new.md, docs/execution-log.md;
  artifacts/plan01b_reporting/report_audit.json và comparison_metrics_with_native.csv.
- Kết quả ghi nhận:7 newH2+7 reusedH1; replay14 arrays,0 clustering fits khi
  xuất báo cáo;{len(checks)} brute-force checks;{len(protected)} protected hashes
  verified. H2k2 R0=0.144557,R1=0.167594,history eta²=0.020643.
- Giới hạn: chưa confirmation/official-validation fit, chưa new-model stability,
  không test. peakRSS trong runtime.json chỉ là stage ghi cuối; không báo là
  maximum toàn pipeline. I/O timing riêng:not applicable; figure mới:not applicable.
"""
    log.write_text(log.read_text(encoding="utf-8").rstrip() + entry, encoding="utf-8")
    print("Plan01B reports published;14 predictions replayed;0 clustering fits.")


if __name__ == "__main__":
    main()
