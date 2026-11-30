"""Regenerate the pilot checkpoint report from saved artifacts without fitting models."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from full12_weighting_io import checksum
from run_full12_weighting_pilot import _write_summary

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/full12_feature_weighting/pilot"
START = "<!-- full12-weighting-pilot:start -->"
END = "<!-- full12-weighting-pilot:end -->"


def main() -> None:
    """Correct the forecast accounting and publish the saved pilot checkpoint."""
    budget_path = OUTPUT / "execution_budget.json"
    budget = json.loads(budget_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(OUTPUT / "pilot_metrics.csv")
    if len(metrics) != 10 or not metrics["converged"].all():
        raise ValueError("Expected exactly ten completed, converged pilot runs.")
    for checkpoint in (OUTPUT / "runs").glob("*/checkpoint.json"):
        saved = json.loads(checkpoint.read_text(encoding="utf-8"))
        for name, digest in saved["outputs"].items():
            if checksum(checkpoint.parent / name) != digest:
                raise ValueError(f"Checkpoint payload differs: {checkpoint.parent / name}")

    projection = budget["projection"]
    preflight = budget["preflight_measurements"]["stage_timings_seconds"]["total_preflight"]
    projection["tier1_known_preprocessing_seconds"] = preflight
    total = sum(
        projection[name]
        for name in (
            "tier1_known_preprocessing_seconds",
            "tier1_kmeans_714_fit_predict_scoring_io_seconds",
            "tier1_gmm_46_fit_predict_scoring_io_seconds",
            "tier1_102_representation_distance_build_seconds",
        )
    )
    projection["tier1_projected_total_seconds"] = total
    projection["tier1_projected_total_hours"] = total / 3600
    projection["tier1_plus_tier2_upper_bound_seconds"] = (
        total + projection["tier2_upper_bound_projected_seconds"]
    )
    projection["tier1_projection_within_four_hours"] = (
        total <= projection["initial_four_hour_budget_seconds"]
    )
    budget["report_finalization"] = {
        "script_sha256": checksum(Path(__file__)),
        "fit_producer_code_hash_preserved": True,
        "model_checkpoints_modified": False,
        "reason": "Use full measured preflight duration; regenerate summary after path fix.",
        "automatic_resume_after_reporting_code_revision_verified": False,
        "verification": {
            "pytest_passed": 69,
            "ruff_src_tests": "passed",
            "compileall_src": "passed",
            "checkpoint_payload_hashes": "10/10 passed",
            "parent_saved_model_predictions_match_saved_labels": "10/10 passed",
            "parent_original_four_artifact_hashes": "unchanged",
        },
    }
    budget_path.write_text(json.dumps(budget, indent=2) + "\n", encoding="utf-8")
    _write_summary(OUTPUT, budget, metrics)
    limitations = """
## Protocol checks and remaining decisions

- All 12 raw feature definitions are preserved. Eleven use the order cache;
  cumulative distinct_products requires the prior-items pass. The same 35,425
  official-train customers are evaluated at prefix 5/10/20. Prefix20 is a
  reference, not ground truth; recent eligibility is 4/5/5 orders respectively.
- Prefix differences combine history length and possible behavioral change over
  time. distinct_products is cumulative by definition. This protocol does not
  separately identify those causes. The Parquet retains the paired feature
  values; feature_reliability.csv contains Spearman and signed/absolute
  difference quantiles, medians and IQRs.
- Pilot k=3 timings do not establish runtimes for every k or GMM covariance.
  Tied/spherical covariance and feature-ablation GMM timings are extrapolated.
  Tier2 time is a scenario at the fit-count ceiling, not a guaranteed time bound.
- The adaptive feature sets, Pareto/tie-breaking rules and final shortlist must
  be specified before their selection is run. No final feature set was selected.
- The 2 GiB distance-cache and 60% RAM limits passed this pilot. The projected
  workload fits the initial four-hour budget under the recorded assumptions;
  full-batch peak RAM and convergence have not been measured.
- Fit producer hashes and ten checkpoint payloads are preserved. Reporting code
  changed after fitting; automatic CLI resume across that code revision has not
  been validated. Canonical configurations and payload hashes remain available
  for explicit compatibility checking before promoting artifacts into a batch.
- Validation/test evaluation, Tier1 remainder, Tier2 and Tier3 were not run.

Verification: 69 tests passed; Ruff and compileall passed. Parent independently
verified all ten saved-model predictions and payload hashes; the four existing
feature/baseline artifacts retained their hashes.
"""
    with (OUTPUT / "summary.md").open("a", encoding="utf-8") as stream:
        stream.write(limitations)

    memory = budget["pilot_measurements"]
    reliability = budget["reliability_cache"]
    rows = [
        START,
        "### 25.1. Full12 weighting — pilot trên inner train",
        "",
        "Cấu hình: E3, StandardScaler fit trên inner-fit; seed 42; k=3; "
        "K-means n_init=10; GMM n_init=5. Có 8 K-means và 2 GMM (full, diag). "
        "Official train: 144.346 khách; inner-fit: 115.476; inner-screen: 28.870; "
        "mẫu scoring cố định: 5.000. Validation và test không được đánh giá.",
        "",
        "Reliability: cùng 35.425 khách official train có ít nhất 20 đơn prior, "
        "tính lại 12 feature tại prefix 5/10/20; prefix20 là mốc tham chiếu. "
        "recent_reorder_rate dùng tương ứng 4/5/5 đơn hợp lệ gần nhất, loại đơn đầu. "
        "11 feature dùng order cache; distinct_products dùng một lượt prior-items "
        "cho mỗi lần build cache. Parquet có 106.275 hàng, kiểm tra round-trip bằng nhau.",
        "",
        "Prior-items: 32.434.489 dòng, 33 chunk; 7.234.103 dòng thuộc cohort trong "
        "20 đơn đầu; 64 partition. Trên 2.036 khách có đúng 20 đơn, sai khác tuyệt đối "
        "lớn nhất giữa prefix20 và cache feature cũ cho 11 feature là 0.",
        "",
        "| Phép đo | Giá trị |",
        "|---|---:|",
        f"| Tiền xử lý/cache, tổng đo thực tế | {preflight:.2f} s |",
        f"| Model phase, tổng đo thực tế | {memory['total_elapsed_seconds_model_phase']:.2f} s |",
        "| Hội tụ | 10/10 |",
        f"| Peak process-tree RSS, lấy mẫu 0,25 s | "
        f"{memory['end_to_end_process_tree_peak_rss_bytes'] / 1024**3:.3f} GiB |",
        f"| Peak distance cache hoạt động | "
        f"{memory['distance_cache_peak_active_bytes'] / 1024**3:.3f} GiB |",
        "| Giới hạn distance cache | 2 GiB |",
        "| Giới hạn RSS / RAM hệ thống | 60% |",
        f"| RSS đo được / RAM hệ thống | "
        f"{memory['process_tree_peak_fraction_of_total'] * 100:.2f}% |",
        "",
        "| Ma trận | Số lượt fit | Trạng thái |",
        "|---|---:|---|",
        "| Tier 1 trước deduplication | 768 | Manifest |",
        "| Tier 1 duy nhất | 760 (714 K-means, 46 GMM) | 10 pilot hoàn thành; 750 còn lại |",
        "| Tier 2 | Tối đa 345 | Chưa khóa adaptive/shortlist; 0 lượt chạy |",
        "| Tier 3 | 0 | Chưa chạy |",
        "",
        f"Dự báo theo giả định trong execution_budget.json: toàn Tier 1 "
        f"{total / 60:.2f} phút; kịch bản Tier 2 tại trần lượt fit "
        f"{projection['tier2_upper_bound_projected_seconds'] / 60:.2f} phút. "
        "Chỉ đo trực tiếp k=3 và GMM full/diag; các cấu hình còn lại được ngoại suy.",
        "",
        "Artifact: `artifacts/full12_feature_weighting/pilot/summary.md`, "
        "`experiment_manifest.json`, `execution_budget.json`, `pilot_metrics.csv`, "
        "`feature_reliability.csv`, `truncated_history_features.parquet`. "
        f"Parquet: {reliability['output_bytes']:,} bytes. Các metric theo model và "
        "phân vị sai khác theo feature nằm trong CSV. Chưa chốt bộ feature cuối.",
        END,
    ]
    report_path = ROOT / "docs/report.md"
    report = report_path.read_text(encoding="utf-8")
    section = "\n".join(rows) + "\n\n"
    if START in report:
        left, rest = report.split(START, 1)
        _, right = rest.split(END, 1)
        report = left + section.rstrip() + right
    else:
        report = report.replace("## 26. File sinh ra", section + "## 26. File sinh ra", 1)
    report_path.write_text(report, encoding="utf-8")

    log_path = ROOT / "docs/execution-log.md"
    log = log_path.read_text(encoding="utf-8")
    step = "Full12 weighting pilot checkpoint"
    if f"— {step}" not in log:
        stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M")
        log += f"""\n## {stamp} GMT+07:00 — {step}

- Report: mục 25.1, protocol prefix, cohort, cache, thời gian và execution matrix.
- Lệnh: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python
  src/prepare_full12_weighting_inputs.py`; cùng biến môi trường chạy
  `src/run_full12_weighting_pilot.py`; `.venv/bin/python
  src/finalize_full12_weighting_pilot.py` xuất báo cáo từ checkpoint, không fit lại.
- Input/source: artifacts/customer_style_features.csv, customer_prior_order_features.csv,
  customer_split.csv; data/order_products__prior.csv; config/project.toml.
  Hash nguồn/producer trong manifest.
- Tham số/seed: seed42; inner80/20 trong official train; E3/StandardScaler inner-fit-only;
  prefix5/10/20 cùng cohort train≥20; recent tối đa5 đơn hợp lệ;
  8 K-means và2 GMM k3; scoring5.000.
- Output: artifacts/full12_feature_weighting/pilot/; docs/report.md; docs/execution-log.md.
  Hình mới: not applicable.
- Số liệu: 10/10 hội tụ; preflight{preflight:.3f}s,
  model phase{memory['total_elapsed_seconds_model_phase']:.3f}s;
  peak RSS{memory['end_to_end_process_tree_peak_rss_bytes']}B;
  peak distance cache{memory['distance_cache_peak_active_bytes']}B;
  cohort35.425, prefixrows106.275; Tier1 canonical760, còn750; Tier2 trần345, chưa chạy.
- Kiểm tra: 69 pytest passed, Ruff và compileall passed; parent kiểm tra10 hash checkpoint,
  dự đoán từ model khớp nhãn, cohort đúng; bốn artifact cũ giữ hash.
  Summary được tái tạo sau lỗi ghép đường dẫn; dự báo sửa dùng đủ preflight26,179s.
  Không sửa producer hash/checkpoint; automatic resume qua reporting revision chưa xác thực.
- Phạm vi: không chạy batch/Tier2/Tier3, không đánh giá validation/test, chưa chọn bộ feature cuối.
  Dự báo có ngoại suy k/covariance; các quyết định adaptive/shortlist vẫn mở.
"""
        log_path.write_text(log, encoding="utf-8")
    print(f"Checkpoint written: {OUTPUT / 'summary.md'}")


if __name__ == "__main__":
    main()
