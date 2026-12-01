"""Export selection figures and a reviewable locked Tier2 handoff; never execute Tier2."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import pandas as pd

from full12_tier1_engine import read_json
from full12_weighting_io import checksum
from instacart_mining.visualization.full12_selection import (
    plot_global_ablation,
    plot_group_diagnostics,
    plot_prefix_differences,
    plot_tradeoffs,
)
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / "artifacts/full12_feature_weighting/selection"
START = "<!-- full12-tier2-selection:start -->"
END = "<!-- full12-tier2-selection:end -->"


def main() -> None:
    """Publish factual measurements separately from explicit research design decisions."""
    started = perf_counter()
    measurement = read_json(DIRECTORY / "measurement_manifest.json")
    adaptive = read_json(DIRECTORY / "adaptive_manifest.json")
    rules = read_json(DIRECTORY / "tier2_selection_rules.json")
    if rules["rules_code_sha256"] != checksum(
        ROOT / "src/instacart_mining/weighting/tier2_rules.py"
    ):
        raise ValueError("Selection rule implementation changed after locking.")
    if rules["adaptive_manifest_sha256"] != checksum(DIRECTORY / "adaptive_manifest.json"):
        raise ValueError("Adaptive schedule changed after locking.")
    metrics = pd.read_csv(ROOT / "artifacts/full12_feature_weighting/tier1/metrics.csv")
    variance = pd.read_csv(DIRECTORY / "intragroup_pca_variance.csv")
    paired = pd.read_csv(DIRECTORY / "feature_ablation_pairs.csv")
    correlation = pd.read_csv(DIRECTORY / "correlation_raw_spearman.csv", index_col=0)
    prefix = pd.read_parquet(
        ROOT / "artifacts/full12_feature_weighting/pilot/truncated_history_features.parquet"
    )
    figure_dir = ROOT / "docs/figures"
    builders = {
        "full12_intragroup_diagnostics": lambda: plot_group_diagnostics(correlation, variance),
        "full12_global_ablation": lambda: plot_global_ablation(paired),
        "full12_reference_tradeoffs": lambda: plot_tradeoffs(metrics, rules["anchor_k"]),
        "full12_prefix_differences": lambda: plot_prefix_differences(prefix),
    }
    figures = {}
    for name, build in builders.items():
        fig = build()
        paths = []
        for extension in ("pdf", "png"):
            path = figure_dir / f"fig_{name}.{extension}"
            with plt.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
                fig.savefig(
                    path,
                    dpi=300,
                    metadata={"Creator": "Instacart Tier1 selection"}
                    if extension == "pdf"
                    else None,
                )
            paths.append(str(path.relative_to(ROOT)))
        figures[name] = {
            "paths": paths,
            "width_mm": float(fig.get_size_inches()[0] * 25.4),
            "height_mm": float(fig.get_size_inches()[1] * 25.4),
            "hashes": {name: checksum(ROOT / name) for name in paths},
        }
        plt.close(fig)
    save_json(
        DIRECTORY / "figure_manifest.json",
        {
            "figures": figures,
            "code_sha256": checksum(
                ROOT / "src/instacart_mining/visualization/full12_selection.py"
            ),
            "scientific_questions": [
                "How much within-group variation is one PCA direction?",
                "How do matched ablations change same-space quality and history association?",
                "How do global representations trade fixed-reference quality against history?",
                "How are raw-unit prefix differences distributed across the fixed cohort?",
            ],
            "n_inner_fit": 115476,
            "n_inner_screen": 28870,
            "n_scoring": 5000,
            "prefix_cohort": 35425,
            "p_values": None,
            "multiple_testing": "not applicable",
        },
    )

    tier1 = ROOT / "artifacts/full12_feature_weighting/tier1"
    pilot = ROOT / "artifacts/full12_feature_weighting/pilot"
    state = read_json(tier1 / "execution_state.json")
    previous = read_json(pilot / "execution_budget.json")
    spent = (
        previous["preflight_measurements"]["stage_timings_seconds"]["total_preflight"]
        + previous["pilot_measurements"]["total_elapsed_seconds_model_phase"]
        + state["elapsed_seconds"]
        + measurement["elapsed_seconds"]
    )
    cost = metrics.copy()
    cost["cost"] = cost[
        [
            "fit_seconds",
            "predict_seconds",
            "posterior_seconds",
            "scoring_seconds",
            "checkpoint_io_seconds",
        ]
    ].sum(axis=1)
    km_max = cost.loc[cost.algorithm.eq("KMeans")].groupby("k")["cost"].max()
    adaptive_seconds = sum(
        km_max[spec["k"]] for spec in adaptive["runs"] if spec["status"] == "not_run"
    )
    gmm = cost.loc[cost.algorithm.eq("GMM") & cost.k.eq(rules["anchor_k"])]
    confirmation_seconds = 65 * max(float(gmm.cost.max()), float(km_max[rules["anchor_k"]])) * 1.25
    job_times = [read_json(path) for path in (tier1 / "jobs").glob("*.result.json")]
    distance_seconds = max(
        float(row.get("native_distance_creation_seconds", 0)) for row in job_times
    )
    representation_count = len({spec["feature_set_id"] for spec in adaptive["runs"]})
    cache_seconds = (representation_count + 65 + 22) * distance_seconds
    elapsed_publication = perf_counter() - started
    ledger = {
        "status": "estimated_not_executed",
        "source": "observed Tier1 maximum per-k costs",
        "measured_prior_execution_seconds": spent + elapsed_publication,
        "remaining_initial_4h_seconds": 4 * 3600 - spent - elapsed_publication,
        "new_adaptive_fit_count": adaptive["new_adaptive_fits_required"],
        "confirmation_and_resampling_fit_ceiling": 65,
        "new_fit_ceiling_before_later_reuse": adaptive["new_adaptive_fits_required"] + 65,
        "adaptive_model_predict_score_io_estimate_seconds": adaptive_seconds,
        "confirmation_resample_scenario_seconds": confirmation_seconds,
        "distance_scenario_seconds": cache_seconds,
        "total_scenario_seconds": adaptive_seconds + confirmation_seconds + cache_seconds,
        "caveats": [
            "Runtime is an extrapolated scenario, not an upper bound or guarantee.",
            "All65 confirmation/resample calls use the observed worst same-k cost x1.25.",
            f"{representation_count} adaptive representations plus65 native spaces "
            "and22 reference spaces are charged.",
            "Worker launch, source validation and unobserved convergence costs may add time.",
            "Final confirmation canonical keys and compatible legacy reuse remain conditional.",
        ],
        "distance_cache_limit_bytes": 2 * 1024**3,
        "RAM_fraction_limit": 0.6,
        "tier2_started": False,
    }
    save_json(DIRECTORY / "tier2_execution_estimate.json", ledger)
    candidate_table = ["| ID | n | Feature list đã khóa | Câu hỏi |", "|---|---:|---|---|"]
    for row in adaptive["candidates"]:
        candidate_table.append(
            f"| {row['id']} | {len(row['features'])} | "
            + ", ".join(f"`{feature}`" for feature in row["features"])
            + f" | {row['question']} |"
        )
    pc1 = variance.loc[variance.component.eq(1)].set_index("group").explained_variance_ratio
    reorder_correlation = correlation.loc["reorder_rate", "recent_reorder_rate"]
    baseline_id = rules["fixed_roles"]["S1"]["run_id"]
    baseline = metrics.loc[metrics.run_id.eq(baseline_id)].iloc[0]
    representative = rules["fixed_roles"]["S3"]
    rate_comparison = paired.loc[paired.label.eq("LOFO_drop_recent_reorder_rate") & paired.k.eq(2)]
    km_rate_delta = rate_comparison.loc[
        rate_comparison.algorithm.eq("KMeans"), "delta_s_common"
    ].iloc[0]
    gmm_rate_delta = rate_comparison.loc[
        rate_comparison.algorithm.eq("GMM"), "delta_s_common"
    ].iloc[0]
    doc = f"""# Tier 2 — adaptive và quy tắc shortlist đã khóa

Trạng thái: đã phân tích Tier1 và khóa thiết kế; **chưa fit Tier2**.
File máy đọc: `artifacts/full12_feature_weighting/selection/adaptive_manifest.json`
và `tier2_selection_rules.json`. Code quy tắc:
`src/instacart_mining/weighting/tier2_rules.py`.

## 1. Phạm vi và bằng chứng đã chạy

Mục tiêu vẫn là phân biệt phong cách mua hàng theo các khía cạnh đã thống nhất.
Full12 W0 là baseline. Correlation/PCA chỉ dùng inner-fit115.476 khách; phép đo
clustering dùng nhãn inner-screen28.870 và mẫu scoring5.000 đã khóa.
Không xem validation/test trong bước này. Prefix reliability dùng cohort train
35.425 khách đã khóa; prefix20 là reference, không phải ground truth.

Đã tính:25 tập con nội nhóm,175 phân hoạch full-group reference; geometry trên
toàn12.497.500 cặp không thứ tự của cùng5.000 khách;144 paired ablations
(126 K-means và18 GMM); profile raw/context/31 tỷ lệ giờ-ngày cho99 cấu hình
global tại k=2; BSS/eta² của12 feature trên R0. Không có clustering fit mới;
5 PCA fit không whitening phục vụ chẩn đoán, không thay input clustering.

PC1 variance: G1={pc1["G1"]:.2%}, G2={pc1["G2"]:.2%},
G4={pc1["G4"]:.2%}, G5={pc1["G5"]:.2%}. G3 một biến nên100% là hiển nhiên.

## 2. Quyết định ứng viên theo khía cạnh

- G1: mean_gap và gap_iqr cung cấp thông tin khác nhau. Core giữ cả hai;
  A11/A12 bỏ từng biến trên cùng nền. Không coi tương quan thấp là bằng chứng
  tự động phải giữ hoặc điểm1D cao là bằng chứng có phân khúc rời rạc.
- G2: core giữ mean_basket/basket_iqr. Trend có thông tin hình học riêng,
  đồng thời thay đổi mạnh theo horizon; A02 thêm riêng trend, A16 bỏ trend
  cùng recent trên nền rộng. Không kết luận prefix disagreement là lỗi đo thuần túy.
- G3: distinct tích lũy theo lịch sử. Giữ ở phần lớn ứng viên, có A10/A18
  không dùng distinct. Tăng distinct từ5 lên20 đơn không phải sai số đo thuần túy.
- G4: Spearman reorder–recent trên inner-fit={reorder_correlation:.4f}.
  Jaccard được giữ trong core như phép đo thành phần giỏ; A03/A04/A07 kiểm tra
  thêm từng rate/cả hai. Geometry Spearman của reorder+Jaccard và recent+Jaccard
  với full-group lần lượt0,9547 và0,9712; không mặc định ba biến tương đương.
  A19/A20 giữ các đối chứng LOFO có kết quả tốt tại k=2 trên nền Full12.
  Hiệu ứng không đồng nhất theo thuật toán: bỏ recent có delta common-space
  Silhouette tại k2 là {km_rate_delta:+.6f} với K-means và {gmm_rate_delta:+.6f}
  với GMM full. Không suy kết quả screening K-means là tối ưu cho GMM.
- G5: daytime và concentration mô tả hai tính chất khác nhau. A05/A06/A08
  kiểm tra thêm từng concentration/cả hai, A09/A18 là các đối chứng nền rộng.
  Concentration không bị loại vĩnh viễn chỉ vì liên hệ với n_orders.

Đây là giả thuyết biểu diễn. Core7 là mốc đối chiếu cho matched additions,
không phải bộ feature đã được công nhận tốt nhất. Các tập không có G3 phải
được ghi rõ thiếu đầu vào diversity khi diễn giải, không gọi là giữ đủ năm nhóm.

## 3. Danh sách đóng cho adaptive screening

{chr(10).join(candidate_table)}

Chạy mỗi tập với W0 và **active-group W4**, K-means k2..8, seed42, cùng
inner split và5.000 scoring IDs. M3a/M3b cùng tập cột; không scale lại sau
weights. Không thêm tập, alpha hoặc GMM grid sau khi xem kết quả Tier2.

Manifest có **{adaptive["unique_adaptive_configurations"]} cấu hình canonical**;
**{adaptive["reusable_tier1_configurations"]} cấu hình W0 tái sử dụng Tier1**
(A09,A18,A19,A20 ×7k), còn **{adaptive["new_adaptive_fits_required"]} fit adaptive mới**.
Điều kiện reuse gồm IDs, scaler, transform, weights, hyperparameters và versions;
chỉ metadata tên stage/label khác không làm fit thành thí nghiệm mới.

## 4. Anchor và tiêu chí sàng lọc

Khóa **k={rules["anchor_k"]}** cho bảng confirmation chính để đối chiếu representation
và thuật toán ở cùng k. Anchor lấy từ Full12 W0 có S_R0 cao nhất trong grid
Tier1; tie bằng S_R1 rồi k nhỏ hơn. S_R0(k2)=0,171318 và S_R0(k3)=0,170490;
độ chênh nhỏ từ một seed không chứng minh k2 tối ưu. Adaptive vẫn chạy đủ k2..8;
các k khác được báo riêng, không tự thay anchor sau khi thấy Tier2.

Eligibility: complete, hội tụ, R0/R1/history hữu hạn, không có cụm rỗng.
Không tự đặt ngưỡng kích thước cụm nghiệp vụ hoặc ngưỡng Silhouette phổ quát.
Ghi đầy đủ cluster sizes; cụm nhỏ không tự được coi là hữu ích.

Pareto **riêng từng thuật toán và từng k** trên: S_R0↑, S_R1↑,
eta² history↓, số feature↓, tỷ trọng cụm nhỏ nhất↑. Không cộng thành một score.
ARI tái hiện baseline và PC1 variance không được tối đa hóa như ground truth.
Reliability/profile dùng để giải thích bằng chứng và rủi ro, không biến thành
một hệ số loại feature tùy ý. Không dùng BIC giữa các feature/scale khác nhau.

## 5. Shortlist — tối đa năm cấu hình tổng cộng

| Slot | Vai trò | Cấu hình |
|---|---|---|
| S1 | M0 baseline | Full12 W0, K-means k2 |
| S2 | M1 weighting | Full12 W4, K-means k2 |
| S3 | M2 gọn | Representative5_35, W0, K-means k2 |
| S4 | M3 adaptive | Chọn theo quy tắc dưới, k2; chưa có kết quả để điền input |
| S5 | Cặp thuật toán chính | GMM full k2, cùng feature/weights với input chính |

S3: {", ".join(representative["features"])}. Nó thuộc Pareto của54
Representative5 tại k2; khóa ưu tiên S_R1 rồi S_R0, history thấp hơn,
min-cluster share cao hơn và ID. R1 ưu tiên ở vai trò **đối chứng cân bằng nhóm**,
không được coi là chuẩn chân lý hoặc chiến thắng chung cuộc.
S3 kiểm tra giả thuyết một biến/nhóm; gap_iqr không thay được mọi ý nghĩa của
mean_gap, hour_concentration không thay được thời điểm ban ngày. Không gọi S3
bảo toàn toàn bộ tính chất con của năm khía cạnh; profile đã giữ các biến bị bỏ.

Để chọn S4, chỉ xét adaptive Pareto tại k2. Một ứng viên được gọi là
**observed baseline dominator** nếu S_R0≥S1, S_R1≥S1, eta² history≤S1 và
có ít nhất một cải thiện ở các metric đó hoặc giảm số feature. So với S1:
S_R0={baseline["scoring_R0.silhouette_mean"]:.9f},
S_R1={baseline["scoring_R1.silhouette_mean"]:.9f},
eta²={baseline["history_eta_squared_log1p_n_orders"]:.9f}.

Trong nhóm đạt điều kiện, ưu tiên: ít feature nhất → min-cluster share lớn
nhất → S_R0 cao nhất → S_R1 cao nhất → history thấp nhất → W0 trước W4 → ID.
Điều kiện này là screening mô tả với margin0; epsilon1e-12 chỉ xử lý số học,
**không phải kiểm định non-inferiority/equivalence hoặc bằng chứng có ý nghĩa thống kê**.

Nếu có dominator: S4 là adaptive input chính; S5 dùng cùng feature/weights/k.
Nếu không: input chính vẫn Full12 W0; S5 dùng Full12 W0; S4 chỉ là diagnostic
adaptive Pareto tốt nhất theo S_R0, S_R1, history, số chiều, balance, W0, ID.
Không nới điều kiện sau khi xem kết quả để bắt buộc có adaptive winner.

GMM full k2 được khóa từ baseline GMM cùng k trong Tier1; không grid-search
GMM trên adaptive rồi vượt trần. Không gọi đây là GMM tối ưu trên bộ adaptive.
S4/S5 phải được bind từ code quy tắc, xuất canonical keys và dedup **trước**
confirmation. Không giả vờ đã biết input của hai slot này khi adaptive chưa chạy.

## 6. Confirmation, stability và giới hạn

- Tối đa5 cấu hình × seed42/43/44 =15 fit, scaler/model fit official train;
  predict official validation. Dùng sample validation5.000 hiện có, đúng thứ tự/hash.
- Tối đa5 ×10 resamples =50 fit. Mỗi mẫu floor(0,8×144.346)=115.476 khách,
  không hoàn lại; default_rng(seed).permutation(sorted train IDs), sampling
  seed42..51, model seed42 cố định; cùng membership cho mọi cấu hình.
- Scaler/PCA có tham số và model fit riêng mỗi resample; predict cùng validation.
  Không dùng scaler full-train cho resample. Báo ARI/NMI, profile và cluster-size
  variability; phân biệt initialization với resampling. Không suy CI từ ba cặp seed.
- Bảng so sánh thuật toán chính ghép S5 với S4 nếu có dominator, ngược lại ghép
  S5 với S1: cùng feature, weights, k, fit IDs và eval IDs. N_init/hyperparameters
  giữ theo manifest; không chọn lại input/k/covariance dựa vào validation.
- Max345 fit danh nghĩa; với reuse adaptive hiện tại, **max317 fit mới** trước
  các reuse confirmation/resampling có thể xác minh sau. Đây không phải số fit
  thực tế đã chạy. Số confirmation canonical chính xác chưa thể biết trước khi bind S4/S5.
- Scenario thời gian từ Tier1: {ledger["total_scenario_seconds"] / 60:.1f} phút;
  ngân sách4h còn khoảng{ledger["remaining_initial_4h_seconds"] / 3600:.2f}h theo các
  stage đã đo. Không phải upper bound runtime; launch/IO/convergence mới có thể tăng.
- Distance cache2GiB, process-tree RSS guard60% RAM, một worker ban đầu;
  không tự cấp thêm4h hoặc cắt grid/n_init/mẫu để đáp ứng ngân sách.
- Chưa fit Tier2/Tier3; không dùng test. Final feature selection và số cụm tối ưu
  chưa được kết luận. Validation đã được xem ở nghiên cứu37 model trước,
  không tuyên bố đây là holdout hoàn toàn chưa từng được quan sát.

## 7. Artifact và tái tạo

Các CSV trong `artifacts/full12_feature_weighting/selection/` lưu correlation,
PCA variance/loadings,25 geometry metrics,175 full-group comparisons,144
common-pair comparisons, Pareto theo k, raw/context/profiling và BSS.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
  .venv/bin/python src/analyze_full12_tier1_selection.py
.venv/bin/python src/lock_full12_tier2_spec.py
MPLCONFIGDIR=/tmp/instacart-selection-mpl \\
  .venv/bin/python src/publish_full12_tier2_selection.py
```

Các lệnh trên không gọi KMeans.fit hoặc GaussianMixture.fit. Script measurement
khóa cả hai hàm fit để kiểm tra điều đó; PCA được phép như mô tả ở mục1.
Code quy tắc và manifest phải giữ nguyên trong khi chạy Tier2; thay đổi cần
revision có lý do, không sửa sau khi xem kết quả rồi vẫn gọi là specification cũ.
"""
    plan_path = ROOT / "docs/plans/full12_tier2_locked_spec.md"
    plan_path.write_text(doc, encoding="utf-8")
    old_plan = ROOT / "docs/plans/full12_representative_feature_weighting_plan.md"
    original = old_plan.read_text(encoding="utf-8")
    pointer = (
        "> Quy tắc adaptive/shortlist hiện hành: "
        "[Tier2 locked specification](full12_tier2_locked_spec.md). "
        "Đã phân tích Tier1; chưa fit Tier2.\n\n"
    )
    if pointer not in original:
        first, rest = original.split("\n\n", 1)
        old_plan.write_text(first + "\n\n" + pointer + rest, encoding="utf-8")

    measured_pc = ", ".join(f"{group}={value:.6f}" for group, value in pc1.items())
    section = f"""{START}
### 25.4. Phân tích Tier 1 và specification adaptive/shortlist

Correlation/PCA fit trên inner-fit115.476; profile/ARI trên inner-screen28.870;
reference Silhouette trên cùng5.000 scoring IDs. Không đánh giá validation/test.
25 tập con,175 phân hoạch nội nhóm và144 common-pair comparisons
(126 K-means,18 GMM). Geometry dùng toàn12.497.500 cặp của5.000 khách;
PC1 explained variance ratio: {measured_pc}. G3 có một biến.

Spearman reorder–recent raw inner-fit: {correlation.loc["reorder_rate", "recent_reorder_rate"]:.6f}.
Geometry Spearman G4: reorder+Jaccard=0,9547, recent+Jaccard=0,9712.
Các giá trị không là kiểm định giả thuyết hoặc feature importance độc lập.
Bỏ recent tại k2: delta S_common K-means={km_rate_delta:+.6f},
GMM full={gmm_rate_delta:+.6f}; cùng thuật toán/k/seed trong mỗi cặp.

Measurement: {measurement["elapsed_seconds"]:.2f}s;
peak RSS{measurement["process_tree_memory"]["peak_process_tree_rss_gib"]:.3f}GiB,
0 clustering fit mới;5 PCA fits không whitening. Profile chứa12 raw scalars,
4 context,31 tỷ lệ và99 cấu hình global tại k2.

Specification:20 adaptive sets × W0/W4 ×7k=280 canonical configs;
28 reuse Tier1,252 adaptive fits mới chưa chạy. Confirmation tối đa15 và
resampling tối đa50; max317 fit mới trước reuse confirmation/resampling.
Anchor confirmation k2. Ba slot đã bind: Full12W0 KMeans, Full12W4 KMeans,
Representative5_35 KMeans. Hai slot adaptive/GMM được bind theo quy tắc sau adaptive.

![Within-group correlations and PC1](figures/fig_full12_intragroup_diagnostics.png)

Correlation Spearman raw; PCA trên E3/StandardScaler inner-fit, n=115.476.
G3 một chiều; PC1=100% không cung cấp phép chọn giữa nhiều feature.

![Matched ablations](figures/fig_full12_global_ablation.png)

Điểm K-means:7 giá trị k2..8, median/IQR mô tả theo k; GMM full:k2.
Delta so Full12 cùng thuật toán/k/seed; common reference là các cột giữ lại
của từng cặp. Không có p-value hoặc CI; không xếp hạng các common spaces khác nhau.

![Fixed-reference tradeoffs](figures/fig_full12_reference_tradeoffs.png)

K-means k2, n_scoring=5.000 và n_history=28.870;77 global representations,
gồm Full12W0, W1–W4,54 Representative5 và18 global ablations.

![Prefix difference distributions](figures/fig_full12_prefix_differences.png)

ECDF delta prefix5/10 trừ prefix20 trên cùng35.425 khách official train≥20 đơn;
trục x dùng đơn vị gốc từng feature. Prefix20 là reference; không tách riêng
tác động lượng lịch sử, thay đổi thời gian và tính tích lũy.

Nguồn và thiết kế: `artifacts/full12_feature_weighting/selection/`,
`docs/plans/full12_tier2_locked_spec.md`. Chưa fit Tier2/Tier3 hoặc chọn feature cuối.
{END}

"""
    report = ROOT / "docs/report.md"
    before = report.read_text(encoding="utf-8")
    if START in before:
        left, rest = before.split(START, 1)
        _, right = rest.split(END, 1)
        after = left + section.rstrip() + right
    else:
        after = before.replace("## 26. File sinh ra", section + "## 26. File sinh ra", 1)
    report.write_text(after, encoding="utf-8")
    if after != before:
        stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%Y-%m-%d %H:%M")
        log = f"""\n## {stamp} GMT+07:00 — Tier1 evidence và khóa quy tắc Tier2

- Report:mục25.4, correlation/PCA,geometry,matched ablations,profiles và4 figure pairs.
- Lệnh:OMP4/OPENBLAS1/MKL1 `.venv/bin/python src/analyze_full12_tier1_selection.py`;
  `.venv/bin/python src/lock_full12_tier2_spec.py`;
  MPLCONFIGDIR=/tmp/instacart-selection-mpl
  `.venv/bin/python src/publish_full12_tier2_selection.py`.
- Input/source:Tier1 và pilot artifacts; raw/profile caches kiểm tra hash;
  measurement_manifest.json lưu chữ ký/source và output hashes. Dữ liệu gốc không ghi.
- Tham số/seed:giữ inner IDs/scoring5.000 seed42; PCA inner-fit không whitening;
  all-pairs12.497.500;common-pair đúng thuật toán/k/seed/weights;
  descriptive only,không kiểm định/p-value/multiple testing.
- Output:artifacts/full12_feature_weighting/selection/;docs/plans/full12_tier2_locked_spec.md;
  docs/figures/fig_full12_{{intragroup_diagnostics,global_ablation,reference_tradeoffs,prefix_differences}}.pdf/.png;
  docs/report.md và docs/execution-log.md.
- Số liệu:25 subsets/175 intra-group partitions/144 ablation pairs/99 profiles;
  measurement{measurement["elapsed_seconds"]:.2f}s,RSS{measurement["process_tree_memory"]["peak_process_tree_rss_gib"]:.3f}GiB;
 0 clustering fit mới,5 PCA fits. Adaptive280 canonical,28 reuse,252 new chưa chạy;
 5 slots confirmation,3 đã bind/2 theo quy tắc;max317new trước later reuse.
- Phương pháp:khóa anchor k2 và Pareto/margin0/tie-break trước Tier2;
  primary KMeans/GMM dùng cùng input/weights/k;không tuyên bố k2 tối ưu hoặc equivalence.
  Các quy tắc dựa trên Tier1 là exploratory;không gọi preregistered trước Tier1.
- Phạm vi:chưa fit Tier2/Tier3;không dùng validation/test cho selection này;
  các quyết định/rationale đặt ngoài factual report. QA figure/test cuối ghi bổ sung sau kiểm tra.
"""
        with (ROOT / "docs/execution-log.md").open("a", encoding="utf-8") as stream:
            stream.write(log)
    print(f"Published locked Tier2 specification: {plan_path}")


if __name__ == "__main__":
    main()
