"""So sánh FP-Growth và Apriori trên cùng dữ liệu giỏ hàng.

Với mỗi số đơn mẫu và mỗi min_support, chạy hai thuật toán; mỗi lần chạy trong
một tiến trình riêng có giới hạn bộ nhớ ảo cấp thêm (RLIMIT_AS) và thời gian
(vượt giới hạn thì ghi trạng thái out_of_memory / timeout thay vì làm treo máy). Đo:
  time_s       thời gian khai phá (không tính đọc dữ liệu)
  memory_mb    RAM tăng thêm trong lúc khai phá (VmHWM − VmRSS lúc bắt đầu, Linux);
               trước khi lấy mốc, heap đã giải phóng được trả lại hệ điều hành
               (malloc_trim) để vùng nhớ kế thừa từ tiến trình cha không che phần tăng thêm
  itemsets     số tập phổ biến theo kích thước
Khi cả hai cùng chạy xong: kiểm tra hai thuật toán cho cùng tập phổ biến và support.

Output: docs/rules_benchmark.json, docs/figures/fig_rules_benchmark.pdf/.png
Chạy: .venv/bin/python src/benchmark_rules.py
"""

from __future__ import annotations

import ctypes
import gc
import json
import multiprocessing as mp
import queue
import resource
import time
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd

from instacart_mining.features.transactions import (
    build_basket_matrix,
    product_order_counts,
    sample_orders,
    to_mlxtend_frame,
    top_products,
)
from instacart_mining.models.association import mine_itemsets

PRIMARY = "#3C78B5"
SECONDARY = "#E07A5F"
NEUTRAL = "#6C757D"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)

ROOT = Path(__file__).resolve().parent.parent
CONFIG = tomllib.loads((ROOT / "config" / "project.toml").read_text(encoding="utf-8"))
DATA = ROOT / CONFIG["paths"]["data_dir"]
DOCS = ROOT / "docs"
FIG = DOCS / "figures"
RULES_CFG = CONFIG["association_rules"]
SEED = CONFIG["reproducibility"]["random_seed"]

SAMPLES = [10_000, 25_000, 50_000, 100_000, 200_000]
SUPPORTS = [0.01, 0.005, 0.002]
ALGORITHMS = ["fpgrowth", "apriori"]
MEMORY_LIMIT_MB = 3_000
TIMEOUT_S = 300
LABELS = {"fpgrowth": "FP-Growth", "apriori": "Apriori"}
COLORS = {"fpgrowth": PRIMARY, "apriori": SECONDARY}
MARKERS = {0.01: "o", 0.005: "s", 0.002: "^"}


def _status_kb(field: str) -> int:
    """Đọc một dòng (kB) trong /proc/self/status, ví dụ VmRSS, VmHWM."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1])
    raise KeyError(field)


def _mine_in_child(
    frame: pd.DataFrame, min_support: float, algorithm: str, results: mp.Queue
) -> None:
    """Chạy trong tiến trình con: giới hạn bộ nhớ, khai phá, gửi kết quả về."""
    # Heap mà tiến trình cha đã free nhưng còn nằm trong RSS sẽ được tái sử dụng mà
    # không làm RSS tăng; trả chúng về hệ điều hành trước khi lấy mốc đo.
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    limit = _status_kb("VmSize") * 1024 + MEMORY_LIMIT_MB * 2**20
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    Path("/proc/self/clear_refs").write_text("5")  # đặt lại mốc RAM đỉnh (VmHWM)
    base_kb = _status_kb("VmRSS")

    start = time.perf_counter()
    try:
        itemsets = mine_itemsets(frame, min_support, RULES_CFG["max_len"], algorithm)
    except MemoryError:
        results.put({"status": "out_of_memory"})
        return
    elapsed = time.perf_counter() - start

    found = {
        tuple(sorted(items)): round(float(support), 9)
        for items, support in zip(itemsets["itemsets"], itemsets["support"])
    }
    results.put(
        {
            "status": "ok",
            "time_s": round(elapsed, 3),
            "memory_mb": round((_status_kb("VmHWM") - base_kb) / 1024, 1),
            "found": found,
        }
    )


def run_once(frame: pd.DataFrame, min_support: float, algorithm: str) -> dict:
    """Chạy một lần trong tiến trình riêng; trả kết quả hoặc trạng thái lỗi."""
    ctx = mp.get_context("fork")
    results = ctx.Queue()
    process = ctx.Process(target=_mine_in_child, args=(frame, min_support, algorithm, results))
    process.start()
    deadline = time.monotonic() + TIMEOUT_S
    while True:
        try:
            result = results.get(timeout=1)
            break
        except queue.Empty:
            if not process.is_alive():
                result = {"status": "crashed"}
                break
            if time.monotonic() > deadline:
                result = {"status": "timeout"}
                break
    process.kill()
    process.join()
    return result


def plot(runs: pd.DataFrame) -> None:
    """A: thời gian, B: RAM theo số đơn; màu = thuật toán, ký hiệu = min_support.

    Lần Apriori vượt giới hạn bộ nhớ ảo được đánh dấu x tại đường giới hạn ở panel B
    (vị trí quy ước, không phải giá trị đo).
    """
    fig, (ax_time, ax_mem) = plt.subplots(1, 2, figsize=(183 / 25.4, 3.0))
    for algorithm in ALGORITHMS:
        for min_support in SUPPORTS:
            group = runs[(runs["algorithm"] == algorithm) & (runs["min_support"] == min_support)]
            done = group[group["status"] == "ok"]
            if done.empty:
                continue
            style = {
                "color": COLORS[algorithm],
                "marker": MARKERS[min_support],
                "markersize": 3.5,
                "linewidth": 1,
                "label": f"{LABELS[algorithm]}, min_support {min_support * 100:g}%".replace(
                    ".", ","
                ),
            }
            ax_time.plot(done["sample_orders"], done["time_s"], **style)
            ax_mem.plot(done["sample_orders"], done["memory_mb"], **style)

    out_of_memory = runs[runs["status"] == "out_of_memory"]
    ax_mem.scatter(
        out_of_memory["sample_orders"],
        [MEMORY_LIMIT_MB] * len(out_of_memory),
        marker="x",
        s=16,
        linewidths=0.9,
        color=SECONDARY,
        zorder=3,
        label="Apriori dừng do vượt giới hạn bộ nhớ ảo",
    )
    ax_mem.axhline(MEMORY_LIMIT_MB, color=NEUTRAL, linewidth=0.6, linestyle="--")
    ax_mem.text(
        SAMPLES[0],
        MEMORY_LIMIT_MB * 1.2,
        f"giới hạn bộ nhớ ảo cấp thêm {MEMORY_LIMIT_MB:,} MB".replace(",", "."),
        color=NEUTRAL,
    )

    for ax, letter, label in [
        (ax_time, "A", "Thời gian khai phá (giây)"),
        (ax_mem, "B", "RAM tăng thêm (MB)"),
    ]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(SAMPLES, [f"{n // 1000}k" for n in SAMPLES])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlabel("Số đơn (giao dịch)")
        ax.set_ylabel(label)
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=8, pad=4)

    handles, labels = ax_mem.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "fig_rules_benchmark.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_rules_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("Đọc dữ liệu ...")
    columns = ["order_id", "product_id"]
    lines = pd.read_csv(
        DATA / CONFIG["data"]["prior_items_file"],
        usecols=columns,
        dtype=dict.fromkeys(columns, "int32"),
    )
    prior_orders = pd.read_csv(DATA / "orders_prior.csv", usecols=["order_id"])
    prior_orders = prior_orders["order_id"].to_numpy()
    top_ids = top_products(product_order_counts(lines), RULES_CFG["top_n"])

    runs = []
    comparisons = []
    failed = set()  # (thuật toán, ngưỡng) đã lỗi ở mẫu nhỏ hơn → bỏ qua mẫu lớn hơn
    for n_orders in SAMPLES:
        order_ids = sample_orders(prior_orders, n_orders, SEED)
        subset = lines[lines["order_id"].isin(order_ids)]
        frame = to_mlxtend_frame(build_basket_matrix(subset, order_ids, top_ids), top_ids)

        for min_support in SUPPORTS:
            found = {}
            for algorithm in ALGORITHMS:
                if (algorithm, min_support) in failed:
                    result = {"status": "skipped"}
                else:
                    result = run_once(frame, min_support, algorithm)
                if result["status"] == "ok":
                    found[algorithm] = result.pop("found")
                    sizes = pd.Series([len(items) for items in found[algorithm]])
                    result["n_itemsets"] = len(found[algorithm])
                    result["itemsets_by_size"] = {
                        int(k): int(v) for k, v in sizes.value_counts().sort_index().items()
                    }
                elif result["status"] != "skipped":
                    failed.add((algorithm, min_support))
                runs.append(
                    {
                        "sample_orders": n_orders,
                        "min_support": min_support,
                        "algorithm": algorithm,
                        **result,
                    }
                )
                print(f"  N={n_orders:>7,}  min_support={min_support:<6} {algorithm:<9}"
                      f" {result['status']:<14} {result.get('time_s', '')}")
            if len(found) == len(ALGORITHMS):
                comparisons.append(
                    {
                        "sample_orders": n_orders,
                        "min_support": min_support,
                        "same_itemsets": found["fpgrowth"] == found["apriori"],
                    }
                )

    summary = {
        "script": "src/benchmark_rules.py",
        "top_n": RULES_CFG["top_n"],
        "max_len": RULES_CFG["max_len"],
        "seed": SEED,
        "memory_limit_mb": MEMORY_LIMIT_MB,
        "memory_limit_kind": "RLIMIT_AS (virtual memory added to child VmSize)",
        "memory_measure": "VmHWM - VmRSS after gc.collect() and malloc_trim(0) in the child",
        "timeout_s": TIMEOUT_S,
        "runs": runs,
        "comparisons": comparisons,
    }
    (DOCS / "rules_benchmark.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot(pd.DataFrame(runs))
    print("Đã ghi docs/rules_benchmark.json và docs/figures/fig_rules_benchmark.pdf/.png")


if __name__ == "__main__":
    main()